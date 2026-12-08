"""
ShinyAudio - AI speech denoiser (Gradio UI)

Models:
  - MossFormer2_SE_48K   (ClearerVoice-Studio, Apache-2.0)  -> default
  - Inworld Voice Isolator (Inworld, Apache-2.0)            -> alternative

Run:  python app.py      (then open http://127.0.0.1:7860)
"""

import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import gradio as gr

import fx

SR = 48000  # both models work at 48 kHz
ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "outputs"
OUT_DIR.mkdir(exist_ok=True)


# --------------------------------------------------------------------------
# Version + update check
# --------------------------------------------------------------------------
# Bump VERSION when you publish a change users should get: the update banner only
# appears when the VERSION on GitHub is newer than the local one.
VERSION_URL = "https://raw.githubusercontent.com/weareedt/shinyaudio/main/VERSION"


def _read_version():
    try:
        return (ROOT / "VERSION").read_text().strip()
    except OSError:
        return "0.0.0"


__version__ = _read_version()


def _ver_tuple(v):
    try:
        return tuple(int(x) for x in v.strip().split("."))
    except ValueError:
        return (0,)


_update_cache = {"t": 0.0, "msg": ""}


def update_banner():
    """Markdown for a banner if GitHub has a newer VERSION, else "".
    Checked at most once an hour; silent when offline or disabled."""
    if os.environ.get("SHINYAUDIO_NO_UPDATE_CHECK"):
        return ""
    if time.time() - _update_cache["t"] < 3600:
        return _update_cache["msg"]
    msg = ""
    try:
        import urllib.request
        with urllib.request.urlopen(VERSION_URL, timeout=4) as r:
            latest = r.read(32).decode("utf-8", "ignore").strip()
        if _ver_tuple(latest) > _ver_tuple(__version__):
            msg = (f"### ⬆️ Update available: version {latest} (you have {__version__})\n"
                   "**Pinokio:** stop the app, click **Update**, then **Start**. "
                   "**Manual install:** `git pull`, then run setup again.")
    except Exception:
        pass
    _update_cache.update(t=time.time(), msg=msg)
    return msg

MODEL_MOSS = "MossFormer2 48k (ClearerVoice) - default"
MODEL_INWORLD = "Inworld Voice Isolator 48k"
MODEL_INWORLD_RT = "Inworld Voice Isolator 48k - realtime variant"
MODEL_DF3 = "DeepFilterNet3 48k - fast, light (good on CPU)"
MODEL_GAN = "MossFormerGAN 16k (ClearerVoice) - strong on heavy noise"
MODEL_FRCRN = "FRCRN 16k (ClearerVoice) - classic, gentle"
MODEL_NONE = "None (skip denoise, only breath / click / de-ess)"
MODELS = [MODEL_MOSS, MODEL_INWORLD, MODEL_INWORLD_RT, MODEL_DF3,
          MODEL_GAN, MODEL_FRCRN, MODEL_NONE]

# ClearerVoice models: UI name -> (clearvoice name, native sample rate)
CLEARVOICE = {
    MODEL_MOSS: ("MossFormer2_SE_48K", 48000),
    MODEL_GAN: ("MossFormerGAN_SE_16K", 16000),
    MODEL_FRCRN: ("FRCRN_SE_16K", 16000),
}

_cache = {}


# --------------------------------------------------------------------------
# Device / model loading (lazy: weights download on first use)
# --------------------------------------------------------------------------
def device_info() -> str:
    try:
        import torch
        if torch.cuda.is_available():
            return f"GPU: {torch.cuda.get_device_name(0)}"
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return "GPU: Apple MPS"
        return "CPU only (works, but slower)"
    except Exception as e:  # pragma: no cover
        return f"torch not available: {e}"


def free_gpu_memory():
    """Give PyTorch's reserved-but-unused GPU memory back to the system."""
    import gc
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
        elif getattr(torch, "mps", None) and torch.backends.mps.is_available():
            torch.mps.empty_cache()
    except Exception:
        pass


SR_KEY = "MossFormer2_SR_48K"   # "Restore highs" (speech super-resolution)
_pinned = set()  # models the current job needs together (denoise + restore highs)


def _keep_only(key):
    """Keep one model loaded: unload every other one before `key` is used.
    Switching back to an unloaded model reloads it from disk (a few seconds)."""
    others = [k for k in _cache if k != key and k not in _pinned]
    for k in others:
        del _cache[k]
    if others:
        free_gpu_memory()


def _fetch_clearvoice(cv_name):
    """Download a ClearVoice model ourselves, before ClearVoice would, so the
    training-only files are skipped: MossFormer2_SR_48K's 1.7 GB 'do_*' file
    and MossFormerGAN's discriminator ('*.disc.pt'). ClearVoice looks in
    checkpoints/<name> (relative to the working dir) and only downloads when
    'last_best_checkpoint' is missing there."""
    target = Path("checkpoints") / cv_name
    if (target / "last_best_checkpoint").is_file():
        return
    from huggingface_hub import snapshot_download
    snapshot_download(repo_id=f"alibabasglab/{cv_name}", local_dir=str(target),
                      ignore_patterns=["do_*", "*.disc.pt"])


def _get_clearvoice(model_name):
    _keep_only(model_name)
    if model_name not in _cache:
        from clearvoice import ClearVoice
        cv_name, _ = CLEARVOICE[model_name]
        _fetch_clearvoice(cv_name)
        _cache[model_name] = ClearVoice(task="speech_enhancement", model_names=[cv_name])
    return _cache[model_name]


def _get_sr():
    _keep_only(SR_KEY)
    if SR_KEY not in _cache:
        from clearvoice import ClearVoice
        _fetch_clearvoice(SR_KEY)
        _cache[SR_KEY] = ClearVoice(task="speech_super_resolution", model_names=[SR_KEY])
    return _cache[SR_KEY]


def restore_highs(y: np.ndarray) -> np.ndarray:
    """Rebuild the missing top end of band-limited speech (16k model output,
    phone / old recordings) with ClearVoice MossFormer2_SR_48K. Only adds
    sound above where the input's own content stops; full-band audio is
    returned unchanged without running the model."""
    fc = _content_cutoff(y)
    if fc is None:          # already full-band: nothing to restore
        return y
    try:
        import torch
        no_grad = torch.no_grad()
    except Exception:
        import contextlib
        no_grad = contextlib.nullcontext()
    try:
        with no_grad:
            cv = _get_sr()
            with tempfile.TemporaryDirectory() as td:
                tmp = os.path.join(td, "input.wav")
                sf.write(tmp, y, SR, subtype="FLOAT")
                out = cv(input_path=tmp, online_write=False)
            if isinstance(out, dict):
                out = next(iter(out.values()))
            out = _match_len(out, len(y))
    finally:
        free_gpu_memory()
    # ClearVoice's own band guess can be far too low (it rebuilt 4-8 kHz of
    # real voice, which sounds robotic). Keep every real sample: only take
    # the generated sound above where the input's own content ends.
    from scipy.signal import butter, sosfiltfilt
    sos = butter(8, fc, btype="highpass", fs=SR, output="sos")
    return (y + sosfiltfilt(sos, out - y)).astype(np.float32)


def _content_cutoff(y):
    """Frequency (Hz) where the audio's own content stops, e.g. ~7.9 kHz for a
    16k model's output. None if it already reaches the top (nothing to add)."""
    from scipy.signal import welch
    f, p = welch(y, SR, nperseg=8192)          # ~6 Hz bins
    db = 10 * np.log10(p + 1e-20)
    k = int(round(250 / (f[1] - f[0])))         # smooth over 250 Hz
    sm = np.convolve(db, np.ones(k) / k, mode="same")
    step = int(round(1000 / (f[1] - f[0])))     # compare with 1 kHz higher up
    # a band-limited signal falls off a cliff (> 25 dB within 1 kHz) at its
    # cutoff; natural speech rolls off far more gently
    for i in range(np.searchsorted(f, 2500), len(f) - step):
        if f[i] > 18000:
            break
        if sm[i] - sm[i + step] > 25:
            return float(f[i] - 300)
    return None


def _get_inworld(realtime=False):
    key = MODEL_INWORLD_RT if realtime else MODEL_INWORLD
    _keep_only(key)
    if key not in _cache:
        from inworld import voice_isolation
        if realtime:
            _cache[key] = voice_isolation.VoiceIsolator(
                "inworld/voice-isolator", mode="streaming", lookahead_frames=2)
        else:
            _cache[key] = voice_isolation.VoiceIsolator("inworld/voice-isolator")
    return _cache[key]


def _df_shim():
    """DeepFilterNet 0.5.6 imports torchaudio.backend.common, which newer
    torchaudio removed. It is only used for file I/O (which we don't use),
    so provide a stub module before importing df."""
    import sys
    import types
    if "torchaudio.backend.common" in sys.modules:
        return
    try:
        import torchaudio.backend.common  # noqa: F401  (old torchaudio: fine)
        return
    except Exception:
        pass
    b = types.ModuleType("torchaudio.backend")
    c = types.ModuleType("torchaudio.backend.common")

    class AudioMetaData:  # placeholder
        pass
    c.AudioMetaData = AudioMetaData
    b.common = c
    sys.modules["torchaudio.backend"] = b
    sys.modules["torchaudio.backend.common"] = c


def _get_df3():
    _keep_only(MODEL_DF3)
    if MODEL_DF3 not in _cache:
        _df_shim()
        from df.enhance import init_df
        model, state, _ = init_df(log_level="ERROR")
        _cache[MODEL_DF3] = (model, state)
    return _cache[MODEL_DF3]


def _resample(y, sr_from, sr_to):
    if sr_from == sr_to:
        return y
    from math import gcd
    from scipy.signal import resample_poly
    g = gcd(sr_from, sr_to)
    return resample_poly(y, sr_to // g, sr_from // g).astype(np.float32)


# --------------------------------------------------------------------------
# Audio helpers
# --------------------------------------------------------------------------
def load_audio_48k_mono(path: str) -> np.ndarray:
    """Load any audio/video file as 48 kHz mono float32.
    Uses ffmpeg when available (handles mp3/m4a/mp4/mov...), else librosa."""
    if shutil.which("ffmpeg"):
        cmd = ["ffmpeg", "-v", "error", "-i", path, "-vn", "-ac", "1",
               "-ar", str(SR), "-f", "f32le", "-"]
        raw = subprocess.run(cmd, capture_output=True, check=True).stdout
        y = np.frombuffer(raw, dtype=np.float32).copy()
    else:
        import librosa
        y, _ = librosa.load(path, sr=SR, mono=True)
        y = y.astype(np.float32)
    if y.size == 0:
        raise gr.Error("Could not read any audio from that file.")
    return y


def _match_len(y: np.ndarray, n: int) -> np.ndarray:
    y = np.asarray(y, dtype=np.float32).squeeze()
    if y.ndim > 1:  # (channels, samples) or (samples, channels) -> mono
        y = y.mean(axis=0) if y.shape[0] < y.shape[-1] else y.mean(axis=1)
    if len(y) >= n:
        return y[:n]
    return np.pad(y, (0, n - len(y)))


def run_model(model_name: str, y: np.ndarray) -> np.ndarray:
    """Return the isolated voice (48 kHz mono, same length as input).
    Runs without gradient tracking and hands the job's working memory back to
    the system afterwards, so an idle app only holds the one loaded model."""
    if model_name == MODEL_NONE:
        _keep_only(MODEL_NONE)          # no AI needed: unload any model
        return y.copy()
    try:
        import torch
        no_grad = torch.no_grad()
    except Exception:
        import contextlib
        no_grad = contextlib.nullcontext()
    try:
        with no_grad:
            return _run_model(model_name, y)
    finally:
        free_gpu_memory()


def _run_model(model_name: str, y: np.ndarray) -> np.ndarray:
    if model_name in (MODEL_INWORLD, MODEL_INWORLD_RT):
        iso = _get_inworld(realtime=(model_name == MODEL_INWORLD_RT))
        voice = iso.isolate(y, SR)  # chunks long audio internally
        if hasattr(voice, "detach"):
            voice = voice.detach().cpu().numpy()

    elif model_name == MODEL_DF3:
        import torch
        model, state = _get_df3()
        from df.enhance import enhance
        x = _resample(y, SR, state.sr())
        voice = enhance(model, state, torch.from_numpy(x)[None]).squeeze(0).cpu().numpy()
        voice = _resample(voice, state.sr(), SR)

    elif model_name in CLEARVOICE:
        cv = _get_clearvoice(model_name)
        _, native_sr = CLEARVOICE[model_name]
        x = _resample(y, SR, native_sr)
        # ClearVoice works on files; write a temp wav at the model's rate
        with tempfile.TemporaryDirectory() as td:
            tmp = os.path.join(td, "input.wav")
            sf.write(tmp, x, native_sr, subtype="FLOAT")
            voice = cv(input_path=tmp, online_write=False)
        if isinstance(voice, dict):
            voice = next(iter(voice.values()))
        voice = _resample(np.asarray(voice, dtype=np.float32).squeeze(), native_sr, SR)
    else:
        raise gr.Error(f"Unknown model: {model_name}")
    return _match_len(voice, len(y))


def normalize_peak(y: np.ndarray, peak_db: float = -1.0) -> np.ndarray:
    peak = float(np.max(np.abs(y))) if y.size else 0.0
    if peak < 1e-6:
        return y
    target = 10 ** (peak_db / 20)
    return y * (target / peak)


def input_channels(path) -> int:
    """Channels of the original file: 1 = mono, 2 = stereo (more is saved as
    stereo). Results are saved with the same count, because a mono file in a
    stereo project often plays on the LEFT side only."""
    try:
        return min(2, max(1, sf.info(path).channels))
    except Exception:
        pass
    probe = shutil.which("ffprobe")
    if probe:
        try:
            r = subprocess.run([probe, "-v", "error", "-select_streams", "a:0",
                                "-show_entries", "stream=channels", "-of", "csv=p=0", path],
                               capture_output=True, text=True, timeout=20)
            return min(2, max(1, int(r.stdout.strip().splitlines()[0])))
        except Exception:
            pass
    return 2  # unknown (e.g. video without ffprobe): stereo is the safe choice


def save(y: np.ndarray, stem: str, suffix: str, fmt: str, channels: int = 1) -> str:
    ext = "flac" if fmt == "FLAC" else "wav"
    path = OUT_DIR / f"{stem}_{suffix}.{ext}"
    subtype = "PCM_24" if ext == "flac" else "PCM_16"
    y = np.clip(y, -1, 1)
    if channels == 2:  # same voice in both ears
        y = np.stack([y, y], axis=1)
    sf.write(str(path), y, SR, subtype=subtype)
    return str(path)


# --------------------------------------------------------------------------
# Main processing
# --------------------------------------------------------------------------
# Three steps, each usable on its own:
#   step 1  AI denoise      original -> model -> strength blend
#   step 2  extra cleanup   (step 1 result or original) -> breath -> click -> de-ess
#   step 3  voice tone      (latest result or original) -> pitch -> EQ -> softness -> loudness
# Each step saves its result and "what was removed" by that step. Peak
# normalising is applied to the saved result only; the next step always works
# on the un-normalised audio, so "removed" stays exact.

def denoise_step(y, model_name, strength, restore=False):
    # with "Restore highs" both models stay loaded for the job (batch: no reloads)
    _pinned.clear()
    if restore:
        _pinned.update({model_name, SR_KEY})
    voice = run_model(model_name, y)
    if restore:
        voice = restore_highs(voice)
    s = strength / 100.0
    # strength = how much of the original is replaced by the clean voice
    return (s * voice + (1 - s) * y).astype(np.float32)


def cleanup_step(y, do_declick=False, click_sens=50, do_deess=False, deess_amt=50,
                 do_breath=False, breath_db=20):
    """Returns (audio, n_breaths, n_clicks)."""
    out, n_breaths, n_clicks = y, 0, 0
    if do_breath:
        out, n_breaths = fx.debreath(out, SR, breath_db)
    if do_declick:
        out, n_clicks = fx.declick(out, SR, click_sens)
    if do_deess:
        out = fx.deess(out, SR, deess_amt)
    return out.astype(np.float32), n_breaths, n_clicks


LOUDNESS = {  # Step 3 loudness choices -> target LUFS (None = off)
    "Off (use the -1 dB peak setting)": None,
    "-16 LUFS (podcasts)": -16.0,
    "-14 LUFS (YouTube, Spotify)": -14.0,
    "-19 LUFS (quieter podcast)": -19.0,
    "-23 LUFS (broadcast, EBU R128)": -23.0,
}
LOUD_OFF = next(iter(LOUDNESS))
TONE_DEFAULTS = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, LOUD_OFF)  # pitch bass warmth presence air softness loud


def _any_tone(pitch, bass, warmth, presence, air, softness, loud):
    return any(abs(float(v)) > 1e-6 for v in (pitch, bass, warmth, presence, air, softness)) \
        or LOUDNESS.get(loud) is not None


def tone_step(y, pitch=0.0, bass=0.0, warmth=0.0, presence=0.0, air=0.0, softness=0.0):
    return fx.voice_tone(y, SR, bass_db=bass, warmth_db=warmth, presence_db=presence,
                         air_db=air, softness=softness, semitones=pitch)


def _level(out, normalize, loud):
    """Final level: LUFS target (with -1 dB peak limiter) if chosen, else the
    peak normalise checkbox. Returns (audio, note)."""
    target = LOUDNESS.get(loud)
    if target is not None:
        out, before = fx.loudness(out, SR, target)
        return out, (f"loudness {before:.1f} -> {target:.0f} LUFS" if np.isfinite(before)
                     else "loudness: audio too quiet to measure, left as is")
    return (normalize_peak(out) if normalize else out), ""


def _finish(out, removed, stem, suffix, removed_suffix, normalize, fmt, channels=1):
    if normalize:
        out = normalize_peak(out)
    return (save(out, stem, suffix, fmt, channels),
            save(removed, stem, removed_suffix, fmt, channels))


def _stem(path):
    return f"{Path(path).stem}_{time.strftime('%H%M%S')}"


def _any_cleanup(do_declick, do_deess, do_breath):
    return bool(do_declick or do_deess or do_breath)


def _cleanup_report(do_breath, n_breaths, do_declick, n_clicks, do_deess):
    parts = []
    if do_breath:
        parts.append(f"breaths reduced: {n_breaths}")
    if do_declick:
        parts.append(f"mouth clicks removed: {n_clicks}")
    if do_deess:
        parts.append("de-ess on")
    return ", ".join(parts)


def process_one(path, model_name, strength, normalize, fmt,
                do_declick=False, click_sens=50, do_deess=False, deess_amt=50,
                do_breath=False, breath_db=20, restore=False,
                pitch=0.0, bass=0.0, warmth=0.0, presence=0.0, air=0.0, softness=0.0,
                loud=LOUD_OFF):
    """All steps in one go (Batch tab and the /denoise_single API). "removed"
    is what steps 1 + 2 took out (step 3 changes tone, it removes nothing)."""
    y = load_audio_48k_mono(path)
    out = denoise_step(y, model_name, strength, restore)
    out, n_breaths, n_clicks = cleanup_step(out, do_declick, click_sens, do_deess,
                                            deess_amt, do_breath, breath_db)
    process_one.last_clicks = n_clicks
    process_one.last_breaths = n_breaths
    removed = y - out
    out = tone_step(out, pitch, bass, warmth, presence, air, softness)
    out, process_one.last_level = _level(out, normalize, loud)
    stem, ch = _stem(path), input_channels(path)
    return (save(out, stem, "clean", fmt, ch), save(removed, stem, "removed", fmt, ch),
            len(y) / SR)


# ---- Progress messages ---------------------------------------------------
_speed = {}  # model -> seconds of processing per second of audio (this session)


def model_label(model_name):
    return model_name.split(" (")[0].split(" - ")[0]


def load_model(model_name):
    """Load a model (and unload the others) without running it."""
    if model_name in (MODEL_INWORLD, MODEL_INWORLD_RT):
        _get_inworld(realtime=(model_name == MODEL_INWORLD_RT))
    elif model_name == MODEL_DF3:
        _get_df3()
    elif model_name in CLEARVOICE:
        _get_clearvoice(model_name)
    else:
        _keep_only(MODEL_NONE)


def _prepare_model(model_name, seconds, progress, at=0.05, prefix=""):
    """Load the model if needed, with honest messages: 'Loading' only when it
    is not in memory yet ('downloads' only the very first time), then
    'Running ... about Ns' once this model's speed is known."""
    if model_name == MODEL_NONE:
        return
    name = model_label(model_name)
    if model_name not in _cache:
        progress(at, desc=f"{prefix}Loading {name} (downloads only on its very first use)...")
        load_model(model_name)
    est = _speed.get(model_name)
    eta = f", about {est * seconds:.0f}s" if est else ""
    progress(at + 0.05, desc=f"{prefix}Running {name} on {seconds:.0f}s of audio{eta}...")


def _note_speed(model_name, seconds, took):
    if model_name != MODEL_NONE and seconds > 1:
        _speed[model_name] = took / seconds


# ---- Single file: un-normalised step results, for the next step ----------
def _keep_raw(out, stem, step):
    raw = OUT_DIR / ".work" / f"{stem}_step{step}.npy"
    raw.parent.mkdir(exist_ok=True)
    for old in raw.parent.glob("*.npy"):      # drop copies older than a day
        if time.time() - old.stat().st_mtime > 86400:
            old.unlink(missing_ok=True)
    np.save(raw, out)
    return str(raw)


def _latest(path, state, keys):
    """The newest un-normalised result for this input among `keys`
    (e.g. ("raw2", "raw")), else None."""
    if not state or state.get("input") != path:
        return None
    for k in keys:
        if state.get(k) and Path(state[k]).exists():
            return k
    return None


# ---- Single file, step 1 -------------------------------------------------
def ui_denoise(path, model_name, strength, normalize, fmt, restore=False,
               progress=gr.Progress()):
    if not path:
        raise gr.Error("Upload or record some audio first.")
    t0 = time.time()
    progress(0.02, desc="Reading audio...")
    y = load_audio_48k_mono(path)
    _prepare_model(model_name, len(y) / SR, progress)
    t1 = time.time()
    if restore:
        progress(0.1, desc="Denoising, then restoring highs (the restore model "
                           "downloads on its very first use)...")
    out = denoise_step(y, model_name, strength, restore)
    if not restore:
        _note_speed(model_name, len(y) / SR, time.time() - t1)
    progress(0.95, desc="Saving...")
    stem = _stem(path)
    den, rem = _finish(out, y - out, stem, "denoised", "denoised_removed", normalize, fmt,
                       input_channels(path))
    state = {"input": path, "stem": stem, "raw": _keep_raw(out, stem, 1)}
    msg = (f"Step 1 done: {len(y) / SR:.1f}s of audio in {time.time() - t0:.1f}s "
           f"({device_info()}).\nSaved to: {den}\n"
           "Listen, then run step 2 or 3 if it still needs work.")
    return den, rem, msg, state, None, None, None


# ---- Single file, step 2 -------------------------------------------------
def ui_cleanup(path, state, normalize, fmt, do_declick, click_sens, do_deess, deess_amt,
               do_breath, breath_db, progress=gr.Progress()):
    if not path:
        raise gr.Error("Upload or record some audio first.")
    if not _any_cleanup(do_declick, do_deess, do_breath):
        raise gr.Error("Turn on at least one of: Reduce breaths, Remove mouth clicks, De-ess.")
    progress(0.2, desc="Extra cleanup...")
    t0 = time.time()
    if _latest(path, state, ("raw",)):
        y = np.load(state["raw"])
        stem, source = state["stem"], "the step 1 result"
        state = {k: v for k, v in state.items() if k != "raw2"}
    else:
        y = load_audio_48k_mono(path)
        stem, source = _stem(path), "the original (step 1 not run)"
        state = {"input": path, "stem": stem}
    out, n_breaths, n_clicks = cleanup_step(y, do_declick, click_sens, do_deess,
                                            deess_amt, do_breath, breath_db)
    clean, rem = _finish(out, y - out, stem, "clean", "cleanup_removed", normalize, fmt,
                         input_channels(path))
    state["raw2"] = _keep_raw(out, stem, 2)
    msg = (f"Step 2 done on {source} in {time.time() - t0:.1f}s: "
           f"{_cleanup_report(do_breath, n_breaths, do_declick, n_clicks, do_deess)}.\n"
           f"Saved to: {clean}")
    return clean, rem, msg, state, None


# ---- Single file, step 3 -------------------------------------------------
def ui_tone(path, state, normalize, fmt, pitch, bass, warmth, presence, air, softness, loud,
            progress=gr.Progress()):
    if not path:
        raise gr.Error("Upload or record some audio first.")
    if not _any_tone(pitch, bass, warmth, presence, air, softness, loud):
        raise gr.Error("All voice tone controls are at 0 and loudness is off: nothing to change.")
    progress(0.2, desc="Voice tone...")
    t0 = time.time()
    k = _latest(path, state, ("raw2", "raw"))
    if k:
        y, stem = np.load(state[k]), state["stem"]
        source = "the step 2 result" if k == "raw2" else "the step 1 result"
    else:
        y, stem, source = load_audio_48k_mono(path), _stem(path), "the original"
    out = tone_step(y, pitch, bass, warmth, presence, air, softness)
    out, note = _level(out, normalize, loud)
    res = save(out, stem, "tone", fmt, input_channels(path))
    msg = (f"Step 3 done on {source} in {time.time() - t0:.1f}s"
           + (f" ({note})" if note else "") + f".\nSaved to: {res}")
    return res, msg


def ui_new_input(_):
    """New file: forget the old step results and clear the result players."""
    return None, None, None, None, None, None, ""


# ---- API: both steps in one call (kept for scripts) ----------------------
def denoise_single(path, model_name, strength, normalize, fmt,
                   do_declick, click_sens, do_deess, deess_amt,
                   do_breath, breath_db, restore=False,
                   pitch=0.0, bass=0.0, warmth=0.0, presence=0.0, air=0.0, softness=0.0,
                   loud=LOUD_OFF, progress=gr.Progress()):
    if not path:
        raise gr.Error("Upload or record some audio first.")
    t0 = time.time()
    if model_name != MODEL_NONE and model_name not in _cache:
        progress(0.05, desc=f"Loading {model_label(model_name)} (downloads only on its very first use)...")
        load_model(model_name)
    progress(0.1, desc=f"Running {model_label(model_name)}...")
    clean, removed, dur = process_one(path, model_name, strength, normalize, fmt,
                                      do_declick, click_sens, do_deess, deess_amt,
                                      do_breath, breath_db, restore,
                                      pitch, bass, warmth, presence, air, softness, loud)
    took = time.time() - t0
    msg = (f"Done: {dur:.1f}s of audio in {took:.1f}s ({device_info()}).\n"
           + (f"Breaths reduced: {process_one.last_breaths}\n" if do_breath else "")
           + (f"Mouth clicks removed: {process_one.last_clicks}\n" if do_declick else "")
           + (f"{process_one.last_level[0].upper()}{process_one.last_level[1:]}\n"
              if process_one.last_level else "")
           + f"Saved to: {clean}")
    return clean, removed, msg


def denoise_batch(files, model_name, strength, normalize, fmt,
                  do_declick, click_sens, do_deess, deess_amt,
                  do_breath, breath_db, restore=False,
                  pitch=0.0, bass=0.0, warmth=0.0, presence=0.0, air=0.0, softness=0.0,
                  loud=LOUD_OFF, progress=gr.Progress()):
    if not files:
        raise gr.Error("Add some files first.")
    outs, log = [], []
    if model_name != MODEL_NONE and model_name not in _cache:
        progress(0, desc=f"Loading {model_label(model_name)} (downloads only on its very first use)...")
        load_model(model_name)
    for i, f in enumerate(files):
        p = f if isinstance(f, str) else f.name
        progress(i / len(files), desc=f"{i + 1}/{len(files)}: {Path(p).name} ({model_label(model_name)})")
        try:
            clean, _, dur = process_one(p, model_name, strength, normalize, fmt,
                                        do_declick, click_sens, do_deess, deess_amt,
                                        do_breath, breath_db, restore,
                                        pitch, bass, warmth, presence, air, softness, loud)
            outs.append(clean)
            log.append(f"OK    {Path(p).name} ({dur:.1f}s)")
        except Exception as e:
            log.append(f"FAIL  {Path(p).name}: {e}")
    log.append(f"\nOutput folder: {OUT_DIR}")
    return outs, "\n".join(log)


# --------------------------------------------------------------------------
# UI
# --------------------------------------------------------------------------
# Pause every <audio>/<video> on the page, also those inside the players'
# shadow DOM (the waveform player keeps its media element there).
STOP_PLAYERS_JS = """() => {
  const walk = (root) => {
    root.querySelectorAll("audio, video").forEach((m) => m.pause());
    root.querySelectorAll("*").forEach((el) => { if (el.shadowRoot) walk(el.shadowRoot); });
  };
  walk(document);
}"""


def build_ui():
    with gr.Blocks(title="ShinyAudio - AI Denoise") as demo:
        gr.Markdown(f"# ✨ ShinyAudio — AI speech denoise <sup>v{__version__}</sup>\n"
                    f"Running on **{device_info()}**. Works best on speech "
                    "(voice, podcasts, interviews). For music, use a stem separator instead.")
        update_md = gr.Markdown(visible=False)
        demo.load(lambda: gr.update(value=(m := update_banner()), visible=bool(m)),
                  None, update_md, api_visibility="private")

        with gr.Row():
            normalize = gr.Checkbox(value=True, label="Normalize results to -1 dB peak")
            fmt = gr.Radio(["WAV", "FLAC"], value="WAV", label="Output format")

        # settings live outside the tabs so Batch uses the same ones
        with gr.Row(equal_height=False):
            with gr.Column():
                gr.Markdown("### Step 1 · AI denoise")
                model = gr.Dropdown(MODELS, value=MODEL_MOSS, label="Denoise model",
                                    info="16k models cut everything above 8 kHz (sounds duller) but can be stronger on heavy noise")
                strength = gr.Slider(0, 100, value=100, step=1,
                                     label="Strength % (lower = blend some original back in)")
                restore = gr.Checkbox(value=False, label="Restore highs (AI)",
                                      info="Rebuilds the missing top end. For the 16k models "
                                           "or band-limited (phone / old) recordings; full-band audio is left as is.")
            with gr.Column():
                gr.Markdown("### Step 2 · Extra cleanup (optional, no AI)")
                with gr.Group():  # one panel instead of three separate cards
                    with gr.Row(equal_height=True):
                        do_breath = gr.Checkbox(value=False, label="Reduce breaths",
                                                container=False, scale=1, min_width=160)
                        breath_db = gr.Slider(0, 40, value=20, step=1, scale=3,
                                              label="Breath reduction dB (40 = remove)")
                    with gr.Row(equal_height=True):
                        do_declick = gr.Checkbox(value=False, label="Remove mouth clicks",
                                                 container=False, scale=1, min_width=160)
                        click_sens = gr.Slider(0, 150, value=50, step=1, scale=3,
                                               label="Click sensitivity (higher = catch more; "
                                                     "100-150 = extra, may soften a \"t\")")
                    with gr.Row(equal_height=True):
                        do_deess = gr.Checkbox(value=False, label="De-ess (soften S / SH)",
                                               container=False, scale=1, min_width=160)
                        deess_amt = gr.Slider(0, 100, value=50, step=1, scale=3,
                                              label="De-ess amount (50 = up to 9 dB)")
        gr.Markdown("### Step 3 · Voice tone (optional, no AI)")
        with gr.Group():
            with gr.Row():
                pitch = gr.Slider(-4, 4, value=0, step=0.5, label="Pitch (semitones)",
                                  info="Keeps the voice's natural tone; ±2 stays natural")
                softness = gr.Slider(0, 100, value=0, step=1, label="Softness",
                                     info="Takes the edge off harsh, shouty parts (2-6 kHz)")
                loud = gr.Dropdown(list(LOUDNESS), value=LOUD_OFF, label="Loudness",
                                   info="Even out level to a standard; peaks kept under -1 dB")
            with gr.Row():
                bass = gr.Slider(-12, 12, value=0, step=0.5, label="Bass dB (120 Hz)",
                                 info="Body, chest")
                warmth = gr.Slider(-6, 6, value=0, step=0.5, label="Warmth dB (300 Hz)",
                                   info="Fullness; minus = less boxy")
                presence = gr.Slider(-6, 6, value=0, step=0.5, label="Presence dB (3.5 kHz)",
                                     info="Clarity, forwardness")
                air = gr.Slider(-6, 6, value=0, step=0.5, label="Air dB (10 kHz)",
                                info="Sparkle, breathiness")
        fx_opts = [do_declick, click_sens, do_deess, deess_amt, do_breath, breath_db]
        tone_opts = [pitch, bass, warmth, presence, air, softness, loud]
        opts = [model, strength, normalize, fmt] + fx_opts + [restore] + tone_opts

        with gr.Tab("Single file"):
            inp = gr.Audio(type="filepath", label="Original audio (upload or record)",
                           sources=["upload", "microphone"])
            state = gr.State(None)

            btn1 = gr.Button("1 · AI denoise", variant="primary")
            with gr.Row():
                out_den = gr.Audio(label="Step 1: denoised", type="filepath")
                out_den_rem = gr.Audio(label="Step 1: what the AI removed", type="filepath")

            btn2 = gr.Button("2 · Apply extra cleanup", variant="secondary")
            gr.Markdown("Runs on the step 1 result. **Only need the cleanup?** Skip step 1 "
                        "and click this straight away: it then runs on the original.")
            with gr.Row():
                out_clean = gr.Audio(label="Step 2: final (denoised + cleanup)", type="filepath")
                out_clean_rem = gr.Audio(label="Step 2: what the cleanup removed", type="filepath")

            btn3 = gr.Button("3 · Apply voice tone", variant="secondary")
            gr.Markdown("Runs on the newest result above (step 2, else step 1), "
                        "or on the original if neither was run.")
            out_tone = gr.Audio(label="Step 3: with voice tone", type="filepath")
            status = gr.Textbox(label="Status", lines=3)

            # stop any player that is still playing when a step starts again
            for b in (btn1, btn2, btn3):
                b.click(None, js=STOP_PLAYERS_JS, api_visibility="private")
            btn1.click(ui_denoise, [inp, model, strength, normalize, fmt, restore],
                       [out_den, out_den_rem, status, state, out_clean, out_clean_rem, out_tone],
                       api_visibility="private")
            btn2.click(ui_cleanup, [inp, state, normalize, fmt] + fx_opts,
                       [out_clean, out_clean_rem, status, state, out_tone],
                       api_visibility="private")
            btn3.click(ui_tone, [inp, state, normalize, fmt] + tone_opts,
                       [out_tone, status], api_visibility="private")
            inp.change(ui_new_input, inp,
                       [state, out_den, out_den_rem, out_clean, out_clean_rem, out_tone, status],
                       api_visibility="private")

            # API only: both steps in one call (no button on the page)
            api_btn = gr.Button(visible=False)
            api_btn.click(denoise_single, [inp] + opts,
                          [out_clean, out_clean_rem, status], api_name="denoise_single")

        with gr.Tab("Batch"):
            gr.Markdown("Runs step 1, then any step 2 effects that are turned on, then "
                        "step 3 voice tone if any control is set, with the settings above.")
            files = gr.File(file_count="multiple", type="filepath",
                            label="Audio or video files")
            bbtn = gr.Button("Process all", variant="primary")
            bout = gr.File(label="Results", file_count="multiple")
            blog = gr.Textbox(label="Log", lines=8)
            bbtn.click(denoise_batch, [files] + opts, [bout, blog])
    return demo


def _quiet_disconnect_errors():
    """Hide the long, harmless 'h11 LocalProtocolError: Too much data for
    declared Content-Length' tracebacks. They come from the web server when a
    file's size no longer matches what was announced for a request (e.g. the
    browser reloads or re-fetches a player file mid-transfer); the page just
    asks again and nothing is lost. Other errors are still shown."""
    import logging

    class _Filter(logging.Filter):
        def filter(self, record):
            exc = record.exc_info[1] if record.exc_info else None
            return not (exc is not None and type(exc).__name__ == "LocalProtocolError")

    logging.getLogger("uvicorn.error").addFilter(_Filter())


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--share", action="store_true", help="public gradio.live link")
    ap.add_argument("--lan", action="store_true", help="allow other devices on your network")
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args()
    _quiet_disconnect_errors()
    build_ui().queue().launch(
        server_name="0.0.0.0" if a.lan else "127.0.0.1",
        server_port=a.port, share=a.share, inbrowser=not a.no_browser)
