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


def _get_clearvoice(model_name):
    if model_name not in _cache:
        from clearvoice import ClearVoice
        cv_name, _ = CLEARVOICE[model_name]
        _cache[model_name] = ClearVoice(task="speech_enhancement", model_names=[cv_name])
    return _cache[model_name]


def _get_inworld(realtime=False):
    key = MODEL_INWORLD_RT if realtime else MODEL_INWORLD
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
    """Return the isolated voice (48 kHz mono, same length as input)."""
    if model_name == MODEL_NONE:
        return y.copy()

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


def save(y: np.ndarray, stem: str, suffix: str, fmt: str) -> str:
    ext = "flac" if fmt == "FLAC" else "wav"
    path = OUT_DIR / f"{stem}_{suffix}.{ext}"
    subtype = "PCM_24" if ext == "flac" else "PCM_16"
    sf.write(str(path), np.clip(y, -1, 1), SR, subtype=subtype)
    return str(path)


# --------------------------------------------------------------------------
# Main processing
# --------------------------------------------------------------------------
def process_one(path, model_name, strength, normalize, fmt,
                do_declick=False, click_sens=50, do_deess=False, deess_amt=50,
                do_breath=False, breath_db=20):
    y = load_audio_48k_mono(path)
    voice = run_model(model_name, y)
    s = strength / 100.0
    # strength = how much of the original is replaced by the clean voice.
    out = s * voice + (1 - s) * y
    n_clicks = n_breaths = 0
    if do_breath:
        out, n_breaths = fx.debreath(out, SR, breath_db)
    if do_declick:
        out, n_clicks = fx.declick(out, SR, click_sens)
    if do_deess:
        out = fx.deess(out, SR, deess_amt)
    noise = y - out  # everything that was taken away
    process_one.last_clicks = n_clicks
    process_one.last_breaths = n_breaths
    if normalize:
        out = normalize_peak(out)
    stem = f"{Path(path).stem}_{time.strftime('%H%M%S')}"
    return (save(out, stem, "clean", fmt),
            save(noise, stem, "removed", fmt),
            len(y) / SR)


def denoise_single(path, model_name, strength, normalize, fmt,
                   do_declick, click_sens, do_deess, deess_amt,
                   do_breath, breath_db, progress=gr.Progress()):
    if not path:
        raise gr.Error("Upload or record some audio first.")
    progress(0.1, desc=f"Running {model_name.split(' - ')[0]} (first use downloads weights)...")
    t0 = time.time()
    clean, removed, dur = process_one(path, model_name, strength, normalize, fmt,
                                      do_declick, click_sens, do_deess, deess_amt,
                                      do_breath, breath_db)
    took = time.time() - t0
    msg = (f"Done: {dur:.1f}s of audio in {took:.1f}s ({device_info()}).\n"
           + (f"Breaths reduced: {process_one.last_breaths}\n" if do_breath else "")
           + (f"Mouth clicks removed: {process_one.last_clicks}\n" if do_declick else "")
           + f"Saved to: {clean}")
    return clean, removed, msg


def denoise_batch(files, model_name, strength, normalize, fmt,
                  do_declick, click_sens, do_deess, deess_amt,
                  do_breath, breath_db, progress=gr.Progress()):
    if not files:
        raise gr.Error("Add some files first.")
    outs, log = [], []
    for i, f in enumerate(files):
        p = f if isinstance(f, str) else f.name
        progress(i / len(files), desc=f"{i + 1}/{len(files)}: {Path(p).name}")
        try:
            clean, _, dur = process_one(p, model_name, strength, normalize, fmt,
                                            do_declick, click_sens, do_deess, deess_amt,
                                            do_breath, breath_db)
            outs.append(clean)
            log.append(f"OK    {Path(p).name} ({dur:.1f}s)")
        except Exception as e:
            log.append(f"FAIL  {Path(p).name}: {e}")
    log.append(f"\nOutput folder: {OUT_DIR}")
    return outs, "\n".join(log)


# --------------------------------------------------------------------------
# UI
# --------------------------------------------------------------------------
def build_ui():
    with gr.Blocks(title="ShinyAudio - AI Denoise") as demo:
        gr.Markdown(f"# ✨ ShinyAudio — AI speech denoise <sup>v{__version__}</sup>\n"
                    f"Running on **{device_info()}**. Works best on speech "
                    "(voice, podcasts, interviews). For music, use a stem separator instead.")
        update_md = gr.Markdown(visible=False)
        demo.load(lambda: gr.update(value=(m := update_banner()), visible=bool(m)),
                  None, update_md, api_visibility="private")

        with gr.Row():
            model = gr.Dropdown(MODELS, value=MODEL_MOSS, label="Denoise model",
                                info="16k models cut everything above 8 kHz (sounds duller) but can be stronger on heavy noise")
            strength = gr.Slider(0, 100, value=100, step=1,
                                 label="Strength % (lower = blend some original back in)")
        with gr.Row():
            normalize = gr.Checkbox(value=True, label="Normalize output to -1 dB peak")
            fmt = gr.Radio(["WAV", "FLAC"], value="WAV", label="Output format")
        with gr.Accordion("Extra cleanup: breaths, mouth clicks & harsh S", open=True):
            with gr.Row():
                do_breath = gr.Checkbox(value=False, label="Reduce breaths")
                breath_db = gr.Slider(0, 40, value=20, step=1,
                                      label="Breath reduction dB (40 = remove)")
            with gr.Row():
                do_declick = gr.Checkbox(value=False, label="Remove mouth clicks")
                click_sens = gr.Slider(0, 100, value=50, step=1,
                                       label="Click sensitivity (higher = catch more)")
            with gr.Row():
                do_deess = gr.Checkbox(value=False, label="De-ess (soften S / SH)")
                deess_amt = gr.Slider(0, 100, value=50, step=1,
                                      label="De-ess amount (50 = up to 9 dB)")
        opts = [model, strength, normalize, fmt, do_declick, click_sens, do_deess, deess_amt,
                do_breath, breath_db]

        with gr.Tab("Single file"):
            inp = gr.Audio(type="filepath", label="Noisy audio (upload or record)",
                           sources=["upload", "microphone"])
            btn = gr.Button("Denoise", variant="primary")
            with gr.Row():
                out_clean = gr.Audio(label="Cleaned", type="filepath")
                out_noise = gr.Audio(label="What was removed", type="filepath")
            status = gr.Textbox(label="Status", lines=2)
            btn.click(denoise_single, [inp] + opts,
                      [out_clean, out_noise, status])

        with gr.Tab("Batch"):
            files = gr.File(file_count="multiple", type="filepath",
                            label="Audio or video files")
            bbtn = gr.Button("Denoise all", variant="primary")
            bout = gr.File(label="Results", file_count="multiple")
            blog = gr.Textbox(label="Log", lines=8)
            bbtn.click(denoise_batch, [files] + opts,
                       [bout, blog])
    return demo


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--share", action="store_true", help="public gradio.live link")
    ap.add_argument("--lan", action="store_true", help="allow other devices on your network")
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args()
    build_ui().queue().launch(
        server_name="0.0.0.0" if a.lan else "127.0.0.1",
        server_port=a.port, share=a.share, inbrowser=not a.no_browser)
