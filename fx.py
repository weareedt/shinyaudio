"""
Speech cleanup effects (pure DSP, no AI model needed):
  - declick(): removes mouth clicks / lip smacks (short high-frequency spikes)
  - deess():   tames harsh "s" / "sh" sounds (dynamic reduction of 4.5-10 kHz)
Both work on mono float32 numpy audio.
"""
import numpy as np
from scipy import signal
from scipy.ndimage import maximum_filter1d, uniform_filter1d


# --------------------------------------------------------------------------
# De-click
# --------------------------------------------------------------------------
def declick(y: np.ndarray, sr: int, sensitivity: float = 50.0) -> tuple[np.ndarray, int]:
    """Remove mouth clicks.

    Clicks are very short (< ~6 ms) bursts of high-frequency energy. We split
    the audio at 2.5 kHz, find spikes in the high band that stand far above
    their surroundings, and duck only the high band there (with short fades),
    so the voice's body underneath is untouched.

    sensitivity 0-100: higher = catches more (quieter) clicks.
    Returns (audio, number_of_clicks_removed).
    """
    if sensitivity <= 0 or y.size < sr // 10:
        return y, 0
    sos = signal.butter(4, 2500, btype="highpass", fs=sr, output="sos")
    high = signal.sosfiltfilt(sos, y)
    low = y - high

    # 1 ms block peaks of the high band
    blk = max(1, int(sr * 0.001))
    nb = len(high) // blk
    hb = np.abs(high[: nb * blk]).reshape(nb, blk).max(axis=1)
    # A click is ISOLATED: much louder than everything 3-15 ms before AND
    # after it. Normal voice buzz repeats every pitch period (3-12 ms), so its
    # neighbours are just as loud and it is left alone.
    near, far = 3, 15
    def side_max(arr, direction):
        out = np.zeros_like(arr)
        for d in range(near, far + 1):
            out = np.maximum(out, np.roll(arr, direction * d))
        return out
    before = side_max(hb, 1)      # values from d blocks earlier
    after = side_max(hb, -1)      # values from d blocks later
    neigh = np.maximum(before, after) + 1e-9
    # threshold: 8x louder than neighbours at sensitivity 0 ... 2x at 100
    k = 8.0 - 6.0 * (sensitivity / 100.0)
    floor = 10 ** (-55 / 20)
    hit_b = (hb > k * neigh) & (hb > floor)
    hit = np.zeros(len(y), dtype=bool)
    hit[: nb * blk] = np.repeat(hit_b, blk)

    # only keep SHORT events (clicks); long ones are real consonants
    max_len = int(sr * 0.006)
    mask = np.zeros_like(y)
    pad = int(sr * 0.001)
    n_clicks = 0
    idx = np.flatnonzero(np.diff(np.concatenate(([0], hit.astype(np.int8), [0]))))
    for s, e in zip(idx[::2], idx[1::2]):
        if e - s <= max_len:
            mask[max(0, s - pad): min(len(y), e + pad)] = 1.0
            n_clicks += 1

    # second pass: BURSTS of clicks (wet mouth crackle) that hide each other
    # from the isolation test above
    for bs, be, n in _burst_spikes(y, sr, high, low, hb, blk, sensitivity, floor):
        s, e = bs * blk, be * blk
        mask[max(0, s - pad): min(len(y), e + pad)] = 1.0
        n_clicks += n
    if n_clicks == 0:
        return y, 0

    # smooth the mask so the duck fades in/out (~1 ms)
    fade = max(1, int(sr * 0.001))
    mask = uniform_filter1d(maximum_filter1d(mask, fade), fade * 2)
    mask = np.clip(mask, 0, 1)
    out = low + high * (1.0 - mask)
    return out.astype(np.float32), n_clicks


def _voiced_frames(y, sr, thr=0.45):
    """Per 10 ms frame: is there a voice pitch (60-400 Hz)? Analysis at 16 kHz,
    40 ms frames, autocorrelation divided by the window's own autocorrelation
    (Boersma), so low voices (~100 Hz) score as high as high ones. Dilated by
    one frame (+-10 ms margin). Returns (voiced, ds, frame, hop)."""
    ds = max(1, sr // 16000)
    a = signal.resample_poly(y, 1, ds) if ds > 1 else y
    asr = sr // ds
    frame, hop = int(asr * 0.040), int(asr * 0.010)
    if len(a) <= frame:
        return np.zeros(0, bool), ds, frame, hop
    n = 1 + (len(a) - frame) // hop
    idx = np.arange(frame)[None, :] + hop * np.arange(n)[:, None]
    w = np.hanning(frame)
    F = a[idx] - a[idx].mean(axis=1, keepdims=True)
    F = F * w[None, :]
    nfft = 2 * frame
    ac = np.fft.irfft(np.abs(np.fft.rfft(F, nfft, axis=1)) ** 2, axis=1)[:, :frame]
    acw = np.fft.irfft(np.abs(np.fft.rfft(w, nfft)) ** 2)[:frame]
    ac = (ac / (ac[:, :1] + 1e-12)) / (acw / acw[0] + 1e-12)
    lo, hi = int(asr / 400), min(int(asr / 60), frame // 2)
    voc = ac[:, lo:hi].max(axis=1)
    rms_db = 10 * np.log10(np.mean(F ** 2, axis=1) + 1e-12)
    voiced = (voc > thr) & (rms_db > rms_db.max() - 50)
    voiced = maximum_filter1d(voiced.astype(np.int8), 3).astype(bool)
    return voiced, ds, frame, hop


def _burst_spikes(y, sr, high, low, hb, blk, sensitivity, floor,
                  ctx_ms=40, max_gap_ms=15, max_run_ms=3, max_span_ms=150,
                  tail_ms=6):
    """Clicks that come in bursts (saliva crackle): list of
    (start_block, end_block, n_clicks) stretches to duck (1 ms blocks).

    A burst spike is a short high-band peak far above the local MEDIAN (a few
    clicks don't raise a median, so neighbouring clicks no longer mask each
    other). Only kept when:
      - 2+ spikes lie within max_gap_ms of each other (a burst),
      - it is in an unvoiced stretch (pause / between words),
      - no sustained loud high band touches the burst (a consonant release or
        "s" is a long run, not separate spikes),
      - the low band (< 2.5 kHz) is not much louder than the high band at that
        moment (that is a voice pulse, e.g. vocal fry, not a click).
    """
    from scipy.ndimage import median_filter
    nb = len(hb)
    ctx = int(ctx_ms)  # blocks are 1 ms
    bg = median_filter(hb, size=2 * ctx + 1, mode="nearest") + 1e-9
    k2 = 6.0 - 3.0 * (sensitivity / 100.0)          # 6x ... 3x above background
    above = (hb > k2 * bg) & (hb > floor)

    # runs of "above": short runs are single spikes. A long run is either
    # consonant noise ("s", "t" aspiration: FLAT, peaks only a few dB over the
    # run's median) or crackle (clicks ringing into each other: PEAKY, clicks
    # stand 8+ dB over the run's median, with dips between them).
    d = np.diff(np.concatenate(([0], above.astype(np.int8), [0])))
    starts, ends = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
    if len(starts) == 0:
        return []
    long_run = np.zeros(nb, dtype=bool)
    loc_max = (hb >= maximum_filter1d(hb, 5))       # peak over +-2 ms
    spikes, run_of = [], {}
    for s, e in zip(starts, ends):
        if e - s <= max_run_ms:
            b = s + int(np.argmax(hb[s:e]))
            spikes.append(b); run_of[b] = (s, e)
            continue
        seg = hb[s:e]
        med = np.median(seg)
        pk = np.flatnonzero(loc_max[s:e] & (seg > 2.5 * med)) + s
        # flat run = consonant noise; a run that goes on well after its last
        # peak is a plosive release + aspiration ("t", "k", "p")
        if len(pk) == 0 or e - pk[-1] > tail_ms:
            long_run[s:e] = True
            continue
        spikes.extend(pk.tolist())
        run_of.update({int(b): (s, e) for b in pk})
    if len(spikes) < 2:
        return []
    spikes = np.array(spikes)

    # a click is treble-heavy; a voice pulse (e.g. vocal fry) is mostly low band
    lb = np.abs(low[: nb * blk]).reshape(nb, blk).max(axis=1)
    ok = lb[spikes] < 2.0 * hb[spikes]

    # unvoiced only
    voiced_f, ds, frame, hop = _voiced_frames(y, sr)
    if len(voiced_f):
        fi = np.clip((spikes * blk / ds - frame // 2) // hop, 0, len(voiced_f) - 1).astype(int)
        ok &= ~voiced_f[fi]
    spikes = spikes[ok]
    if len(spikes) < 2:
        return []

    # group into bursts; keep bursts of 2+ spikes, not touching consonant noise
    margin = 5
    out = []
    groups = np.split(spikes, np.flatnonzero(np.diff(spikes) > max_gap_ms) + 1)
    for g in groups:
        if len(g) < 2 or g[-1] - g[0] > max_span_ms:
            continue
        if long_run[max(0, g[0] - margin): g[-1] + margin + 1].any():
            continue
        # duck the whole stretch of the runs holding the clicks: it is unvoiced
        # and not a consonant, so between clicks there are only click tails
        out.append((min(run_of[b][0] for b in g), max(run_of[b][1] for b in g), len(g)))
    return out


# --------------------------------------------------------------------------
# De-ess
# --------------------------------------------------------------------------
def deess(y: np.ndarray, sr: int, amount: float = 50.0,
          lo_hz: float = 4500.0, hi_hz: float = 10000.0) -> np.ndarray:
    """Reduce sibilance.

    In each ~10 ms frame we compare the sibilant band (lo_hz..hi_hz) to the
    rest of the voice. When the band dominates (an "s"), that band only is
    turned down — the more it dominates, the more reduction.

    amount 0-100 -> max reduction 0..18 dB.
    """
    if amount <= 0:
        return y
    max_red_db = 18.0 * amount / 100.0
    nper = 1024 if sr >= 32000 else 512
    f, t, Z = signal.stft(y, fs=sr, nperseg=nper, noverlap=nper * 3 // 4)
    P = np.abs(Z) ** 2
    band = (f >= lo_hz) & (f <= hi_hz)
    body = (f >= 150) & (f < lo_hz)

    e_band = P[band].sum(axis=0) + 1e-12
    e_body = P[body].sum(axis=0) + 1e-12
    ratio_db = 10 * np.log10(e_band / e_body)          # > 0 => band louder than body
    level_db = 10 * np.log10(e_band + e_body)

    # start acting when the band is within 6 dB of the body, full effect at +6 dB
    over = np.clip((ratio_db + 6.0) / 12.0, 0, 1)
    active = level_db > (np.max(level_db) - 50)         # ignore silence
    red_db = max_red_db * over * active

    # smooth in time: fast attack, slower release
    hop_s = (nper // 4) / sr
    rel = np.exp(-hop_s / 0.060)
    sm = np.empty_like(red_db)
    prev = 0.0
    for i, r in enumerate(red_db):
        prev = r if r > prev else rel * prev + (1 - rel) * r
        sm[i] = prev

    gain = np.ones_like(P)
    # soft spectral edges so it doesn't sound like a hard EQ cut
    w = np.clip((f - (lo_hz - 1000)) / 1000, 0, 1) * np.clip(((hi_hz + 3000) - f) / 3000, 0, 1)
    gain *= 10 ** (-(w[:, None] * sm[None, :]) / 20)
    _, out = signal.istft(Z * gain, fs=sr, nperseg=nper, noverlap=nper * 3 // 4)
    out = out[: len(y)]
    if len(out) < len(y):
        out = np.pad(out, (0, len(y) - len(out)))
    return out.astype(np.float32)


# --------------------------------------------------------------------------
# Breath reduction
# --------------------------------------------------------------------------
def _frame_features(y, sr, frame, hop):
    n = 1 + max(0, (len(y) - frame) // hop)
    idx = np.arange(frame)[None, :] + hop * np.arange(n)[:, None]
    F = y[idx] * np.hanning(frame)[None, :]
    rms_db = 10 * np.log10(np.mean(F ** 2, axis=1) + 1e-12)
    spec = np.abs(np.fft.rfft(F, n=2 * frame, axis=1)) ** 2
    freqs = np.fft.rfftfreq(2 * frame, 1 / sr)
    centroid = (spec * freqs).sum(1) / (spec.sum(1) + 1e-12)
    # voicing = normalised autocorrelation peak in the pitch range (70-400 Hz)
    ac = np.fft.irfft(spec, axis=1)[:, :frame]
    ac = ac / (ac[:, :1] + 1e-12)
    lo, hi = int(sr / 400), int(sr / 70)
    voicing = ac[:, lo:hi].max(axis=1)
    return rms_db, centroid, voicing


def debreath(y: np.ndarray, sr: int, reduce_db: float = 20.0,
             min_ms: float = 180, max_ms: float = 1200) -> tuple[np.ndarray, int]:
    """Turn down breaths between phrases.

    A breath = a stretch that is (a) unvoiced (no pitch), (b) quieter than the
    voice but above silence, (c) not sibilant (spectral centroid < 3.5 kHz),
    and (d) 180 ms - 1.2 s long. Short unvoiced bits ("h", "f", "s", "t")
    are too short or too bright, so they are left alone.

    reduce_db: how much to lower breaths (40+ = basically remove).
    Returns (audio, number_of_breaths).
    """
    if reduce_db <= 0 or len(y) < sr // 2:
        return y, 0
    # decimate to 16 kHz for the analysis only (faster, voice band is enough)
    ds = max(1, sr // 16000)
    a = signal.resample_poly(y, 1, ds) if ds > 1 else y
    asr = sr // ds
    frame, hop = int(asr * 0.030), int(asr * 0.010)
    rms_db, cen, voc = _frame_features(a, asr, frame, hop)

    voiced = (voc > 0.55) & (rms_db > rms_db.max() - 50)
    if voiced.sum() < 10:
        return y, 0
    speech_ref = np.percentile(rms_db[voiced], 90)
    silence = rms_db < speech_ref - 55
    cand = (~voiced) & (~silence) & (rms_db < speech_ref - 6) & (cen < 3500)
    # close tiny gaps (2 frames) inside a breath
    cand = maximum_filter1d(cand.astype(np.int8), 3).astype(bool) & ~voiced

    mask_f = np.zeros(len(rms_db))
    count = 0
    d = np.diff(np.concatenate(([0], cand.astype(np.int8), [0])))
    for s, e in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)):
        dur_ms = (e - s) * 10
        if min_ms <= dur_ms <= max_ms:
            mask_f[s:e] = 1.0
            count += 1
    if count == 0:
        return y, 0

    # frames -> samples, with ~20 ms fades, keep 10 ms margin next to speech
    centers = (np.arange(len(mask_f)) * hop + frame // 2) * ds
    mask = np.interp(np.arange(len(y)), centers, mask_f)
    mask = (mask > 0.5).astype(np.float32)
    shrink = int(sr * 0.010)
    if shrink > 1:  # erode so we never touch the first/last bit of speech
        mask = 1 - maximum_filter1d(1 - mask, 2 * shrink + 1)
    fade = int(sr * 0.020)
    mask = uniform_filter1d(mask, fade)
    gain = 1 - mask * (1 - 10 ** (-reduce_db / 20))
    return (y * gain).astype(np.float32), count
