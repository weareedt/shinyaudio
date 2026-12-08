"""
Speech cleanup effects (pure DSP, no AI model needed):
  - declick(): removes mouth clicks / lip smacks (short high-frequency spikes)
  - deess():   tames harsh "s" / "sh" sounds (dynamic reduction of 4.5-10 kHz)
  - debreath(): turns down breaths between phrases
  - voice_tone(): pitch, bass / warmth / presence / air EQ, softness
  - loudness(): LUFS normalisation with a peak limiter
All work on mono float32 numpy audio.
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

    sensitivity 0-150: higher = catches more (quieter) clicks. 100-150 is an
    "extra" range for heavy mouth noise: it also reaches quieter clicks and
    clicks closer to the voice, with more risk of softening a "t" or "k".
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
    # threshold: 8x louder than neighbours at sensitivity 0 ... 2x at 100,
    # then on to 1.6x at 150; the level floor drops from -55 to -62 dBFS
    k, floor = _click_thresholds(sensitivity)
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

    # third pass: clicks / crackle ON TOP of voiced speech (the passes above
    # miss them: voice pulses are as loud as the clicks there)
    vgain, n_voiced = _voiced_clicks(y, sr, high, sensitivity, floor)
    n_clicks += n_voiced
    # fourth pass: loud clicks / crackle in PAUSES, turned down in full (no
    # voice to protect there, and loud clicks have low-frequency energy too)
    pgain, n_pause = _pause_crackle(y, sr, sensitivity)
    n_clicks += n_pause
    if n_clicks == 0:
        return y, 0

    # smooth the mask so the duck fades in/out (~1 ms)
    fade = max(1, int(sr * 0.001))
    mask = uniform_filter1d(maximum_filter1d(mask, fade), fade * 2)
    mask = np.clip(mask, 0, 1)
    out = (low + high * (1.0 - mask) * vgain) * pgain
    return out.astype(np.float32), n_clicks


def _pitch_periods(y, sr):
    """Per 10 ms frame: the voice's pitch period in seconds (0 = unvoiced).
    Same analysis as _voiced_frames (16 kHz, 40 ms, window-normalised
    autocorrelation). Returns (periods, frame_hop_s, first_frame_centre_s)."""
    ds = max(1, sr // 16000)
    a = signal.resample_poly(y, 1, ds) if ds > 1 else y
    asr = sr // ds
    frame, hop = int(asr * 0.040), int(asr * 0.010)
    if len(a) <= frame:
        return np.zeros(0), hop / asr, frame / asr / 2
    n = 1 + (len(a) - frame) // hop
    idx = np.arange(frame)[None, :] + hop * np.arange(n)[:, None]
    w = np.hanning(frame)
    F = (a[idx] - a[idx].mean(axis=1, keepdims=True)) * w[None, :]
    nfft = 2 * frame
    ac = np.fft.irfft(np.abs(np.fft.rfft(F, nfft, axis=1)) ** 2, axis=1)[:, :frame]
    acw = np.fft.irfft(np.abs(np.fft.rfft(w, nfft)) ** 2)[:frame]
    ac = (ac / (ac[:, :1] + 1e-12)) / (acw / acw[0] + 1e-12)
    lo, hi = int(asr / 400), min(int(asr / 60), frame // 2)
    lag = lo + ac[:, lo:hi].argmax(axis=1)
    voc = ac[np.arange(n), lag]
    rms_db = 10 * np.log10(np.mean(F ** 2, axis=1) + 1e-12)
    per = np.where((voc > 0.45) & (rms_db > rms_db.max() - 50), lag / asr, 0.0)
    return per, hop / asr, frame / asr / 2


def _voiced_clicks(y, sr, high, sensitivity, floor, max_ms=3.0):
    """Clicks ON TOP of voiced speech (wet mouth crackle while talking).

    A voice pulse's high band repeats every pitch period; a click doesn't. So
    a 0.5 ms block is a click when it is far louder than the same spot 1 and 2
    periods before and after (median of the 4, +-1 block for jitter). There
    the high band is turned down to that reference level, so the voice's own
    highs stay. Returns (gain for the high band, number of clicks)."""
    per, fhop, foff = _pitch_periods(y, sr)
    ones = np.ones(len(y), dtype=np.float32)
    if not len(per) or not (per > 0).any():
        return ones, 0
    blk = max(1, int(sr * 0.0005))
    nb = len(high) // blk
    hb = np.abs(high[: nb * blk]).reshape(nb, blk).max(axis=1)
    tb = (np.arange(nb) + 0.5) * blk / sr
    fi = np.clip(np.round((tb - foff) / fhop).astype(int), 0, len(per) - 1)
    P = per[fi]
    Tb = np.round(P * sr / blk).astype(int)
    hbm = maximum_filter1d(hb, 3)
    i = np.arange(nb)
    ref = np.median(np.stack([hbm[np.clip(i + m * Tb, 0, nb - 1)] for m in (-2, -1, 1, 2)]),
                    axis=0) + 1e-9
    s = float(np.clip(sensitivity, 0, 150)) / 100.0
    k = 6.0 - 3.0 * min(s, 1.0) - 0.7 * max(0.0, s - 1.0)      # 6x .. 3x .. 2.3x
    hit = (P > 0) & (hb > k * ref) & (hb > floor)
    idx = np.flatnonzero(np.diff(np.concatenate(([0], hit.astype(np.int8), [0]))))
    g = np.ones(nb)
    n = 0
    for a, b in zip(idx[::2], idx[1::2]):
        if (b - a) * blk / sr <= max_ms / 1000:
            lo_, hi_ = max(0, a - 1), min(nb, b + 1)
            g[lo_:hi_] = np.minimum(g[lo_:hi_], 1.2 * ref[a:b].max() / hb[a:b].max())
            n += 1
    if n == 0:
        return ones, 0
    gs = np.ones(len(y))
    gs[: nb * blk] = np.repeat(g, blk)
    return uniform_filter1d(gs, 2 * blk).astype(np.float32), n   # ~1 ms fades


def _pause_crackle(y, sr, sensitivity, max_event_ms=60):
    """Loud clicks and crackle while nobody speaks.

    Pause = no voice pitch within a margin (120 ms at sensitivity 0, 80 ms at
    100, 60 ms at 150, so "t"/"k" releases next to words are safe). There, an
    event is a group of 1 ms peaks (above 1 kHz) far over the pause's own
    background (median over +-100 ms), and it must be PEAKY: its loudest peak
    well above its own median. Smooth hiss-like sounds ("s", "sh", "f",
    breaths) are not peaky and are left alone. Events are turned down in full
    to about the background level. Returns (gain, number of events).

    A "t" / "k" / "p" release (with its breathy tail) can also sit in a
    pause, so an event only counts as mouth noise when every spike in it is
    SHARP: at most 2.5 ms wide at -12 dB (measured on real clicks: 2-2.5 ms;
    a consonant burst rings for 3-10 ms and then fades over 50-100 ms)."""
    from scipy.ndimage import median_filter, binary_dilation
    ones = np.ones(len(y), dtype=np.float32)
    s = float(np.clip(sensitivity, 0, 150)) / 100.0
    per, fhop, foff = _pitch_periods(y, sr)
    if not len(per):
        return ones, 0
    blk = max(1, int(sr * 0.001))
    nb = len(y) // blk
    sos = signal.butter(2, 1000, btype="highpass", fs=sr, output="sos")
    hab = np.abs(signal.sosfiltfilt(sos, y))
    hpk = hab[: nb * blk].reshape(nb, blk).max(axis=1)
    hb2 = max(1, blk // 2)                                  # 0.5 ms blocks for widths
    nb2 = len(y) // hb2
    h05 = hab[: nb2 * hb2].reshape(nb2, hb2).max(axis=1)

    def sharp(run_a, run_b):
        """-12 dB width of the run's main peak <= 2.5 ms?"""
        a2, b2 = run_a * blk // hb2, min(nb2, (run_b * blk) // hb2 + 2)
        if b2 <= a2:
            return True
        i = a2 + int(np.argmax(h05[a2:b2]))
        thr = h05[i] / 4
        lo_, hi_ = i, i
        while lo_ > 0 and h05[lo_ - 1] > thr:
            lo_ -= 1
        while hi_ < nb2 - 1 and h05[hi_ + 1] > thr:
            hi_ += 1
        return (hi_ - lo_ + 1) * hb2 / sr <= 0.0025
    pk = np.abs(y[: nb * blk]).reshape(nb, blk).max(axis=1)
    tb = (np.arange(nb) + 0.5) * blk / sr
    fi = np.clip(np.round((tb - foff) / fhop).astype(int), 0, len(per) - 1)
    margin = int(round(120 - 40 * min(s, 1.0) - 20 * max(0.0, s - 1.0)))   # ms = blocks
    pause = ~binary_dilation(per[fi] > 0, iterations=margin)
    bg = median_filter(hpk, size=201, mode="nearest") + 1e-9
    kp = 8.0 - 4.0 * min(s, 1.0) - 1.0 * max(0.0, s - 1.0)                  # 8x .. 4x .. 3x
    spike = pause & (hpk > kp * bg) & (hpk > 10 ** (-60 / 20))
    idx = np.flatnonzero(spike)
    if not len(idx):
        return ones, 0
    groups = np.split(idx, np.flatnonzero(np.diff(idx) > 20) + 1)   # within 20 ms = one event
    g = np.ones(nb)
    n = 0
    for grp in groups:
        a, b = max(0, grp[0] - 2), min(nb, grp[-1] + 4)
        if b - a > max_event_ms:
            continue
        seg = hpk[a:b]
        # every distinct spike (6 dB above the dip next to it) must be sharp
        ldb = 20 * np.log10(np.concatenate(([seg.min()], seg, [seg.min()])) + 1e-9)
        pks, _ = signal.find_peaks(ldb, prominence=6.0,
                                   height=20 * np.log10(kp * np.median(bg[a:b])))
        pks = pks - 1
        if not len(pks) or not all(sharp(a + q, a + q + 1) for q in pks):
            continue                                      # ringing burst: a consonant
        # nothing loud may follow right after (a consonant's breathy tail)
        tail = hpk[b:min(nb, b + 15)]
        if len(tail) and tail.max() > 0.25 * seg.max():
            continue
        ref = 1.5 * np.median(bg[a:b])                    # target: background level
        gg = np.clip(ref / np.maximum(pk[a:b], 1e-9), 0.01, 1.0)
        g[a:b] = np.minimum(g[a:b], np.where(pause[a:b], gg, 1.0))   # pause part only
        n += 1
    if n == 0:
        return ones, 0
    from scipy.ndimage import minimum_filter1d
    g = minimum_filter1d(g, 3)                            # cover the edges
    gs = np.ones(len(y))
    gs[: nb * blk] = np.repeat(g, blk)
    return uniform_filter1d(gs, 2 * blk).astype(np.float32), n   # ~2 ms fades


def _click_thresholds(sensitivity):
    s = float(np.clip(sensitivity, 0, 150))
    if s <= 100:
        return 8.0 - 6.0 * s / 100.0, 10 ** (-55 / 20)
    x = (s - 100) / 50.0
    return 2.0 - 0.4 * x, 10 ** ((-55 - 7 * x) / 20)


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
    s = min(float(sensitivity), 150.0)
    k2 = 6.0 - 3.0 * s / 100.0 if s <= 100 else 3.0 - 0.7 * (s - 100) / 50  # 6x..3x..2.3x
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


# --------------------------------------------------------------------------
# Voice tone (step 3): EQ, softness, pitch, loudness
# --------------------------------------------------------------------------
def _biquad(kind, f0, gain_db, q, sr):
    """RBJ audio-EQ-cookbook biquad as an SOS row."""
    A = 10 ** (gain_db / 40)
    w = 2 * np.pi * f0 / sr
    cw, sw = np.cos(w), np.sin(w)
    if kind == "peak":
        al = sw / (2 * q)
        b = [1 + al * A, -2 * cw, 1 - al * A]
        a = [1 + al / A, -2 * cw, 1 - al / A]
    else:  # shelves, slope S = 1
        al = sw / 2 * np.sqrt(2)
        k = 2 * np.sqrt(A) * al
        if kind == "low":
            b = [A * ((A + 1) - (A - 1) * cw + k), 2 * A * ((A - 1) - (A + 1) * cw),
                 A * ((A + 1) - (A - 1) * cw - k)]
            a = [(A + 1) + (A - 1) * cw + k, -2 * ((A - 1) + (A + 1) * cw),
                 (A + 1) + (A - 1) * cw - k]
        else:
            b = [A * ((A + 1) + (A - 1) * cw + k), -2 * A * ((A - 1) + (A + 1) * cw),
                 A * ((A + 1) + (A - 1) * cw - k)]
            a = [(A + 1) - (A - 1) * cw + k, 2 * ((A - 1) - (A + 1) * cw),
                 (A + 1) - (A - 1) * cw - k]
    b, a = np.array(b) / a[0], np.array(a) / a[0]
    return np.concatenate([b, a])


def tone_eq(y: np.ndarray, sr: int, bass_db=0.0, warmth_db=0.0,
            presence_db=0.0, air_db=0.0) -> np.ndarray:
    """Four broad tone controls (dB, +/-):
    bass      low shelf at 120 Hz  (body, chest)
    warmth    bell at 300 Hz       (fullness; minus = less boxy / muddy)
    presence  bell at 3.5 kHz      (clarity, forwardness; minus = more distant)
    air       high shelf at 10 kHz (sparkle, breathiness)"""
    rows = []
    if bass_db:
        rows.append(_biquad("low", 120, bass_db, 0, sr))
    if warmth_db:
        rows.append(_biquad("peak", 300, warmth_db, 0.8, sr))
    if presence_db:
        rows.append(_biquad("peak", 3500, presence_db, 0.9, sr))
    if air_db:
        rows.append(_biquad("high", 10000, air_db, 0, sr))
    if not rows:
        return y
    return signal.sosfilt(np.array(rows), y).astype(np.float32)


def soften(y: np.ndarray, sr: int, amount: float = 50.0) -> np.ndarray:
    """Take the edge off harsh, shouty parts (2-6 kHz).

    Per ~20 ms frame the 2-6 kHz band is compared with the voice body
    (150 Hz-2 kHz). Frames that are harsher than this recording's own typical
    balance get that band turned down (up to 10 dB at 100), plus a gentle
    fixed dip of up to 2 dB. Normal speech passes almost unchanged."""
    if amount <= 0:
        return y
    a = amount / 100.0
    nper = 2048 if sr >= 32000 else 1024
    f, t, Z = signal.stft(y, fs=sr, nperseg=nper, noverlap=nper * 3 // 4)
    P = np.abs(Z) ** 2
    band = (f >= 2000) & (f <= 6000)
    body = (f >= 150) & (f < 2000)
    e_band = P[band].sum(0) + 1e-12
    e_body = P[body].sum(0) + 1e-12
    ratio = 10 * np.log10(e_band / e_body)
    level = 10 * np.log10(e_band + e_body)
    active = level > np.max(level) - 40
    if not active.any():
        return y
    typical = np.median(ratio[active])
    # reduce what is harsher than typical, 1 dB per dB over (+2 dB grace)
    red = np.clip(ratio - typical - 2.0, 0, None) * active
    red = np.minimum(red, 10.0) * a + 2.0 * a * active
    # smooth: 10 ms attack, 80 ms release
    hop_s = (nper // 4) / sr
    att, rel = np.exp(-hop_s / 0.010), np.exp(-hop_s / 0.080)
    sm = np.empty_like(red)
    prev = 0.0
    for i, r in enumerate(red):
        c = att if r > prev else rel
        prev = c * prev + (1 - c) * r
        sm[i] = prev
    # soft-edged band weight peaking at 2.5-5 kHz
    w = np.clip((f - 1500) / 1000, 0, 1) * np.clip((7500 - f) / 2500, 0, 1)
    gain = 10 ** (-(w[:, None] * sm[None, :]) / 20)
    _, out = signal.istft(Z * gain, fs=sr, nperseg=nper, noverlap=nper * 3 // 4)
    out = out[: len(y)]
    if len(out) < len(y):
        out = np.pad(out, (0, len(y) - len(out)))
    return out.astype(np.float32)


def _envelope_db(Z, width):
    """Spectral envelope per frame in dB: energy smoothed over `width` bins
    (wider than the harmonic spacing, so it follows the formants, not the
    individual harmonics)."""
    from scipy.ndimage import uniform_filter1d
    return 10 * np.log10(uniform_filter1d(np.abs(Z) ** 2, width, axis=0) + 1e-12)


def pitch_shift(y: np.ndarray, sr: int, semitones: float = 0.0) -> np.ndarray:
    """Raise / lower the voice's pitch while keeping its natural tone.

    Signalsmith Stretch moves the pitch; that also moves the formants (the
    resonances that make a voice sound like itself), which gives the
    "chipmunk" / "giant" effect. So afterwards each frame's spectral envelope
    is put back to the original's."""
    if abs(semitones) < 0.01:
        return y
    import python_stretch as ps
    st = ps.Signalsmith.Stretch()
    st.preset(1, sr)
    st.setTransposeSemitones(float(semitones))
    # the wrapper already compensates its latency; pad so the tail is flushed
    lat = st.inputLatency() + st.outputLatency()
    x = np.concatenate([y, np.zeros(lat, dtype=np.float32)])[None, :]
    sh = st.process(np.ascontiguousarray(x, dtype=np.float32))[0][: len(y)]

    nper = 2048 if sr >= 32000 else 1024
    kw = dict(fs=sr, nperseg=nper, noverlap=nper * 3 // 4)
    _, _, Zo = signal.stft(y, **kw)
    _, _, Zs = signal.stft(sh, **kw)
    n = min(Zo.shape[1], Zs.shape[1])
    Zo, Zs = Zo[:, :n], Zs[:, :n]
    width = max(5, int(round(350 / (sr / nper))))      # ~350 Hz
    corr_db = np.clip(_envelope_db(Zo, width) - _envelope_db(Zs, width), -12, 12)
    _, out = signal.istft(Zs * 10 ** (corr_db / 20), **kw)
    out = out[: len(y)]
    if len(out) < len(y):
        out = np.pad(out, (0, len(y) - len(out)))
    return out.astype(np.float32)


def _limit(y, sr, ceiling_db=-1.0):
    """Simple look-ahead peak limiter: never above the ceiling."""
    thr = 10 ** (ceiling_db / 20)
    peak = np.abs(y)
    if peak.max() <= thr:
        return y
    look = int(0.005 * sr)
    need = np.minimum(1.0, thr / np.maximum(peak, 1e-9))
    # look ahead: start turning down 5 ms before a peak
    from scipy.ndimage import minimum_filter1d
    g = minimum_filter1d(need, 2 * look + 1)
    # smooth release (~80 ms) while never going above the needed gain
    rel = np.exp(-1 / (0.080 * sr))
    g = signal.lfilter([1 - rel], [1, -rel], g - 1) + 1
    g = np.minimum(g, minimum_filter1d(need, 2 * look + 1))
    g = uniform_filter1d(g, look)          # short attack ramp
    out = y * np.minimum(g, 1.0)
    return np.clip(out, -thr, thr).astype(np.float32)


def loudness(y: np.ndarray, sr: int, target_lufs: float = -16.0,
             ceiling_db: float = -1.0) -> tuple[np.ndarray, float]:
    """Bring integrated loudness to target_lufs (ITU-R BS.1770), with a peak
    limiter at ceiling_db. Returns (audio, measured LUFS before)."""
    import pyloudnorm as pyln
    meter = pyln.Meter(sr)
    before = float(meter.integrated_loudness(y.astype(np.float64)))
    if not np.isfinite(before):
        return y, before
    out = y * 10 ** ((target_lufs - before) / 20)
    return _limit(out.astype(np.float32), sr, ceiling_db), before


def voice_tone(y: np.ndarray, sr: int, bass_db=0.0, warmth_db=0.0, presence_db=0.0,
               air_db=0.0, softness=0.0, semitones=0.0):
    """Step 3 chain (no loudness): pitch -> EQ -> softness."""
    out = pitch_shift(y, sr, semitones)
    out = tone_eq(out, sr, bass_db, warmth_db, presence_db, air_db)
    out = soften(out, sr, softness)
    return out.astype(np.float32)
