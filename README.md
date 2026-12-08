# ShinyAudio - AI speech denoise (Gradio)

## Setup (Windows, one time)
Double-click **setup.bat**. It:
1. installs `uv` if missing (it also downloads Python 3.11 for you)
2. creates `.\env`
3. installs PyTorch (CUDA build if an NVIDIA GPU is found, otherwise CPU)
4. installs the app packages

Optional: `winget install Gyan.FFmpeg` for M4A / video input.

## Setup (macOS, one time) - untested
These scripts have not been tested on a real Mac yet. If you try them, please open an
issue with your result (working or not) and your Mac model.

1. In Terminal, run once inside this folder: `chmod +x *.command`
   (or right-click `setup.command` -> Open, the first time, to get past Gatekeeper)
2. Double-click **setup.command**. Apple silicon (M1-M4) gets PyTorch with Apple GPU (MPS) support.
   Intel Macs get the last supported PyTorch (2.2.2), CPU only - it works but is slow.
3. Optional: `brew install ffmpeg` for M4A / video input.

Then double-click **run.command** (or `./run.command --share`).

## Run
Windows: double-click **run.bat**. Mac: **run.command**. The browser opens at http://127.0.0.1:7860.
- `run.bat --share` gives a temporary public link
- `run.bat --lan` opens it to other devices on your Wi-Fi

Results are saved in `.\outputs` (`*_clean` and `*_removed`).

## Updates
The version is shown next to the title. When a newer version is published, a banner at the
top of the page says so. Pinokio: stop the app, click **Update**, then **Start**. Manual
install: `git pull`, then run setup again.
The check reads one small file from GitHub when the page opens (at most once an hour). To
turn it off, set the environment variable `SHINYAUDIO_NO_UPDATE_CHECK=1`.

## Models
| Model | Rate | Best for |
|---|---|---|
| MossFormer2 (ClearerVoice) | 48k | default, all-round |
| Inworld Voice Isolator | 48k | most natural, keeps breaths/timbre (newest, Nov 2026) |
| Inworld Voice Isolator realtime | 48k | same model family, streaming variant (slightly lower quality) |
| DeepFilterNet3 | 48k | very fast, light, good on CPU / laptops; gentler |
| MossFormerGAN (ClearerVoice) | 16k | very heavy noise; output is duller (no highs above 8 kHz) |
| FRCRN (ClearerVoice) | 16k | classic, gentle; also 16k |
| None | - | only run breath / click / de-ess |

Weights download on first use of each model (Hugging Face / GitHub).

**Restore highs (AI)** (Step 1 checkbox): rebuilds the missing top end of band-limited
speech with ClearerVoice `MossFormer2_SR_48K`: use it with the 16k models or on phone / old
recordings. Your own audio is kept below the point where its content stops; only the
missing highs are added. Full-band audio is left as is. One-off download: about 440 MB.
Not included: Resemble Enhance (needs an old PyTorch 2.1 that conflicts with the others).

## How it works: three steps
1. **AI denoise**: pick a model, click **1 · AI denoise**. Listen to the result and to
   "what the AI removed". Often this is all you need.
2. **Extra cleanup** (optional, no AI): turn on breaths / mouth clicks / de-ess and click
   **2 · Apply extra cleanup**. It runs on the step 1 result, without running the AI again,
   so you can try different settings quickly and compare.
   **Only need the cleanup?** Skip step 1 and click step 2 directly: it runs on the original.
3. **Voice tone** (optional, no AI): pitch, bass / warmth / presence / air, softness and
   loudness. Click **3 · Apply voice tone**: it runs on the newest result (step 2, else
   step 1, else the original), so you can try settings quickly.

Files: step 1 saves `*_denoised` and `*_denoised_removed`; step 2 saves `*_clean` and
`*_cleanup_removed`; step 3 saves `*_tone`.

## Voice tone (step 3) - `fx.py`
In this order: pitch -> EQ -> softness -> loudness.
- **Pitch**: -4 to +4 semitones (Signalsmith Stretch), with the voice's own spectral envelope
  put back afterwards so it doesn't sound like a chipmunk or a giant. ±2 stays natural.
- **Bass** (low shelf 120 Hz), **Warmth** (300 Hz; minus = less boxy), **Presence**
  (3.5 kHz; clarity), **Air** (high shelf 10 kHz; sparkle).
- **Softness**: turns down 2-6 kHz only in moments that are harsher than the recording's own
  usual balance (up to 10 dB), plus a gentle 2 dB dip. Takes the edge off shouty parts.
- **Loudness**: -16 LUFS (podcasts), -14 (YouTube, Spotify), -19, -23 (broadcast), with a
  peak limiter at -1 dB. When on, it replaces the -1 dB peak normalise for this step.

## Controls
- **Strength**: 100 = fully cleaned, 85-95 often sounds more natural
- **What ... removed**: listen to these to check nothing is eating your voice
- **Batch** tab: many files at once; runs step 1, then whichever step 2 effects are on, then
  step 3 if any voice tone control is set.
  Pick model **None** to run only the cleanup.

## Extra cleanup (no AI model, fast on CPU) - `fx.py`
Step 2, in this order: breaths -> de-click -> de-ess (then normalize, if on).
- **Reduce breaths**: lowers unvoiced, non-sibilant sounds lasting 0.18-1.2 s between phrases
  ("h", "f", "s" are too short/bright and are kept). 20 dB = natural, 40 = removed.
  Tip: Inworld keeps breaths on purpose; MossFormer already lowers some.
- **Remove mouth clicks**: finds short high-frequency spikes (< 6 ms) and ducks only the
  >2.5 kHz part there, so the voice underneath stays. Also catches bursts of clicks (wet
  mouth / saliva crackle) in pauses and unvoiced moments; "s", "t"/"k" releases and the
  voice itself are left alone. The status line shows how many
  were removed. Raise sensitivity if some remain; lower it if "t"/"k" sounds get dull.
  100-150 is an extra range for heavy mouth noise (about 1.5x the clicks found at 100).
  Also catches clicks on top of speech (a click doesn't repeat with the voice's pitch) and
  turns loud, sharp clicks in pauses down in full; "t"/"k"/"p" sounds are kept.
- **De-ess**: turns down 4.5-10 kHz only while an "s"/"sh" dominates. 50 = up to 9 dB.
  Go higher for harsh mics; if the voice starts to lisp, go lower.

## License
ShinyAudio's code is MIT-licensed (see `LICENSE`). The AI models and Python packages it
uses have their own licenses and credits: see `THIRD_PARTY_NOTICES.md`.
