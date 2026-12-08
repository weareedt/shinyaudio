# Third-party notices

ShinyAudio's own code (`app.py`, `fx.py`, the setup and run scripts) is MIT-licensed;
see [LICENSE](LICENSE).

This repository **does not include** any third-party code or model weights. The
packages below are installed by the setup scripts, and the model weights are
downloaded by those packages the first time each model is used. Each one stays under
its own license. If you redistribute any of them (for example in an offline bundle),
include its license and NOTICE files and keep the credits below.

## AI models

| Model in the app | Project / authors | License | Source |
|---|---|---|---|
| MossFormer2 48k, MossFormerGAN 16k, FRCRN 16k, MossFormer2_SR_48K (Restore highs) | ClearerVoice-Studio, Speech Lab, Alibaba Group (Tongyi) | Apache-2.0 | https://github.com/modelscope/ClearerVoice-Studio |
| Inworld Voice Isolator (offline and realtime) | Inworld AI | Apache-2.0 | https://huggingface.co/inworld/voice-isolator |
| DeepFilterNet3 | Hendrik Schröter et al. | MIT or Apache-2.0 (dual) | https://github.com/Rikorose/DeepFilterNet |

Please cite the original papers when you publish results made with these models:

- **MossFormer2**: Zhao et al., "MossFormer2: Combining Transformer and RNN-Free
  Recurrent Network for Enhanced Time-Domain Monaural Speech Separation", ICASSP 2024.
- **FRCRN**: Zhao et al., "FRCRN: Boosting Feature Representation Using Frequency
  Recurrence for Monaural Speech Enhancement", ICASSP 2022.
- **DeepFilterNet**: Schröter et al., "DeepFilterNet: Perceptually Motivated Real-Time
  Speech Enhancement", Interspeech 2023.

## Python packages

| Package | License |
|---|---|
| `clearvoice` (ClearerVoice-Studio) | Apache-2.0 |
| `python-stretch` (Signalsmith Stretch wrapper) | MIT |
| `pyloudnorm` | MIT |
| `inworld-voice-isolation` | Apache-2.0 |
| `deepfilternet` | MIT or Apache-2.0 |
| `gradio` | Apache-2.0 |
| `torch`, `torchaudio` (PyTorch) | BSD-3-Clause |
| `numpy` | BSD-3-Clause |
| `scipy` | BSD-3-Clause |
| `soundfile` | BSD-3-Clause |
| `librosa` | ISC |

## Tools

| Tool | License | Notes |
|---|---|---|
| `uv` (Astral) | MIT or Apache-2.0 | installed by the setup scripts |
| FFmpeg | LGPL-2.1+ / GPL-2+ depending on build | optional, installed separately by the user; not bundled |

License information was taken from each project's repository or model page. Check the
current license there before redistributing.
