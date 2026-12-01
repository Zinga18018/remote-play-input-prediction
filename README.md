<div align="center">

# Remote Play Input Prediction

**Learning to anticipate controller inputs from gameplay frames and recent actions**

A research prototype for investigating short-horizon input forecasting in remote console gaming.

[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.3%2B-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org/)
![Computer Vision](https://img.shields.io/badge/Computer_Vision-CNN_%7C_ViT-475569?style=flat-square)
![Platform](https://img.shields.io/badge/Platform-Windows_%7C_Linux-0F766E?style=flat-square)
![Status](https://img.shields.io/badge/Status-Research_Prototype-6366F1?style=flat-square)
[![Tests](https://github.com/Zinga18018/remote-play-input-prediction/actions/workflows/tests.yml/badge.svg)](https://github.com/Zinga18018/remote-play-input-prediction/actions/workflows/tests.yml)

[Experiment design](docs/experiment.md) · [GTA V recording guide](docs/recording-gta.md) · [Smoke-test evidence](docs/smoke-test.json)

</div>

## Research question

Long-distance Remote Play introduces unavoidable propagation delay. A relay may improve routing or jitter, but cannot remove that physical constraint. Could recent visual context and controller history predict a player's next analog action early enough to offset some perceived input delay?

The project starts with synchronized observation, offline evaluation and shadow inference. **No speculative inputs are sent to the console.** A retail PS5 has no game-state rollback, so erroneous predictions can worsen gameplay. No real-world latency reduction has been demonstrated.

| Forecast horizons | Observation rate | Controller inputs |
| :---: | :---: | :---: |
| 50 / 100 / 150 ms | Target 40 Hz | 6 analog axes |

## Architecture

```mermaid
flowchart LR
    A[PS5 / Remote Play] --> B[Visible gameplay frames]
    C[Physical gamepad] --> D[Controller states]
    B --> E[Synchronized recorder]
    D --> E
    E --> F[Session files]
    F --> G[Session-level split]
    G --> H[Train / validation / test]
    H --> I[Prediction model]
    I --> J[Shadow inference]
    F --> K[Future ground truth]
    J --> L[Offline evaluation]
    K --> L
```

## Models and baselines

| Approach | Visual context | Action history |
| --- | --- | --- |
| Persistence | No | Yes |
| Linear extrapolation | No | Yes |
| History Transformer | No | Yes |
| CNN + temporal Transformer | Yes | Yes |
| Small ViT + temporal Transformer | Yes | Yes |
| Frozen pretrained ViT + temporal head | Yes | Yes |

The neural models forecast analog inputs and estimate uncertainty. The conservative gate operates on stick axes only; its threshold is chosen using validation sessions. Test sessions remain separate. The pretrained option requires compatible torchvision and a weight download.

## Quick start

Python 3.11 or newer. In Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
remoteplay simulate recordings/toy --sessions 6 --seconds 10
remoteplay train recordings/toy runs/vit --model vit --epochs 5
python -m pytest -q
```

On Linux, activate with `source .venv/bin/activate` instead. The synthetic generator lets you test the pipeline without a console. Its road-like images deliberately encode upcoming turns; results do not establish gameplay performance.

## Record a real GTA V dataset

Use local screen-region capture plus controller logging; OBS is optional for a separate full-resolution reference video. Capture only the game window and keep credentials, private content and recordings out of the repository.

```powershell
pip install -e ".[capture]"
remoteplay gamepads
remoteplay inspect-pad --index 0
Copy-Item controller.example.json controller.local.json
remoteplay record recordings/gta/drive01.npz --region 0 0 1280 720 --seconds 300 --mapping controller.local.json
```

Adjust the controller mapping and capture rectangle to the actual device. Record twelve five-minute chunks for the initial one-hour GTA V driving experiment. Use diverse sessions rather than random windows from the same session for evaluation.

```powershell
powershell -ExecutionPolicy Bypass -File scripts/record_gta_hour.ps1 -RegionLeft 0 -RegionTop 0 -RegionWidth 1280 -RegionHeight 720 -Mapping controller.local.json -OutputFolder recordings/gta_hour
```

Linux equivalents and detailed steps are in the [recording guide](docs/recording-gta.md). Direct PS5 decoded-frame preview through chiaki-py is experimental and requires authorized console pairing; hardware verification is outstanding.

## Train and evaluate

```sh
remoteplay train recordings/gta_hour runs/history --model history --epochs 10
remoteplay train recordings/gta_hour runs/cnn --model cnn --epochs 10
remoteplay train recordings/gta_hour runs/vit --model vit --epochs 10
```

Compare persistence, linear extrapolation and learned models on held-out sessions. Record MAE per horizon, gated MAE, intervention fraction and harmful-intervention fraction. The optional pretrained model is available via `pip install -e ".[vision]"`.

### Shadow mode

```sh
remoteplay record recordings/shadow/drive01.npz --region 0 0 1280 720 --seconds 120 --mapping controller.local.json --checkpoint runs/vit/model.pt
remoteplay score-shadow recordings/shadow/drive01.npz recordings/shadow/drive01.npz.predictions.jsonl --upstream-ms 100
```

Shadow predictions are logged asynchronously, never transmitted as gamepad events. Scoring considers prediction readiness and an assumed upstream delay. This is a counterfactual estimate, not a measured console latency benefit.

## Repository map

| Directory / file | Responsibility |
| --- | --- |
| `remoteplay/capture.py` | Screen capture, controller logging and optional native preview |
| `remoteplay/data.py` | Timestamp alignment, causal windows and session splits |
| `remoteplay/model.py` | History, CNN and ViT model variants |
| `remoteplay/train.py` | Training, validation gate selection, held-out evaluation |
| `remoteplay/gate.py` | Conservative stick-only proposal logic |
| `remoteplay/shadow.py` | Nonblocking shadow worker |
| `remoteplay/replay.py` | Prediction readiness and replay scoring |
| `remoteplay/synthetic.py` | Synthetic road-turn fixture |
| `scripts/` | Windows and Linux setup, recording and model training |
| `tests/` | Model, split, gate and deadline tests |
| `docs/` | Experiment protocol, capture instructions and smoke-test results |

## Evidence and roadmap

- Implemented: synthetic pipeline, causal windowing, session splits, model variants, gate and shadow scoring.
- Local smoke test: the initial ViT did not beat persistence on the toy data. See the saved report.
- Next: verify controller mapping and capture on real hardware; collect one hour of GTA V; compare models and baselines; evaluate readiness under realistic timing.
- Not implemented: live speculative control, WAN clock alignment, console rollback, or a verified reduction in end-to-end latency.

## Research topics

`ps5` · `remote-play` · `cloud-gaming` · `computer-vision` · `pytorch` · `vision-transformer` · `time-series-forecasting` · `imitation-learning` · `controller-prediction` · `latency` · `gta-v` · `shadow-inference`

## License and attribution

See [LICENSE-NOTICE.md](LICENSE-NOTICE.md). A public distribution license has not yet been selected. This is an independent research prototype, not affiliated with Sony or Rockstar Games. No game assets, credentials or pretrained model weights are distributed.
