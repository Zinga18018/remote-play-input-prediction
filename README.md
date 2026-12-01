# Remote Play Input Prediction

[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Docker](https://img.shields.io/badge/Docker-2496ED?style=flat-square&logo=docker&logoColor=white)](Dockerfile)
[![Tests](https://github.com/Zinga18018/remote-play-input-prediction/actions/workflows/tests.yml/badge.svg)](https://github.com/Zinga18018/remote-play-input-prediction/actions/workflows/tests.yml)

I'm working on this because playing a PS5 over a long-distance connection makes small steering corrections feel delayed. Better routing can help with jitter, but it cannot remove the time it takes for a signal to travel. I wanted to see whether a model could learn enough from the current game view and recent controller movements to anticipate the next action.

The first experiment is GTA V driving. The code records frames and gamepad inputs, trains short-horizon forecasting models, and evaluates them against simple baselines. Predictions are logged rather than sent to the console.

[Experiment notes](docs/experiment.md) · [GTA V recording guide](docs/recording-gta.md) · [Local benchmark](docs/benchmark-smoke.md)

## How it works

```mermaid
flowchart TD
    A["PS5 Remote Play + gamepad"] --> B["Capture RGB frames and six analog inputs"]
    B --> C["Timestamped NPZ sessions"]
    C --> D["Audit timing, duplicates and usable windows"]
    D --> E["Split by recording session"]
    E --> F["Train history / CNN / ViT models"]
    F --> G["Select checkpoint and gate on validation"]
    G --> H["Evaluate on held-out sessions"]
    H --> I["Compare against persistence and linear forecasts"]
    I --> J["Log shadow predictions and deadline misses"]
    classDef capture fill:#12344a,stroke:#5788a2,color:#fff
    classDef data fill:#17443d,stroke:#58a89a,color:#fff
    classDef model fill:#37325a,stroke:#a099cd,color:#fff
    classDef evaluation fill:#51402c,stroke:#bc9e6a,color:#fff
    class A,B capture
    class C,D,E data
    class F,G model
    class H,I,J evaluation
```

A recording targets 40 observations per second. Each sample contains 16 controller observations (375 ms from first to last), plus the latest four RGB frames. The model predicts six analog values at 50, 100 and 150 ms ahead. Buttons are logged, but not predicted or injected.

| Model | Why compare it? |
| --- | --- |
| Persistence | Holding the current input is difficult to beat when the player maintains a turn. |
| Linear extrapolation | Tests whether recent movement alone is enough. |
| History Transformer | Learns from controller history without seeing the screen. |
| CNN + temporal Transformer | Adds local visual features. |
| Small ViT + temporal Transformer | Tests whether patch attention improves forecasting. |
| Pretrained ViT | Optional frozen backbone; still needs separate verification. |

The comparison between history-only and vision models matters more than model size. If the visual model cannot beat the history baseline, extra inference overhead is hard to justify.

## Run locally

For Python 3.11 or newer:

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
python -m pytest -q

remoteplay simulate recordings/toy --sessions 3 --seconds 2
python -m remoteplay.benchmark recordings/toy runs/toy --epochs 1 --device cpu
```

The toy dataset is deliberately simple. It encodes road turns in synthetic frames and is useful for checking the pipeline, not for estimating real gameplay accuracy.

## Run with Docker

The CPU image runs training, data validation and evaluation without a console or GPU. The Compose service mounts only local recording and run directories, and disables runtime networking.

```bash
docker compose build
docker compose run --rm lab python -m pytest -q /app/tests
docker compose run --rm lab remoteplay simulate recordings/toy --sessions 3 --seconds 2
docker compose run --rm lab python -m remoteplay.benchmark recordings/toy runs/docker-demo --epochs 1 --device cpu
```

Results appear under `runs/docker-demo/` on the host. Use a new output directory for every benchmark. Capture must run on the desktop with the actual gamepad; it is not part of the CPU container. For CUDA training, use native PyTorch with a compatible GPU installation. Docker verification is configured in GitHub Actions; the image has not been built locally yet.

## Collect the first real dataset

1. Install `python -m pip install -e ".[capture]"`.
2. Run `remoteplay gamepads` and `remoteplay inspect-pad --index 0`. Copy `controller.example.json` to `controller.local.json` and correct the axis mapping.
3. Record a short test to check the capture rectangle and controller range.

```powershell
remoteplay record recordings/check/drive01.npz --region 0 0 1280 720 --seconds 30 --mapping controller.local.json
```

Then record twelve five-minute drives, preferably with distinct routes and varied driving conditions. Use [the recording scripts](scripts/) or the [detailed capture instructions](docs/recording-gta.md).

```bash
python -m remoteplay.audit recordings/gta_hour --output runs/gta-audit.json
python -m remoteplay.benchmark recordings/gta_hour runs/gta-v1 --epochs 10
```

The audit reports timing gaps, frame age, exact duplicate content and usable windows. A session split prevents overlapping windows from a single file appearing on both sides of evaluation; independent driving sessions are still necessary. Adjacent chunks from one continuous drive are not independent experiments.

The benchmark writes an audit, split assignments, model checkpoints, per-horizon errors and a Markdown comparison. See [the output format](docs/benchmark-smoke.md).

## What the results say so far

The initial ViT smoke test and a subsequent one-epoch comparison both ran on synthetic data. Neither established a neural forecasting advantage.

| Forecast | Persistence MAE | Linear MAE | ViT MAE |
| --- | ---: | ---: | ---: |
| 50 ms | 0.02079 | 0.01608 | 0.40913 |
| 100 ms | 0.04239 | 0.04079 | 0.31029 |
| 150 ms | 0.06429 | 0.06370 | 0.35172 |

These numbers come from the small CPU smoke run with three two-second sessions and 59 held-out windows. They are not a real-game result. A conservative validation-selected gate can fall back to the last observed action rather than relying on a weak prediction. See the [full comparison](docs/benchmark-smoke.md) for history and CNN results as well.

## Shadow inference

After training, the recorder can run a model alongside normal gameplay.

```bash
remoteplay record recordings/shadow/drive01.npz --region 0 0 1280 720 --seconds 120 --mapping controller.local.json --checkpoint runs/gta-v1/vit/model.pt
remoteplay score-shadow recordings/shadow/drive01.npz recordings/shadow/drive01.npz.predictions.jsonl --upstream-ms 100
```

The worker records inference time and queue delay. Replay scoring checks whether a prediction was ready before its target horizon. This estimates possible arrival lead under an assumed network delay, not the actual input-to-photon latency of a PS5.

## Code map

| File | Purpose |
| --- | --- |
| [capture.py](remoteplay/capture.py) | Desktop/gamepad capture and experimental PS5 preview |
| [data.py](remoteplay/data.py) | Causal windows and session splitting |
| [audit.py](remoteplay/audit.py) | Recording quality checks |
| [model.py](remoteplay/model.py) | History, CNN and ViT architectures |
| [train.py](remoteplay/train.py) | Training and validation-only gate selection |
| [benchmark.py](remoteplay/benchmark.py) | Comparable model runs and report generation |
| [gate.py](remoteplay/gate.py) | Bounded analog-input proposals |
| [shadow.py](remoteplay/shadow.py) / [replay.py](remoteplay/replay.py) | Asynchronous inference and offline deadline scoring |
| [tests/](tests/) | Core behavior and experiment checks |

## Remaining work

- [x] Build the recording format, synthetic pipeline and model variants.
- [x] Add dataset auditing, comparison reports and container configuration.
- [ ] Verify capture and axis mapping on real hardware.
- [ ] Collect and evaluate the first hour of GTA V driving.
- [ ] Measure actual client/host timing and GPU inference overhead.
- [ ] Decide whether a bounded, opt-in closed-loop experiment is justified.

No automatic controller injection, game-state rollback, WAN clock synchronization or verified latency reduction has been implemented. Console pairing through chiaki-py remains experimental. See [experiment notes](docs/experiment.md) for the timing assumptions and references.

Recordings, credentials and model weights stay local. Independent project, not affiliated with Sony or Rockstar Games. See [licensing notice](LICENSE-NOTICE.md).
