# CPU benchmark smoke test

A small local run to exercise the full comparison pipeline. This is an implementation check, not evidence of successful gameplay forecasting.

```bash
remoteplay simulate recordings/toy --sessions 3 --seconds 2
python -m remoteplay.benchmark recordings/toy runs/toy --epochs 1 --device cpu
```

Source: synthetic; seed: 42; epochs: 1. Three distinct two-second sessions, one each for training, validation and test. 59 held-out windows.

| Model | Horizon (ms) | Persistence MAE | Linear MAE | Model MAE | Gated MAE |
| --- | ---: | ---: | ---: | ---: | ---: |
| history | 50 | 0.02079 | 0.01608 | 0.33614 | 0.02079 |
| history | 100 | 0.04239 | 0.04079 | 0.35985 | 0.04239 |
| history | 150 | 0.06429 | 0.06370 | 0.26444 | 0.06446 |
| cnn | 50 | 0.02079 | 0.01608 | 0.25692 | 0.02079 |
| cnn | 100 | 0.04239 | 0.04079 | 0.45715 | 0.04239 |
| cnn | 150 | 0.06429 | 0.06370 | 0.25988 | 0.06429 |
| vit | 50 | 0.02079 | 0.01608 | 0.40913 | 0.02079 |
| vit | 100 | 0.04239 | 0.04079 | 0.31029 | 0.04239 |
| vit | 150 | 0.06429 | 0.06370 | 0.35172 | 0.06429 |

All neural models underperformed persistence in this intentionally short run. At 150 ms, the history model's gated output also slightly underperformed persistence; a gate selected on validation is not guaranteed to help on test.

The benchmark creates:

- `dataset_audit.json`: per-session timing, valid windows and content hashes.
- `comparison.md` and `comparison.json`: the comparable held-out results and split filenames.
- A folder per model with `model.pt` and `metrics.json`.

The local Python test suite returned 11 passing tests. The Docker runtime was unavailable locally, so Docker execution is not yet verified. Exact numeric outputs may differ with PyTorch versions and hardware.

The earlier ViT-only result remains in [smoke-test.json](smoke-test.json).
