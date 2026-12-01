"""Run the same session split and report format for each forecasting model."""
import argparse
import json
from pathlib import Path

from .audit import audit
from .train import train


def benchmark(folder, output, epochs=5, batch=32, device='auto', seed=42,
              models=('history', 'cnn', 'vit')):
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError('Use an empty output directory to preserve earlier runs.')
    if not models or len(set(models)) != len(models):
        raise ValueError('Specify distinct model names.')
    quality = audit(folder)
    output.mkdir(parents=True, exist_ok=True)
    (output / 'dataset_audit.json').write_text(json.dumps(quality, indent=2) + '\n')
    reports = {kind: train(folder, output / kind, kind, epochs, batch, device, seed)
               for kind in models}
    keys = ('train_sessions', 'validation_sessions', 'test_sessions')
    first = reports[models[0]]
    if any(r[k] != first[k] for r in reports.values() for k in keys):
        raise RuntimeError('Model reports use different session splits.')
    lines = ['# Forecasting benchmark', '',
             f'Source: {quality["sessions"][0]["source"]}; seed: {seed}; epochs: {epochs}.',
             '', '| Model | Horizon (ms) | Persistence MAE | Linear MAE | Model MAE | Gated MAE |',
             '| --- | ---: | ---: | ---: | ---: | ---: |']
    for kind, report in reports.items():
        for horizon, r in report['horizons_ms'].items():
            values = ' | '.join(f'{r[k]:.5f}' for k in
                                ('persistence_mae', 'linear_mae', 'model_mae', 'gated_mae'))
            lines.append(f'| {kind} | {horizon} | {values} |')
    lines += ['', 'Offline prediction error only. Not an input-to-photon latency measurement.']
    (output / 'comparison.md').write_text('\n'.join(lines) + '\n')
    (output / 'comparison.json').write_text(json.dumps(reports, indent=2) + '\n')
    return reports


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder')
    p.add_argument('output')
    p.add_argument('--epochs', type=int, default=5)
    p.add_argument('--batch', type=int, default=32)
    p.add_argument('--device', default='auto')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--models', nargs='+', choices=['history', 'cnn', 'vit', 'pretrained'],
                   default=['history', 'cnn', 'vit'])
    args = p.parse_args()
    benchmark(**vars(args))


if __name__ == '__main__':
    main()
