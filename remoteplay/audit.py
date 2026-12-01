"""Check recorded sessions before spending time training a model."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from .data import AXES, window_indices


def inspect_session(path):
    with np.load(path, allow_pickle=False) as session:
        t = session['time_ns']
        ft = session['frame_time_ns']
        frames = session['frames']
        actions = session['actions']
        source = str(session['source'])
        axes = tuple(session['axes'].tolist())
        buttons = session['buttons']
    n = len(t)
    if (n < 2 or t.shape != (n,) or ft.shape != (n,)
            or t.dtype.kind not in 'iu' or ft.dtype.kind not in 'iu'
            or frames.shape != (n, 64, 96, 3) or frames.dtype != np.uint8
            or actions.shape != (n, 6) or axes != AXES
            or buttons.ndim != 2 or len(buttons) != n):
        raise ValueError(f'{path.name}: unexpected session schema')
    t, ft = t.astype(np.int64), ft.astype(np.int64)
    if (np.any(np.diff(t) <= 0) or np.any(np.diff(ft) < 0) or np.any(ft > t)
            or not np.isfinite(actions).all() or np.any(abs(actions[:, :4]) > 1)
            or np.any((actions[:, 4:] < 0) | (actions[:, 4:] > 1))):
        raise ValueError(f'{path.name}: invalid timestamps or controller values')
    age_ms = (t - ft) / 1e6
    gaps_ms = np.diff(t) / 1e6
    valid = 0
    for i in range(n):
        indices = window_indices(t, i)
        if indices is not None and np.all(age_ms[indices[0]] <= 100):
            valid += 1
    digest = hashlib.sha256()
    for array in (t, ft, frames, actions):
        digest.update(np.ascontiguousarray(array).tobytes())
    return {'file': path.name, 'source': source, 'samples': n,
            'duration_seconds': float((t[-1] - t[0]) / 1e9),
            'median_interval_ms': float(np.median(gaps_ms)),
            'p95_interval_ms': float(np.percentile(gaps_ms, 95)),
            'gaps_over_50ms': int((gaps_ms > 50).sum()),
            'p95_frame_age_ms': float(np.percentile(age_ms, 95)),
            'valid_windows': valid, 'content_sha256': digest.hexdigest()}


def audit(folder):
    paths = sorted(Path(folder).glob('*.npz'))
    if len(paths) < 3:
        raise ValueError('At least three sessions are needed.')
    rows = [inspect_session(path) for path in paths]
    if len({r['source'] for r in rows}) != 1:
        raise ValueError('Do not mix recording sources.')
    if len({r['content_sha256'] for r in rows}) != len(rows):
        raise ValueError('Duplicate session content found.')
    if any(r['valid_windows'] == 0 for r in rows):
        raise ValueError('At least one session contains no usable windows.')
    return {'sessions': rows, 'total_windows': sum(r['valid_windows'] for r in rows)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    report = json.dumps(audit(args.folder), indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(report + '\n', encoding='utf-8')
    print(report)


if __name__ == '__main__':
    main()
