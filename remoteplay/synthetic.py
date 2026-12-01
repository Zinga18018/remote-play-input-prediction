"""Toy road-like images encode an upcoming turn. Not real gameplay evidence."""
from pathlib import Path
import numpy as np
from .data import save_session


def generate(folder, sessions=6, seconds=10, seed=42):
    rng = np.random.default_rng(seed)
    for k in range(sessions):
        n = int(seconds * 40)
        t = np.arange(n) * 25_000_000
        curve = np.zeros(n + 12, dtype=np.float32)
        for j in range(0, len(curve), 24):
            curve[j:j+24] = rng.choice([-0.75, 0., .75])
        a = np.zeros((n, 6), dtype=np.float32)
        f = np.zeros((n, 64, 96, 3), dtype=np.uint8)
        steer = 0.
        for i in range(n):
            steer = .77 * steer + .23 * curve[i]
            a[i] = [steer, 0, 0, 0, 0, .8 - .2*abs(steer)]
            f[i, :, :, :] = [34, 85, 47]
            # The road ahead reveals a turn before it becomes a controller input.
            upcoming = curve[i+4]
            for y in range(64):
                center = int(48 + upcoming * (63-y)*.42)
                width = 5 + y//3
                f[i, y, max(0, center-width):min(96, center+width)] = [92, 94, 100]
                f[i, y, center:center+1] = [245, 220, 105]
            f[i, 54:60, 44:52] = [210, 60, 45]
        save_session(Path(folder)/f'toy_{k:02}.npz', t, f, a, source='synthetic')
