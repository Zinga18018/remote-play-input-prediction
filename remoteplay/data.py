"""One file per session; windows never cross a session boundary."""
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset

AXES = ('left_x', 'left_y', 'right_x', 'right_y', 'left_trigger', 'right_trigger')
HORIZONS = (50, 100, 150)
STEP_MS = 25
HISTORY = 16
VISUAL_HISTORY = 4


def save_session(path, times, frames, actions, *, source, buttons=None, frame_times=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    t = np.asarray(times, dtype=np.int64)
    f = np.asarray(frames, dtype=np.uint8)
    a = np.asarray(actions, dtype=np.float32)
    ft = t if frame_times is None else np.asarray(frame_times, dtype=np.int64)
    b = np.zeros((len(t), 0), dtype=np.uint8) if buttons is None else np.asarray(buttons, dtype=np.uint8)
    if len(t) < 2 or f.ndim != 4 or f.shape[-1] != 3 or a.shape != (len(t), 6) or len(f) != len(t):
        raise ValueError('Expected aligned timestamps, RGB frames and six analog axes.')
    if ft.shape != t.shape or b.ndim != 2 or len(b) != len(t) or np.any(ft > t) or np.any(np.diff(t) <= 0) or np.any(np.diff(ft) < 0):
        raise ValueError('Timestamps must increase; frames must already exist at the input sample.')
    if not np.isfinite(a).all() or np.any(np.abs(a[:, :4]) > 1) or np.any((a[:, 4:] < 0) | (a[:, 4:] > 1)):
        raise ValueError('Invalid analog values.')
    np.savez_compressed(path, time_ns=t, frame_time_ns=ft, frames=f, actions=a, buttons=b, source=np.array(source), axes=np.array(AXES))


def window_indices(times, i, *, tolerance_ms=20):
    """Only use observed inputs at or before the requested history time."""
    t = times[i]
    past = t - np.arange(HISTORY - 1, -1, -1) * STEP_MS * 1_000_000
    future = t + np.array(HORIZONS) * 1_000_000
    hi = np.searchsorted(times, past, side='right') - 1
    yi = np.searchsorted(times, future, side='left')
    if hi[0] < 0 or yi[-1] >= len(times):
        return None
    tol = tolerance_ms * 1_000_000
    if np.any(past - times[hi] > tol) or np.any(times[yi] - future > tol):
        return None
    return hi, yi


def tensors(frames, actions):
    # Sample the four most recent visual observations; preserve RGB ordering.
    return (torch.from_numpy(np.ascontiguousarray(frames[-VISUAL_HISTORY:])).permute(0, 3, 1, 2).float() / 255,
            torch.from_numpy(np.ascontiguousarray(actions)).float())


class Windows(Dataset):
    def __init__(self, paths):
        self.sessions, self.index = [], []
        for path in paths:
            with np.load(path, allow_pickle=False) as d:
                t, f, a = d['time_ns'], d['frames'], d['actions']
                ft = d['frame_time_ns']
            sid = len(self.sessions)
            self.sessions.append((f, a))
            for i in range(len(t)):
                idx = window_indices(t, i)
                if idx is not None:
                    hi, yi = idx
                    # A stalled capture cannot masquerade as fresh visual context.
                    if np.any(t[hi] - ft[hi] > 100_000_000):
                        continue
                    self.index.append((sid, hi, yi))
        if not self.index:
            raise ValueError('No valid windows. Record longer sessions near 40 Hz.')

    def __len__(self):
        return len(self.index)

    def __getitem__(self, item):
        sid, hi, yi = self.index[item]
        frames, actions = self.sessions[sid]
        x, h = tensors(frames[hi[-VISUAL_HISTORY:]], actions[hi])
        return x, h, torch.from_numpy(actions[yi]).float()


def split_sessions(folder, seed=42):
    paths = sorted(Path(folder).glob('*.npz'))
    if len(paths) < 3:
        raise ValueError('At least three separate sessions are required for train/validation/test.')
    sources = set()
    for path in paths:
        with np.load(path, allow_pickle=False) as d:
            sources.add(str(d['source']))
    if len(sources) != 1:
        raise ValueError('Keep synthetic, screen-observed and native-preview recordings in separate folders.')
    rng = np.random.default_rng(seed)
    rng.shuffle(paths)
    n_val = max(1, len(paths)//5)
    n_test = max(1, len(paths)//5)
    return paths[n_val+n_test:], paths[:n_val], paths[n_val:n_val+n_test]
