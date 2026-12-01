"""Offline-only intervention policy. No hardware input injection."""
import numpy as np

def proposal(last, predicted, uncertainty, threshold, max_delta=.12):
    last, predicted, uncertainty = map(np.asarray, (last, predicted, uncertainty))
    allowed = np.zeros_like(last, dtype=bool)
    allowed[..., :4] = (uncertainty[..., :4] <= threshold) & (np.abs(predicted[..., :4]-last[..., :4]) <= max_delta)
    # Never change triggers or buttons; also reject direction reversals.
    allowed[..., :4] &= last[..., :4] * predicted[..., :4] >= 0
    allowed[..., :4] &= np.abs(last[..., :4]) > .08
    allowed &= np.isfinite(predicted) & np.isfinite(uncertainty)
    return np.where(allowed, predicted, last), allowed
