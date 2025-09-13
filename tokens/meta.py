# multivqa/tokens/meta.py
import numpy as np

def pos_bins(grid_hw: tuple, P: int) -> np.ndarray:
    """
    Derive (x,y) bin per patch assuming a HxW grid layout.
    Returns int array [P, 2] with (xb, yb).
    """
    H, W = grid_hw
    ys, xs = np.divmod(np.arange(P), W)
    return np.stack([xs, ys], axis=-1)  # [P,2]

def coarse_color_bins(rgb_patches: np.ndarray, n_bins: int = 4) -> np.ndarray:
    """
    rgb_patches: [P, 3] mean RGB per patch in [0,1]
    Return per-channel coarse bins in 0..(n_bins-1): [P, 3]
    """
    x = np.clip(rgb_patches, 0.0, 1.0)
    bins = np.floor(x * n_bins).astype(int)
    bins = np.clip(bins, 0, n_bins - 1)
    return bins

def saliency_simple(norm_feats: np.ndarray) -> np.ndarray:
    """
    norm_feats: [P, D] L2-normalized patch features
    Simple saliency = L2 distance from mean (higher = more unique)
    Returns [P] scores.
    """
    mu = norm_feats.mean(axis=0, keepdims=True)
    d = np.linalg.norm(norm_feats - mu, axis=1)
    return d
