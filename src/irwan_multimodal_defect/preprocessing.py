"""Image preprocessing for multi-modal defect detection."""
import numpy as np

def normalize_channel(img: np.ndarray) -> np.ndarray:
    """Normalize single-channel image to [0,1]."""
    mn, mx = img.min(), img.max()
    if mx > mn:
        return (img - mn) / (mx - mn)
    return np.zeros_like(img, dtype=float)

def clahe_enhance(img: np.ndarray, clip_limit: float = 2.0) -> np.ndarray:
    """CLAHE contrast enhancement (requires opencv or skimage)."""
    try:
        from skimage.exposure import equalize_adapthist
        return equalize_adapthist(img, clip_limit=clip_limit)
    except ImportError:
        return normalize_channel(img)

def stack_channels(pl: np.ndarray, backscatter: np.ndarray, om: np.ndarray) -> np.ndarray:
    """Stack 3 physical channels into [3, H, W] tensor."""
    return np.stack([normalize_channel(pl), normalize_channel(backscatter),
                     normalize_channel(om)], axis=0).astype(np.float32)
