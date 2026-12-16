# utils/metrics.py  (Phase 3: image quality metrics)
import numpy as np
from skimage.metrics import structural_similarity


class MetricsError(Exception):
    """Raised when two images cannot be compared."""


def _check_pair(img_a, img_b):
    if img_a.shape != img_b.shape:
        raise MetricsError(
            f"Images must have the same size, got {img_a.shape} and {img_b.shape}."
        )
    if img_a.ndim != 2:
        raise MetricsError("Images must be 2-D grayscale arrays.")


def calculate_mse(img_a, img_b):
    """Mean Squared Error between two grayscale images."""
    _check_pair(img_a, img_b)
    # Convert to float first. With uint8, 5 - 10 would wrap around to 251.
    diff = img_a.astype(np.float64) - img_b.astype(np.float64)
    return float(np.mean(diff ** 2))


def calculate_psnr(img_a, img_b):
    """Peak Signal-to-Noise Ratio in dB. Returns infinity for identical images."""
    mse = calculate_mse(img_a, img_b)
    if mse == 0:
        return float("inf")
    return float(10 * np.log10((255.0 ** 2) / mse))


def calculate_ssim(img_a, img_b):
    """Structural Similarity Index (0 to 1) for 8-bit grayscale images."""
    _check_pair(img_a, img_b)
    return float(structural_similarity(img_a, img_b, data_range=255))


def calculate_all(img_a, img_b):
    """Return MSE, PSNR and SSIM together, rounded for display."""
    mse = calculate_mse(img_a, img_b)
    psnr = calculate_psnr(img_a, img_b)
    ssim = calculate_ssim(img_a, img_b)
    return {
        "mse": round(mse, 4),
        "psnr": psnr if psnr == float("inf") else round(psnr, 3),
        "ssim": round(ssim, 4),
    }