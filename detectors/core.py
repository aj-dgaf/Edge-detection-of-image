"""
core.py — Pure NumPy edge detection operators.

All convolutions are implemented from scratch using stride tricks.
No OpenCV edge-detection functions are used.
"""

import numpy as np
from numpy.lib.stride_tricks import as_strided


# ────────────────────────────────────────────────────────────────────────────
# Helpers
# ────────────────────────────────────────────────────────────────────────────

def fast_convolve2d(image: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """
    2-D convolution using stride tricks (vectorised, no explicit Python loops).
    Uses zero-padding to maintain output size equal to input size.

    Parameters
    ----------
    image  : 2-D float64 array  (H × W)
    kernel : 2-D float64 array  (kH × kW)

    Returns
    -------
    2-D float64 array  (H × W)
    """
    ih, iw = image.shape
    kh, kw = kernel.shape
    pad_h, pad_w = kh // 2, kw // 2

    padded = np.pad(image, ((pad_h, pad_h), (pad_w, pad_w)), mode="constant")
    kernel_flipped = np.flip(kernel)

    shape   = (ih, iw, kh, kw)
    strides = padded.strides + padded.strides
    windows = as_strided(padded, shape=shape, strides=strides)

    return np.einsum("ijkl,kl->ij", windows, kernel_flipped)


def normalize(arr: np.ndarray) -> np.ndarray:
    """Normalise *arr* to [0, 1].  Returns zero array when constant."""
    mn, mx = arr.min(), arr.max()
    if mx - mn < 1e-10:
        return np.zeros_like(arr)
    return (arr - mn) / (mx - mn)


# ────────────────────────────────────────────────────────────────────────────
# Operator 1 — Roberts Cross
# ────────────────────────────────────────────────────────────────────────────

def roberts_edge(image: np.ndarray):
    """
    Roberts Cross operator.

    Returns
    -------
    Gx, Gy, magnitude  (all 2-D arrays)
    """
    Kx = np.array([[1,  0],
                   [0, -1]], dtype=np.float64)
    Ky = np.array([[0,  1],
                   [-1, 0]], dtype=np.float64)

    Gx = fast_convolve2d(image, Kx)
    Gy = fast_convolve2d(image, Ky)
    return Gx, Gy, np.sqrt(Gx**2 + Gy**2)


# ────────────────────────────────────────────────────────────────────────────
# Operator 2 — Prewitt
# ────────────────────────────────────────────────────────────────────────────

def prewitt_edge(image: np.ndarray):
    """
    Prewitt operator.

    Returns
    -------
    Gx, Gy, magnitude, angle  (all 2-D arrays; angle in degrees)
    """
    Kx = np.array([[-1, 0, 1],
                   [-1, 0, 1],
                   [-1, 0, 1]], dtype=np.float64)
    Ky = np.array([[ 1,  1,  1],
                   [ 0,  0,  0],
                   [-1, -1, -1]], dtype=np.float64)

    Gx  = fast_convolve2d(image, Kx)
    Gy  = fast_convolve2d(image, Ky)
    mag = np.sqrt(Gx**2 + Gy**2)
    ang = np.arctan2(Gy, Gx) * (180.0 / np.pi)
    return Gx, Gy, mag, ang


# ────────────────────────────────────────────────────────────────────────────
# Operator 3 — Sobel
# ────────────────────────────────────────────────────────────────────────────

def sobel_edge(image: np.ndarray):
    """
    Sobel operator.

    Returns
    -------
    Gx, Gy, magnitude, angle  (all 2-D arrays; angle in degrees)
    """
    Kx = np.array([[-1, 0, 1],
                   [-2, 0, 2],
                   [-1, 0, 1]], dtype=np.float64)
    Ky = np.array([[ 1,  2,  1],
                   [ 0,  0,  0],
                   [-1, -2, -1]], dtype=np.float64)

    Gx  = fast_convolve2d(image, Kx)
    Gy  = fast_convolve2d(image, Ky)
    mag = np.sqrt(Gx**2 + Gy**2)
    ang = np.arctan2(Gy, Gx) * (180.0 / np.pi)
    return Gx, Gy, mag, ang


# ────────────────────────────────────────────────────────────────────────────
# Operator 4 — Laplacian of Gaussian (LoG)
# ────────────────────────────────────────────────────────────────────────────

def _gaussian_kernel(size: int, sigma: float) -> np.ndarray:
    """Build a (size × size) Gaussian kernel with the given sigma."""
    k = size // 2
    x = np.arange(-k, k + 1, dtype=np.float64)
    y, x = np.meshgrid(x, x)
    kernel = np.exp(-(x**2 + y**2) / (2 * sigma**2))
    return kernel / kernel.sum()


def log_edge(image: np.ndarray, sigma: float = 1.0, kernel_size: int = 9):
    """
    Laplacian of Gaussian (LoG) edge detector.

    Parameters
    ----------
    image       : 2-D float64 array
    sigma       : Gaussian standard deviation
    kernel_size : Size of the Gaussian kernel (must be odd)

    Returns
    -------
    log_response   : Raw LoG response
    zero_crossings : Binary mask of zero crossings (uint8)
    """
    # Gaussian blur first
    gauss_k = _gaussian_kernel(kernel_size, sigma)
    blurred = fast_convolve2d(image, gauss_k)

    # Laplacian kernel
    laplacian_k = np.array([[0,  1, 0],
                             [1, -4, 1],
                             [0,  1, 0]], dtype=np.float64)
    log_response = fast_convolve2d(blurred, laplacian_k)

    # Zero-crossing detection
    rows, cols = log_response.shape
    zero_cross = np.zeros((rows, cols), dtype=np.uint8)
    pos = log_response > 0
    neg = log_response < 0
    for dr, dc in [(0, 1), (1, 0), (1, 1), (1, -1)]:
        pos_shift = np.roll(np.roll(pos, dr, axis=0), dc, axis=1)
        neg_shift = np.roll(np.roll(neg, dr, axis=0), dc, axis=1)
        zero_cross |= ((pos & neg_shift) | (neg & pos_shift)).astype(np.uint8)

    return log_response, zero_cross


# ────────────────────────────────────────────────────────────────────────────
# Operator 5 — Canny (full pipeline)
# ────────────────────────────────────────────────────────────────────────────

def _canny_blur(image: np.ndarray, sigma: float = 1.0) -> np.ndarray:
    size   = max(3, int(6 * sigma + 1) | 1)          # next odd number ≥ 3
    kernel = _gaussian_kernel(size, sigma)
    return fast_convolve2d(image, kernel)


def _canny_gradients(blurred: np.ndarray):
    Kx = np.array([[-1, 0, 1],
                   [-2, 0, 2],
                   [-1, 0, 1]], dtype=np.float64)
    Ky = np.array([[ 1,  2,  1],
                   [ 0,  0,  0],
                   [-1, -2, -1]], dtype=np.float64)
    Gx = fast_convolve2d(blurred, Kx)
    Gy = fast_convolve2d(blurred, Ky)
    mag = np.hypot(Gx, Gy)
    ang = np.arctan2(Gy, Gx) * (180.0 / np.pi) % 180.0
    return mag, ang


def _non_max_suppression(mag: np.ndarray, ang: np.ndarray) -> np.ndarray:
    rows, cols = mag.shape
    suppressed = np.zeros_like(mag)
    for i in range(1, rows - 1):
        for j in range(1, cols - 1):
            a = ang[i, j]
            if   (0   <= a < 22.5)  or (157.5 <= a <= 180):
                q, r = mag[i, j+1], mag[i, j-1]
            elif (22.5 <= a < 67.5):
                q, r = mag[i+1, j-1], mag[i-1, j+1]
            elif (67.5 <= a < 112.5):
                q, r = mag[i+1, j], mag[i-1, j]
            else:
                q, r = mag[i-1, j-1], mag[i+1, j+1]
            if mag[i, j] >= q and mag[i, j] >= r:
                suppressed[i, j] = mag[i, j]
    return suppressed


def _double_threshold(suppressed: np.ndarray, low_ratio: float, high_ratio: float):
    high_thresh = suppressed.max() * high_ratio
    low_thresh  = high_thresh * low_ratio
    strong = np.uint8(255)
    weak   = np.uint8(75)
    result = np.zeros(suppressed.shape, dtype=np.uint8)
    result[suppressed >= high_thresh]                                = strong
    result[(suppressed >= low_thresh) & (suppressed < high_thresh)]  = weak
    return result, weak, strong


def _hysteresis_tracking(thresh: np.ndarray, weak: int, strong: int) -> np.ndarray:
    rows, cols = thresh.shape
    final = thresh.copy()
    for i in range(1, rows - 1):
        for j in range(1, cols - 1):
            if thresh[i, j] == weak:
                neighbourhood = thresh[i-1:i+2, j-1:j+2]
                if strong in neighbourhood:
                    final[i, j] = strong
                else:
                    final[i, j] = 0
    return final


def canny_edge(
    image: np.ndarray,
    sigma: float       = 1.0,
    low_ratio: float   = 0.05,
    high_ratio: float  = 0.15,
):
    """
    Full Canny edge-detection pipeline (pure NumPy).

    Parameters
    ----------
    image      : 2-D float64 array
    sigma      : Gaussian blur sigma
    low_ratio  : Low threshold = high_thresh × low_ratio
    high_ratio : High threshold = max_gradient × high_ratio

    Returns
    -------
    final  : Binary edge map (uint8, values 0 or 255)
    mag    : Gradient magnitude after Gaussian blur
    """
    blurred    = _canny_blur(image, sigma)
    mag, ang   = _canny_gradients(blurred)
    suppressed = _non_max_suppression(mag, ang)
    thresh, wk, st = _double_threshold(suppressed, low_ratio, high_ratio)
    final = _hysteresis_tracking(thresh, weak=wk, strong=st)
    return final, mag
