"""Feature extraction and anti-aliased resampling for tail IMU windows."""
import numpy as np
from scipy.signal import resample_poly

STATES = ("STANDING", "LYING", "WALKING", "FEEDING")


def features32(windows):
    """Eight statistics across (ax, ay, az, |a|) -> (N, 32) float64."""
    v = np.asarray(windows, dtype=np.float64)
    if v.ndim != 3 or v.shape[1] != 3:
        raise ValueError(f"Expected (N, 3, L), got {v.shape}")
    v = np.concatenate([v, np.linalg.norm(v, axis=1, keepdims=True)], axis=1)
    q1, med, q3 = np.quantile(v, [0.25, 0.5, 0.75], axis=2)
    a = v[:, :, :-1] - v[:, :, :-1].mean(2, keepdims=True)
    b = v[:, :, 1:] - v[:, :, 1:].mean(2, keepdims=True)
    den = np.sqrt((a * a).sum(2) * (b * b).sum(2))
    ac1 = np.divide((a * b).sum(2), den, out=np.zeros_like(den), where=den > 0)
    rmssd = np.sqrt((np.diff(v, axis=2) ** 2).mean(2))
    out = np.concatenate([v.mean(2), v.std(2), v.min(2), v.max(2), med, q3 - q1, rmssd, ac1], axis=1)
    if not np.isfinite(out).all():
        raise FloatingPointError("Non-finite values in 32-feature matrix")
    return out


def transition_features(windows):
    """Six within-window statistics per channel for posture-transition views."""
    x = np.asarray(windows, dtype=np.float64)
    if x.ndim != 3:
        raise ValueError(f"Expected (N, C, L), got {x.shape}")
    t = np.linspace(-1.0, 1.0, x.shape[-1], dtype=np.float64)
    slope = (x * t).sum(-1) / (t * t).sum()
    return np.concatenate([
        x.mean(-1), x.std(-1), np.ptp(x, axis=-1),
        np.sqrt((x * x).mean(-1)), np.abs(np.diff(x, axis=-1)).mean(-1), slope,
    ], axis=1)


def crop_resample(windows, samples=256, rate_hz=50, base_hz=50):
    """Centred temporal crop followed by anti-aliased polyphase downsampling."""
    v = np.asarray(windows, dtype=np.float64)
    total = v.shape[-1]
    if samples > total or base_hz % rate_hz != 0:
        raise ValueError(f"Invalid crop/rate: samples={samples}, rate_hz={rate_hz}, base_hz={base_hz}")
    s0 = (total - samples) // 2
    cropped = v[:, :, s0:s0 + samples]
    return resample_poly(cropped, 1, base_hz // rate_hz, axis=2, padtype="line") if rate_hz < base_hz else cropped
