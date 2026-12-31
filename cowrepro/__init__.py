"""Tail-mounted IMU behaviour recognition, transfer and calibration models."""
from .features import STATES, crop_resample, features32, transition_features
from .train import CowRepro, calibrate_rf, duration_errors, eval_walking, fit_hierarchy, sweep_rate_window, train_transition

__version__ = "0.1.0"
_TORCH_EXPORTS = {"ZeroSumConv1d", "Kernel8CCNN", "HierarchicalCCNN", "dct_basis", "load_collar_encoder", "masked_losses"}
__all__ = [
    "STATES", "CowRepro", "ZeroSumConv1d", "Kernel8CCNN", "HierarchicalCCNN",
    "dct_basis", "load_collar_encoder", "masked_losses", "features32", "transition_features",
    "crop_resample", "calibrate_rf", "duration_errors", "sweep_rate_window",
    "fit_hierarchy", "eval_walking", "train_transition",
]


def __getattr__(name):
    if name in _TORCH_EXPORTS:
        from . import models
        return getattr(models, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
