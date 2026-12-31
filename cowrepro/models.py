"""DCT-constrained convolutional networks for collar-to-tail transfer."""
import math
import torch
from torch import nn
import torch.nn.functional as F

ENCODER_PREFIXES = ("ccnn_linear.", "ccnn_nonlinear.", "nonlinear_convs.")
HEAD_NAMES = ("posture", "walking", "feeding")


def dct_basis(n_filters=4, kernel_size=8):
    if not 1 <= n_filters < kernel_size:
        raise ValueError("n_filters must lie in [1, kernel_size - 1]")
    n = torch.arange(kernel_size, dtype=torch.float64)
    rows = [torch.cos(math.pi * (n + 0.5) * k / kernel_size) for k in range(1, n_filters + 1)]
    return torch.stack([r / r.norm() for r in rows]).to(torch.float32)


class ZeroSumConv1d(nn.Conv1d):
    """DCT-II initialised Conv1d projected to zero filter sum after each step."""
    def __init__(self, in_channels=3):
        super().__init__(in_channels, 4, kernel_size=8, bias=False)
        self.reset_dct()

    @torch.no_grad()
    def reset_dct(self):
        w = dct_basis(4, 8)[:, None, :].repeat(1, self.in_channels, 1) / math.sqrt(self.in_channels)
        self.weight.copy_(w)
        self.project()

    @torch.no_grad()
    def project(self):
        self.weight.sub_(self.weight.mean(dim=(1, 2), keepdim=True))


def _mlp(in_dim=8, hidden=6, out_dim=2):
    return nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(), nn.Linear(hidden, out_dim))


class Kernel8CCNN(nn.Module):
    """Two-branch constrained CNN used for collar pretraining and walking transfer."""
    n_features = 8
    min_length = 29

    def __init__(self, in_channels=3, n_classes=3):
        super().__init__()
        self.ccnn_linear = ZeroSumConv1d(in_channels)
        self.ccnn_nonlinear = ZeroSumConv1d(in_channels)
        self.nonlinear_convs = nn.ModuleList([nn.Conv1d(4, 4, kernel_size=8, bias=False) for _ in range(3)])
        self.feature_bn = nn.BatchNorm1d(self.n_features)
        self.classifier = _mlp(self.n_features, 6, n_classes)

    def forward_features(self, x):
        if x.ndim != 3 or x.shape[1] != 3 or x.shape[-1] < self.min_length:
            raise ValueError(f"Expected (B, 3, L>={self.min_length}), got {tuple(x.shape)}")
        lin_seq = self.ccnn_linear(x)
        lin = lin_seq.sort(dim=-1).values[..., (lin_seq.shape[-1] - 1) // 2]
        nonlin = self.ccnn_nonlinear(x)
        for conv in self.nonlinear_convs:
            nonlin = torch.tanh(conv(nonlin))
        return torch.cat((lin, nonlin.abs().mean(dim=-1)), dim=1)

    def forward(self, x):
        return self.classifier(self.feature_bn(self.forward_features(x)))

    @torch.no_grad()
    def project_constraints(self):
        self.ccnn_linear.project()
        self.ccnn_nonlinear.project()


class HierarchicalCCNN(nn.Module):
    """828-parameter hierarchical four-state network (posture, walking, feeding)."""
    def __init__(self, base_cls=Kernel8CCNN):
        super().__init__()
        base = base_cls(in_channels=3, n_classes=3)
        self.ccnn_linear = base.ccnn_linear
        self.ccnn_nonlinear = base.ccnn_nonlinear
        self.nonlinear_convs = base.nonlinear_convs
        self.n_features = int(base.n_features)
        self.posture_bn = nn.BatchNorm1d(self.n_features)
        self.walking_bn = nn.BatchNorm1d(self.n_features)
        self.feeding_bn = nn.BatchNorm1d(self.n_features)
        self.posture_head = _mlp(self.n_features)
        self.walking_head = _mlp(self.n_features)
        self.feeding_head = _mlp(self.n_features)

    def forward_features(self, x):
        lin_seq = self.ccnn_linear(x)
        lin = lin_seq.sort(dim=-1).values[..., (lin_seq.shape[-1] - 1) // 2]
        nonlin = self.ccnn_nonlinear(x)
        for conv in self.nonlinear_convs:
            nonlin = torch.tanh(conv(nonlin))
        return torch.cat((lin, nonlin.abs().mean(dim=-1)), dim=1)

    def forward(self, x):
        feat = self.forward_features(x)
        return {
            "posture_logits": self.posture_head(self.posture_bn(feat)),
            "walking_logits": self.walking_head(self.walking_bn(feat)),
            "feeding_logits": self.feeding_head(self.feeding_bn(feat)),
        }

    @staticmethod
    def compose_probabilities(outputs):
        posture = torch.softmax(outputs["posture_logits"], dim=1)
        walking = torch.softmax(outputs["walking_logits"], dim=1)
        feeding = torch.softmax(outputs["feeding_logits"], dim=1)
        non_walk = walking[:, 0]
        upright = non_walk * posture[:, 0]
        state = torch.stack((upright * feeding[:, 0], non_walk * posture[:, 1],
                             walking[:, 1], upright * feeding[:, 1]), dim=1)
        return {"posture": posture, "walking": walking, "feeding": feeding, "state": state}

    @torch.no_grad()
    def project_constraints(self):
        self.ccnn_linear.project()
        self.ccnn_nonlinear.project()


def masked_losses(outputs, states):
    """Conditional cross-entropy across posture, walking and feeding heads."""
    p_mask = states != 2
    f_mask = (states == 0) | (states == 3)
    zero = outputs["walking_logits"].sum() * 0.0
    p_loss = F.cross_entropy(outputs["posture_logits"][p_mask], (states[p_mask] == 1).long()) if bool(p_mask.any()) else zero
    w_loss = F.cross_entropy(outputs["walking_logits"], (states == 2).long())
    f_loss = F.cross_entropy(outputs["feeding_logits"][f_mask], (states[f_mask] == 3).long()) if bool(f_mask.any()) else zero
    return {"total": p_loss + w_loss + f_loss, "posture": p_loss, "walking": w_loss, "feeding": f_loss}


def load_collar_encoder(model, source_state):
    """Copy 14 binary collar encoder + walking-head tensors into HierarchicalCCNN."""
    if isinstance(source_state, dict) and "model_state" in source_state:
        source_state = source_state["model_state"]
    dst = {k: v.detach().clone() for k, v in model.state_dict().items()}
    for src_k, val in source_state.items():
        if src_k.startswith(ENCODER_PREFIXES):
            dst_k = src_k
        elif src_k.startswith("feature_bn."):
            dst_k = "walking_bn." + src_k.removeprefix("feature_bn.")
        elif src_k.startswith("classifier."):
            dst_k = "walking_head." + src_k.removeprefix("classifier.")
        else:
            raise KeyError(f"Unexpected source key: {src_k}")
        if dst[dst_k].shape != val.shape:
            raise ValueError(f"Shape mismatch on {src_k}: {val.shape} vs {dst[dst_k].shape}")
        dst[dst_k] = val.detach().cpu().clone()
    model.load_state_dict(dst, strict=True)
    return model
