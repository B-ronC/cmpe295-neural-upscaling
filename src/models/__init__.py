"""Model registry: every SR model is built from a (name, kwargs) pair stored in its config.

Add a new architecture by importing it here and adding it to MODEL_REGISTRY;
the training, inference, evaluation and benchmark scripts pick it up automatically.

    fast_sr       ESPCN/FSRCNN-style plain conv net             (tiny / fast tiers)
    rep_sr        re-parameterizable conv net, fused at runtime  (balanced / robust tiers)
    simple_sr     EDSR-lite residual network                     (quality tier)
    recurrent_sr  causal recurrent video SR with hidden state    (temporal tier)
"""

import torch.nn as nn

from models.fast_sr import FastSRModel
from models.recurrent_sr import RecurrentSRModel
from models.rep_sr import RepSRModel
from models.simple_sr import SimpleSRModel

MODEL_REGISTRY: dict[str, type[nn.Module]] = {
    "simple_sr": SimpleSRModel,
    "fast_sr": FastSRModel,
    "rep_sr": RepSRModel,
    "recurrent_sr": RecurrentSRModel,
}


def build_model(arch: str, scale: int, **kwargs) -> nn.Module:
    if arch not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model architecture '{arch}'. Available: {sorted(MODEL_REGISTRY)}")
    return MODEL_REGISTRY[arch](scale=scale, **kwargs)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
