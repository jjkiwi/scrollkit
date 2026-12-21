"""The organizers' ink TimeSformer, as a plain torch module (no Lightning needed at run time)."""
from __future__ import annotations

import pickle
import types
from pathlib import Path

import torch
from timesformer_pytorch import TimeSformer

# published PHerc0172 weights on Hugging Face (MIT): name -> (repo, checkpoint file)
BASES = {
    "july_retreat": ("scrollprize/timesformer_scroll5_july_retreat",
                     "timesformer_scroll5_july_retreat_20241113070770_frepoch=9.ckpt"),
    "27112024": ("scrollprize/timesformer_scroll5_27112024",
                 "timesformer_scroll5_27112024_20241108111522_epoch=19.ckpt"),
}

FULL = dict(dim=512, image_size=64, patch_size=16, num_frames=26, num_classes=16, channels=1,
            depth=8, heads=6, dim_head=64, attn_dropout=0.1, ff_dropout=0.1)
TINY = dict(FULL, dim=32, depth=1, heads=2, dim_head=16)   # for tests on the laptop's CPU


class InkTimeSformer(torch.nn.Module):
    """(B, 26, 64, 64) float layers -> (B, 1, 4, 4) ink logits (one per 16x16 px cell)."""

    def __init__(self, cfg: dict):
        super().__init__()
        self.cfg = dict(cfg)
        self.backbone = TimeSformer(**cfg)   # attribute name matches the Lightning checkpoint keys

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.backbone(x.unsqueeze(2))    # frames = layers, one channel each
        return y.view(-1, 1, 4, 4)


def build_model(tiny: bool = False) -> InkTimeSformer:
    return InkTimeSformer(TINY if tiny else FULL)


class _Stub:
    """Stands in for a class a checkpoint names but this environment cannot import (callbacks, loggers)."""

    def __init__(self, *a, **k):
        pass

    def __setstate__(self, state):
        pass


class _LenientUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        try:
            return super().find_class(module, name)
        except (ImportError, AttributeError):
            return type(name, (_Stub,), {"__module__": module})


_lenient_pickle = types.SimpleNamespace(Unpickler=_LenientUnpickler, load=pickle.load, loads=pickle.loads,
                                        __name__="scrollkit_lenient_pickle")


def load_base(path: Path, tiny: bool = False) -> InkTimeSformer:
    """Load the backbone weights of a Lightning checkpoint (keys `backbone.*`)."""
    ckpt = torch.load(str(path), map_location="cpu", weights_only=False, pickle_module=_lenient_pickle)
    sd = ckpt.get("state_dict", ckpt) if isinstance(ckpt, dict) else {}
    back = {k[len("backbone."):]: v for k, v in sd.items() if k.startswith("backbone.")}
    if not back:
        raise ValueError(f"{path} has no backbone.* weights: not an ink TimeSformer checkpoint")
    m = build_model(tiny)
    missing, unexpected = m.backbone.load_state_dict(back, strict=False)
    if missing or unexpected:
        raise ValueError(f"backbone weights do not match the model: missing {missing[:3]}, unexpected {unexpected[:3]}")
    return m
