"""Exports a model to TorchScript, and to ONNX when `onnx` is installed.

Inputs and outputs are float32 RGB tensors in [0, 1]. A temporal model exports as one step that
takes (lr, prev_lr, hidden) and returns (sr, hidden).

    python export.py --model ../weights/fast_x2.pt
"""

import argparse
from pathlib import Path

import torch

from utils.checkpoint import load_bundle


class _Wrapper(torch.nn.Module):
    """Positional-only forward, which tracing / ONNX export expects."""

    def __init__(self, model: torch.nn.Module):
        super().__init__()
        self.model = model

    def forward(self, lr: torch.Tensor) -> torch.Tensor:
        return self.model(lr)


class _StepWrapper(torch.nn.Module):
    """Streaming step of a recurrent model with explicit state tensors."""

    def __init__(self, model: torch.nn.Module):
        super().__init__()
        self.model = model

    def forward(self, lr: torch.Tensor, prev_lr: torch.Tensor, hidden: torch.Tensor):
        sr, (_, new_hidden) = self.model.step(lr, (prev_lr, hidden))
        return sr, new_hidden


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True)
    parser.add_argument("--format", choices=["torchscript", "onnx", "all"], default="all")
    parser.add_argument("--out-dir", default="../weights/exported")
    args = parser.parse_args()

    model, info = load_bundle(args.model)
    if hasattr(model, "reparameterize"):
        model.reparameterize()
    recurrent = bool(getattr(model, "is_recurrent", False))
    wrapper = (_StepWrapper(model) if recurrent else _Wrapper(model)).eval()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    lr = torch.rand(1, 3, 64, 64)
    example = (lr, lr, torch.zeros(1, model.num_features, 64, 64)) if recurrent else (lr,)
    names_in = ["lr", "prev_lr", "hidden"] if recurrent else ["lr"]
    names_out = ["sr", "hidden_out"] if recurrent else ["sr"]

    if args.format in ("torchscript", "all"):
        traced = torch.jit.trace(wrapper, example)
        path = out_dir / f"{info['name']}.ts"
        traced.save(str(path))
        reference, result = wrapper(*example), traced(*example)
        reference = reference if isinstance(reference, tuple) else (reference,)
        result = result if isinstance(result, tuple) else (result,)
        assert all(torch.allclose(a, b, atol=1e-5) for a, b in zip(reference, result))
        print(f"TorchScript saved to {path}")

    if args.format in ("onnx", "all"):
        try:
            import onnx  # noqa: F401
        except ImportError:
            print("Skipping ONNX: `pip install onnx onnxruntime` to enable it.")
            return
        path = out_dir / f"{info['name']}.onnx"
        axes = {name: {0: "batch", 2: "height", 3: "width"} for name in names_in + names_out}
        torch.onnx.export(wrapper, example, str(path), input_names=names_in, output_names=names_out,
                          dynamic_axes=axes, opset_version=17, dynamo=False)
        print(f"ONNX saved to {path}")


if __name__ == "__main__":
    main()
