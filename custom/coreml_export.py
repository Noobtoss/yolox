import os
import sys
from pathlib import Path
import argparse
from argparse import Namespace
import torch
import torch.nn as nn
from yolox.exp import get_exp

sys.path.append(str(Path(__file__).parent))
sys.path.append(str(Path(__file__).parents[0] / "src"))

from src.coreml.coreml_converter import DEVICE, coreml_converter

# Example: python -m custom.coreml_export --ckpt runs/06Base_baseline/best_ckpt.pth --exp_file custom/src/06Base.py

DEFAULT_ARGS = Namespace(
    exp_dir="07Demo",
    opts=[]
)


def build_model(exp, ckpt: str) -> nn.Module:
    """Build the YOLOX model and load its checkpoint."""
    model = exp.get_model()

    # PyTorch >=2.6 defaults to weights_only=True, which can reject NumPy AP metrics.
    # For trusted training checkpoints, weights_only=False permits loading that metadata.
    checkpoint = torch.load(ckpt, map_location=DEVICE, weights_only=False)
    if "model" in checkpoint:
        checkpoint = checkpoint["model"]

    model.load_state_dict(checkpoint)
    model.head.decode_in_inference = True
    return model.eval().to(DEVICE)


def parse_args() -> Namespace:
    """Parse and return command-line arguments."""
    parser = argparse.ArgumentParser(description="YOLOX Core ML Deployment")
    parser.add_argument("--exp_dir", type=str, default=None, help="Experiment directory")
    parser.add_argument("--exp_file", type=str, default=None, help="Experiment description file")
    parser.add_argument("--ckpt", type=str, default=None, help="Checkpoint path")
    parser.add_argument("opts", nargs=argparse.REMAINDER, help="Modify config options using the command-line")

    args = parser.parse_args()
    if args.exp_dir is not None:
        assert args.ckpt is None and args.exp_file is None, "--exp_dir cannot be combined with --ckpt or --exp_file"
    return args


def resolve_exp(args: Namespace) -> None:
    if args.exp_dir is not None:
        args.exp_file = os.path.join(args.exp_dir, "exp.py")
        with os.scandir(args.exp_dir) as files:
            checkpoints = [file.path for file in files if file.is_file() and file.name.endswith(".pth")]
        args.ckpt = checkpoints[0]


def main():
    if len(sys.argv) > 1:
        args = parse_args()
    else:
        args = DEFAULT_ARGS

    resolve_exp(args)

    exp = get_exp(args.exp_file, None)
    exp.ckpt = args.ckpt
    exp.merge(args.opts)

    model = build_model(exp=exp, ckpt=args.ckpt)

    ct_model = coreml_converter(model=model, exp=exp)
    ct_model.save(os.path.splitext(args.ckpt)[0] + ".mlpackage")


if __name__ == "__main__":
    main()
