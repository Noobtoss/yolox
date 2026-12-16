import os
import sys
from pathlib import Path
import argparse
from argparse import Namespace
from yolox.exp import get_exp

sys.path.append(str(Path(__file__).parent))
sys.path.append(str(Path(__file__).parents[0] / "src"))

from src.coreml.coreml_converter import coreml_converter
from src.coreml.coreml_yolox import build_model

# Example: python -m custom.coreml_export --ckpt runs/06Base_baseline/best_ckpt.pth --exp_file custom/src/06Base.py

DEFAULT_ARGS = Namespace(
    exp_dir="../results/yolox/07Demo",
    opts=[]
)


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
            checkpoints = sorted([file.path for file in files if file.is_file() and file.name.endswith(".pth")])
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

    ct_model = coreml_converter(model=model, score_thresh=0.4, nms_thresh=0.5)
    ct_model.save(os.path.splitext(args.ckpt)[0] + ".mlpackage")


if __name__ == "__main__":
    main()
