import os
import sys
import argparse
from argparse import Namespace
import torch
import torch.nn as nn
from yolox.exp import get_exp
import coremltools as ct

# Example: python -m custom.coreml_export --ckpt runs/06Base_baseline/best_ckpt.pth --exp_file custom/src/06Base.py

sys.path.append("src")

DEVICE = torch.device("cpu")

DEFAULT_ARGS = Namespace(
    exp_dir="07Demo",
    opts=[]
)


class YoloxDetectModel(nn.Module):
    """Wrap a YOLOX model for Apple iOS CoreML export."""

    def __init__(self, model, im, num_of_class, device='cpu'):
        """Initialize the YOLOXDetectModel class with a YOLO model and example image."""
        super().__init__()
        _, _, h, w = im.shape
        self.model = model
        self.nc = num_of_class  # number of classes
        self.register_buffer("normalize", torch.tensor([1.0 / w, 1.0 / h, 1.0 / w, 1.0 / h], device=device))

    def forward(self, x):
        """Normalize predictions of object detection model with input size-dependent factors."""
        x = x[:, [2, 1, 0], :, :]  # RGB to BGR
        out_pred = self.model(x)
        xywh = out_pred[:, :, :4][0]
        objectness = out_pred[0][:, 4:5]
        class_conf = out_pred[0][:, 5:5 + self.nc]
        class_scores = objectness * class_conf
        return class_scores, xywh * self.normalize


def build_model(exp, ckpt: str) -> nn.Module:
    """Build the YOLOX model and load its checkpoint."""
    model = exp.get_model()

    # PyTorch >=2.6 defaults to weights_only=True, which can reject NumPy AP metrics.
    # For trusted training checkpoints, weights_only=False permits loading that metadata.
    checkpoint = torch.load(ckpt, map_location=DEVICE)
    if "model" in checkpoint:
        checkpoint = checkpoint["model"]

    model.load_state_dict(checkpoint)
    model.head.decode_in_inference = True
    return model.eval().to(DEVICE)


def coreml_export(model: nn.Module, exp, output_name: str) -> None:
    """Convert the YOLOX model to Core ML and save it."""
    names = [name for _, name in sorted(exp.names.items())]
    nc = exp.num_classes
    if len(names) != nc:
        raise ValueError("Experiment class names do not match num_classes")

    im = torch.zeros(1, 3, exp.test_size[0], exp.test_size[1]).to(DEVICE)
    model = YoloxDetectModel(model, im, nc, DEVICE)
    model.eval().to(DEVICE)

    with torch.no_grad():
        y = model(im)
        traced_model = torch.jit.trace(model, im, strict=False)

    bias = [0.0, 0.0, 0.0]
    ct_model = ct.convert(
        traced_model,
        convert_to="neuralnetwork",
        inputs=[ct.ImageType("image", shape=im.shape, bias=bias)]
    )
    _, _, h, w = list(im.shape)
    spec = ct_model.get_spec()
    out0, out1 = iter(spec.description.output)

    out0_shape = tuple(y[0].size())
    out1_shape = tuple(y[1].size())

    out0.type.multiArrayType.shape[:] = out0_shape
    out1.type.multiArrayType.shape[:] = out1_shape

    nms_spec = ct.proto.Model_pb2.Model()
    nms_spec.specificationVersion = 5
    for i in range(2):
        decoder_output = spec.description.output[i].SerializeToString()
        nms_spec.description.input.add()
        nms_spec.description.input[i].ParseFromString(decoder_output)
        nms_spec.description.output.add()
        nms_spec.description.output[i].ParseFromString(decoder_output)

    nms_spec.description.output[0].name = "confidence"
    nms_spec.description.output[1].name = "coordinates"

    output_sizes = [nc, 4]
    for i in range(2):
        ma_type = nms_spec.description.output[i].type.multiArrayType
        ma_type.shapeRange.sizeRanges.add()
        ma_type.shapeRange.sizeRanges[0].lowerBound = 0
        ma_type.shapeRange.sizeRanges[0].upperBound = -1
        ma_type.shapeRange.sizeRanges.add()
        ma_type.shapeRange.sizeRanges[1].lowerBound = output_sizes[i]
        ma_type.shapeRange.sizeRanges[1].upperBound = output_sizes[i]
        del ma_type.shape[:]

    nms = nms_spec.nonMaximumSuppression
    nms.confidenceInputFeatureName = out0.name
    nms.coordinatesInputFeatureName = out1.name
    nms.confidenceOutputFeatureName = "confidence"
    nms.coordinatesOutputFeatureName = "coordinates"
    nms.iouThresholdInputFeatureName = "iouThreshold"
    nms.confidenceThresholdInputFeatureName = "confidenceThreshold"
    nms.iouThreshold = 0.5
    nms.confidenceThreshold = 0.4
    nms.pickTop.perClass = False  # Intentionally suppress overlapping boxes across classes.
    nms.stringClassLabels.vector.extend(names)
    nms_model = ct.models.MLModel(nms_spec)

    pipeline = ct.models.pipeline.Pipeline(
        input_features=[
            ("image", ct.models.datatypes.Array(3, h, w)),
            ("iouThreshold", ct.models.datatypes.Double()),
            ("confidenceThreshold", ct.models.datatypes.Double()),
        ],
        output_features=["confidence", "coordinates"],
    )

    # Model from spec
    _model = ct.models.MLModel(spec)

    pipeline.add_model(_model)
    pipeline.add_model(nms_model)

    pipeline.spec.description.input[0].ParseFromString(_model._spec.description.input[0].SerializeToString())
    pipeline.spec.description.output[0].ParseFromString(nms_model._spec.description.output[0].SerializeToString())
    pipeline.spec.description.output[1].ParseFromString(nms_model._spec.description.output[1].SerializeToString())

    pipeline.spec.specificationVersion = 5
    pipeline.spec.description.metadata.userDefined.update(
        {"IoU threshold": str(nms.iouThreshold), "Confidence threshold": str(nms.confidenceThreshold)}
    )

    ct_model = ct.models.MLModel(pipeline.spec)
    ct_model.input_description["image"] = "Input image"
    ct_model.input_description["iouThreshold"] = f"(optional) IoU threshold override (default: {nms.iouThreshold})"
    ct_model.input_description["confidenceThreshold"] = (
        f"(optional) Confidence threshold override (default: {nms.confidenceThreshold})"
    )
    ct_model.output_description["confidence"] = 'Boxes × Class confidence (see user-defined metadata "classes")'
    ct_model.output_description["coordinates"] = "Boxes × [x, y, width, height] (relative to image size)"

    metadata = {
        "description": "yolox",
        "author": "Noobtoss"
    }
    ct_model.short_description = metadata.pop("description")
    ct_model.author = metadata.pop("author")
    ct_model.user_defined_metadata.update({k: str(v) for k, v in metadata.items()})

    ct_model.save(output_name)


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


def main():
    if len(sys.argv) > 1:
        args = parse_args()
    else:
        args = DEFAULT_ARGS

    if args.exp_dir is not None:
        args.exp_file = os.path.join(args.exp_dir, "exp.py")
        with os.scandir(args.exp_dir) as files:
            for file in files:
                if file.is_file() and file.name.endswith(".pth"):
                    args.ckpt = file.path
                    break

    exp = get_exp(args.exp_file, None)
    exp.ckpt = args.ckpt
    exp.merge(args.opts)

    model = build_model(exp=exp, ckpt=args.ckpt)

    coreml_export(model=model,
                  exp=exp,
                  output_name=os.path.splitext(args.ckpt)[0] + ".mlpackage"
                  )


if __name__ == "__main__":
    main()
