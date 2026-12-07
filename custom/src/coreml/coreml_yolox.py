import torch
import torch.nn as nn


DEVICE = torch.device("cpu")


class CoreMLYolox(nn.Module):
    """Wrap a YOLOX model for Apple iOS CoreML export."""

    def __init__(self, model, im, num_of_class, names, device='cpu'):
        """Initialize the wrapper with a YOLOX model and example image."""
        super().__init__()
        _, _, h, w = im.shape
        self.model = model
        self.nc = num_of_class  # number of classes
        self.names = names
        self.test_size = (h, w)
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


def build_model(exp, ckpt: str) -> CoreMLYolox:
    """Load the YOLOX checkpoint and return the model ready for Core ML conversion."""
    model = exp.get_model()

    # PyTorch >=2.6 defaults to weights_only=True, which can reject NumPy AP metrics.
    # For trusted training checkpoints, weights_only=False permits loading that metadata.
    checkpoint = torch.load(ckpt, map_location=DEVICE, weights_only=False)
    if "model" in checkpoint:
        checkpoint = checkpoint["model"]

    model.load_state_dict(checkpoint)
    model.head.decode_in_inference = True
    im = torch.zeros(1, 3, exp.test_size[0], exp.test_size[1]).to(DEVICE)
    model = CoreMLYolox(model, im, exp.num_classes, exp.names, DEVICE)
    return model.eval().to(DEVICE)
