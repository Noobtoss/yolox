import torch
import torch.nn as nn
from yolox.models.network_blocks import SPPBottleneck


DEVICE = torch.device("cpu")


class CoreMLSPPBottleneck(nn.Module):
    def __init__(self, spp: SPPBottleneck):
        super().__init__()
        self.conv1 = spp.conv1
        self.conv2 = spp.conv2
        self.pool = spp.m[0]

    def forward(self, x):
        x = self.conv1(x)
        # Successive 5x5, stride-1 pools cover 5x5, 9x9, and 13x13.
        pool5 = self.pool(x)
        pool9 = self.pool(pool5)
        pool13 = self.pool(pool9)
        return self.conv2(torch.cat((x, pool5, pool9, pool13), dim=1))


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
    for parent in model.modules():
        for name, layer in parent.named_children():
            if isinstance(layer, SPPBottleneck) and [pool.kernel_size for pool in layer.m] == [5, 9, 13]:
                setattr(parent, name, CoreMLSPPBottleneck(layer))

    model.head.decode_in_inference = True
    im = torch.zeros(1, 3, exp.test_size[0], exp.test_size[1]).to(DEVICE)
    model = CoreMLYolox(model, im, exp.num_classes, exp.names, DEVICE)
    return model.eval().to(DEVICE)
