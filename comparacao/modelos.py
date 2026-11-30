"""Faster R-CNN com projeção e cabeça comuns aos cinco backbones."""

from torch import nn
from torchvision import models
from torchvision.models.detection import FasterRCNN
from torchvision.models.detection.anchor_utils import AnchorGenerator
from torchvision.models.feature_extraction import create_feature_extractor
from torchvision.ops import MultiScaleRoIAlign

from comparacao.metricas import AP_CONF, MAX_DETECTIONS, NMS_IOU


FEATURES = {
    "ResNet": ("resnet50", "layer4", 2048),
    "WideResNet": ("wide_resnet50_2", "layer4", 2048),
    "InceptionV3": ("inception_v3", "Mixed_7c", 2048),
    "MnasNet": ("mnasnet1_0", "layers", 1280),
}


class Backbone(nn.Module):
    out_channels = 256

    def __init__(self, extractor, channels, key):
        super().__init__()
        self.extractor = extractor
        self.key = key
        self.project = nn.Conv2d(channels, self.out_channels, kernel_size=1)

    def forward(self, images):
        return self.project(self.extractor(images)[self.key])


def faster_rcnn(model, num_classes, image_size):
    normalization = {}
    if model == "Xception":
        import timm

        name = "legacy_xception.tf_in1k"
        extractor = timm.create_model(name, pretrained=True, features_only=True, out_indices=(4,))
        cfg = timm.get_pretrained_cfg(name)
        normalization = {"image_mean": cfg.mean, "image_std": cfg.std}
        backbone = Backbone(extractor, extractor.feature_info.channels()[0], 0)
    else:
        name, feature, channels = FEATURES[model]
        network = models.get_model(name, weights=models.get_model_weights(name).DEFAULT)
        extractor = create_feature_extractor(network, return_nodes={feature: "0"})
        backbone = Backbone(extractor, channels, "0")

    return FasterRCNN(
        backbone, num_classes=num_classes + 1, min_size=image_size, max_size=image_size,
        rpn_anchor_generator=AnchorGenerator(((16, 32, 64, 128, 256, 512),), ((0.5, 1.0, 2.0),)),
        box_roi_pool=MultiScaleRoIAlign(["0"], output_size=7, sampling_ratio=2),
        box_score_thresh=AP_CONF, box_nms_thresh=NMS_IOU,
        box_detections_per_img=MAX_DETECTIONS, **normalization,
    )
