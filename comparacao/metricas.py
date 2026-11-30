"""Métricas comuns de detecção, calculadas sobre as mesmas caixas em pixels."""

import numpy as np
import torch
from torchvision.ops import box_iou


AP_CONF = 0.001
TOP_CONF = 0.25
NMS_IOU = 0.50
MAX_DETECTIONS = 100
IOU_THRESHOLDS = np.linspace(0.50, 0.95, 10)


def match(ious, threshold):
    """Ordenação por escore e correspondência 1:1 com a melhor caixa livre."""
    hits = np.zeros(len(ious))
    if not ious.shape[1]:
        return hits
    available = np.ones(ious.shape[1], dtype=bool)
    for index, overlaps in enumerate(ious):
        eligible = np.where(available, overlaps, -1.0)
        best = eligible.argmax()
        if eligible[best] >= threshold and eligible[best] > 0:
            hits[index] = eligible[best]
            available[best] = False
    return hits


@torch.inference_mode()
def evaluate(loader, predict):
    from ultralytics.utils.metrics import ap_per_class

    ap_hits, ap_scores, ap_classes, truth_classes = [], [], [], []
    images = correct = objects = 0
    iou_sum = 0.0

    for batch, annotations in loader:
        for prediction, target in zip(predict(batch), annotations, strict=True):
            order = prediction["scores"].argsort(descending=True, stable=True)
            scores = prediction["scores"][order]
            order = order[scores >= AP_CONF][:MAX_DETECTIONS]
            scores = prediction["scores"][order].cpu().numpy()
            labels = prediction["labels"][order].cpu()
            truth = target["labels"]
            ious = box_iou(prediction["boxes"][order].cpu(), target["boxes"])
            ious = (ious * (labels[:, None] == truth[None, :])).numpy()
            ap_hits.append(np.column_stack([match(ious, threshold) > 0 for threshold in IOU_THRESHOLDS]))
            ap_scores.append(scores)
            ap_classes.append(labels.numpy())
            truth_classes.append(truth.numpy())

            confident = ious[scores >= TOP_CONF]
            hits = ap_hits[-1][scores >= TOP_CONF, 0].sum()
            correct += int(len(confident) == len(truth) == hits)
            iou_sum += float(match(confident, 0.0).sum())
            objects += len(truth)
            images += 1

    ap = ap_per_class(np.concatenate(ap_hits), np.concatenate(ap_scores),
                     np.concatenate(ap_classes), np.concatenate(truth_classes))[5]
    return {
        "images": images, "objects": objects, "iou": iou_sum / objects,
        "mAP50": float(ap[:, 0].mean()), "mAP50_95": float(ap.mean()),
        "accuracy": correct / images, "correct_images": correct,
    }
