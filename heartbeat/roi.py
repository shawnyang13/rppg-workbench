import cv2
import numpy as np


def bbox(points):
    lo, hi = points.min(axis=0), points.max(axis=0)
    return np.r_[lo, hi]


def iou(a, b):
    size = np.maximum(0, np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2]))
    overlap = np.prod(size)
    return overlap / max(np.prod(a[2:] - a[:2]) + np.prod(b[2:] - b[:2]) - overlap, 1e-8)


class FaceSelector:
    def __init__(self):
        self.target = None

    def choose(self, boxes, click=None):
        if click is not None:
            self.target = None
            hits = [i for i, b in enumerate(boxes) if np.all(click >= b[:2]) and np.all(click <= b[2:])]
            index = hits[0] if hits else None
        elif self.target is None:
            index = 0 if len(boxes) == 1 else None
        else:
            scores = [iou(self.target, b) for b in boxes]
            index = int(np.argmax(scores)) if scores and max(scores) > 0.25 else None
        if index is not None:
            self.target = boxes[index].copy()
        # Retain the old target on loss: never silently select another person.
        return index


def forehead(frame, points):
    h, w = frame.shape[:2]
    upper = points[[103, 67, 109, 10, 338, 297, 332]]
    lower = points[[300, 293, 334, 296, 336, 9, 107, 66, 105, 63, 70]]
    # Move the top away from the hairline and the bottom above the eyebrows.
    center = lower.mean(axis=0)
    upper = upper * 0.80 + center * 0.20
    lower = lower * 0.80 + points[10] * 0.20
    polygon = np.round(np.vstack((upper, lower)) * [w, h]).astype(np.int32)
    polygon[:, 0] = np.clip(polygon[:, 0], 0, w - 1)
    polygon[:, 1] = np.clip(polygon[:, 1], 0, h - 1)
    mask = np.zeros((h, w), np.uint8)
    cv2.fillConvexPoly(mask, cv2.convexHull(polygon), 255)
    mask = cv2.erode(mask, np.ones((3, 3), np.uint8))
    area = cv2.countNonZero(mask)
    if area < 150:
        return None, polygon, 0.0
    pixels = frame[mask > 0]
    valid = (pixels.min(axis=1) > 12) & (pixels.max(axis=1) < 245)
    usable = float(valid.mean())
    if valid.sum() < 100:
        return None, polygon, usable
    return pixels[valid].mean(axis=0)[::-1], polygon, usable
