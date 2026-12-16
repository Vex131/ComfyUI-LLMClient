"""Small CPU-only visual signals for the sampled-video index.

All calculations use a 32x32 RGB preview; no decoded frame or
model state is retained. These are heuristics, not semantic scene recognition.
"""

import numpy as np

_SPATIAL_BINS = (np.repeat(np.repeat(np.arange(16).reshape(4, 4), 8, axis=0), 8, axis=1)[:, :, None] * 12
                 + np.arange(3)[None, None, :] * 4)


def _luma(image):
    image = image.astype(np.float32)
    return image if image.ndim == 2 else (
        .299 * image[:, :, 0] + .587 * image[:, :, 1] + .114 * image[:, :, 2])


def _features(image):
    if image.ndim == 2:
        image = np.repeat(image[:, :, None], 3, axis=2)
    image = image.astype(np.float32)
    luma = _luma(image)
    histogram = np.concatenate([
        np.bincount((image[:, :, c].astype(np.uint8) // 32).ravel(), minlength=8)
        / (3 * image.shape[0] * image.shape[1]) for c in range(3)])
    color_bins = image.astype(np.uint8) // 64
    spatial_histogram = np.bincount((_SPATIAL_BINS + color_bins).ravel(),
                                    minlength=16 * 3 * 4) / (32 * 32 * 3)
    blocks = image.reshape(4, 8, 4, 8, 3).mean(axis=(1, 3)) / 255.0
    # Spatial edge maps distinguish different layouts even when overall edge
    # density is identical.
    gx = np.zeros_like(luma)
    gy = np.zeros_like(luma)
    gx[:, :-1] = np.abs(luma[:, 1:] - luma[:, :-1])
    gy[:-1, :] = np.abs(luma[1:, :] - luma[:-1, :])
    edges = np.stack((gx, gy), axis=2).reshape(8, 4, 8, 4, 2).mean(axis=(1, 3)) / 255.0
    # Favor visible structure and well-exposed images over cut/blank frames.
    exposure = max(0.0, 1.0 - abs(float(luma.mean()) - 127.5) / 127.5)
    quality = min(1.0, float(edges.mean()) * 6.0) * .7 + exposure * .3
    return histogram, blocks, edges, quality, spatial_histogram


def _distance(first, second):
    hist = float(np.abs(first[0] - second[0]).sum()) / 2.0
    spatial = float(np.abs(first[1] - second[1]).mean())
    edge = min(1.0, float(np.abs(first[2] - second[2]).mean()) * 3.0)
    spatial_histogram = float(np.abs(first[4] - second[4]).sum()) / 2.0
    return .20 * hist + .25 * spatial + .25 * spatial_histogram + .30 * edge


def _motion(previous, current, with_direction=False):
    """Estimate camera translation, then measure compensated local change.

    Search a fixed five-by-five window on a strided inner crop. The residual
    tile distribution distinguishes local changes from coherent camera motion.
    """
    a = _luma(previous)
    b = _luma(current)
    # Uniform exposure changes are not object or camera displacement.
    brightness = float(np.median(b[4:28, 4:28]) - np.median(a[4:28, 4:28]))
    reference = b[4:28:2, 4:28:2]
    best = None
    for dy in range(-2, 3):
        for dx in range(-2, 3):
            sample = a[4 + dy:28 + dy:2, 4 + dx:28 + dx:2]
            error = float(np.abs(reference - sample - brightness).mean())
            key = (error, abs(dx) + abs(dy), dy, dx)
            if best is None or key < best:
                best = key
    _, _, dy, dx = best
    aligned = a[4 + dy:28 + dy, 4 + dx:28 + dx]
    residual = np.abs(b[4:28, 4:28] - aligned - brightness) / 255.0
    tiles = residual.reshape(3, 8, 3, 8).mean(axis=(1, 3))
    excess = np.maximum(tiles - .015, 0)
    local = float(excess.mean() + .5 * excess.max())
    flow = 0.0
    flow_x = flow_y = 0.0
    # Bounded block matching finds coherent local displacement relative to the
    # global camera shift. Ignore flat blocks and matches without improvement.
    for y in (8, 16, 24):
        for x in (8, 16, 24):
            target = b[y - 3:y + 3, x - 3:x + 3]
            if float(target.max() - target.min()) < 20:
                continue
            base = float(np.abs(target - a[y - 3 + dy:y + 3 + dy,
                                           x - 3 + dx:x + 3 + dx] - brightness).mean())
            best_local = (base, 0, dy, dx)
            for sy in range(-2, 3):
                for sx in range(-2, 3):
                    patch = a[y - 3 + sy:y + 3 + sy, x - 3 + sx:x + 3 + sx]
                    error = float(np.abs(target - patch - brightness).mean())
                    candidate = (error, abs(sx - dx) + abs(sy - dy), sy, sx)
                    if candidate < best_local:
                        best_local = candidate
            if base - best_local[0] > 4:
                flow += min(1.0, (abs(best_local[2] - dy) + abs(best_local[3] - dx)) / 4)
                flow_x += best_local[3] - dx
                flow_y += best_local[2] - dy
    flow /= 9.0
    global_motion = (abs(dx) + abs(dy)) / 4.0
    score = min(1.0, local * 1.5 + flow * .5 + global_motion * .12)
    return (score, (flow_x, flow_y)) if with_direction else score


class VisualAnalyzer:
    def __init__(self, scene_sensitivity, motion_sensitivity, scenes, motion):
        self.scenes = scenes
        self.motion = motion
        self.scene_sensitivity = scene_sensitivity
        self.motion_sensitivity = motion_sensitivity
        self.previous = None
        self.previous_features = None
        self.anchor = None
        self.age = 0
        self.previous_direction = (0.0, 0.0)
        self.motion_anchor = None
        self.motion_anchor_age = 0

    def observe(self, preview):
        features = _features(preview)
        scene = movement = 0.0
        if self.previous is not None:
            if self.scenes:
                change = _distance(features, self.previous_features)
                drift = _distance(features, self.anchor)
                threshold = .23 - .16 * self.scene_sensitivity
                # Anchor comparison catches sustained gradual changes; age
                # prevents repeatedly splitting an ongoing transition.
                if change >= threshold or (self.age >= 4 and drift >= threshold * .45):
                    scene = max(change, drift)
                    self.anchor = features
                    self.age = 0
                else:
                    self.age += 1
            if self.motion:
                motion, direction = _motion(self.previous, preview, with_direction=True)
                # Subpixel-per-frame motion can disappear in 32px previews.
                # Periodically compare against an older preview so sustained
                # displacement is observable without amplifying frame noise.
                self.motion_anchor_age += 1
                if self.motion_anchor_age % 10 == 0:
                    accumulated = _motion(self.motion_anchor, preview)
                    motion = max(motion, accumulated)
                    # Retain the anchor across low-displacement windows; resetting
                    # on every probe loses gradual motion before it is visible.
                    if accumulated >= .12:
                        self.motion_anchor = preview
                        self.motion_anchor_age = 0
                # Repeated local displacement in the same direction indicates
                # progression rather than an isolated noisy frame.
                if direction[0] * self.previous_direction[0] + direction[1] * self.previous_direction[1] > 0:
                    motion *= 1.15
                self.previous_direction = direction
                movement = max(0.0, motion -
                               (.065 - .055 * self.motion_sensitivity))
        else:
            self.anchor = features
            self.motion_anchor = preview
        self.previous = preview
        self.previous_features = features
        return scene, movement, features[3]
