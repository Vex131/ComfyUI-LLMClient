"""Bounded representative selection from sampled frames, not temporal inference."""
import io
import math


def select_scene_frames(frames, limit, *, threshold=0.35):
    """Prefer sampled visual transitions, then fill temporal coverage gaps.

    A transition is a deterministic coarse RGB histogram change. It is not a
    semantic scene label or an exact shot boundary. Unsampled events can be
    missed; the caller must preserve that coverage limitation.
    """
    if type(limit) is not int or limit < 1 or not 0 < threshold <= 1:
        raise ValueError("invalid representative-frame settings")
    if not isinstance(frames, list) or len(frames) > 4096:
        raise ValueError("sampled-frame analysis limit exceeded")
    from PIL import Image
    records = []
    prior = None
    last_stamp = -1.0
    for timestamp, data in frames:
        if (type(timestamp) not in (int, float) or not math.isfinite(timestamp)
                or timestamp < 0 or timestamp <= last_stamp or not isinstance(data, bytes)):
            raise ValueError("invalid sampled frame")
        with Image.open(io.BytesIO(data)) as image:
            hist = image.convert("RGB").resize((16, 16)).histogram()
        # Quantized channel histograms keep scene comparison bounded and robust
        # to small intensity shifts. Each channel has unit mass.
        signature = tuple(sum(hist[channel * 256 + start:channel * 256 + start + 16]) / 256
                          for channel in range(3) for start in range(0, 256, 16))
        change = sum(abs(a - b) for a, b in zip(signature, prior)) / 6 if prior else 0.0
        records.append((float(timestamp), data, change))
        prior = signature
        last_stamp = timestamp
    if not records:
        return [], {"status": "unavailable", "complete": False, "sampled_transitions": []}
    transitions = [i for i, record in enumerate(records) if record[2] >= threshold]
    selected = {0}
    # Stronger transitions first, then timestamp order for stable tie-breaking.
    for i in sorted(transitions, key=lambda i: (-records[i][2], records[i][0])):
        if len(selected) >= limit:
            break
        selected.add(i)
    while len(selected) < min(limit, len(records)):
        # Cover long static regions without replacing already selected events.
        remaining = set(range(len(records))) - selected
        index = max(remaining, key=lambda i: (
            min(abs(records[i][0] - records[j][0]) for j in selected), -records[i][0]))
        selected.add(index)
    chosen = [(records[i][0], records[i][1]) for i in sorted(selected)]
    return chosen, {
        "status": "sampled_frame_analysis", "complete": False,
        "method": "rgb_histogram_change_v1", "candidate_frames": len(records),
        "selected_frames": len(chosen),
        "sampled_transitions": [records[i][0] for i in transitions],
        "omitted_sampled_transitions": sum(i not in selected for i in transitions),
        "boundary_precision": "sampled_timestamps_not_exact_shot_boundaries",
    }
