"""Pure rational target grids and streaming nearest-frame selection for video."""

from fractions import Fraction


def _fraction(value, name):
    try:
        if isinstance(value, bool):
            raise ValueError
        return Fraction(str(value)) if isinstance(value, float) else Fraction(value)
    except (TypeError, ValueError, ZeroDivisionError, OverflowError) as exc:
        raise ValueError(f"{name} must be a finite number") from exc


def target_grid(start, end, fps, sampling, allowance):
    """Return exact logical targets; the end target is exclusive for eligibility.

    Uniform uses both segment endpoints when possible, but the final endpoint
    is a target only: a source frame at the exclusive end is never eligible.
    """
    start, end, fps = (_fraction(start, "start"), _fraction(end, "end"),
                       _fraction(fps, "fps"))
    if start < 0 or end <= start or fps <= 0:
        raise ValueError("Video segment and frame rate must be positive and ordered")
    if isinstance(allowance, bool) or not isinstance(allowance, int) or allowance < 1:
        raise ValueError("No video frame allowance remains")
    demand = (end - start) * fps
    desired = -(-demand.numerator // demand.denominator)
    if sampling == "fixed_fps":
        if desired > allowance:
            raise ValueError(
                f"Fixed-FPS segment requires {desired} frames at {float(fps):g} FPS "
                f"over {float(end - start):g} seconds; allowance is {allowance}. "
                "Shorten the segment, lower FPS, or increase the allowance."
            )
        return tuple(start + Fraction(i, 1) / fps for i in range(desired))
    if sampling != "uniform":
        raise ValueError("Unknown video sampling mode")
    count = min(desired, allowance)
    if count == 1:
        return ((start + end) / 2,)
    return tuple(start + (end - start) * i / (count - 1) for i in range(count))


def select_nearest(frames, targets, start, end, interrupt=None, retained=None):
    iterator = iter(frames)
    try:
        yield from _select_nearest(iterator, targets, start, end, interrupt, retained)
    finally:
        close = getattr(iterator, "close", None)
        if close is not None:
            close()


def _select_nearest(frames, targets, start, end, interrupt=None, retained=None):
    """Yield (target_index, target, timestamp, identity, frame), retaining two candidates.

    Input entries are (timestamp, identity, frame) in strictly increasing PTS
    order. Out-of-segment pre/post-roll participates in PTS validation only.
    Repeated selection of an existing frame is emitted only at its first target.
    """
    start, end = _fraction(start, "start"), _fraction(end, "end")
    targets = tuple(_fraction(t, "target") for t in targets)
    if end <= start or any(t < start or t > end for t in targets):
        raise ValueError("Targets must lie within the ordered segment")
    if any(a > b for a, b in zip(targets, targets[1:])):
        raise ValueError("Targets must be chronological")
    previous_pts = None
    before = None
    last_identity = object()
    target_index = 0
    frame = current = selected = None
    try:
        for pts, identity, frame in frames:
            if interrupt:
                interrupt()
            if pts is None:
                raise ValueError("Video frame has no presentation timestamp; re-encode the source")
            pts = _fraction(pts, "presentation timestamp")
            if previous_pts is not None and pts <= previous_pts:
                raise ValueError("Video presentation timestamps are not strictly increasing; re-encode the source")
            previous_pts = pts
            if pts < start:
                frame = None
                continue
            if pts >= end:
                frame = None
                break
            current = (pts, identity, frame)
            if retained:
                retained(before[2] if before else None, current[2])
            while target_index < len(targets) and targets[target_index] <= pts:
                target = targets[target_index]
                selected = current
                if before is not None and target - before[0] <= pts - target:
                    selected = before
                if selected[1] != last_identity:
                    yield (target_index, target, *selected)
                    last_identity = selected[1]
                # Do not pin an older selection as candidates advance.
                del selected
                target_index += 1
            before = current
            if retained:
                retained(before[2], None)
            del current, frame
            if target_index == len(targets):
                break
        while target_index < len(targets) and before is not None:
            if before[1] != last_identity:
                yield (target_index, targets[target_index], *before)
                last_identity = before[1]
            target_index += 1
    finally:
        before = current = selected = frame = None
