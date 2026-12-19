"""Pure rational target grids and streaming nearest-frame selection for video."""

from fractions import Fraction


def temporal_rate(value, *, interval=False):
    """Recover ordinary rational rates lost in float/UI serialization.

    Accept a simpler rational only within 1e-12 relative error. Very small rates
    must not round to zero, and genuinely fractional requests stay fractional.
    """
    rate = _fraction(value, "temporal sampling")
    if rate <= 0:
        raise ValueError("Temporal sampling must be positive")
    if interval:
        rate = 1 / rate
    simple = rate.limit_denominator(1_000_000_000)
    if simple > 0 and abs(simple - rate) <= rate / 10**12:
        rate = simple
    return rate


def temporal_count(duration, rate):
    """Count targets on a half-open segment without float boundary extras."""
    demand = _fraction(duration, "duration") * rate
    return -(-demand.numerator // demand.denominator)


def _fraction(value, name):
    try:
        if isinstance(value, bool):
            raise ValueError
        return Fraction(str(value)) if isinstance(value, float) else Fraction(value)
    except (TypeError, ValueError, ZeroDivisionError, OverflowError) as exc:
        raise ValueError(f"{name} must be a finite number") from exc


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
