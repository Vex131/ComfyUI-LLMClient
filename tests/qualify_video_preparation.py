"""Run synthetic, isolated process-RSS measurements (no provider inference)."""

import gc
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
from fractions import Fraction
from unittest.mock import patch

sys.path.insert(0, os.environ.get("COMFYUI_ROOT", os.path.expanduser("~/ComfyUI")))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import psutil
import torch
from comfy_api.latest._input_impl.video_types import VideoFromComponents, VideoFromFile, VideoFromList
from comfy_api.latest._util import VideoComponents

from services.video import prepare_video
from services import video as video_service
from services.video_config import VideoSettings
from tests.video_fixtures import video_bytes


CASES = {
    "short": (320, 180, 8, 2),
    "90s": (320, 180, 180, 2),
    "long-720p": (1280, 720, 600, 2),
    "1080p": (1920, 1080, 8, 2),
    "4k": (3840, 2160, 4, 2),
    "high-detail": (1280, 720, 8, 2),
    "file-720p": (1280, 720, 4, 2),
    "file-short-720p": (1280, 720, 80, 4),
    "file-1080p": (1920, 1080, 4, 2),
    "file-4k": (3840, 2160, 4, 2),
    "file-90s-720p": (1280, 720, 90, 1),
    "file-300s-720p": (1280, 720, 150, Fraction(1, 2)),
    "high-detail-byte-failure": (1280, 720, 8, 2),
    "trim-crop": None,
    "composed": None,
    "file-preroll-720p": None,
    "file-composed-preroll-720p": None,
}


def child(case):
    if case in ("file-preroll-720p", "file-composed-preroll-720p"):
        raw = video_bytes(pts=tuple(range(40)), width=1280, height=720,
                          rate=Fraction(4), codec="mpeg4", pattern=True, static=True)
        source = VideoFromFile(io.BytesIO(raw), start_time=1.25, duration=2.)
        if case == "file-composed-preroll-720p":
            source = VideoFromList([source, VideoFromFile(io.BytesIO(raw),
                                                        start_time=1.25, duration=2.)])
    elif case in ("trim-crop", "composed"):
        raw = video_bytes()
        source = VideoFromFile(io.BytesIO(raw), start_time=.5, duration=1, crop=(2, 2, 16, 12))
        if case == "composed":
            source = VideoFromList([source, VideoFromFile(io.BytesIO(raw))])
    elif case.startswith("file-"):
        width, height, count, rate = CASES[case]
        source = VideoFromFile(io.BytesIO(video_bytes(pts=tuple(range(count)),
                                                      width=width, height=height, rate=Fraction(rate))))
    else:
        width, height, count, rate = CASES[case]
        generator = torch.Generator().manual_seed(17)
        frame = (torch.rand((height, width, 3), generator=generator) if case.startswith("high-detail")
                 else torch.full((height, width, 3), .5))
        # Expanded sources represent a pre-existing input without allocating a
        # duration-proportional tensor; preparation must not copy the batch.
        source = VideoFromComponents(VideoComponents(
            images=frame.unsqueeze(0).expand(count, -1, -1, -1),
            frame_rate=Fraction(rate)))
    failure = None
    result = None
    discarded = {"preroll": 0, "exclusive_end": 0}
    original_open = video_service._open

    class PacketObserver:
        def __init__(self, packet):
            self.packet = packet

        def decode(self):
            decoded = self.packet.decode()
            for frame in decoded:
                timestamp = Fraction(frame.pts) * frame.time_base
                discarded["preroll"] += timestamp < Fraction(5, 4)
                discarded["exclusive_end"] += timestamp >= Fraction(13, 4)
            # Do not carry a frame reference back into the decoder.
            return decoded

    class ContainerObserver:
        def __init__(self, container):
            self.container = container

        def __getattr__(self, name):
            return getattr(self.container, name)

        def demux(self, stream):
            for packet in self.container.demux(stream):
                yield PacketObserver(packet)

    def observed_open(*args):
        container, handle = original_open(*args)
        return ContainerObserver(container), handle

    observes_discarded = case in ("file-preroll-720p", "file-composed-preroll-720p")
    gc.collect()
    process = psutil.Process()
    baseline = process.memory_info().rss
    peak = [baseline]
    done = threading.Event()
    def sample():
        while not done.wait(.002):
            peak[0] = max(peak[0], process.memory_info().rss)
    thread = threading.Thread(target=sample)
    thread.start()
    started = time.perf_counter()
    try:
        try:
            with patch.object(video_service, "_open", observed_open if observes_discarded else original_open):
                result = prepare_video(source, VideoSettings(),
                                       available_bytes=100 if case == "high-detail-byte-failure" else None)
        except ValueError as error:
            if case != "high-detail-byte-failure" or "wire-byte" not in str(error):
                raise
            failure = str(error)
    finally:
        done.set()
        thread.join()
    peak[0] = max(peak[0], process.memory_info().rss)
    if failure:
        return dict(case=case, baseline_rss=baseline, observed_peak_rss=peak[0],
                    peak_additional_rss=peak[0] - baseline, seconds=time.perf_counter() - started,
                    expected_failure=failure, available_bytes=100)
    if observes_discarded:
        assert discarded["preroll"] == (10 if case == "file-composed-preroll-720p" else 5), discarded
        assert result.max_retained_raw_frames <= 2
    return dict(case=case, baseline_rss=baseline, observed_peak_rss=peak[0],
                peak_additional_rss=peak[0] - baseline,
                 duration_seconds=result.source_duration, seconds=result.preparation_seconds,
                 source_kind=result.source_kind,
                 dimensions=result.source_dimensions, requested_fps=result.requested_fps,
                 transmitted_dimensions=sorted({frame.transmitted_dimensions for frame in result.frames}),
                requested_target_count=result.requested_target_count, frame_allowance=result.frame_allowance,
                timestamp_range=[result.frames[0].timestamp, result.frames[-1].timestamp],
                metadata_seconds=result.metadata_seconds, probe_seconds=result.probe_seconds,
                probe_frames=result.probe_frames, decode_seconds=result.decode_seconds,
                resize_encode_seconds=result.resize_encode_seconds,
                max_retained_raw_frames=result.max_retained_raw_frames,
                max_retained_raw_bytes=result.max_retained_raw_bytes,
                 decoded_frames=result.decoded_frames, decoded_pixels=result.decoded_pixels,
                 discarded_frames=sum(discarded.values()) if observes_discarded else None,
                 preroll_frames=discarded["preroll"] if observes_discarded else None,
                 exclusive_end_frames=discarded["exclusive_end"] if observes_discarded else None,
                 discarded_frame_count_note="Scalar packet observer for trimmed correction workloads; no frame references retained.",
                selected_frames=result.frame_count, png_bytes=result.encoded_bytes,
                base64_bytes=result.base64_bytes, wire_bytes=result.wire_bytes)


def main():
    if len(sys.argv) == 3 and sys.argv[1] == "--child":
        print(json.dumps(child(sys.argv[2])))
        return
    results = []
    for case in CASES:
        completed = subprocess.run([sys.executable, __file__, "--child", case],
                                   check=True, capture_output=True, text=True)
        results.append(json.loads(completed.stdout))
    evidence = {
        "method": "isolated process, psutil RSS sampled every 2ms during prepare_video",
        "limitations": "Synthetic expanded tensor inputs; FFV1 90s/300s files are low-FPS and low-detail; trim/crop and composed files are tiny. Sampled RSS can miss brief peaks. Source ceiling and retained candidate cap do not bound codec-internal native buffers. No provider inference.",
        "python": sys.version,
        "results": results,
    }
    destination = Path("docs/development/video-support/evidence/phase-01/video-rss-synthetic.json")
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf-8")
    print(destination)


if __name__ == "__main__":
    main()
