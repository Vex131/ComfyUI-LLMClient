# Focused independent correction review

Status: complete. Verdict: **pass**, findings `[]`.

Independent read-only reviewer inspected actual source and tests, comparing
`services/video.py` and `services/video_sampling.py` with the authenticated
archived baseline rather than Git HEAD (the Phase 1 service files are untracked).
HEAD anchor: `cbc4cd1931e0ebfbc83b5c1c01f5e6cae9859848`.

## Inspected

- Actual `_iter_frames` packet collection/frame ownership, pre-roll and
  exclusive-end filtering, empty/multi-frame packets, packet/demux boundaries,
  composed-chunk transitions and no-eligible chunks.
- Nested timing/sampler/consumer lifetimes, early termination, explicit close,
  decoder/encoding/budget failures, cancellation, `_open` interruption cleanup
  and caller-owned source preservation.
- Unique scalar frame identity/plane-byte accounting, shared references,
  discarded decoder frames, unchanged two-frame and 134,217,728-byte limits.
- Deterministic content evidence, refreshed actual-media resource measurements,
  exporter/verifier implementation, screenshot availability and the actual ZIP.
- Phase boundary and archived/current `video_config.py` equality.

## Independent execution

Installed ComfyUI Python environment:

```text
host-python -m unittest tests.test_video_decoder_lifetime tests.test_video_preparation.VideoPreparationTests.test_actual_decoder_chunk_boundary_lifetime -v
```

**8 passed**, zero failures/skips. This exercises the actual decoder, not only
the historical simplified sampler-lifetime regression.

The strict evidence verifier independently passed with **41 evidence files /
212 current source hashes** at the review boundary. The reviewer independently
tested ZIP integrity and confirmed the three required screenshots exist in the
actual generated archive.

## Reused evidence, explicitly distinguished

- Authenticated archived-source failure (three live frames) and current pass
  (two), separate permanent before/after logs.
- Twelve-case archived/current output equivalence and fresh repeated output.
- Six fresh installed-host process resource qualifications, including measured
  five/ten pre-roll frames in trim/composed workloads.
- Aggregate: Python **786 passed / 1 opt-in credential-manager skip /
  0 failures or errors**, frontend **119 passed / 0 failures/skips**;
  source unchanged during checks.
- Root's actual ZIP per-entry evidence/source hash verification. The reviewer
  reused these recorded per-entry hashes rather than independently recomputing
  each one; ZIP integrity and screenshot presence were independently checked.

The reviewer found no blocking or substantive issue and requested only the
already-planned final documentation update, manifest refresh and archive repack.
Adding this report increases the final manifest inventory beyond the reviewed
41-file snapshot; no runtime/test source changed after the passing gate/review.

## Limitations

Immediate weak-reference observations are CPython-qualified. Codec-internal,
conversion and encoding allocations are outside raw candidate accounting;
sampled RSS is not a hard memory cap. No running-server backend reload or live
provider inference was tested or claimed.

```text
<build-review-result>{"status":"pass","findings":[]}</build-review-result>
```
