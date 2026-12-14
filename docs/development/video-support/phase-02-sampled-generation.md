# Phase 2 — Sampled-frame generation integration

Status: **Phase 2 qualified**. Automated integration qualification, independent
review, user-confirmed restart, installed-host/browser acceptance and focused
live-provider understanding passed. Final export is validated by the detached
`phase-02-review.verification.json` receipt, not a self-referential archive claim.

Phase 1 and its decoder corrections are the accepted baseline. Historical
evidence and its three PNG screenshots are preserved. No Phase 3/4 work or
native video/audio transport is authorized.

## Public and execution contracts

Generate appends one optional native `io.Video.Input("video")` after every
existing input, with an appended optional execute argument. Existing positional
arguments and `output`, `reasoning`, `session`, `stats` STRING outputs remain
unchanged. Video Config stays nested under Model Config; no Generate video
widgets or configuration socket are added.

Both execution paths use shared generation preparation. Preparation is
execution-local and runs once for a connected video. Canonical text/image parts,
not source objects, are reused for counting, inference, compatibility retries,
Agent iterations, repairs, finalization and context recovery.

Configuration resolution uses `resolve_video_config(model_config.get("video_config"))`.
Automatic and explicit sampled modes use existing vision policy; explicit
native mode fails. Unused configuration must not alter text/image generation.
Preparation settings remain excluded from structural continuation signatures
and provider sampling parameters.

## Budget-resolution order

1. Reject explicit unqualified native mode and disallowed image capability
   before source inspection/decoding.
2. Encode current reference images once using the existing image policy.
   Determine their actual count and Base64/serialized contributions.
3. Resolve the compatible outgoing checkpoint/history representation. Count
   its actual image parts, including pinned media; do not count history already
   legitimately replaced by an established checkpoint.
4. Resolve video allowance as the minimum of configured **video** max_frames,
   `32 - current_references`, any configured mixed-turn image-count allowance
   minus references, and a reliable provider complete-request limit minus
   projected history images and current references. Configured video max_frames
   is not itself a combined reference+frame limit. The 32 ceiling is not a new
   total-history limit on image-only sessions.
5. Serialize known request contributions without new video: prompt, instructions,
   encoded references, projected history, document/workflow context, tool and
   structured-output schemas and JSON escaping/overhead. Reserve additional
   metadata/transformation headroom; pass only remaining wire-equivalent bytes.
6. Pass effective frame/byte allowances into the bounded service before
   selection. Uniform redistributes reduced targets over the full segment;
   fixed-FPS rejects an oversized grid. Never drop prepared frames afterward.
7. Preserve final complete-request byte/image validation for actual count and
   inference payloads, including compatibility retries and later transformations.
   The service's per-frame overhead is an allowance, not final measurement.

## Evidence and acceptance ledger

| Gate | Status |
| --- | --- |
| Source contract / Phase 1 handover audit | Complete |
| Frontend socket restoration / video label / OFF preservation | 70 focused frontend tests passed |
| Python integration and regression coverage | Implemented; focused owner checks passed |
| Actual host VIDEO implementations through Generate / local HTTP | 20 cases plus two inherited-continuation checks passed |
| Complete Python and frontend aggregate | Python 810 passed / 1 opt-in skip; frontend 122 passed; source unchanged |
| Independent source review | Pass after exporter R-001 fix; 24 focused integration/export tests and 70 frontend correction tests passed |
| Required question-tool restart confirmation | User selected “Restarted — continue verification” |
| Restarted host and Chrome workflow acceptance | Passed; including corrected legacy converted-widget indices and links |
| Focused live Strata visual-understanding matrix | Six cases passed; semantic observations below |
| Final manifests and actual narrow-export ZIP verification | Integrity manifest plus detached export receipt; commands below |

Permanent evidence belongs in `evidence/phase-02/`. Reusable runners:
`tests/qualify_video_generation.py`,
`tests/qualify_video_generation_regressions.py`,
`tests/verify_video_generation_evidence.py`,
`tests/export_video_review.py`.

The local HTTP qualification proves actual media transport and session
preservation, not semantic understanding. Live results must be separately
recorded without credentials or raw Base64. The exporter rejects missing
browser screenshots and verifies the actual archive hashes; historical Phase 1
runtime hashes are not falsely asserted to match changed Phase 2 sources.

## Implementation and changed files

- Public/backend: `nodes/generate.py`, `nodes/config.py`, `nodes/video_config.py`;
  `core/generation/{preparation,direct,agent}.py`;
  `services/{video_config,video_content}.py`; `providers/capabilities.py`.
- Frontend: `web/modules/{generate-layout,execution-status}.mjs`.
- Regression coverage: `tests/test_video_generation.py`,
  `tests/test_video_review_export.py`, `tests/test_{timeouts,video_config}.py`,
  `tests/test_{generate,execution_status}_ui.cjs`.
- Reusable qualification: `tests/qualify_video_generation.py`,
  `tests/qualify_video_generation_regressions.py`,
  `tests/video_generation_fixtures.py`,
  `tests/verify_video_generation_evidence.py`, `tests/export_video_review.py`.
- Documentation: node/image/testing references, `docs/video-support.md`, this
  report and permanent Phase 2 evidence.

The decoder, sampler, resource ceilings, session whitelist, memory identity,
promotion/revision policies, context-compaction policy and standard stats
formatter are unchanged. No dependency, persistent media cache or embedding
cache is introduced. No Git staging, commit or push is authorized.

## Shared preparation, canonical representation and reuse

`preparation.prepare()` validates connected-video configuration/capability,
encodes reference images through the existing `user_content()` path and
constructs execution-local history/workflow state. Direct and Agent callers
assemble their known document/schema/tool/request contributions, then call the
shared `preparation.attach_video()` boundary exactly once. This deferral permits
pre-decode budgeting without duplicating decoding in either executor.

`video_content.prepare()` calls the unchanged bounded `prepare_video()` service
once and immediately converts its immutable PNG frames to canonical content.
The prepared PNG object is not retained by the production execution after
conversion. The resulting parts preserve the original prompt, a reference-image
heading, existing reference order/labels, concise sampled-segment metadata, and
chronological frame images. Timestamp-enabled labels use actual logical
timestamps with deterministic round-trip precision (`.17g`), not raw PTS.
Timestamp-disabled content omits labels, not internal preparation timestamps.
The summary states that these are selected frames, not continuous observation,
and reports requested/effective density and frame-budget reduction.

Frames are PNG data URLs using existing `image_url` parts. No provider-native
video fields, encoded video as text, audio, source paths, temporary identifiers,
wall-clock timestamps or preparation durations enter canonical messages.

## Direct, Agent and context integration

Direct retains existing reasoning, native/local JSON, schema validation,
documents and custom instructions. Agent retains native/JSON tool protocols,
registration/permissions, policy markers, workflow/document context and
structured final-output handling. Canonical current-turn media is reused through
compatibility retries, tool iterations, structured repairs, finalization and
overflow recovery. Compaction may summarize authorized older turns; it must not
remove selected current-turn frames.

Every image part—including references, sampled frames and transmitted historical
media—uses the existing dimension-aware visual estimator. Base64 is not ordinary
text-token content; sampling/timestamp text is counted normally. Estimates remain
advisory and compatible provider usage/counts remain authoritative. No native-video
token formula, output-reservation change or automatic frame reduction is added.

Both original and adapter-transformed count bodies already have complete size
gates; inference and compatibility retries retain their complete request gates.
The new provider image-limit accessor reuses existing advertised metadata
selection instead of inventing native-video capability discovery.

## Basic sessions, stats, monitoring and cancellation

Canonical session packing retains exact submitted image payloads, ordering and
text under the existing HMAC-signed envelope and 128 MiB limit. Downstream
text-only and new-video continuations reuse inherited media without decoding or
encoding it again. Basic persistent round trips and oversized-session atomic
rejection are covered. These are basic integration checks, **not** the full
Phase 3 persistent-memory, identity-combination or measured KV-cache matrix.

Sampled frames populate existing image metadata: original displayed dimensions,
transmitted dimensions and `encoded_bytes = Base64 bytes`. Raw PNG and
wire-equivalent bytes are separate evidence metrics. No video-specific standard
stats lines, formatting changes or output sockets are added.

The existing execution reporter gains only the `video` display label,
“Preparing video”. Live stats OFF remains entirely hidden, and its one-second
default/configurable interval and Debug Config/privacy contracts are unchanged.
Preparation remains synchronous on the owning execution path, using the host
interrupt callback. No detached worker, unmanaged thread or global serialization
is added; Phase 1 cleanup/resource ownership applies on cancellation.

## Automated and actual-media qualification

Authoritative aggregate commands:

```text
host-python -m unittest discover -s tests -t . -v
node --test --test-reporter=tap <all tests/test_*.cjs files>
```

**Python: 811 total, 810 passed, 1 skipped, 0 failures/errors.**
The skip is the explicitly opt-in Windows Credential Manager smoke test.
**Frontend: 122 passed, 0 failures/skips.** Runtime/test source hashes were
unchanged throughout this aggregate. An earlier all-green run overlapped final
test edits and failed the source-integrity condition; it is not the acceptance
gate. The final logs/manifests replace that provisional evidence.

New integration tests decode actual submitted PNGs and inspect fixture pixels.
They cover Direct, native/JSON Agent tool loops, repair/finalization/overflow,
compatibility retry, multiple labels, documents/system instructions, count-body
gates, capability/byte/frame rejection, checkpoint history, timestamp policy,
preparation/encoding call counts, inherited/persistent sessions and cancellation.
Existing text/image payload equality with unused native Video Config is retained.

Actual-media qualification uses installed `VideoFromFile`,
`VideoFromComponents`, `VideoFromList` and the unchanged Phase 1 service.
Twenty cases span both executors: file, tensor, trim, crop, composed, VFR,
reference+video, bounded 90-second uniform clips and controlled shape changes.
All compare submitted PNG hashes against prepared PNGs and exact session media.
Shape fixtures additionally verify decoded scene colors against the separate
fixture answer key. Two downstream inheritance checks preserve exact images
with zero old-video preparation calls and one call for the new video.

### Representative measured qualification table

All rows below use a **local synthetic HTTP responder**, not a real model.
Dimensions, durations, byte sizes and preparation times are measured; visual
tokens are advisory estimates. “Usage” is unavailable as live provider evidence.
Encoded size means video-frame Base64 bytes; request size includes all content.

| Workflow / source | Duration s | Requested FPS | Refs / history | Video allowance / selected | Frame dimensions | Prep calls / measured s | Encoded bytes | Complete request bytes | Estimated visual tokens | Provider usage | Result |
| --- | ---: | ---: | --- | --- | --- | --- | ---: | ---: | ---: | --- | --- |
| Direct / file | 2 | 2 | 0 / 0 | 32 / 3 | 32×24 | 1 / 0.0446 | 504 | 1,312 | 1,536 | Synthetic only | Pass |
| Direct / tensor | 2 | 2 | 0 / 0 | 32 / 4 | 12×8 | 1 / 0.00136 | 408 | 1,346 | 2,048 | Synthetic only | Pass |
| Direct / file + reference | 2 | 2 | 1 / 0 | 31 / 3 | 32×24 | 1 / 0.0313 | 504 | 1,542 | 2,048 | Synthetic only | Pass |
| Direct / longer shapes | 90 | 2 | 0 / 0 | 8 / 8 | 320×240 | 1 / 0.1743 | 12,776 | 14,214 | 4,096 | Synthetic only | Pass |
| Agent / file | 2 | 2 | 0 / 0 | 32 / 3 | 32×24 | 1 / 0.0332 | 504 | 1,347 | 1,536 | Synthetic only | Pass |
| Agent / file + reference | 2 | 2 | 1 / 0 | 31 / 3 | 32×24 | 1 / 0.0303 | 504 | 1,577 | 2,048 | Synthetic only | Pass |
| Agent / longer shapes | 90 | 2 | 0 / 0 | 8 / 8 | 320×240 | 1 / 0.1900 | 12,776 | 14,249 | 4,096 | Synthetic only | Pass |

For both longer-shape rows actual logical timestamps are
`0, 13, 26, 39, 51, 64, 77, 89` seconds. Uniform covers all three visual thirds,
with truthful reduced-density metadata. Raw PNG total is 9,569 bytes and the
preparation wire-equivalent allowance total is 14,824 bytes, not the measured
complete request size. Full per-frame identities/hashes and all cases are in
`evidence/phase-02/actual-media.json`. These observations are not resource maxima;
accepted Phase 1 decoder/resource ceilings remain unchanged.

## Independent review, installed host and live provider

Independent source review passed after correcting its exporter privacy finding
(R-001). The reviewer independently passed 24 focused integration/export tests;
details and limitations are in `evidence/phase-02/independent-review.md`.
The actual question tool obtained “Restarted — continue verification” before
installed-host inference. Chrome verified the running native VIDEO schema,
LoadVideo/CreateVideo connections, simultaneous IMAGE+VIDEO, shared Model Config,
serialization/reload, duplication, native copy/paste and undo/redo. A legacy
workflow with connected STRING and converted INT sockets exposed native
configuration mutating the saved input order before `onConfigure`. The correction
captures and seeds fresh saved-order slots before native validation. Installed
Chrome now preserves the entire saved prefix, seed slot/link target 13, and
appends VIDEO at 22. The independent reviewer accepted this bounded correction
and independently passed 70 frontend tests. See `browser-legacy-workflow.json`,
`browser-corrected-roundtrip.json` and `browser-corrected-copy-undo.json`.

Live provider: Strata, existing model `qwen4-35b-a3b-ud-q6_k_xl`; no inference
configuration was changed. Fixtures are synthetic 320×240 scenes, with an
independent answer key not disclosed in prompts. Short source: 6 seconds, 2 FPS;
longer source: 90 seconds, 1 FPS; requested sampling: 2 FPS, bounded uniform.

| Case | Frames / references | Base64 bytes | Provider input / output / reasoning | Observed result |
| --- | --- | ---: | --- | --- |
| A Direct changes | 6 / 0 | 9,240 | 631 / 122 / 93 | Correct red circle → blue square → green triangle |
| B CreateVideo + reference | 6 / 1 | 10,324 combined | 722 / 63 / 286 | Blue-square reference matched middle scene |
| C Agent + inspect_workflow | 6 / 0 | 9,240 | 1,857 / 437 / 195 | Two requests, authorized tool, correct visual order retained |
| D structured analysis, Live stats OFF | 6 / 0 | 9,240 | 715 / 107 / 138 | Valid structured states at 0, 2.5, 5 seconds |
| E longer bounded uniform | 8 / 0 | 12,776 | 811 / 182 / 179 | All three scenes, explicit non-continuous sampling limitation |
| F inherited text-only continuation | 6 historical / 0 new | 9,240 inherited | 33 new / 11 / 64 | Parent only said “ready”; child recovered first/last shapes without VIDEO |

Agent workflow inspection returned an unresolved workflow summary, not an
identified video producer; this is not counted as successful producer recognition.
Its subsequent visual sequence and two-request execution are the accepted
observations. Model descriptions of unobserved transitions are not ground truth.
Provider usage and cache fields are reported observations, not Phase 3 cache
qualification. Live request byte totals and preparation-only timing were not
instrumented; the separate local-HTTP table supplies measured transport evidence.
Per-case sanitized results and PNG hashes are in `live-*.json`.

Targeted cancellation during `video` produced `cancelled` at 21 ms with request
index 0 and no session output. Explicit native mode failed before a session was
produced. Live stats OFF footer size stayed `[400, -4]` before/during/after.
Screenshots show the final corrected layout; live execution observations are in
JSON rather than implied by static screenshots. Owned browser tab was closed;
all six exact synthetic input copies were removed only after matching hashes.

## Permanent evidence, archive and limitations

Automated logs, source hashes, real-host schema and sanitized actual-media
records, browser screenshots, focused live results and review findings/resolutions
are permanent and Git-trackable. Required final screenshots are explicitly named; the exporter
does not admit arbitrary media from the evidence directory.

Native video/audio, continuous observation, full persistent-video-memory and
measured KV-cache continuity remain unqualified. Supported source/codec and
native interruption boundaries retain Phase 1 limitations. Provider metadata may
be unknown; sampled input follows existing vision policy, not invented native
support. One opt-in Credential Manager test remains intentionally skipped.

## Phase 3 handover (not started)

Phase 3 must separately qualify persistent-video memory, identity combinations
and measured KV-cache behavior. Basic inherited media here is not that matrix.
Do not infer native video/audio support, continuous observation or codec support
beyond Phase 1. No production workflow was queued, core modified, service
automatically restarted, dependency added, or Git staging/commit/push performed.
