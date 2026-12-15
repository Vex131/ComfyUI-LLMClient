# Phase 5 — Final sampled-frame qualification

Initial qualification status: **PARTIAL; not final sampled-frame acceptance.**
Closure status: **PASS — outstanding browser checks and independent review complete.**
Native provider video: **DEFERRED, not implemented**. Audio: outside scope.
Session date: 2026-12-15; observed host UTC clock is 2026-12-14. This discrepancy
is preserved, as in Phase 4.

The original qualification record below is historical. The closure section at the
end records fresh observations without replacing prior successful or failed results.

## Baseline and scope

Starting Git worktree was clean at `b49f2e3`. Exact Phase 4 source/runtime-input
inventory comparison showed no changed/removed existing entries. Production
`nodes/`, `services/`, `core/`, `providers/`, `web/`, `api/` matched. A Git diff
from accepted Phase 3 `0cf4e70` to Phase 4 found no production changes.
No runtime fix, interface change, dependency or service restart was necessary.
Phase 4's investigation status and all historical manifests remain unchanged.

Read the Phase 0 architecture/amendments, Phase 1 preparation/corrections, Phase 2
generation, Phase 3 sessions, Phase 4 investigation and public node/context/status
guides. Current runtime contracts were checked through source anchors, exact
hash equivalence, installed V3 schemas, real local execution and browser actions;
this is not a fresh line-by-line security audit of every module.

## Public contracts

```text
LLM Video Config → video_config → LLM Model Config → model_config → LLM Generate
Load Video / Create Video ───────── native ComfyUI VIDEO ─────────→ LLM Generate
```

Real installed `io` schemas and server `/object_info` preserve:

- Video Config identity/category, exactly eight widgets, one `LLM_VIDEO_CONFIG`
  output `video_config`; defaults auto/uniform/2.0/32/768/0.0/-1.0/true.
- FPS 0.1–30, frames 1–32, transmitted edge 64–4096; strict finite segment
  validation. Model Config optional appended typed input and old five widget
  order/defaults/output unchanged. Defensive configuration copying has no mutable
  shared execution state.
- Generate exactly one optional `VIDEO` plus existing IMAGE, no Video Config
  input or video widgets. Four outputs remain output/reasoning/session/stats,
  all STRING, in that order.

The current complete regression gate tests legacy non-video payload equivalence,
unused native config, shared settings, prepared-media immutability and checkpoint
compatibility. Existing frontend layout/migration/status source is unchanged.

## Practical workflow ledger

| Workflow | Fresh evidence | Result/boundary |
| --- | --- | --- |
| A basic | actual-media; live parent plus hidden-answer historical follow-up | Defaults prepare once; first/last shapes recovered; parent acknowledgment alone is not visual success |
| B custom | workflows segment cases | Uniform/fixed grid, 0.5–2.0s, 64×48, actual 0.5/1/1.5 timestamps, labels ON/OFF |
| C reference | captured requests; live comparison; installed review | Correct reference-first/video-second distinction; live answer overclaims unobserved interval, not accepted as evidence |
| D structured | repair captures; live native JSON; installed schema review | Valid schema, actual timestamps, sampling limitations; strict local enforcement rejects fenced JSON, media preserved through repair |
| E Agent | live two requests; local native/JSON tool/repair/recovery gates | One preparation; harmless inspect_workflow only, assets/web disabled |
| F prompt/review/refine | local A→B→C and installed three-Generate chain | LoadVideo → GetVideoComponents → CreateVideo → B; inherited A session, C Agent refinement; no diffusion |
| G persistence | five-mode local matrix; live source-deleted reopen | Fresh-process production path passes; installed reopen selected wrong cloned owner and remains unqualified |
| H long | 90s semantic clip, 20/90/300s 720p profiles | Full segment sampled, not first-N; actual 90s live samples 0/13/26/39/51/64/77/89s |

Six importable frontend workflows are under `examples/video/`. Chrome's file
chooser imported every actual JSON and verified every link's target/origin slot.
They use placeholders and no persistent identifiers/credentials/private paths.
Custom sampling is intentionally editable rather than a new strategy/node.

## Mixed media and transformations

Fresh local captured requests cover text, image, video, text+video, multiple
images+video, video+documents, all three, historical video+new reference and
historical video+new video. PNG/pixel hashes and ordering are checked, not HTTP
status alone. Document extraction is mocked in the combined matrix; existing
document suites separately test actual extraction.

Accepted file/tensor/composed implementations, VFR/origins, trims/crops/rotation,
per-frame CPU transfers and alpha remain covered. Unsupported HDR, unknown source,
ambiguous duration/PTS and multi-frame decode packets fail closed. No original
audio, native video payload or source handle enters canonical history.

Direct/Agent reuse current media across tool loops, compatibility retries,
structured repair/finalization and overflow. Current-turn content is not removed
to fit. Ordinary text/image representations remain regression-protected.

## Measured preparation and transport

Fresh final profiles use actual owned on-disk encoded files, except the in-memory
tensor row. Requested sampling 2 FPS, default edge 768. Application-retained
decoded file count never exceeded two; tensor source storage is not counted as a
new raw decoded candidate. RSS sampled every 2ms after upstream construction.

| Source | Duration | Selected / scanned | Metadata ms | Prep s | PNG / Base64 B | Max raw B | Additional sampled RSS B |
| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| FFV1 720p short | 20s | 32 / 80 | 7.33 | 0.840 | 58,598 / 78,152 | 7,372,800 | 12,423,168 |
| FFV1 720p longer | 90s | 32 / 90 | 7.74 | 0.910 | 58,598 / 78,152 | 7,372,800 | 12,410,880 |
| FFV1 720p long | 300s | 32 / 150 | 10.86 | 1.309 | 58,598 / 78,152 | 7,372,800 | 12,435,456 |
| FFV1 4K → 768×432 | 2s | 3 / 4 | 8.52 | 0.359 | 4,999 / 6,668 | 66,355,200 | 74,481,664 |
| High-detail tensor 720p | 4s | 7 / 8 | 0.08 | 0.498 | 6,745,760 / 8,994,356 | 0 | 18,116,608 |
| Two trimmed MPEG-4 720p chunks | 4s | 8 / 28 | 15.45 | 0.120 | 17,258 / 23,032 | 2,764,800 | 10,289,152 |

Low-detail long files run at 4/1/0.5 source FPS respectively; these are not
high-FPS movie throughput measurements. Effective selected densities are
1.6/0.356/0.107 FPS for the 20/90/300s rows. Composed case has ten actual pre-roll
frames. Native decoder buffers/reformat/encoding copies remain outside the raw
candidate ceiling. Sampled RSS is not a certified memory bound.

Real Generate/local HTTP mixed workload: two references plus seven 720p noisy
tensor samples, prep 0.514s, 8,999,203 request bytes, 9,000,339 signed-session
bytes, 6,400 advisory visual tokens, additional sampled RSS 246,149,120 bytes.
Inherited follow-up: zero preparation/encoding, 8,999,293 request bytes,
9,000,587 session bytes, 54,091,776 additional sampled RSS. Serialization and
transport copying can dominate preparation retention. No provider usage is
invented for synthetic responders. GPU preparation allocation was not measured;
these CPU-source cases do not certify every GPU/source type.

Complete request/session sizes for other real media cases are in actual-media,
workflows and baseline observations, separate from preparation-only measurements.
Per-request inclusive live usage is in live-results; encoded bytes are not visual
token cost.

## Limits and long-video qualification

Actual constants preserve: 32 selected/current combined attachments; 4096
transmitted edge; 8192 source edge; 16,777,216 pixels/frame; two raw candidates;
128MiB raw bytes; 32,768 scanned/decoded frames; 64 billion cumulative pixels;
131,072 packets/file pass; 2GiB reads/open; 1024 chunks; 128MiB complete request
and session each. Input operations check interruption; no unbounded duration
fallback is introduced.

New expanded-tensor tests use actual constants: 32,768 1×1 scans pass, 32,769
reject; 7,716 3840×2160 scans pass, 7,717 reject despite 64×36 transmission.
They allocate one bounded base tensor, not a giant film. These are source-scan
boundary tests, not codec/native-decoder allocation certification.

At 2 requested FPS, 5/10/30/90/300s desire 10/20/60/180/600 targets. Uniform caps
at 32 across the segment; fixed-FPS rejects insufficient allowance. Source PTS
selection may deduplicate targets; no artificial frames/interpolation.
Two-hour 30-FPS sources exceed frame work before considering cumulative pixels,
packets or input bytes. Lower transmitted resolution cannot remove source decode
work. Remedies: shorter logical segment, uniform, fewer references, lower output
resolution for context/payload, existing authorized context management.
No segmentation, seeking redesign, larger ceilings or adaptive sampling.

## Sessions, capability, cache and stats

Current local tests reuse full accepted memory matrix OFF/OFF, ON/OFF, OFF/ON,
ON/ON, ON/OFF/ON. Temporary-only turns remain in flight but are not retroactively
saved after identity establishment. Exact media/prefix, source-independent
persistence, process-signature restart invalidation, revision/digest conflict,
atomic limits and isolated storage are checked. History is never re-prepared.

Known text-only/vision-disabled outgoing views reject, current incompatible
video rejects before decode, valid image-free checkpoints remain usable. Current
references/video share 32; reliable provider limits count actual complete outgoing
images. Base64 is not text; usage anchors/visual estimates remain conservative.

Focused Direct live parent E=1127, child T=1152, C=1128, N=24. Exact request prefix
matches; zero historical preparation/encoding. Eligible-prefix conservative lower
bound is 1103/1127 = **97.87%**, distinct from 97.92% overall request cache rate.
No required percentage, cache clear or cache-hit retry. Historical 6/24-frame
96.31/98.91% comparisons remain historical sampled-image evidence, not native
video. Agent/multiple-request boundaries remain unverified physically.

Standard stats socket/formatter/accounting are unchanged. Video uses existing
image attachment lines. OFF retains final stats, has [400,-4] hidden widget
geometry, and emits no periodic/intermediate monitoring. Default interval stays
1s; existing Debug Config controls remain regression-tested.

## Failure, installed-host gap and completion boundary

Current automation covers unsupported source/config/native/capability, malformed
media, duration fault injection, HDR, frame/byte allowance, context failure and
recovery, timeouts, interruption/cleanup and session atomicity. Browser native
failure and preparation/request-zero and response/request-one cancellation
produced no outputs. No partial turn or detached decoder service was introduced.
See failure ledger and full logs for actual checks and fault-injection boundaries.

Installed multi-node execution passed, but a cloned/reloaded persistent reopen
changed the selected owner (actual submitted identity hashes differ) and returned
no old visuals. Immediate selector restoration comparison was false after graph
reload. Neither result is hidden or scored as pass. The corrective same-node
check could not proceed: Playwright new-tab calls repeatedly returned
`browserBackend.callTool: Target crashed`, including default context; listing
still showed the user's original tab. No browser/service was killed or restarted.

Therefore final installed reopen/selector verification plus fresh save/reload,
clipboard/duplication/undo/redo, node-library and legacy seed/widget-link browser
checks remain incomplete. Historical accepted artifacts and current automated
regressions are retained, not relabeled as new observations. No runtime defect is
established by the wrong-identity check; a product or compatibility correction
would require reproduction, regression, independent review and explicit restart
confirmation before installed qualification.

The consolidated report records final regression, independent review and verified
partial archive status. **Do not promote this report to PASS until the remaining
installed-host observations and independent feature acceptance are complete.**

Final unchanged-source suites: Python **862 total / 861 passed / 1 opt-in
Credential Manager skip / 0 failed / 0 errors**; frontend **122 passed /
0 failed / 0 errors / 0 skipped**. Failure-focused suite also passed; detailed
command/log is in `failures.json` and `failure-regressions.txt`.

Independent partial-package review passed after resolving tooling R-001:
qualification-only session cleanup used assertions for ownership checks.
Unconditional graph/prompt/exact audited identity validation now runs before any
deletion, including optimized Python. Two focused tests passed and independent
recheck accepted the correction. Production runtime was unaffected; final feature
acceptance remains partial. The final aggregate above follows this correction.

## Browser closure — 2026-12-15

Final sampled-frame qualification is **PASS**. The outstanding installed-browser
checks and focused independent closure review passed; the actual final root
archive is verified against its detached receipt. The original **PARTIAL** outcome
above is preserved.

### Recovery and scope

New isolated `about:blank` tabs still returned `Target crashed`, even after user
reconnection. Existing-tab listing/evaluation worked. About 18GiB physical RAM was
free at sampling. Correcting the host to `http://100.84.76.75:8189/` did not by itself
fix tab creation. Configuration showed MCP uses isolated Chrome, not an arbitrary
Guest window. After explicit question-tool authorization, only the disposable MCP
browser was closed; fresh navigation recovered. No normal Chrome window,
persistent Chrome configuration, ComfyUI or inference service was changed.

This isolates the blocker to failed browser/MCP target state, not a demonstrated
LLMClient defect. The underlying renderer crash cause remains unproven; no claim
of memory exhaustion or frontend root cause is made.

### Previously outstanding checks

`evidence/phase-05/closure.json` is the complete C-01–C-10 evidence inventory.
All checks below passed on the installed host, not a mocked frontend:

- Persistent VIDEO creation and inherited video follow-up. The parent answered
  only `ACK`; downstream recovered first/last shapes without a new VIDEO.
- Same original node and submitted identity reopened after hash-checked source
  deletion, with no LoadVideo/VIDEO in the actual API graph. It recovered the
  previously undisclosed middle shape, `Blue square`.
- Inherited selector rejected pointer/menu changes and preserved the local
  identity. After disconnect and two animation frames, its original editable
  local `New Session` selection returned; reconnect restored inherited display.
- OFF/ON/OFF temporary-to-persistent promotion preserved the promoting node's
  identity and video-containing in-flight history. The memory-OFF child inherited
  the persistent identity and answered correctly without new VIDEO. An initial
  pre-settlement graph capture left a pending UI label; a timing-stable capture
  of the unchanged graph resolved it. Both runs are retained, not concealed.
- Actual Save export/dialog, Load file chooser and Ctrl+R; clipboard Ctrl+C/V,
  undo/redo, host clone/add duplication; legacy seed and converted-temperature
  links; actual Node Library search; shared Video Config feeding two Model Configs.

Save/import preserved all eight nodes, saved widget values, existing input
contracts, exact links and outputs. Raw descriptor equality was **false** because
the host regenerates omitted unconnected widget-input descriptors. The explicit
comparison records this normalization, not byte equality. Subsequent page reload
matched the complete projected graph. Compatibility graphs were never queued.

Actual owned prompt IDs, inspected prequeue graphs and runtime results are in
`closure*.json`. Four isolated submissions were made; none contained production
diffusion nodes. Two new screenshots supplement, rather than replace, the prior
twelve. Session audit records eleven inline images under each established owner.

### Integrity, regression and cleanup

Production runtime and runtime inputs are unchanged. Installed custom-node
directory aliases this repository; the served sessions module hash also matches.
After the user reported a server restart, full current source inventory still
matched the refreshed gate; completed observations were not repeated. MCP briefly
disappeared and returned with only `about:blank`; that empty managed browser was
closed. No agent-issued service restart occurred.

Only three qualification files changed: `tests/export_video_review.py`,
`tests/test_video_review_export.py`, `tests/verify_video_final_evidence.py`.
The old root detached receipt was being counted as a new source input. Exact
generated root review receipts are now excluded to prevent self-reference;
nested/runtime JSON remains included. Two new screenshots are mandatory.
The previous unconditional cleanup-helper correction is unchanged.

Because regression-relevant tooling changed, a fresh aggregate was executed:
**863 Python total / 862 passed / 1 opt-in Credential Manager skip / zero
failures/errors; frontend122 passed / zero failures/errors/skips.**
Source inventory was frozen during both suites. The earlier 861-pass aggregate,
logs, integrity and review are preserved under `closure-baseline/`.

Cleanup validates every exact identity against its earlier durable audit before
any deletion. Both owned session JSONs are absent after normal API deletion;
normal tombstones remain. Both owned synthetic videos were hash-checked and
removed; the exported compatibility JSON was archived then removed from downloads.
No user session, workflow, media or provider configuration was deleted.
Exact diagnostic helper/state files remain in approved temporary storage; helper
sources are permanent evidence under `closure-tools/`. No wildcard cleanup.

Focused independent closure review **PASS**, findings `[]`, after correcting
R-002: the save/import narrative said seven nodes but actual records show eight.
The correction was independently rechecked; no runtime/test delta followed.
`closure-independent-review.md` records scope, evidence and finalization boundary.

Delivery is project-root `phase-05-review.zip` plus
`phase-05-review.verification.json`. Actual ZIP bytes, every member and required
manifest entry, both reports, all six examples, permanent Phase0–5 evidence and
all **14** screenshots are verified against the detached receipt. Upload these
exact two files, not the ordinary timestamped repository export.

Native provider video remains
**DEFERRED**; audio is outside scope. All earlier resource, model-semantic,
cache-residency and codec qualification limitations still apply.
