# Phase 3 — Sampled-video sessions, memory and continuity

Status: **Phase 3 qualified within the explicit evidence boundaries below**.
Backend corrections, full automated
aggregate, focused independent review, user-confirmed ComfyUI restart and
affected installed-host acceptance passed. Phase 4 is not authorized.

## Architecture assessment and runtime correction

Sampled video already uses the correct session architecture: ordinary canonical
text and inline PNG `image_url` parts. Source VIDEO objects, paths, tensors,
decoders and provider KV handles do not enter persistent history. The public
session envelope remains version 1 with process-local HMAC authentication.
Memory identity, turn provenance, revision/digest checks, promotion and atomic
replacement remain unchanged.

The targeted correction applies the **existing image policy to actual outgoing
projections**, not to the complete canonical transcript. Previously, a known
text-only receiving model or disabled vision could still receive inherited
images when no new media was connected. Preflight counting also used full
historical images instead of the compatible checkpoint projection when there
was no new video.

- `core/generation/preparation.py`: shared projected-image policy validation.
- `core/generation/direct.py`: checkpoint-aware discovery/counting and actual
  inference/summary/recovery policy gates.
- `core/generation/agent.py`: equivalent projected-view gates across Agent
  preparation, summaries and recovery.

Unknown capability and explicit image enable retain their established policy.
Compacted-away media does not itself make a text-only request incompatible.
Current images remain protected; no image is silently removed to pass validation.
No provider API, session format, storage subsystem, decoder limit or public
socket change was necessary.

The initial seven local session tests ran before runtime edits. Expanded
`baseline.json` is a **current-source requalification**, not a claim that its
later source hashes describe the historical Phase 2 implementation. Historical
Phase 1/2 manifests remain intact.

## Temporary sessions and exact media preservation

`tests/video_session_helpers.py` preserves canonical text/part order in sanitized
observations, replacing media with PNG SHA-256 and byte counts. Comparisons use
actual canonical parts and ordered PNG bytes, not just frame counts. Timestamp
labels and sampling metadata remain canonical text. Timestamp-disabled
representations retain chronological image order.

The real Generate/local-HTTP tests use actual bounded preparation with synthetic
VIDEO objects. They cover temporary chains, branches, reference images and new
videos. Source-file independence is exercised by deleting only an owned
synthetic fixture and reopening stored history. A separate process reads the
persisted frame hashes and creates/authenticates a new envelope; old
process-signed envelopes are rejected.

Function spies establish one preparation for a connected source, zero for
inherited text-only follow-ups, and no historical image batch encoding. Live
host observations count `video` stage entries separately: these are corroborating
stage evidence, not a substitute for function-level spies.

## Memory combination matrix

| Chain | In-flight history | Persistent history |
| --- | --- | --- |
| OFF → OFF | Both turns including video | None |
| ON → OFF | Both; inherited persistent identity | First only |
| OFF → ON | Temporary prefix promoted into selected destination | Prefix and enabled turn |
| ON → ON | Both; first persistent identity wins | Both, once |
| ON → OFF → ON | All three, including temporary-only video | First and third only |

`memory-matrix.json`, `baseline.json` and runnable regression assertions contain
actual ordered media identities, not just expected counts.
The controlled mixed live chain has two six-frame
videos in flight; only the memory-enabled video's turn is stored. The final
answer can still distinguish the forward and reversed sequences.

## Identity, promotion, revisions and transport safety

The first enabled node establishes identity. An inherited identity overrides a
downstream local selector without replacing its serialized local choice.
Chrome exercised read-only inherited selection and local restoration on
disconnect. API/headless promotion, empty/nonempty destinations, deduplication
and compatible checkpoint/anchor rules reuse existing session-promotion tests.

Isolated tests exercise revision conflicts, actual saved-content digest
mismatch and independent concurrent sessions. Failed updates preserve disk
bytes; branches are not silently merged.

Process-local signing remains unchanged. Mutation, duplicate JSON keys, invalid
structure/signatures, reduced size limits and previous-process strings reject.
Restart does not destroy persistent canonical history; it invalidates old
session output strings and requires upstream re-execution.

## Instructions, configuration and receiving models

Empty/identical downstream custom instructions inherit without repeated
injection. Explicit and connected replacements take effect, then travel to a
subsequent empty prompt. Operational/schema/tool instructions stay request-local.
Video preparation metadata does not become custom system guidance.

All eight Video Config fields remain excluded from preparation's structural
Model Config signature. Without a new VIDEO, changed settings preserve
historical content and compatible request prefixes. New settings affect only
newly prepared media. Unused native mode does not block inherited sampled images.
Actual model/provider/system/tool/format/lifecycle changes remain significant.

Receiving capability qualification uses local fixtures, not remote provider
switching. Known-false and disabled-vision outgoing image views reject; unknown
capability stays permissive. Authorized checkpoint projections without images
remain usable by a text-only receiving request.

## Context checkpoints, usage anchors and current-turn media

Full canonical stored history and outgoing checkpoint views are distinct.
Compaction may summarize completed older video turns without deleting canonical
media. Pinned media counts against the actual outgoing allowance. The focused
Agent overflow/tool-loop regression keeps every current sampled image through
recovery and subsequent requests.

Compatible measured anchors retain exact image identity. Changed systems,
providers/models, Agent representation and incompatible projections invalidate
appropriate state. Provider usage is authoritative when compatible; generic
visual estimates are advisory, not exact visual consumption. Base64 is never
counted as ordinary text.

## Structural continuity and best-effort provider reuse

`Scope.observe()`, `finish()`, `_digest()` and `_step()` remain unchanged.
Historical image data and timestamp text remain inside keyed request-prefix
digests. Monitoring and unused preparation settings do not alter that prefix.
Structural compatibility is not proof of physical KV residency.

Agent and multiple-request executions retain
`agent_boundary_unverified` / `multiple_request_boundary`; changed tool
representation can instead report a genuine structural invalidation. Neither is
converted into a qualified Direct descriptor. Cache misses do not cause a retry,
cache clearing or generation failure.

## Controlled native baseline and live observations

Runner: `tests/qualify_video_session_live.py`. Actual advertised Strata model:
`qwen4-35b-a3b-ud-q6_k_xl`. Host: ComfyUI 0.45.6 / Python 3.13.7.
No inference configuration, model residency, service or cache was changed.
Prompts omit the fixture answer key. Parent completions acknowledge only
“ready”; follow-ups require historical visual knowledge.

Native requests use the same image-message representation, system instructions,
seed and inference parameters. Distinct equal-length nonces precede reusable
content to avoid accidentally warming the LLMClient prefix. Parent **measured**
input is E; no visual estimator supplies eligible-prefix tokens.

Only consistent measured fields satisfying E > 0, T ≥ E, 0 ≤ C ≤ T and
C + N = T support the conservative bound
`100 * max(0, C - (T - E)) / E`. Overall cache rate is separately `100*C/T`.
The established helper conservatively leaves unqualified structural boundaries
unverified even when cached tokens are observed.

### Initial live continuity table — before backend correction restart

Source: `live-continuity-pre-restart.json`. Prep is the downstream `video`
stage count; exact function counts are local.
All rows preserved historical media and answered correctly. “Compatible” means
the actual Direct boundary matched, not guaranteed cache residency.

| Workflow | Memory | Old / new frames | Prep | Media equal | Structure | E | T | C | N | Overall % | Eligible lower bound % | Native % | Visual |
| --- | --- | ---: | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Direct short | OFF/OFF | 6 / 0 | 0 | Yes | Compatible | 675 | 701 | 676 | 25 | 96.43 | 96.30 | 96.31 | Correct |
| Direct larger | OFF/OFF | 24 / 0 | 0 | Yes | Compatible | 2291 | 2317 | 2292 | 25 | 98.92 | 98.91 | 98.91 | Correct |
| New-video B | OFF/OFF | 6 / 6 | 1 | Yes | Compatible | 674 | 1282 | 675 | 607 | 52.65 | 9.94 | N/A | Acknowledged |
| New-video C | OFF/OFF/OFF | 12 / 0 | 0 | Yes | Compatible | 1282 | 1306 | 1283 | 23 | 98.24 | 98.21 | N/A | Both correct |
| Persistent | ON/ON | 6 / 0 | 0 | Yes | Matched; cache miss | 675 | 701 | 0 | 701 | 0 | Unverified¹ | N/A | Correct |
| Promotion | OFF/ON | 6 / 0 | 0 | Yes | Compatible | 675 | 701 | 676 | 25 | 96.43 | 96.30 | N/A | Correct |
| Mixed C | ON/OFF/ON | 12 / 0 | 0 | Yes | Compatible | 1281 | 1305 | 1282 | 23 | 98.24 | 98.20 | N/A | Both correct |
| Direct → Agent | OFF/OFF | 6 / 0 | 0 | Yes | Tool schemas changed | N/A | 1309 | 1190 | 119 | 90.91 | Unverified | N/A | Correct |
| Agent → Direct | OFF/OFF | 6 / 0 | 0 | Yes | No prior Direct boundary | N/A | 1003 | 0 | 1003 | 0 | Unverified | N/A | Correct |
| Agent → Agent | OFF/OFF | 6 / 0 | 0 | Yes | Agent boundary unverified | N/A | 1293 | 1262 | 31 | 97.60 | Unverified | N/A | Correct |
| Changed system | OFF/OFF | 6 / 0 | 0 | Yes | Invalidated | N/A | 707 | 0 | 707 | 0 | Unverified | N/A | Correct |

¹ The established qualification helper does not award a reuse qualification to
a `miss` classification. Its arithmetic cached-prefix lower bound is zero. The
isolated miss is retained, not attributed to eviction or hidden provider
behavior. Local captured payloads and signed Direct structural matching establish
the preserved request prefix. The short/larger controlled comparisons closely
match native reuse. Post-restart observations follow below.

New-video appending has a large noneligible suffix: the conservative bound
deliberately undercredits cached input rather than assuming all cached tokens
belong to the inherited prefix. Agent table fields describe the final actual
request, not aggregate run usage. `live-continuity.json` retains per-request
measurements and all parent observations separately.

### Post-user-confirmed-restart qualification

The actual question tool returned **“Restarted — continue verification”**.
Chrome then exercised an inherited persistent image history with vision
disabled: the installed backend rejected it with the new actionable
“request contains an image” error. This establishes corrected behavior,
not merely unchanged registration metadata.

The complete controlled live runner was repeated against the restarted host
with fresh equal-length native/LLMClient isolation nonces. All historical media
comparisons and persistent-file comparisons passed. These are new qualification
executions, not retries issued because cache reuse was low.

| Workflow | Memory | Old / new frames | Prep | Media equal | Structure | E | T | C | N | Overall % | Eligible lower bound % | Native % | Visual |
| --- | --- | ---: | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Direct short | OFF/OFF | 6 / 0 | 0 | Yes | Compatible | 678 | 704 | 679 | 25 | 96.45 | 96.31 | 96.29 | Correct |
| Direct larger | OFF/OFF | 24 / 0 | 0 | Yes | Compatible | 2290 | 2316 | 2291 | 25 | 98.92 | 98.91 | 98.91 | Correct |
| New-video B | OFF/OFF | 6 / 6 | 1 | Yes | Compatible | 677 | 1285 | 678 | 607 | 52.76 | 10.34 | N/A | Acknowledgment only |
| New-video C | OFF/OFF/OFF | 12 / 0 | 0 | Yes | Compatible | 1285 | 1309 | 1286 | 23 | 98.24 | 98.21 | N/A | Both correct |
| Persistent | ON/ON | 6 / 0 | 0 | Yes | Compatible | 675 | 701 | 676 | 25 | 96.43 | 96.30 | N/A | Correct |
| Promotion | OFF/ON | 6 / 0 | 0 | Yes | Compatible | 676 | 702 | 677 | 25 | 96.44 | 96.30 | N/A | Correct |
| Mixed B | ON/OFF | 6 / 6 | 1 | Yes | Matched; cache miss | 674 | 1282 | 0 | 1282 | 0 | Unverified | N/A | Acknowledgment only |
| Mixed C | ON/OFF/ON | 12 / 0 | 0 | Yes | Compatible | 1282 | 1306 | 1283 | 23 | 98.24 | 98.21 | N/A | Both correct |
| Direct → Agent | OFF/OFF | 6 / 0 | 0 | Yes | Tool schemas changed | N/A | 1152 | 0 | 1152 | 0 | Unverified | N/A | Unverified: “ready” |
| Agent → Direct | OFF/OFF | 6 / 0 | 0 | Yes | No prior boundary | N/A | 707 | 0 | 707 | 0 | Unverified | N/A | Correct |
| Agent → Agent | OFF/OFF | 6 / 0 | 0 | Yes | Multiple requests unverified | N/A | 1423 | 1304 | 119 | 91.64 | Unverified | N/A | Correct |
| Changed system | OFF/OFF | 6 / 0 | 0 | Yes | Invalidated | N/A | 707 | 0 | 707 | 0 | Unverified | N/A | Correct |

The acknowledgment-only Direct→Agent result is **not** scored as visual
success. The same mode transition separately answered an independent brightness
follow-up correctly in the instrumented real-provider audit below. Agent tool
requests are model decisions: some installed cases did not invoke the requested
tool. Actual request counts/classifications are retained, not inflated to the
requested number. Agent→Agent did execute multiple requests.

`live-request-audit.json` supplements installed-host execution with a fresh
process running the production Generate pipeline and real Strata HTTP.
Only V3 output construction and host interruption interfaces use the existing
test loader; preparation, context, memory, continuation and provider results are
not mocked. Observers wrap both Direct `chat_stream` and Agent `chat_turn`.
Actual per-request sanitized representations, component hashes and paired
provider usage are retained. A local HTTP regression proves the observer records
every actual request across all cross-Agent pairs.

The persistent audit's parent request messages are exactly the child request
prefix, with identical tool/format component hashes. Its usage is parent
203 input, child 225 inclusive / 204 cached / 21 new. This and the signed
installed Direct structural match investigate representation rather than
attributing earlier misses to eviction. The provider's miss cause remains
unknown; no model unload, cache clear or cache-hit retry was sent.

The audit also recorded actual Agent request usage: Direct→Agent child requests
680/0/680 then 718/694/24 (inclusive/cached/new); Agent→Agent child requests
723/696/27 then 761/737/24. Despite measured reuse, their conservative Agent and
multiple-request classifications remain intact. All audit brightness answers
were correct, and inherited preparation calls were zero.

## Limits, atomic failures and performance

Session and complete-request limits remain 128 MiB. Reduced-limit tests check
UTF-8 and signed overhead, inherited image/request rejection and unchanged disk
bytes on failures. No partial envelope, frame eviction or safety-limit increase
is introduced. The benchmark supplies a representative real PNG workload well
below the ceiling rather than allocating a full 128 MiB envelope beside inference.

`tests/benchmark_video_sessions.py` narrowly extends established transport
methodology with actual noisy PNGs in constructed canonical histories.

| Logical media / session | PNG bytes | Base64 bytes | Saved file bytes | Snapshot ms | Pack / unpack ms | Persist ms | Prefix observe ms | Additional sampled RSS |
| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| Small / 198,160 B | 148,059 | 197,412 | 198,048 | 0.107 | 0.92 / 1.03 | 18.41 | 0.82 | 1,961,984 B |
| Moderate / 4,731,056 B | 3,547,048 | 4,729,408 | 4,731,024 | 0.221 | 20.91 / 21.73 | 115.92 | 10.54 | 19,193,856 B |
| Larger / 37,820,502 B | 28,363,024 | 37,817,408 | 37,820,598 | 0.583 | 204.45 / 205.30 | 794.02 | 129.28 | 189,358,080 B |

Three trials; persistence includes disk sync. Historical PNG encodes and video
preparation are zero during measured operations. Strings are immutable/shared;
logical media size differs from retained allocation. RSS includes serialization
copies and native allocations; 2 ms sampling can miss brief peaks and
tracemalloc itself adds overhead. These are observations, not certified maxima
or constant-time guarantees. No speculative performance refactor was made.

## Monitoring, regression, browser and independent review gates

The `output`, `reasoning`, `session`, `stats` sockets and standard formatter are
unchanged. Existing image stats, cache accounting and final context accounting
remain. Real Debug Config variations, console logging disabled and Live stats
ON/OFF preserve canonical content and request identity. Chrome observed
`[400, -4]` status-widget size with Live stats OFF before and after generation.
Default interval remains one second.

Focused implementation-owner suite: **123 passed**. Complete current aggregate:
**837 Python total, 836 passed, one opt-in Credential Manager skip, zero
failures/errors; frontend 122 passed, zero failures/skips**. Source hashes were
unchanged during this final gate; logs and hashes are in `regressions.json`.

Chrome used a new isolated workflow, never the production graph. Before queueing,
the submitted classes, session/video links and output dependencies were checked.
OFF/OFF, OFF/ON, ON/ON, ON/OFF/ON, shared configs, downstream new video,
source-disconnected persistent reopen and selector restoration succeeded on the
accepted running Phase 2 host. After the confirmed restart, Chrome repeated the
affected ON/OFF/ON/new-video chain, verified exact saved-vs-in-flight message
hashes (6 in flight, 4 stored), and reopened persistent visual history after
deleting the owned synthetic source. Only the downstream Generate executed;
the answer was correct. Read-only selector mutation was blocked and its local
choice restored on disconnect. Live stats OFF was `[400, -4]` before/after.
Screenshots were refreshed on the corrected host and contain no raw session
strings. They are static UI evidence, not per-call telemetry.

Independent read-only source review: **pass after R-001 correction**. The added
live-audit helper initially missed Agent's separate `chat_turn` path. It now
observes Direct and Agent calls without replacing results; a real local HTTP
regression checks all cross-Agent pairs and exact observed request counts.
The reviewer accepted the focused delta. Production runtime had no additional
blocking/substantive finding. See `independent-review.md`.

## Permanent evidence and review archive

Directory: `docs/development/video-support/evidence/phase-03/`.

- `baseline.json`, `memory-matrix.json`, `session-safety.json`: sanitized current
  local requests, canonical hashes, memory and authentication/storage evidence.
- `continuity.json`: focused context/capability/instruction/structural checks.
- `live-continuity.json`: post-restart controlled native/installed observations.
  `live-continuity-pre-restart.json` preserves the initial observations.
- `live-summary.json`, `live-request-audit.json`: truthful visual/cache outcome
  summary and actual per-request Direct/Agent representation/usage observations.
- `transport-benchmarks.json`: measured inline-media serialization overhead.
- `browser-acceptance.json`, `browser-*.png`: owned Chrome workflow evidence.
- `regressions.json`, `regression-*.txt`, `independent-review.md`: final aggregate
  and focused independent source/evidence/archive-review evidence.
- `integrity.json`: current Phase 3 source/evidence hashes.
- `browser-persistence.json`, `host-restarted-policy.json`,
  `screenshot-redaction.json`: exact persisted projection, corrected running-host
  behavior and narrowly redacted overview endpoint provenance.

The narrow exporter supports `--phase phase-03`. It preserves all required
Phase 1/2 screenshots and historical manifests, checks current source against
the Phase 3 manifest only, and verifies **actual ZIP members and hashes**.
Arbitrary media and private credential files remain excluded.

Final deliverables are in `%LOCALAPPDATA%\Temp\opencode\`:
`phase-03-review.zip` and detached `phase-03-review.verification.json`.
The receipt contains the final ZIP SHA-256, complete member count, verified
manifest-entry count and ten exact screenshot paths. It verifies actual ZIP
bytes, not merely the worktree. Its hash is deliberately detached to avoid a
self-referential archive. Upload **this verified Phase 3 archive**, not the
ordinary repository export.

## Remaining limitations and Phase 4 handover

Provider cache misses remain normal;
Agent/multiple-request physical continuity is not certified. Constructed boundary
and performance fixtures are distinguished from actual VIDEO and live inference.
No exact native media token estimator or universal codec guarantee is claimed.

Native video transport/discovery, audio, scene sampling, segmentation,
content-addressed storage and persistent embedding caches remain out of scope.
The user restarted ComfyUI after the actual question-tool confirmation; the
agent did not stop, restart or relaunch any host/inference service. No unload,
cache clear, dependency installation, core host edit, Git staging, commit or
push was performed. Owned fixture/session files were removed after evidence
capture; original workflow nodes/assets/sessions were not touched. **Stop after Phase 3; Phase 4
requires the user's authorization after external independent review.**
