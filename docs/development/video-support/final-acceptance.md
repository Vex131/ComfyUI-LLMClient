# Sampled-frame video — consolidated final feature report

**Overall: PASS — sampled-frame video; Phase 5 browser closure accepted.**
**Native provider video: DEFERRED, not implemented.**

**Closure update:** all outstanding installed-browser observations and focused
independent closure review passed. The final actual root archive is verified.
The original PARTIAL report below is retained as history; see the final closure
section for current evidence and delivery.

## Historical initial qualification — PARTIAL

Original outcome: **Overall: PARTIAL — Phase 5 final acceptance remains open.**
All sections before “Final browser closure” below describe that historical result,
not the current closure status.

No production runtime was changed in Phase 5. Accepted Phases 1–3 implementation
and Phase 4 investigation are preserved. Current local, resource and real-provider
checks support sampled functionality, but required installed-browser follow-up
and independent final acceptance are incomplete. This is not a sampled-feature
PASS declaration.

## Feature status

| Feature | Current evidence-supported status |
| --- | --- |
| Native ComfyUI VIDEO socket | Implemented; schema and fresh installed Load/Create path qualified |
| Sampled-frame video understanding | Implemented; fresh semantic tests passed within measured scope; final acceptance partial |
| Direct and Agent support | Implemented; local and live two-request Agent qualified |
| Mixed reference-image/video input | Implemented; actual transport and visual match qualified; model overclaim retained |
| Structured video analysis | Implemented; native JSON schema/live and installed review qualified; local fenced JSON rejected |
| Video session inheritance | Implemented; exact media and live historical follow-up qualified |
| Persistent video memory | Implemented; automated/fresh-process live qualified; final installed reopen/selector check incomplete |
| Direct KV-cache continuity | Qualified within focused measured scope; residency not guaranteed |
| Native provider video transport | Deferred, not implemented |
| Audio understanding | Outside scope |
| Larger frame budgets | Deferred enhancement |
| Automatic long-video segmentation | Deferred enhancement |

## Architecture and supported behavior

Video Config feeds Model Config; Model Config feeds Generate. Load/Create Video
connects separately to Generate's one optional VIDEO input; IMAGE/documents can
coexist. No new Generate widget/socket/output: output, reasoning, session, stats
remain the four STRING outputs in their accepted order.

File-backed, in-memory and composed supported host VIDEO classes retain logical
trims/crops/orientation and source PTS. Unknown classes, ambiguous metadata/PTS,
HDR transformations and multiple-frame decode packets fail closed. Exact host
private-field contracts are version-qualified, not universal codec guarantees.

Eight defaults remain auto/uniform/2FPS/32frames/768edge/start0/end-1/timestampsON.
Auto is sampled; explicit native rejects without fallback, unused native config
does not affect executions without new VIDEO. Uniform covers the entire selected
segment within allowance; fixed-FPS retains requested grid or rejects. Only unique
eligible source frames are selected; actual PTS may differ from target positions.
Shared configuration copies do not share execution state.

Direct and Agent prepare once. Captured media identities/order survive tools,
repairs, compatibility transformations and current-turn context recovery.
Structured JSON enforces the schema but cannot force a noncompliant model to
avoid Markdown: local failures were retained; native JSON enforcement succeeded
without implementing native video.

## Resource, context and duration limits

Ceilings remain 32 selected/current attachments, 4096 output edge, 8192 source
edge, 16,777,216 source pixels/frame, two retained candidates/128MiB raw bytes,
32,768 scans/64-billion pixels, 131,072 demux packets/pass, 2GiB reads/open,
1024 composed chunks and 128MiB request/session. No ceiling was relaxed.

Fresh actual on-disk 720p 20/90/300s profiles selected 32 each, decoded 80/90/150
frames, took 0.840/0.910/1.309s, and observed about 11.8MiB additional sampled RSS.
A 2s 4K case selected 3/decoded4, 0.359s, about 71MiB sampled RSS. CPU tensor
and trimmed/composed profiles also completed. These low-FPS/low-detail examples
are not arbitrary movie/codec certification.

Mixed noisy tensor/reference request measured 8,999,203B, signed session
9,000,339B, preparation 0.514s; total execution sampled RSS rose about 235MiB.
Inherited request measured 8,999,293B/session9,000,587B, zero re-encoding/prep,
about 52MiB additional sampled RSS. Serialization/native allocations matter;
raw-candidate accounting is not total process memory. No GPU allocation bound
was measured. Full details: Phase 5 report and resource JSON.

At 2FPS, 90s requests 180 grid positions; uniform caps at32 across the segment,
fixed-FPS rejects. Five minutes similarly desires600. New bounded expanded tensor
tests exercise actual scan ceilings, not a huge real movie. Two-hour high-FPS
sources cannot be advertised as supported merely because output is32 frames.
Shorter logical segments/uniform/fewer references/context management are options;
lower transmitted resolution reduces context/payload, not necessarily decode work.
No continuous observation or between-frame event guarantee.

Visual estimates are advisory; encoded Base64 is not ordinary text or visual
token cost. Inclusive provider usage remains authoritative. Checkpoint-aware
capability validation rejects actual unsupported outgoing media without discarding
it. Current-turn frames remain intact through supported overflow recovery.

## Memory, continuity and compatibility

All five accepted memory chains pass current automation, preserving temporary
in-flight vs persistent history, identity inheritance, revision conflicts, atomic
failure and process-local signatures. Saved inline frames survive source deletion;
old session strings require upstream re-execution after restart. Fresh live
Direct and source-independent persistent follow-ups recovered undisclosed shapes.

Direct focused prefix: E1127/T1152/C1128/N24, exact request prefix and zero old
encoding/preparation; conservative eligible reuse97.87%, request cache97.92%.
Historical controlled Phase 3 baselines remain96.31%/98.91%, not native-video
measurements. Best effort is preserved; Agent/multiple-request physical continuity
is not certified. No caches were cleared or requests retried for cache scores.

Existing text/image suites, provider accounting, stats formatter, four outputs,
Live stats OFF and 1s/default Debug interval remain unchanged. Installed OFF
geometry before/after success/failure is[400,-4]; final stats still available.
Browser interruption during preparation/request0 and generation/request1 returned
no outputs. Source tests cover cleanup and failure atomicity; no background
decoder/monitor worker was added.

## Practical workflows and live qualification

Six frontend-importable examples: basic, custom-sampling, reference-structured,
review-refine, persistent, agent under `examples/video/`. Real Chrome file import
verified their link integrity. Select your own running local vision model and
video/reference; no credentials, preset persistent identity, private asset path
or diffusion job. Review-refine intentionally substitutes a fixture for generation.

Live target was positively observed Strata with active
`qwen4-35b-a3b-ud-q6_k_xl-ple-bf16`, advertised by current models and health.
Phase 4's earlier build `Strata 0.1.77` is historical, not a newly verified build
for every Phase 5 response. No inference configuration or service was changed.
Other endpoints were not re-inventoried/certified.

Eight recorded fresh-process cases: seven completed, one strict local-JSON
failure; an earlier local-JSON attempt is separately disclosed. Ordered shapes,
reference subject, historical/persistent recall, two Agent requests, 90s end
coverage and native-JSON observations were checked semantically. Reference output
incorrectly inferred absence during an unobserved interval; Agent added ungrounded
border detail. Those are not accepted ground truth or hidden as transport success.

Installed owned A→B→C executed CreateVideo plus mixed schema review and Agent
historical refinement. The attempted persistent reopen cloned an owner, submitted
a different identity and failed to recall visuals. An immediate selector
restoration comparison after reload was false. Corrected same-node checks were
blocked when Playwright new tabs repeatedly returned **Target crashed**. The
original user tab was preserved; no browser/service was forcibly restarted.

## Final gates and remaining work

Final stable-source aggregate: **Python 862 total, 861 passed, zero failures,
zero errors, one skip** (explicit opt-in Windows Credential Manager smoke test);
**frontend 122 total/passed, zero failures/errors/skips/cancellations**.
Commands: `host-python -m unittest discover -s tests -t . -v` and
`node --test --test-reporter=tap` with every `tests/test_*.cjs` file expanded.
Exact source/runtime-input inventory was unchanged throughout both suites.
Logs/counts in `evidence/phase-05/regressions.json` are authoritative. The earlier
856/860-total aggregates preceded final failure/cleanup safety coverage and are
not the final gate.

Independent **partial-package** review passed with no substantive findings;
full feature acceptance remains blocked by the installed-host gaps. The reviewer
inspected actual source/artifacts and the pre-final-record archive/receipt; root
rehashes/repackages the final review record and verifies all actual member hashes.
One major qualification-tool cleanup finding (assertions removable by optimized
Python) was corrected with unconditional exact identity guards, two new tests
including optimized Python, and a passing independent focused recheck. No
production backend correction or restart was needed.
Independent review and archive verification are recorded in
`evidence/phase-05/independent-review.md` and `integrity.json`, with detached ZIP
receipt. A review of partial evidence cannot substitute for final feature
acceptance.

Outstanding: recover existing authorized Chrome tooling; exact same-node
source-deleted persistent reopen; timing-aware read-only inherited selector/local
restoration; final browser compatibility actions (save/reload, clipboard,
duplication, undo/redo, legacy seed/widget links, library search) or explicit
acceptance of valid historical reuse; then focused independent feature recheck.
No unresolved observation is silently converted to PASS.

Permanent evidence contains sanitized actual-media, workflows, resource,
live/request/session/cache, browser, failure, regression and review records.
Historical reports/manifests and all ten PNGs are preserved. Final narrow export:
`phase-05-review.zip` and `phase-05-review.verification.json`, in the approved
OpenCode temporary directory. **Upload both verified artifacts, not the ordinary
repository ZIP.** Receipt status is partial.

## Future handover — not implemented

- Resume deferred native work only with positively established installed runtime,
  active video-capable model/encoder/transport, enforceable processing limits,
  compatible settings, truthful token accounting and semantic visual evidence.
- Larger frame budgets require separate provider count/context/transport/session,
  preparation-memory and historical-overhead qualification.
- Long-video candidates: bounded seeking, scene/motion/context-aware allocation,
  segmentation and hierarchical summaries require separate authorization.
- Inline history is accepted today. Content-addressed storage or reduced copying
  needs separate authentication, persistence and compatibility qualification.

No native inference, audio, larger budgets, automatic segmentation, dependencies,
ComfyUI core edits, service restarts, Git staging/commit/push or extra enhancements
were performed.

## Final browser closure — 2026-12-15

The original **PARTIAL** outcome is preserved above and in
`evidence/phase-05/closure-baseline/`. No prior successful result was discarded
or relabeled as a new observation.

Browser recovery used explicit user authorization to close only MCP's disposable
isolated Chrome session, then navigate to `http://100.84.76.75:8189/`.
Before recovery even `about:blank` creation crashed, while listing/evaluation
worked and about18GiB RAM was free. Failed target state is established; the
underlying Chrome crash cause is not. No speculative runtime change, normal
Chrome termination, persistent browser reconfiguration or agent service restart.

### Acceptance evidence

All C-01–C-10 checks in `evidence/phase-05/closure.json` passed:

| Previously open observation | Fresh installed evidence |
| --- | --- |
| Persistent creation, inherited identity/history and no-new-VIDEO visual follow-up | `closure-create-*.json`, `closure-session-audit.json` |
| Same-node, exact-identity, source-deleted reopen | `closure-reopen-*.json`; undisclosed middle recovered as Blue square |
| Inherited selector read-only and disconnected local restoration | `closure-selector.json`; original local identity preserved |
| Temporary promotion and inherited visuals with child memory OFF | `closure-promotion-*.json`; timing-stable capture resolves runtime selector |
| Save/import/page reload | `closure-save-reload*.json`, `closure-page-reload.json` |
| Clipboard, clone duplication, undo/redo | `closure-copy-undo-duplicate.json` |
| Legacy seed/converted widget links | `closure-legacy-links.json` |
| Library search and actual shared Video Config links | `closure-node-library.json`, `closure-config-sharing.json` |

All actual API graphs were inspected before the four owned submissions; no
production workflow was queued. Parent ACK-only replies leave visual answers
undisclosed. Two closure screenshots bring required permanent PNGs to **14**.
Save/import's raw descriptor comparison was false because the installed host
regenerates omitted unconnected widget-input descriptors; explicit comparison
proves all eight saved nodes, values, existing input contracts, links and outputs preserved.
Actual subsequent page reload matches the full projection. The initial promotion
capture's pending label and corrected stable-capture result are both disclosed.

### Runtime, gates and cleanup

`closure-integrity-check.json`: zero production/runtime-input changes, current
source inventory matches the fresh gate, installed directory is this repository,
served sessions-module SHA-256 matches. User-reported server restart occurred
after completed browser checks; affected integrity was rechecked without
repeating qualification. Reappearing MCP exposed only an empty tab, which was
closed; normal browser/Guest windows were not touched.

Three qualification-only files changed to exclude exact generated root detached
receipts from their own source/export inventory, regression-test that exclusion,
and require closure screenshots. Runtime JSON remains enrolled. The earlier
unconditional cleanup ownership guards remain intact.

Fresh `host-python -m unittest discover -s tests -t . -v` and the expanded
`node --test --test-reporter=tap` gate: **862 Python passed, one opt-in skip,
zero failures/errors; frontend122 passed, zero failures/errors/skips**.
Exact sources were unchanged during these checks. This is a newly executed gate
because tooling changed, not a claim that the old 861-pass evidence was rerun
unchanged. The old gate is preserved under `closure-baseline/`.

Both exact audited persistent test identities were deleted through the normal
session API; JSON absence and normal tombstones verified. Both owned clips were
hash-checked before deletion. The owned exported workflow is permanent evidence;
its download was removed. No user artifacts, provider configuration or broad
wildcards were involved. Approved-temp diagnostic helpers/state are intentionally
retained and helper sources archived. See `closure-cleanup.json`.

### Independent review and delivery

Focused independent closure review: **PASS**, findings `[]`. R-002 corrected an
eight-node save/import narrative denominator and passed independent recheck;
no implementation defect or further source/test change was required.
Overall sampled-frame acceptance is **PASS**.
The verified delivery paths are now project-root `phase-05-review.zip` and
`phase-05-review.verification.json`, not the ordinary timestamped repository ZIP
or an earlier temporary-directory archive. The final receipt authenticates actual
archive size, members, required manifest entries, every member SHA-256 and 14 PNGs.
All six examples, both reports and permanent Phase0–5 evidence are included.
**Upload these exact two root files**, not any ordinary timestamped repository
export. `closure-independent-review.md` distinguishes semantic acceptance from
the final artifact-verification boundary.

Remaining limitations are unchanged: finite sampled-frame evidence is not
continuous video observation or universal codec/provider certification; cache
residency is best effort. **Native provider video: DEFERRED, not implemented.
Audio understanding: outside scope.** No larger budgets, segmentation, storage
redesign, public-interface or stats changes, Git staging/commit/push.
