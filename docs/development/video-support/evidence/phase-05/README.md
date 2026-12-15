# Phase 5 evidence

Initial status: **PARTIAL**. Current closure: **PASS** after independent review.
Sampled-frame implementation is unchanged; native provider
video is deferred, audio excluded. See `acceptance.json` for current status.

- `audit.json`: initial clean tree, accepted Phase 4 exact source inventory and
  unchanged production files. Git comparison Phase 3 → Phase 4 also returned no
  production changes.
- `host-compatibility.json`, `offline-host-schema.json`, `host-initial.json`:
  current real host interfaces, versions and actual server schema.
- `actual-media.json`: 20 real VIDEO/Generate/local HTTP cases plus inheritance.
- `workflows.json`: 16 focused segment/mixed/repair/A→B→C cases. Document extraction
  is an explicit mock; media preparation, canonical messages and HTTP are real.
- `baseline.json`, `memory-matrix.json`, `session-safety.json`: current exact media,
  five persistence combinations, source independence, authentication/revision and
  atomic-boundary tests. Isolated owned temporary storage only.
- `resources.json`: six fresh isolated profiles, actual on-disk file backing
  (except tensor), source/decode/PNG/timing/RSS counters.
- `integration-resources.json`: real mixed and inherited Generate transport,
  complete request and signed-session bytes plus sampled process RSS.
- `live-results.json`, `live-summary.json`: actual active Strata model, sanitized
  image identities/order, per-request usage, exact Direct prefix and semantic
  observations. Local JSON failure and model overclaim are retained. Native JSON
  here means JSON enforcement, **not native video**.
- `browser-*.json`, two `browser-*.png`: fresh installed-host actions and exact
  shortcomings. Initial wrong-identity reopen is preserved, not scored as success.
  `browser-acceptance.json` records the later `Target crashed` tool blocker.
- `regression-*.txt`, `regressions.json`: complete suites and exact unchanged
  source/runtime-input fingerprints.
- `independent-review.md`: independent acceptance findings and limits.
- `integrity.json`: final manifest; historical Phase 0–4 manifests are read-only.

Reproduction with the already installed host interpreter:

```text
host-python tests/qualify_video_final.py audit
host-python tests/qualify_video_final.py host_contract
host-python tests/qualify_video_final.py local
host-python tests/qualify_video_final.py resources
host-python tests/qualify_video_final.py integration_profile
host-python tests/qualify_video_final_workflows.py
host-python tests/qualify_video_final_regressions.py
host-python tests/verify_video_final_evidence.py --refresh
host-python tests/verify_video_final_evidence.py
host-python tests/export_video_review.py --phase phase-05
```

Audit is expected to list new qualification files after this phase; it must still
show no production differences. Live runner is explicitly opt-in and sends real
sampled-image inference using existing configuration. Do not run it merely to
chase a cache hit. Browser asset generation/removal acts only on exact owned names
and hashes; it never queues a graph. Browser qualification used Playwright MCP,
not a standalone automation replacement.

RSS: 2ms sampling after upstream fixture construction, not certified bounds.
The initial integration-profile responder rejected a >1MiB body; only the test
responder allowance was corrected to the unchanged production 128MiB request
ceiling. Initial file profiles used BytesIO; final profiles explicitly use owned
on-disk files. No resource limits were relaxed.

Sanitization excludes private media, Base64, signed sessions and credentials.
Historical live captures omit provider addresses; closure prequeue records retain
the actual private-network qualification host/provider URLs, without credentials.
Prompt text/results describe owned synthetic tests.
Host/session logs retain identifiers only when useful for correlation; no
user-owned session was opened or modified.

The local browser selector changed on reload, so original submitted memory
identity cleanup was separately verified from the two exact owned prompt API
histories. `installed-identity-cleanup.json` records only identity hashes and
normal API statuses. Both test identities were deleted; tombstones remain under
the unchanged storage policy. No arbitrary session listing or user-history scan
was used.

Upload the actual verified `phase-05-review.zip` **and**
`phase-05-review.verification.json`, not the ordinary repository export. The
receipt must match the final independently reviewed status; the original archive
was `partial`, not final feature acceptance.

## Browser closure evidence

- `closure.json`: C-01–C-10 outstanding-check inventory and exact result anchors.
- `closure-browser-recovery.json`: failed operations, memory diagnostic, explicit
  isolated-browser reset authorization and recovery boundary.
- `closure-*-prequeue.json`, `closure-*-results.json`: sanitized inspected API
  graphs and actual installed-host outcomes; no production graph was queued.
- `closure-selector.json`, `closure-legacy-links.json`, `closure-copy-undo-duplicate.json`,
  `closure-save-reload*.json`, `closure-page-reload.json`, `closure-node-library.json`,
  `closure-config-sharing.json`: remaining browser acceptance, including retained
  raw save-descriptor inequality and timing-stable promotion correction.
- `closure-session-audit.json`, `closure-session-cleanup.json`, `closure-cleanup.json`:
  point-in-time inline history/identity audit and exact-owned deletion evidence.
- `browser-closure-persistent-reopen.png`, `browser-closure-promotion.png`: two
  additional screenshots; fourteen total are required across all phases.
- `closure-integrity-check.json`: unchanged runtime, post-restart source/gate and
  installed served-module equivalence.
- `closure-independent-review.md`: focused closure PASS and resolved R-002
  eight-node narrative correction, distinct from historical partial review.
- `closure-baseline/`: original final gate, integrity, acceptance and review,
  preserved byte-for-byte. `closure-tools/`: exact executed diagnostic/helper
  sources, not a standalone browser-automation replacement.

Current refreshed gate: Python862passed/1opt-in-skip; frontend122passed;
zero failures/errors. Only exporter/verification tooling and its test changed.
No claim that the old861-pass gate was newly executed unchanged.
