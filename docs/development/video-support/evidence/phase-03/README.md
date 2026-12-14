# Phase 3 permanent evidence

The governing report is `../../phase-03-video-sessions.md`.

## Reproduction

Use the existing installed-host Python environment; no dependencies are added.

```text
host-python tests/qualify_video_sessions.py
host-python -m unittest tests.test_video_session_continuity tests.test_video_session_live_audit -v
host-python tests/benchmark_video_sessions.py
host-python tests/qualify_video_session_regressions.py
```

These are local/synthetic checks. The first runner refreshes the current-source
qualification named `baseline.json`; it must not be described as a historical
Phase 2 hash record. The initial seven tests preceded runtime edits; expanded
current evidence is deliberately distinguished.

`tests/qualify_video_session_live.py` is opt-in **real-provider and installed-host**
qualification, using the currently configured Strata model, owned synthetic
assets and random sessions. `--audit-requests` adds a fresh-process production
pipeline observer for both actual Direct and Agent request paths. Neither is a
mock cache benchmark. Do not run against a busy host, change inference settings,
unload models, clear caches or retry solely to improve cache observations.
Backend changes require the documented tests/review/question-tool restart gate.

## Inventory and evidence boundaries

- `baseline.json`: current source hashes, exact sanitized canonical turns,
  ordered PNG identities, local request observations and preparation spies.
- `memory-matrix.json`: measured in-flight/persisted media identities for all
  five memory combinations.
- `session-safety.json`, `qualification-session-focused.txt`: authentication,
  storage/revision/digest, isolated promotion and resource-limit checks.
- `continuity.json`: context/policy/instruction/anchor/structural focused evidence;
  native count calls are mocked in those local projection tests.
- `live-continuity-pre-restart.json`: initial accepted-host observations, including
  a persistent cache miss. It is preserved, not overwritten by a better result.
- `live-continuity.json`: post-user-confirmed-restart controlled native and actual
  installed-host matrix.
- `live-request-audit.json`: real per-request representations and paired provider
  usage through both production paths; only host/V3 test-loader interfaces are
  substituted. Tool arguments are hashed, media is replaced with PNG identities.
- `live-summary.json`: derived truthful visual/cache outcomes, including the
  acknowledgment-only Direct→Agent observation marked unverified.
- `transport-benchmarks.json`: genuine noisy PNGs in constructed canonical
  histories; serialization, persistence and hashing costs, not inference.
- `browser-acceptance.json`, `browser-persistence.json`,
  `host-restarted-policy.json`: actual Chrome/installed-host behavior, exact
  saved/in-flight projection hashes and corrected inherited-image rejection.
- Three required `browser-*.png`: corrected-host UI captures. The overview
  endpoint alone is redacted with provenance in `screenshot-redaction.json`.
- `regression-{python,frontend}.txt`, `regressions.json`: final authoritative
  **836 Python passed / 1 opt-in skip / 0 failures/errors; 122 frontend passed**,
  source unchanged during the gate.
- `independent-review.md`: source review, R-001 correction/recheck and independent
  provisional-archive/evidence supplement; final ZIP differs after repacking.
- `integrity.json`: current phase source and permanent evidence integrity.

No raw Base64, signed session strings, credentials or private source videos are
permanent evidence. Synthetic prompts/answers are retained only where useful
for semantic correctness or request identity. Source-removal/cleanup touched only
owned fixtures and random test sessions. The owned Chrome tab was closed.

## Verified review delivery

```text
host-python tests/verify_video_session_evidence.py --refresh
host-python tests/verify_video_session_evidence.py
host-python tests/export_video_review.py --phase phase-03
```

Upload `%LOCALAPPDATA%\Temp\opencode\phase-03-review.zip` and the detached
`phase-03-review.verification.json`, **not the ordinary repository export**.
The exporter verifies actual ZIP members/hashes, all ten required Phase 1–3
screenshots and the current source. Historical manifests stay preserved without
falsely asserting their source hashes match later runtime changes.

Cache observations do not guarantee provider residency. Agent and multiple
request boundaries remain structurally unverified where appropriate. No Phase 4
native transport, audio, storage redesign or strict cache-hit policy is included.
