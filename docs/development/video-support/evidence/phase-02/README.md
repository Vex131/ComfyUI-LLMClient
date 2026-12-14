# Phase 2 permanent evidence

Phase 2 qualification passed; final archive hashes are recorded in the detached
`phase-02-review.verification.json` receipt beside the ZIP.

- `offline-host-schema.json`: actual installed V3 schema classes used to evaluate
  Generate's append-only VIDEO declaration; not running-server registration.
- `actual-media.json`: 20 real-host-source transport cases through Generate and
  the Phase 1 preparation service, plus inherited text-only/new-video checks.
  Local HTTP responses are synthetic. PNG/pixel hashes and sanitized text parts
  establish delivered media; they do not establish model understanding.
- `regressions.json`: Python 810 passed / 1 opt-in skip; frontend 122 passed;
  source unchanged during the final aggregate.
- `independent-review.md`: original review and exporter finding resolution.
- `frontend-correction-review.md`: passing independent legacy socket correction review.
- `restarted-host.json`, `browser-*.json`, four `browser-*.png`: installed-host
  schema, compatibility, cancellation/failure and final-layout evidence.
- `live-A-direct.json` through `live-F-inherited.json`, `live-summary.json`:
  six live Strata semantic checks; no Base64 sessions are stored.

Reproduce with the installed host interpreter from the repository root:

```text
host-python tests/qualify_video_generation.py
host-python tests/qualify_video_generation_regressions.py
```

No private media, source paths, credentials or Base64 payloads belong here.
Synthetic fixture generation remains in `tests/video_generation_fixtures.py`. Detailed
decoder resource qualification is inherited from accepted Phase 1 evidence,
not repeated here.

After all acceptance evidence exists, run:

```text
host-python tests/verify_video_generation_evidence.py --refresh
host-python tests/verify_video_generation_evidence.py
host-python tests/export_video_review.py
```

The exporter validates actual archive entries, including the three original
Phase 1 PNGs and explicitly manifested Phase 2 browser PNGs. It excludes other
media and emits a detached archive-hash receipt to avoid self-reference.
Historical Phase 1 screenshots/manifests must not be regenerated or rewritten.
