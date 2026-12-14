# Phase 4 investigation evidence

**Blocked at investigation. No native provider is qualified or auto-eligible.**
No native transport, media preparation, session schema or runtime is implemented.
The user's follow-up explicitly requires stopping at this boundary.

- `installed-inventory.json`: sanitized actual metadata GETs; no inference.
  The probe host clock is 2026-12-14 UTC; session investigation date is
  2026-12-15. A server build string is not separate app/engine identification.
- `installed-strata-initial.json`: retained initial Strata build/model metadata.
  Final safe-probe models/props were unavailable; observations remain separate.
- `upstream-research.json`: exact upstream references, proposal revisions,
  correction and installed-evidence limitations.
- `regression-{python,frontend}.txt`, `regressions.json`: actual current
  full-suite results and unchanged source hashes, not native qualification.
- `independent-review.md`: focused investigation/probe/export review.
- `integrity.json`: current investigation source/evidence hashes only.
  Historical Phase 1–3 manifests remain unchanged.

Reproduction with the existing host interpreter:

```text
host-python tests/qualify_native_video_inventory.py
host-python -m unittest tests.test_native_video_inventory tests.test_native_video_investigation_integrity tests.test_video_review_export -v
host-python tests/qualify_native_video_regressions.py
host-python tests/verify_native_video_investigation.py --refresh
host-python tests/verify_native_video_investigation.py
host-python tests/export_video_review.py --phase phase-04
```

The inventory command contacts configured providers only for metadata, using
existing credentials without recording them. Re-running it intentionally updates
the inventory evidence. No configuration, model residency or service changes
are made. The corrected probe skips llama.cpp `/props` to prevent autoloading
even when router state is unknown. The initial unsafe unknown-state assumption
and its correction are disclosed in the report and independent review.

The review ZIP is **investigation-only**, not an accepted native implementation.
It includes all ten historical required screenshots; no Phase 4 installed-host
screenshots exist because no backend integration or restart was performed.
The exporter only permits this omission when both the final manifest scope and
status explicitly identify the blocked investigation. Acceptance exports still
require Phase 4 screenshots. Actual member hashes are verified and the detached
receipt names the ZIP's SHA-256. Upload `phase-04-review.zip`, not the ordinary
timestamped repository export.
