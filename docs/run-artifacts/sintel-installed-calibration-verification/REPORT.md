# Sintel Installed Calibration Verification

**HISTORICAL — PARTIAL. Central acceptance FAIL; saved reuse, restart persistence
and calibrated full-film run BLOCKED.** These statuses describe that run; later
run reports can differ and do not erase this historical outcome.

## Reported results

- UI, decoding, preparation, overflow handling and Calibration OFF were reported
  PASS. Calibration ON remained FAIL: `unverified_visual_usage`, **zero probes**,
  no numeric profile. Full-film inference was blocked rather than substituted
  with an oversized generic request.
- Saved calibration reuse and restart persistence were **BLOCKED** because no
  qualified profile existed. Calibration isolation was PARTIAL; nonzero-probe
  isolation could not be demonstrated while probes were gated.
- Independent review retained **changes_required** for the missing verifiable
  deployment/model/processor-bound complete visual-usage and cache contract.
  Safety checks were not weakened.
- Historical gates: **1,012 Python** (one skip), **123 frontend** and
  **35 workflow/example** tests reported PASS. These are not live-provider
  certification and are not current checks.

Raw screenshots/runtime evidence is archived locally under
`artifacts/run-artifacts-originals/sintel-installed-calibration-verification/`;
it is not part of portable maintained evidence. This summary does not re-verify
the original run.
