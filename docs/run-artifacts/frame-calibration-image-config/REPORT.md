# Frame Calibration Image Config

**HISTORICAL — PARTIAL.** This run's results are reported observations, not
independently reproducible retained raw evidence.

## Historical outcomes

- Actual live Strata calibration remained **UNVERIFIED**. The safety gate found
  no reliable complete visual-usage contract; budget was at most six probes,
  but actual probes were **zero**.
- Native complete multimodal-count verification remained unresolved. Independent
  review status was **changes_required** for that remaining contract; no safety
  gate was weakened. Successful live calibration/reuse was not established.
- Historical fixture gates: **1,010 Python** (one opt-in skip), **124 frontend**,
  **34 workflow** tests; compilation, bundle, syntax and whitespace checks were
  reported PASS. Not a current verification.
- Synthetic live packaging covered four provider requests; it did not certify
  provider calibration. Full-provider calibration and saved reuse remained
  UNVERIFIED.

## Superseded controls and limits

Earlier Image Config exposed JPEG/WebP, quality/detail options and zero-as-
preserve behavior. These controls are **SUPERSEDED** by
[image-config-revision](../image-config-revision/REPORT.md): lossless PNG and
`max_resolution=-1` for no resize limit. This earlier report is not a guide to
current behavior.

Original raw diagnostics/screenshots were moved to the local ignored archive
`artifacts/run-artifacts-originals/frame-calibration-image-config/`; they are
not included in portable maintained evidence. This summary cannot reproduce
the original observations.
