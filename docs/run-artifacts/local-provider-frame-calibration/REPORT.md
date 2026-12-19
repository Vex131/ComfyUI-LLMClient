# Local Provider Frame Calibration

**HISTORICAL — PASS** for empirical calibration and isolated installed-client
qualification on the tested Strata configuration only. Values below are
reported historical observations; raw event evidence is not retained here.

## Outcomes and scope

- Six calibration probes produced a **321 estimated tokens/frame** profile.
  Compatible ON reuse used zero probes; OFF also used zero probes while retaining
  the compatible estimate. A fresh client process loaded the profile from disk.
  This was **not** a shared ComfyUI restart/editor test.
- One bounded full-film request was accepted once; 644 of 800 requested frames
  were submitted. Inherited follow-up had no VIDEO, zero preparation/probes,
  and reported 168,417 occupied input tokens. No physical KV reuse is claimed.
- Authoritative multimodal counting was **NOT AVAILABLE**. Empirical estimates
  are not exact counts. Shared-editor acceptance was **PENDING** at this run;
  later outcome is recorded in
  [shared-editor acceptance](../shared-editor-calibration-acceptance/REPORT.md).
- Historical gates: **1,022 Python** (one skipped), **123 frontend** and
  **35 workflow** tests reported PASS. These are not current checks.

## Limitations

Unknown/partial model or processor revisions used a **three-day TTL**; same-name
replacement could therefore remain stale until expiry. Both known revisions
permitted 30 days. Fresh-ON/OFF and full-film results were not replayed after later
review fixes. Provider applicability remains limited to the tested configuration.

Original diagnostic artifacts are archived locally under
`artifacts/run-artifacts-originals/local-provider-frame-calibration/` and are
not portable maintained evidence. This report does not re-verify them.
