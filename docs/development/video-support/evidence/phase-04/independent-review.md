# Phase 4 investigation — independent review

Status: **focused source review passed after R-001 and R-002 corrections**.
This is review of a blocked investigation, not native implementation acceptance.

The read-only reviewer inspected the actual tracked diff and named new probe,
test, regression, integrity/export and documentation files. Source anchor:
HEAD `0cf4e7038a2d529049ac2cb9f11994702cd87f9e` plus unstaged/untracked task work.
No production-runtime changes were shown. The reviewer did not edit files,
contact endpoints or run inference.

## R-001 — unsafe unknown router assumption

The initial probe treated missing/malformed router metadata as non-router,
authorizing llama.cpp `/props`. That endpoint may autoload a router model.
No usable llama.cpp response or model-load evidence was returned; no claim is
made that absence of unintended side effects was independently proven.

Correction: `/props` is now requested only following live `service == "strata"`
identification. All llama.cpp profiles skip it, including unknown/malformed
router listings. Unknown router state is null rather than false. Regression
subcases cover None, empty and malformed listings, plus valid router and Strata
precedence. The corrected safe probe ran once; it returned Strata health, while
models/props were unavailable. The initial successful Strata build/model
observation is separately retained as an extract, not reconstructed as a final
successful response.

Independent focused recheck: **R-001 resolved**.

## R-002 — incomplete source inventory

Initial verification checked hashes of existing entries but not newly added
source paths. The first fix covered executable/config suffixes but missed
runtime JSON, specifically `resources/workflow_profiles/manifest.json`.

Final correction: regression, refresh/strict verification and export share the
exact Git-selected exportable **non-documentation** inventory, including runtime
JSON, resource Markdown, prompt text, root files, tools and executable code.
Changed final documentation is additionally enrolled in the final manifest.
New/removed paths and modified hashes reject certification/export.

Regressions cover a new source file at manifest refresh, strict verification and
atomic export, and post-gate runtime JSON mutation. A failed export preserves the
existing archive. No historical manifest or screenshot requirement was removed.
Only an explicitly blocked investigation may omit Phase 4 browser screenshots;
an acceptance export without them still fails.

Independent final R-002 recheck:

```text
<build-review-result>{"status":"pass","findings":[]}</build-review-result>
```

## Test evidence and boundaries

Owner's exact focused command:

```text
host-python -m unittest tests.test_native_video_inventory tests.test_native_video_investigation_integrity tests.test_video_review_export -v
```

**15 passed.** The reviewer inspected the correction source and reused this
successful evidence; it did not independently rerun the tests.

The initial review found no positive native support and accepted the decision to
stop. Missing metadata is unknown/unverified, not confirmed unsupported. Strata
API-key values are excluded from persisted observations. Historical upstream
claims are preserved and explicitly corrected.

Two earlier full suites preceded the final fixes; the second correctly reported
changed source during its run. Neither is the final-source gate. The authoritative
post-fix full-suite results reside in `regressions.json` and its logs.

At the focused source verdict, the final aggregate, integrity manifest and ZIP
were still pending and were **not** certified by that verdict. Final archive
hashes/member verification are separately established by the detached receipt.
There is no live native transport, semantic, session, cache, browser or runtime
acceptance claim. No unresolved source finding remains within the reviewed
investigation-tool scope.

Root's final post-fix aggregate subsequently completed: **847 Python total,
846 passed, one opt-in Credential Manager skip; frontend 122 passed; no
failures/errors and unchanged source/runtime-input hashes during checks**.
The source reviewer did not independently execute or certify that aggregate;
its exact logs and hashes are retained for inspection.
