# Live stats spacing and missing-metrics refinement

## Current successor implementation

The spacing qualification below is **historical**, preserved as the accepted
baseline rather than current verification. The current implementation removes
the cache heading/bar, uses three-column cache and independent Generated/PP/decode
groups, retains last-valid measurements and iterations, and appends concise media
statistics. Installed default-width runtime height is now **183 px**, not 209 px.
Current evidence, classifications and remaining qualification limits are in
`docs/development/live-stats-and-media-statistics-report.md`.

## Historical spacing acceptance status

| Area | Current classification |
| --- | --- |
| Spacing and missing-metrics refinement | PASS — installed-frontend deterministic fixtures |
| Stable ordinary layout | PASS — fixed 209 px at widths 300–600; narrow stacked layout is 249 px at 240 |
| Regression and lifecycle verification | PASS — offline suites and installed fixture checks; native clone/reload height caveat remains PARTIAL |
| Real-provider qualification | UNVERIFIED — this task used no real inference |
| ≤2% monitoring-overhead objective | INCONCLUSIVE — no fresh performance benchmark was run |

Independent review status is recorded below. Screenshots and runtime events in
this qualification use deterministic fixtures, **not real inference**.

## Current behavior

The existing layout structure is retained, with its former 180 px reservation
expanded for readability. `statusLayout()` is shared by drawing and runtime
reservation. At 400 px its sections are top padding 8 px, heading 24 px, context
51 px, 6 px gap, cache 66 px, 6 px gap, generation 40 px and bottom padding 8 px:
209 px total. Type remains 17 px values, 12 px labels and 14 px heading; bars
remain 5 px. Generation stacks at 240 px, yielding 249 px. No content is clipped
to force a height target.

Unknown count, percentage, cache-hit rate and speed render as muted `—`; partial
counts do not imply a fabricated percentage. A known capacity remains visible
when its associated occupancy is unavailable, and real zero remains a measured
zero. Stale speed clears to `—`. During prompt reading, only documented prompt
speed is shown. Character fallback remains labeled characters, never tokens.
Estimated values carry `≈`; exact values are unmarked. The panel has no bottom
separator or availability messages.

Actual canvas text widths govern responsive layout. The ordinary envelope covers
counts through 9,999,999, speeds through 9,999.9 tok/s and capacity through
262,144 tokens. Larger values can reflow and increase height rather than being
truncated. The 180 px width is not a recommended working width. Backend requests,
accounting, provenance, cache validation, persistence and routing are unchanged.

## Geometry and visual evidence

Installed Chrome geometry in logical pixels, excluding the native toggle and
other node widgets:

| Node width | Runtime height |
| ---: | ---: |
| 180 | 307 |
| 240 | 249 |
| 300 | 209 |
| 360 | 209 |
| 400 | 209 |
| 440 | 209 |
| 600 | 209 |

At 400 px, active and completed use the same geometry: durable size 400×506,
rendering size 400×715, runtime height 209, toggle Y=474 and runtime Y=498.
With Live stats OFF, rendering remains 400×506 and runtime height is zero.
Before the refinement, the 400 px panel reserved 180 px and rendering size was
400×686. The heights above are authoritative from
`artifacts/live-stats-spacing/screenshot-geometry-summary.json`.

Actual 400 px clearances include heading-to-context-label 8 px, context
label-to-value 9 px, value-to-bar 4 px, context-bar-to-separator 6.5 px,
cache-heading-to-bar 5 px, cache-bar-to-label 5 px, cache-label-to-value 9 px,
cache-value-to-separator 6.5 px, and separator-to-generation-label 6.5 px.
Across 63 observations, minima were 6 px text/text, 4 px text/bar, and 6.5 px
text/separator and bar/separator; no clipping or overlap was observed.
`clearance-comparison.json` contains the detailed comparison. The fixed-width
preparing-through-completed matrix contains
63 observations: seven widths (180, 240, 300, 360, 400, 440, 600) across nine
stages, with identical height at each width. Nine additional edge cases are
recorded in `edge-cases-and-off.json`.

## Execution-state comparisons

The installed matrix records nine observations per width: empty preparing,
waiting for the provider, prompt reading, generation with missing cache,
generation with missing speed, all measurements, estimates replaced by exact
measurements, finalizing and completed.

| Stage | 240 px node | 300 px node | 400 px node |
| --- | ---: | ---: | ---: |
| Preparing without measurements | 249 | 209 | 209 |
| Waiting for the provider | 249 | 209 | 209 |
| Prompt reading | 249 | 209 | 209 |
| Generating, cache missing / available | 249 | 209 | 209 |
| Speed missing / available | 249 | 209 | 209 |
| Estimated / exact measurements | 249 | 209 | 209 |
| Finalizing | 249 | 209 | 209 |
| Completed | 249 | 209 | 209 |
| Live stats OFF | 0 | 0 | 0 |

At 400 px, active and completed screenshots use identical node width and
100% canvas zoom: both reserve **209 px**, with durable size 400×506,
rendering size 400×715, toggle Y=474 and runtime-widget Y=498. The installed
OFF capture uses the native widget's value/callback path, not a trusted hardware
click. Offline regressions retain native toggle, lifecycle, serialization and
terminal-arrival coverage. This correction did not rerun provider queue/executor,
clipboard, clone or reload qualification.

## Screenshots and visual assessment

Genuine installed-frontend captures are under ignored
`artifacts/live-stats-spacing/` and included in the external review ZIP:

| Capture | Content |
| --- | --- |
| `01-before-active-reported-dark.png` | Before, active at 400 px |
| `02-before-preparing-dark.png` | Before, preparing at 400 px |
| `03-after-preparing-dark.png`–`10-after-completed-dark.png` | Preparing, waiting, prompt reading, missing cache/speed, populated, finalizing and completed |
| `11-after-narrow240-dark.png`, `12-after-narrow300-dark.png` | Stacked 240 px and two-column 300 px |
| `13`–`15-after-working80-*.png` | 80% canvas zoom: missing cache, populated and completed |
| `16`–`18-after-*-light.png` | Light theme: missing cache, populated and preparing |
| `19-after-live-stats-off-dark.png` | Live stats OFF |

Every screenshot was visually reviewed. They show improved clearance, stable reservation, missing-value
markers, retained cache alignment and theme behavior. At 300 px generation
columns remain side by side. At 240 px they stack. The 180 px stress width
requires extra height and is not recommended as a working width.

## Regression and performance evidence

- Layout/lifecycle regressions are included in the current full frontend suite,
  including a seven-width speed-column arrival regression.
- `node --test tests/*.cjs`: **142 passed**, zero failures.
  Log: `frontend-tests.txt`.
- `C:\Users\ahmed\ComfyUI\venv\Scripts\python.exe -m unittest discover -s tests -q`:
  **870 tests, OK, one opt-in test skipped**. Log: `python-tests.txt`.
- `git diff --check` and `git diff --cached --check`: passed; only existing
  Windows line-ending notices were emitted.
- Fresh browser console output had six unrelated optional CSS/userdata,
  autocomplete and Crystools monitor errors; no renderer exception
  (`browser-console-final.txt`).
- `node --check tests/fixtures/execution_status_browser.js`: passed.

Independent source and visual review returned **PASS, no findings**. The reviewer
checked the focused source delta against the 180 px baseline, active, incomplete,
finalizing and completed
screenshots, the 63-observation matrix, and reused 142-frontend/870-Python
evidence; the browser summary's source SHA matches the reviewed source.
Documentation was outside that review. No fresh performance benchmark was run,
so the ≤2% monitoring-overhead objective remains INCONCLUSIVE.

Authoritative runtime evidence is `installed-stage-matrix.json`,
`edge-cases-and-off.json`, `screenshot-geometry-summary.json` and
`clearance-comparison.json` in the spacing artifact directory. The maintained
`statusAcceptance.verifyClearance()` browser helper measures actual glyph ascent,
descent and horizontal bounds, bars, and separator half-strokes. Node tests use
conservative synthetic ink bounds and do not replace this browser check.
The final browser summary's renderer SHA-256 matches local source.
Preliminary stale-HTTP-cache and oversized `window.name` harness trials are
excluded: the final matrix used fresh source, sessionStorage for the harness,
and a healthy WebSocket. Those trials were test-harness issues, not product fixes.

## Review

Independent source and visual review: **PASS, no findings; unresolved findings:
none**. This is scoped UI fixture acceptance, not real inference qualification.

## Remaining limitations and delivery

- No real provider request was made. Real inference remains **UNVERIFIED**;
  ≤2% monitoring overhead remains **INCONCLUSIVE**.
- Extreme values beyond the documented ordinary envelope can require more
  height. No valid measurements are hidden to force the compact target.
- Native manual-height clone/reload behavior remains **PARTIAL / not fixed here**.
  This separately documented issue was not reopened.
- Real-provider health checks and inference were not performed in this task.
  Historical results are not current provider certification.
- Glyph clearances use the installed Chrome fonts; other platforms can differ.
- Entry renderer/test sources were recovered from the prior checksummed compact
  review archive, not captured before the first edit. Contemporaneous before
  screenshots and ink bounds independently record the 180 px baseline.

The focused `live-stats-spacing-review.zip`, `verification-manifest.json` and
`SHA256SUMS.txt` are delivered outside the repository at
`C:\Users\ahmed\Documents\ComfyUI-LLMClient-Review\live-stats-spacing\`.
No staging, commit or push is part of this task.

Final Git status (the same path set was dirty/untracked on entry):

```text
 M docs/development/architecture.md
 M docs/development/testing.md
 M docs/execution-status.md
 M tests/fixtures/execution_status_browser.js
 M tests/test_execution_status_ui.cjs
 M web/modules/execution-status.mjs
?? docs/development/live-stats-ui-redesign-report.md
?? image.png
```

`docs/development/architecture.md` and `image.png` remain byte-identical to entry.
The bundle contains the focused correction diff and per-file hashes; it does not
include unrelated work, credentials or provider configuration.
