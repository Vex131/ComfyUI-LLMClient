# Phase 1 evidence

Only controlled synthetic media and local test data are permitted here.
No private videos, credentials or real provider inference responses.
Files are not automatically staged.

## Recorded

- `host-compatibility.json`: exact Phase 0 environment-version comparison,
  current SHA-256 for the four required host sources, actual host V3 offline
  configuration schemas and transformation audit.
- Initial `git status --short` before implementation produced no output:
  the worktree and index were clean. No pre-existing changes were discarded.
- Root focused configuration run:
  `host-python -m unittest tests.test_video_config -v` — 7 passed, no skips.
  This includes shared/concurrent resolution, historical signatures,
  live continuation/checkpoint retention and captured local direct/Agent
  text/image payload equality. Subsequent authoritative aggregate evidence
  supersedes this focused run when available.
- Frontend registration focused run:
  `node --test tests/test_ui_registration.cjs` — 5 passed, no skips.

## Reproduction entry points

Run from the repository root with the installed ComfyUI Python interpreter:

```text
host-python tests/qualify_video_host_config.py
host-python tests/qualify_video_regressions.py
```

`host-python` is a symbolic name for the host venv interpreter, not a new command
installed by this project. The ordinary system Python lacks required packages
on this machine; its initial attempted focused run was an environment failure,
not a passing qualification. No packages were installed to work around it.

The regression runner records exact Python and frontend counts, full logs,
skip reasons and source hashes. A check is authoritative only when its recorded
source hashes still match relevant current source.

## Final acceptance evidence

- `regressions.json`, `regression-python.txt`, `regression-frontend.txt`:
  773 Python tests (772 passed, one explicitly opt-in Windows credential-manager
  skip, no failures/errors); frontend 119 passed, no failures/skips.
- `video-rss-synthetic.json`, `video-resource-notes.md`: isolated native RSS
  observations, actual source/selected/timing/byte metrics and limitations.
- `video-determinism.json`: five source cases, two identical preparations each,
  including selected-frame PNG hashes.
- `independent-review.md`: two major findings fixed, independent nine-test
  focused recheck passed, no remaining findings.
- `registration.json`, `registration-summary.json`: actual restarted-host
  node/socket contracts.
- `browser-*.json`, `browser-library.txt` and `browser-*.png`: isolated Chrome
  acceptance. User confirmed restart through the actual question tool before
  these checks. No workflow was queued; no real inference was submitted.
- `integrity.json`, produced by `verify_evidence.py`: current source hashes
  match the final aggregate; evidence JSON parses and files are not Git-ignored.

Complete analysis, resource/sampling tables, supported-path limitations and Phase 2
handover are in `../../phase-01-video-preparation.md`. Phase 2 was not implemented.

## External-review corrections

Historical records above describe the original qualification, not acceptance of
the subsequent decoder-loop correction. Final correction evidence is under
`corrections/`; see `../../phase-01-corrections.md`.

The original three installed-host screenshots are unchanged and match the
original integrity manifest. The local, ignored `generate-repo-zip.bat` omits
**all PNG files** explicitly, independently of Git ignore rules. Do not use its
unmodified output for the next review. Use the narrow permanent-evidence export:

```text
host-python tests/qualify_video_corrections.py screenshots
host-python tests/qualify_video_corrections.py reproduction
host-python tests/qualify_video_corrections.py determinism
host-python tests/qualify_video_corrections.py resources
host-python tests/qualify_video_regressions.py
host-python docs/development/video-support/evidence/phase-01/verify_evidence.py --refresh
host-python docs/development/video-support/evidence/phase-01/verify_evidence.py
host-python tests/qualify_video_corrections.py archive
```

The archive command exports the current Git-listed working tree, including
nonignored untracked work, without staging anything. It preserves the export's
general PNG exclusion with exactly three exceptions for the required Phase 1
screenshots, and checks the actual ZIP against every manifest hash. Output is
`%LOCALAPPDATA%\Temp\opencode\phase-01-corrections-review.zip`.
After first creating `corrections/archive-verification.json`, refresh/verify the
manifest and regenerate the archive so the report itself is included.

The evidence verifier now checks existing required entries rather than silently
dropping missing files on refresh. Default mode is read-only; `--refresh` updates
hashes after final qualification but still requires all existing entries and
unchanged readable original screenshots. Original aggregate logs/manifests are
preserved in `corrections/historical/`.

`corrections/baseline-source/` contains the exact original video, sampling and
config modules recovered from the actual old review ZIP, authenticated against
the historical final regression hashes (`baseline-source.json`). Reproduction
and output comparison load those modules under an isolated package name without
editing the working tree. The reproduction runner expects the original decoder
to fail the corrected two-frame assertion and the current decoder to pass; its
separate before/after unittest logs are permanent evidence. Do not confuse the
intentional historical failure with a failure of the current regression suite.

Final correction qualification: Python 786 passed / one opt-in skip; frontend
119 passed; eight focused actual-decoder tests passed; twelve deterministic
cases match the authenticated original. Independent focused review returned
`pass`, findings `[]` (`corrections/independent-review.md`). Final integrity
verifies 212 source hashes and 42 permanent evidence files, and the generated
review ZIP includes all three screenshots with matching original hashes.
