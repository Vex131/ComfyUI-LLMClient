# Phase 1 — External-review corrections

Status: complete; ready for external re-review. Focused independent review passed.
Scope: R-001 decoder ownership/accounting and R-002 permanent evidence export.
The current working tree, including existing unstaged and untracked Phase 1
work, is the baseline. No Phase 2 behavior is authorized or introduced.

## R-001 — Decoder retention

The prior sampler/consumer fixes released `selected` and `candidate`, but the
actual file decoder still retained its previous `decoded` list and `frame`
local during the next `packet.decode()` and across composed chunks.
Assignment evaluates the new decode before replacing the old list. A legitimate
preceding sampler candidate plus a stale discarded decoder frame and a new
pre-roll frame therefore yielded three application-owned decoded objects while
the sampler-only callback reported two.

The correction covers decoder, timing wrapper, sampler and consumer ownership,
including discarded pre-roll and exclusive-end frames:

- `services/video.py::_iter_frames`: transfer the single decoded frame out of
  the packet list, delete the collection, and clear the frame in `finally`
  before the next packet/demux operation or source close. Unsupported multi-frame
  lists are cleared before rejection.
- `prepare_video`'s execution-local `DecodeStats`: sampler ownership is recorded
  as bounded `id → plane-byte-size` scalars, never frame references. Observe each
  decoder frame before eligibility filtering and union it by identity with
  sampler candidates. Check the unchanged two-frame / 128 MiB ceilings.
- `prepare_video/timed_frames`, the consumer, `_encode`, and
  `services/video_sampling.py::{select_nearest,_select_nearest}`: explicitly
  clear yielded/selected/candidate locals and close the nested iterator chain on
  completion, failure or cancellation. Preserve the prior `del selected` and
  `del candidate` fixes.
- `_open`: close the owned cursor on `BaseException`, including interruption
  while opening. Caller-owned `BytesIO` stays open and its cursor is preserved.

Prepared diagnostic names remain unchanged, but now include unique
application-retained decoded file frames across both decoder and sampler
ownership. Tensor source storage is not newly allocated decoded file-frame
memory. No frame is retained solely for accounting.

### Qualification evidence

The original modules were recovered from the actual old review ZIP; all three
source hashes exactly match the historical final regression gate. They are
preserved under `corrections/baseline-source/`. The same regression executes the
actual archived and corrected `_iter_frames`, with instrumented containers,
packets and weakly observed decoded objects; it never substitutes that decoder
with a simplified generator.

| Measurement | Before correction | After correction |
| --- | --- | --- |
| Observed live decoded frames in reproduction | 3 | 2 |
| Reported retained frame count | 2 | 2 |
| Retention accounting completeness | Sampler-only; incomplete | Unique decoder + sampler objects, including discarded frames |
| Selected frame identities | Archived baseline | Equal in 12 deterministic cases |
| PNG content hashes | Archived baseline | Equal in 12 deterministic cases |
| Missing evidence screenshots in review archive | 3 | 0 after narrow export verification |

The lifetime sequence changed from `A0=1, A1=2, B0=3, B1=3, B2=3`
to `1,2,2,2,2`, with the legitimate A0 candidate still available and correct
selected identities/timestamps. Both reported maxima are two / 80 bytes in this
40-byte-plane fixture; the new count is independently confirmed, not trusted as
its own lifetime oracle. One shared frame reports one / 53 bytes. An exclusive
end fixture reaches two / 90 bytes, and heterogeneous composed chunks two / 80.
A retained 67,108,864-byte candidate plus a discarded 67,108,865-byte pre-roll
frame is rejected at 134,217,729 bytes under the unchanged 134,217,728-byte cap,
before the next packet or any partial result.

The additional invalid-PTS reproduction observed one obsolete frame at source
close before the cleanup correction and zero afterward. CPython-qualified weak
observers cover consecutive pre-roll, empty packets, exclusive end, early
selection, exhaustion, no-eligible and repeated-pre-roll chunks, file/tensor
transitions, explicit iterator close, invalid PTS, multi-frame rejection,
decoder/PNG/raw/wire failures and cancellation during pre-roll, between packets
and at chunk transitions. Owned containers/handles close; interruptions and
decoder errors propagate. Immediate destruction observations are qualified for
installed CPython, not promised on runtimes with different destruction timing.

Permanent logs: `actual-decoder-{before,after}.txt`, `reproduction.json`,
`r001-lifetime.txt`, `regression-focused.txt`. The focused actual-decoder run
passed **8/8**; the expected archived-source failure is recorded separately.
Historical evidence remains intact; original aggregate logs/manifests are also
preserved under `evidence/phase-01/corrections/historical/`.

### Output equivalence and regression qualification

`corrections/determinism.json` compares the authenticated archived implementation
with two current preparations in **12 cases**: file, VFR/nonzero origin,
trim/crop, tensor, composition, fixed-FPS file/tensor/VFR, trimmed composition
requiring pre-roll, high requested density on a slower source, rational source
rate, and rotation/crop with audio present. Targets, actual timestamps,
identities, PNG hashes, dimensions, frame/byte totals, effective density,
duplicate reduction and budget-reduction metadata match. Timings and retention
diagnostics are excluded from content equivalence.

Final aggregate commands are recorded in `regressions.json`:

- Installed-host Python: `-m unittest discover -s tests -t . -v` —
  **787 tests: 786 passed, 1 opt-in credential-manager skip, 0 failures/errors**.
- Frontend: all `tests/test_*.cjs` via `node --test --test-reporter=tap` —
  **119 passed, 0 failures/skips**.
- Source hashes were unchanged across the aggregate. This current-tree count,
  not an external archive's historical 120-test count, is authoritative; no
  existing test was removed.

The aggregate covers complete video preparation/sampling/configuration,
Model Config integration and structural compatibility, as well as existing
text/image generation, provider parameters, session inheritance, persistent
memory, Live stats, Debug Config and output contracts. It uses synthetic/local
responders, not live provider inference.

### Refreshed process-level resources

Same 2 ms isolated-process RSS methodology; all transmitted frames are 768×432.
The 720p sources are 1280×720; 4K is 3840×2160. Raw count peaks are **two**
for every row. Bytes below are application-retained decoded plane bytes, not RSS.
The trim fixtures are constructed as 40-frame, 4-FPS (10-second) raw files;
each supported `VideoFromFile` exposes a 2-second logical trimmed window.

| File workload | Logical duration s | Selected / decoded | Pre-roll / end discarded | Prep s | Max raw bytes | Additional RSS MiB | PNG bytes |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| Short FFV1 720p | 20 | 32 / 80 | Not separately counted | 0.879 | 7,372,800 | 11.88 | 58,598 |
| Longer FFV1 720p | 90 | 32 / 90 | Not separately counted | 0.909 | 7,372,800 | 11.87 | 58,598 |
| Long FFV1 720p | 300 | 32 / 150 | Not separately counted | 1.250 | 7,372,800 | 11.95 | 58,598 |
| Trimmed MPEG-4 720p | 2 | 4 / 14 | 5 / 1 | 0.053 | 2,764,800 | 9.83 | 8,629 |
| Two trimmed MPEG-4 chunks | 4 | 8 / 28 | 10 / 2 | 0.097 | 2,764,800 | 9.90 | 17,258 |
| FFV1 4K | 2 | 3 / 4 | Not separately counted | 0.376 | 66,355,200 | 70.96 | 4,999 |

See `corrections/resources.json` for exact bytes, baseline/peak RSS and timing
details. Historical additional RSS was 11.92 / 11.97 / 11.97 MiB for the
20/90/300-second files and 69.97 MiB for 4K. These are comparisons, not
thresholds; no RSS reduction is claimed. The unaffected 4K tensor case
(historical 104.93 MiB) was not rerun. A scalar-only packet observer confirms
actual pre-roll in the two new workloads; the initial scene-changing fixture
with zero pre-roll was rejected as qualification and replaced by a static
patterned GOP fixture. No limits were relaxed.

## R-002 — Evidence completeness

All three original screenshots were available in the intended permanent evidence
directory and readable as PNG. Their bytes and SHA-256 hashes exactly match the
original integrity manifest:

| Screenshot | Bytes | Original manifest match |
| --- | ---: | --- |
| `browser-config-sharing.png` | 52,236 | Yes |
| `browser-default-widgets.png` | 105,168 | Yes |
| `browser-library.png` | 54,722 | Yes |

Inspection of the actual existing `ComfyUI-LLMClient.zip` found none of them.
The local ignored `generate-repo-zip.bat` has an explicit `$rel -like '*.png'`
exclusion. It lists nonignored untracked files, so omission was not caused by
their untracked status or by Git ignore rules.

The screenshots are preserved, not regenerated. Existing installed-host browser
records establish their provenance; visual inspection and PNG verification
confirm their content/readability. No browser workflow was queued.
`corrections/screenshots.json` and `original-archive-investigation.json` record
the checks and archive/exporter hashes.

The documented narrow export in `tests/qualify_video_corrections.py archive`
retains general PNG exclusion with exactly three exceptions for these permanent
verification artifacts. It uses current Git-listed working-tree files, including
nonignored untracked files, and verifies actual ZIP contents against every
integrity-manifest hash. The old exporter is not silently modified.

The evidence verifier now rejects missing required entries or hash mismatches
instead of rebuilding a manifest that silently omits absent evidence. Explicit
`--refresh` updates qualification hashes while still requiring all previous
entries and the unchanged original screenshots.

Final strict integrity verification covers **212 current source hashes and
42 permanent evidence files**. The actual generated review ZIP contains all
three screenshots, every manifest entry and all regression-source hashes, with
matching bytes/hashes. No permanent evidence is Git-ignored.

## Independent review and final state

The focused independent read-only reviewer inspected the actual decoder and
nested generator chain, tests, accounting, cleanup, determinism/resources and
export/verifier code. It independently ran the eight actual-decoder tests and
strict evidence verifier, checked the actual ZIP's integrity and screenshot
presence, and reused the final aggregate/resource/determinism and per-entry ZIP
hash evidence. Verdict: **pass**, findings `[]`. See
`corrections/independent-review.md` for the exact evidence boundary and
limitations. No blocking or substantive finding remains.

Final Git state retains the ten pre-existing tracked modifications and all
Phase 1 untracked work, plus correction files. The index is empty; no file was
staged, committed, pushed, reverted or discarded. `git diff --check` passed.
Runtime/test hashes still match the final aggregate after review and
documentation-only completion.

Review archive:
`%LOCALAPPDATA%\Temp\opencode\phase-01-corrections-review.zip`.
The final repack is verified against the refreshed manifest, including this
review's permanent evidence; use this archive, not the old PNG-excluding ZIP.

## Installed-host boundary and limitations

Correction qualification uses fresh processes in the installed ComfyUI Python
environment with the actual supported `VideoInput` implementations. This loads
the corrected service directly and requires no restart of the running server.
It is **not** evidence that the already-running ComfyUI process reloaded backend
code. Phase 1 has no public Generate video-preparation workflow.

The application-retained frame count/plane bytes are separate from measured RSS.
Native codec buffers, allocations during `packet.decode()`, reformatting,
encoding temporaries and allocator behavior remain outside the raw-candidate
budget. Sampled RSS can miss brief peaks. Multi-frame packets remain unsupported
and fail closed; their transient allocation cannot be prevented by Python-level
accounting after decode returns. No total preparation-memory certification is
claimed. Native calls are interruptible only at surrounding checkpoints.

No staging, commit, push, host restart, inference request, installed-core edit,
resource-ceiling increase or Phase 2 integration is part of this correction.
