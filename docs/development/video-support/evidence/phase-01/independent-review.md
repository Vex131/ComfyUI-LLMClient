# Independent Phase 1 review and resolution

Reviewer: independent read-only reviewer agent, direct source inspection.
Worktree base HEAD: `cbc4cd1931e0ebfbc83b5c1c01f5e6cae9859848`.
The implementation was unstaged/untracked; HEAD alone does not identify the
reviewed implementation. Final source hashes are in `regressions.json`.

## Scope and initial result

The review covered the four Phase 0 amendments, append-only node/config contracts,
strict validation, shared-object isolation, structural/provider separation,
source classification/materialization avoidance, logical sampling/transforms,
resource and byte budgets, immutable output, cancellation/ownership, fixture and
RSS evidence, regression coverage and the Phase 1 boundary.

Reviewer independently ran:

```text
host-python -m unittest tests.test_generate.GenerateTests.test_schema_and_canonical_ownership tests.test_video_config tests.test_video_preparation tests.test_video_sampling -v
```

Result: 39 passed, zero skipped. Initial verdict: `changes_required`.

| Finding | Severity | Direct source evidence | Resolution |
| --- | --- | --- | --- |
| Review R-001 | Major | `services/video_sampling.py` retained `selected`; the outer preparation loop retained `candidate` while decoding advanced. Two-candidate accounting could undercount actual live frames. | Explicitly release both stale references before advancing; WeakSet regression observes actual object lifetimes over sparse targets, ≤2 live source objects, 80 candidate bytes and zero remaining references after return. |
| Review R-002 | Major | Tensor preparation ignored the host components color-space setting and could interpret HDR samples as SDR PNG values. | Reject HDR and HDR PQ at classified components inspection, before transfer/conversion; actual host instances exercise both settings. |

These are Phase 1 review identifiers, separate from identically numbered Phase 0
contract-amendment identifiers.

## Focused independent recheck

Reviewer directly inspected the fix delta and independently ran:

```text
host-python -m unittest tests.test_video_preparation.VideoPreparationTests.test_actual_live_decoded_frames_never_exceed_two tests.test_video_preparation.VideoPreparationTests.test_hdr_tensor_color_rejected_before_transfer tests.test_video_sampling -v
```

Result: 9 passed, zero skipped. Verdict: `pass`, findings `[]`.
No blocking or substantive findings remain from this review.

The lifetime regression initially used a recording mock encoder that itself
retained arguments; replacing that test instrument with a nonrecording callable
removed the measurement artifact without weakening its ≤2 lifetime assertion.

## Separate final gates

After the fixes, root refreshed resource measurements and determinism results,
then ran the complete aggregate: Python 772 passed / 1 opt-in skip / 0 failures
or errors; frontend 119 passed / 0 failures or skips. Source hashes stayed
unchanged during that aggregate.

This review does not claim certified native-memory peaks or universal codec
support. Multi-frame packets, unqualified HDR transforms and unusable duration
metadata fail closed. Installed-host/browser acceptance follows the mandatory
user-confirmed restart and remains a separate gate.
