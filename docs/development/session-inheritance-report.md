# Generate session inheritance implementation report

> Historical implementation evidence. Instruction semantics in §7 are superseded
> by `automatic-session-continuity-report.md`: connected empty system prompts now
> inherit established instructions. The measurements below describe the original run.

Date: 2026-12-12. **Implemented and fixture-qualified.** Full live-provider,
GPU-resource and exhaustive installed-browser lifecycle certification is not
claimed. No Git staging, commit, push or destructive operation was performed.
The worktree was clean before this task.

## 1. Implementation summary

Generate now accepts one optional socket-only STRING `session` input and always
returns the updated canonical conversation on successful execution. Output names,
types and order remain `output`, `reasoning`, `session`, `stats`. The unified
direct/agent architecture and existing memory infrastructure remain in place.

## 2. Changed files and responsibilities

| Paths | Responsibility |
| --- | --- |
| `nodes/generate.py` | Socket, execution-local entry, promotion/eligible deltas, persistence coordination, metadata, fingerprint policy |
| `core/session_transport.py` | Canonical allowlisted snapshot, versioned authenticated transport, size/shape validation, turn IDs |
| `core/memory.py` | Saved-content digest and expected-revision checks inside existing transaction |
| `core/generation/direct.py`, `core/generation/agent.py` | Avoid obsolete request-transcript serialization for the public Generate path; preserve internal adapter defaults |
| `web/modules/sessions.mjs` | Pending/confirmed inherited display, read-only selection, local-owner preservation, graph/submission lifecycle |
| `web/modules/generate-layout.mjs` | Append missing session socket to restored workflows without shifting links |
| `web/modules/execution-status.mjs`, `tests/test_execution_status_ui.cjs` | Reserve rendering-only footer space during widget layout without enlarging flexible JSON fields or changing durable geometry |
| `tests/test_generate.py`, `tests/test_session_transport.py`, `tests/test_context_boundary.py` | Matrix/chains, projection/authorization, transport boundaries, compaction/accounting/failure regressions |
| `tests/test_file_host_compat.py`, `tests/test_timeouts.py` | Existing fixture compatibility with fresh Generate fingerprints and transport imports |
| `tests/test_generate_ui.cjs` | Inheritance display, routing, local restoration and socket restoration |
| `tests/test_session_examples.py` | API recipe links and typed slot contracts |
| `tests/check_session_http.py`, `tests/benchmark_session_transport.py` | Opt-in installed-host functional/repeated-run checks and isolated transport profiling |
| `tests/capability_fixtures.py`, `tests/run_workflow_http.py` | Test-only prompt-dependent pixels, deterministic responses, isolated session inspection/resource lifecycle |
| `tests/run_workflow_host.py`, `tests/check_execution_status_http.py`, `tests/check_real_execution_status.py` | Intentional output-format/cache-policy assertion migration |
| `examples/session-*-api.json`, `examples/README.md` | Five session recipes and usage requirements |
| `docs/context-and-memory.md`, `docs/nodes.md`, `docs/security.md`, `docs/agent-tools.md`, `docs/development/architecture.md`, `docs/development/testing.md`, this report | Behavior, migration, architecture, privacy and verification |

No production provider adapter, new public node, dependency, session-management
service or process-global snapshot registry was introduced. Existing context,
protocol, stats, execution-events, permissions and API session routes were reused.

## 3. Final transport representation

```json
{
  "version": 1,
  "entry": {
    "created_at": 1797088000.0,
    "messages": [],
    "runs": []
  },
  "provenance": {
    "persistent": false,
    "turns": [],
    "omitted": false
  },
  "signature": "<HMAC-SHA256>"
}
```

`entry` also carries applicable checkpoint, measured anchor, workflow-history
version and generation/agent compatibility signatures. Persistent provenance
adds the validated internal `identifier`, saved `revision` and saved-entry
`digest`; temporary turn records contain UUIDs and message/run index ranges,
not duplicated message payloads. Persistent files keep revision and deduplication
IDs separately as `_session_revision` and `_session_turn_ids`.

The process-local signing key never travels. Envelopes are opaque continuation
capabilities, invalidated by restart or modification. A restart requires upstream
re-execution, not a destructive saved-session migration. No clients, registries,
active grants, provider credentials or filesystem storage locations travel.
Conversation text can itself contain user-supplied sensitive content.

## 4. Memory combinations

| Chain | Execution history | Saved history |
| --- | --- | --- |
| OFF → OFF | Both turns | None |
| ON → OFF | Both turns, established identity retained | First only |
| OFF → ON | Saved target history, temporary prefix, current turn | Both turns plus existing target history |
| ON → ON | Both turns, first identity overrides local second selector | Both, once |
| ON → OFF → ON | All three turns | First and third only |

The same rule applies across longer chains. An entirely temporary prefix is
promoted exactly once by turn ID. Post-identity OFF turns remain execution-local.
Saved answers may refer to information from those omitted turns.

## 5. Persistence and revision strategy

Persistent continuation checks revision **and actual saved-content digest** under
the existing async file lock before inference/tools. It appends only eligible
turn deltas, never replaces saved history with the full transferred snapshot.
Stale branches fail instead of merging; deletion markers prevent resurrection.
Atomic replacement, creation timestamps, kind isolation and the existing storage
limit remain. Failures, cancellation, invalid structured output and failed
compaction do not publish partial sessions or replace the saved entry.
Earlier successful node commits are not rolled back.

## 6. Frontend behavior

Graph hints are marked pending. Successful routed runtime metadata confirms
persistent/temporary status and the timestamp label without transmitting history.
Inherited persistent selectors are read-only even with memory off; temporary
promotion keeps the local selector editable. Local hidden `sessions` values
are not overwritten by inheritance and restore on disconnect.

Runtime state stays outside serialization. Submission graph capture and
dependency epochs reject late results after relevant changes. Removal cleans
listeners; reattachment reinstalls routing. Non-Generate session sources remain
pending when their dependency provenance cannot be safely tracked. Their actual
runtime input is still validated by the backend.

## 7. Direct/Agent interoperability

Each Generate independently chooses its provider, model, current system
instructions, output settings and Agent Config. Canonical native tool exchanges
remain retained; direct mode projects them only in the outbound request.
Historical calls are not dispatched again. The current registry enforces
permissions even when inherited history contains earlier permissions or tools.
Prior system instructions remain run metadata, not a new active system prefix.

## 8. Caching decisions

Generate always returns a non-reusable fingerprint, including with fixed seeds.
Installed `execution.py` fingerprinting obtains constant inputs without the
dynamic prompt and supplies `None` for linked inputs. It cannot reliably detect
all session consumers of an otherwise disconnected root. Reusing that root's
temporary or persistent snapshot is unsafe for promotion and revision correctness.
Other ComfyUI nodes and provider prompt/KV caching remain independent.

Existing host tests initially failed because they asserted the former fixed-seed
cache policy. They now assert a fresh request/execution identity, not weaker or
removed generation assertions.

## 9. Context and accounting

The existing request preparation receives the inherited entry in all modes,
including memory-off. Existing compatibility invalidation, actual request
projection, compaction and usage anchors therefore apply. New tests exercise real
temporary-chain compaction, checkpoint reuse/invalidation, own-run statistics and
omitted-history checkpoint exclusion. Metadata referencing omitted temporary
history is conservatively excluded from saved entries. Canonical history is not
rewritten by compaction, and upstream inference totals are not imported.

## 10. Compatibility and migration

The public session STRING now contains an object, not a request-message array.
External parsers must migrate to `entry.messages`; they must not expect active
system prompts or request-only file/workflow/repair material there. Legacy arrays
are rejected as inheritance inputs, not trusted or silently converted.
No production frontend transcript parser was found. Existing installed-status
check scripts expecting arrays were updated. Internal direct/agent compatibility
entry points retain their prior transcript default.

Existing saved Generate entries load without destructive migration, and restored
workflows gain the new input without shifting existing links. Existing socket
connections stay STRING-compatible. Retired Chat/Agent architectures were not
restored. Storage remains unencrypted. Unloading resources does not erase session
data and does not promise provider KV-cache preservation.

## 11. Automated checks

| Command/check | Result |
| --- | --- |
| `C:\Users\ahmed\ComfyUI\venv\Scripts\python.exe -m unittest discover -s tests -q` | 648 run; 647 passed, one opt-in credential-manager skip; 47.838 s |
| `node --test tests/*.cjs` | 91 passed |
| `python -m compileall -q core nodes providers services tools tests api __init__.py config.py routes.py` | Passed |
| All 16 frontend source files through `node --input-type=module --check` | Passed |
| `git diff --check` | Passed |

Windows quoting broke the documented Python `-c` syntax-check one-liner; an
equivalent temporary Python script ran the same 16 source checks successfully.
No checks were disabled. The transport-limit regression tests the exact UTF-8
boundary with a reduced configured cap rather than allocating 128 MiB.

## 12. Installed-host and browser verification

All checks used the installed host at `C:\Users\ahmed\ComfyUI`, CPU-only, with
isolated temporary user/cache directories and loopback providers. Existing user
session directories were not used.

* `tests/check_session_http.py`: **102 queues / 248 generation requests**,
  including three expected stale/forged rejection queues. All four memory
  combinations, seven longer/mixed chains, four direct/agent combinations,
  writer/extraction/image/review/correction, stale siblings before inference,
  raw API continuation/replay/forgery, and repeated-run persistence passed.
* Resource case executed actual **LLM Unload** and **Free ComfyUI Models** nodes:
  writer → unload → extraction → deterministic image → free models → reviewer,
  with the session link bypassing those stages. The fixture recorded exactly
  generation → unload → generation, with inherited history and pixels intact.
* Existing installed executor: **26 scenarios / 34 requests**, passed.
* Existing workflow HTTP acceptance: **31 queues / 61 requests**, passed.
* Existing status HTTP acceptance: **eight principal scenarios**, fixed-seed
  fresh execution, failure/cancellation, two clients, headless operation and
  actual compaction passed.
* Playwright MCP with existing Chrome, isolated browser context: native session
  socket links, temporary/persistent confirmation, independent toggles,
  read-only behavior, local-owner restoration, workflow load and page reload,
  actual review request history/image/system instructions, downstream correction,
  continuous context events and temporary promotion passed.
* Actual `Comfy.Undo`/`Comfy.Redo` commands restored/disconnected the session link
  without changing the local selection. Opening a copied graph in a third native
  workflow tab isolated its local owner while retaining the original tab's owner.
* Twenty fixed-seed browser image-chain executions retained exactly **14,265
  workflow bytes** and stable node sizes: **400×544, 400×514, 400×568**.
  Generated answers, review text and inline images were absent from serialization.
* After the footer correction, another 20-run persistent-promotion image chain
  retained exactly **14,401 bytes** and **400×612, 400×514, 400×568** node sizes.
  At executions 1/5/10/20, the final selector ended at y=568 and the footer
  began at y=568, with no overlap or serialized geometry change.

Evidence: `artifacts/session-host.json`,
`artifacts/session-image-review-browser.png`,
`artifacts/execution-status-http.json`; focused MCP observations remain in the
session tooling logs. Runtime artifacts are intentionally ignored by Git.
Task-owned fixture processes and browser tabs are closed after verification;
no normal host workload was used or stopped.

## 13. Performance measurements

Five synthetic pack/unpack trials per size with `tracemalloc` enabled:

| History | Bytes | Median pack+unpack | Traced peak |
| --- | ---: | ---: | ---: |
| 1 text turn | 35,271 | 0.79 ms | 147,071 B |
| 5 text turns | 175,523 | 2.90 ms | 711,065 B |
| 10 text turns | 350,838 | 5.56 ms | 1,416,639 B |
| 20 text turns | 701,468 | 10.30 ms | 2,826,239 B |
| 1 multimodal turn | 118,720 | 1.53 ms | 491,296 B |
| 5 multimodal turns | 592,772 | 9.12 ms | 2,386,510 B |
| 10 multimodal turns | 1,185,337 | 18.13 ms | 4,762,661 B |
| 20 multimodal turns | 2,370,467 | 34.89 ms | 9,511,144 B |

Final installed-queue cumulative wall time over 20 executions: text temporary
**0.434 s**, text persistent **0.933 s**, image temporary **0.794 s**, image
persistent **3.277 s**. Saved message counts were respectively **0, 80, 0, 120**.
Each profile also checked executions 1, 5 and 10. These include mock transport,
file I/O and host work; they are not isolated session overhead.
`artifacts/session-transport-performance.json` contains transport-only values.
Windows CPU timer resolution yielded zero for some short samples, not proof of
zero CPU cost. These synthetic measurements do not certify live-provider
throughput, absence of OS-level leaks or full-capacity 128 MiB operation.

## 14. Independent review

An independent read-only reviewer examined architecture, canonical retention,
mixed provenance, CAS/persistence, ownership, caching, authorization, context,
frontend lifecycle and regressions. Initial disposition was blocked only on
missing runtime evidence, with no confirmed code findings. After the final
regression/host/browser/performance evidence and narrow source delta were supplied,
the reviewer returned **pass for fixture acceptance**. Subsequent visual inspection
found **R-001**, a flexible JSON editor consuming rendering-only footer space and
overlapping the lower controls after reload. A node-local widget-layout reservation
fixed it without changing normal computed/serialized size. The new regression,
91-test frontend suite and installed Chrome recheck passed; independent narrow-delta
review marked R-001 resolved with no new findings. No unresolved findings remain.
No full live-provider certification was asserted.

## 15. Remaining limitations

* No real-provider inference, actual diffusion quality, resident GPU/VRAM
  reclamation or real-provider throughput certification was performed.
* Installed-browser undo/redo and multiple-tab adversarial scenarios were not
  exhaustively exercised; related automated lifecycle coverage is not an
  exhaustive installed-host matrix.
* Arbitrary non-Generate STRING-source runtime identities remain UI-pending when
  dependency tracking cannot confirm them safely.
* Runtime envelope authentication intentionally expires on server restart.
* Stale persistent branches fail; automatic fork/merge UI is not implemented.
* Performance is synthetic and bounded to the stated histories, not a proof
  against every large multimodal allocation or third-party provider behavior.

These are certification/behavior qualifications, not unreported PASS results.
