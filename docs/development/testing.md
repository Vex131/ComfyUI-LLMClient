# Testing and verification

Use offline regression fixtures by default. The ordinary suite should not
contact a live generation provider, download models, restart ComfyUI, unload
models or mutate user workflows. Credential-vault integration is explicitly
opt-in.

## Local developer checks

Run from the repository root with the Python environment used for development:

```text
python -m unittest discover -s tests -q
node --test tests/*.cjs
python -m compileall -q core nodes providers services tools tests api __init__.py config.py routes.py
```

The first command runs Python unit/regression tests, including architecture,
context, authorization, persistence and document fixtures. The Node command
runs frontend behavior tests. `compileall` checks Python syntax over the listed
source/test paths; it is not a type checker. For a focused test, use unittest's
module path, for example:

```text
python -m unittest tests.test_architecture -q
python -m unittest tests.test_context_corrections -q
python -m unittest tests.test_rag -q
```

The Windows Credential Manager test is opt-in via
`COMFYUI_LLMCLIENT_RUN_CREDMAN`; ordinary runs skip it unless explicitly enabled.
Do not set that flag casually on a host with real credentials: it exercises the
platform credential store. No secrets should be printed or committed.

To syntax-check all ten frontend sources (including the ES-module entry point),
feed each file to Node in module mode. Run from the repository root:

```text
python -c "import pathlib,subprocess; files=[pathlib.Path('web/llmclient.js'),*pathlib.Path('web/modules').glob('*.mjs')]; [subprocess.run(['node','--input-type=module','--check'],input=p.read_text(encoding='utf-8'),text=True,check=True) for p in files]; print(f'{len(files)} frontend files: syntax OK')"
```

Frontend behavior still requires the Node suite; syntax checks alone do not
validate registration, serialization or workflow compatibility. To check patch
whitespace without changing the index, run both commands:

```text
git diff --check
git diff --cached --check
```

## Focused coverage by contract

| Change area | Relevant offline coverage |
| --- | --- |
| Module identity, API paths, public node registration/order | `tests/test_architecture.py` |
| Measured usage anchors, estimate provenance, cache/reasoning breakdowns, attachments and compaction | `tests/test_context.py`, `tests/test_context_corrections.py` |
| Active Agent call/result recovery, permission policy, cancellation and no repeated side effects | `tests/test_agent.py`, `tests/test_agent_policy.py`, `tests/test_timeouts.py` |
| Sessions/checkpoints and migration | `tests/test_memory.py`, `tests/test_settings_migration.py` |
| Extraction caps, links, PDF page attribution, malformed/encrypted/unsupported files, index freshness and CPU executor | `tests/test_rag.py`, `tests/test_document_cpu_executor.py`, `tests/test_file_integration.py` |
| Credential-store selection and masked handling | `tests/test_credstore.py` |
| Workflow/API/node serialized compatibility | `tests/test_file_host_compat.py`, `tests/test_workflow_frontend.py`, `tests/test_file_examples.py` |

Use fixtures/mocks for provider usage and genuine overflow response contracts.
They prove classification/recovery behavior, not a live provider's precise
capacity. A provider endpoint returning success does not certify multimodal
tokenization or absence of silent context shifting.

## Opt-in installed-host fixtures

These fixtures are separate from the portable offline unit suite. Use a
disposable ComfyUI installation/worktree with no active user workload and only
synthetic prompts and data. Neither fixture contacts a real generation provider
or loads diffusion weights; they use an ephemeral loopback mock provider. Do not
point a normal ComfyUI instance, user profile, credentials store, provider or
active queue at these scripts. A test instance can expose unauthenticated
ComfyUI routes: bind only to loopback, isolate its user/cache directories, and
stop it explicitly when authorized. They are opt-in acceptance tools, not
commands to run as part of ordinary docs verification.

The actual executor fixture uses the ComfyUI Python environment and checks host
node schema/execution compatibility without browser or HTTP queue:

```text
python tests/run_workflow_host.py --comfy-root PATH_TO_DISPOSABLE_COMFYUI
```

The HTTP fixture runs an isolated host/provider at `127.0.0.1` with a temporary
user directory; start it in one terminal:

```text
python tests/run_workflow_http.py --comfy-root PATH_TO_DISPOSABLE_COMFYUI --port 8190
```

Then run its affected browser/queue acceptance in another terminal:

```text
python tests/check_workflow_http.py --base http://127.0.0.1:8190
```

It covers queued executions, serialized workflow metadata, registration and
tool modes, policy revocation, and workflow snapshots. It does not exercise a
real LLM, diffusion generation, cross-machine upload or genuine provider
overflow. Preserve evidence only when it contains synthetic/sanitized values.

## Outstanding installed-host acceptance

After an explicitly authorized ComfyUI restart has loaded the changed Python,
use disposable sessions and synthetic files. Record source identity,
provider/model, device, request counts and sanitized outcomes. Do not record
credentials, private source text or full image bodies. Do not disturb an active
queue or change model/provider configuration just to force a failure.

1. **Estimate is not rejection:** with Context Management disconnected, disabled
   and enabled, submit a complete synthetic attachment whose approximate count
   exceeds a positive target but which the safe provider accepts. Verify the
   captured outbound request contains the complete content, succeeds on a first
   request without an anchor, and retains explicit output settings.
2. **Usage provenance:** complete a request, add a user turn and Agent tool
   results, and compare completed prompt usage with next-request planning.
   Check measured prefix plus estimated suffix; no double-counted assistant,
   cache or discarded reasoning. Exercise absent/partial usage in fixtures;
   unknown context/output must not become invented headroom or utilization.
3. **Anchor invalidation:** independently change provider/model, system
   instructions, tool schema/strategy, workflow context, file and image. Confirm
   incompatible anchors are not reused. Removing/replacing transient files must
   preserve a compatible checkpoint and must not accumulate raw attachment text
   in session history.
4. **Compaction and genuine overflow:** with older complete turns and a current
   file/image, verify proactive compaction preserves all mandatory current
   content. A deterministic captured provider response can test exactly one
   meaningful reduction/retry and failure after a second rejection. Genuine
   provider overflow is a separate authorized environmental check; never send
   an enormous request to a loaded large model or alter provider configuration
   merely to obtain it.
5. **Active Agent side effects:** complete a synthetic tool call before the next
   generation overflows. Verify recovery includes call/result and dispatches the
   tool once. Cancellation, summary failure/overflow and recovery failure must
   leave persistent session state unchanged.
6. **Tolerant extraction:** use synthetic long PDF pages including a
   non-extractable page 77 followed by readable pages, plus readable, scanned,
   encrypted, malformed and unsupported files. Check complete available text,
   original page attribution, coverage notice and no fabricated OCR. A selected
   unreadable file fails; mixed readable directories continue; unusable
   directories fail; old-policy indexes are not reused.
7. **CPU lifecycle:** repeat equivalent CPU index/search work across actual
   ComfyUI execution boundaries; record warmup and repeated RSS/private-memory,
   thread/handle and latency curves, plus failure, cancellation, concurrency
   and source-change behavior. Confirm direct mode does not initialize
   embeddings and keep GPU acceptance separate; only run a focused GPU smoke
   check if the final change affects GPU behavior.

Still separate: **cross-machine upload** requires a genuinely separate
controlled computer; a second local browser context is insufficient.
**Genuine real-provider overflow** requires a safe, authorized provider test;
fixtures prove error classification/recovery only. **Native allocation
attribution** is unresolved: dead Python model references do not prove bounded
native memory. Successful response does not prove unknown backend retention or
absence of silent context shifting.

## Preserved verification evidence and boundaries

The final recorded measurement-first run reported **440 Python tests run: 439
passed, one opt-in skip, zero failures; 46 frontend tests passed**. Python
compilation, all ten frontend syntax checks via the module-mode driver,
architecture regressions, and staged and unstaged whitespace checks were
reported passing. An independent read-only review passed after three findings
were repaired and rechecked. The earlier 395-test/46-frontend result was
superseded for that correction. The exact tested commit/source snapshot was not
recorded; the report associated these results with an uncommitted correction
source and a measurement-first run.

These historical results do not certify the current checkout or a running
ComfyUI process. The recorded `f8e6b56b4b6c5bc3776662f703812301d99108e0`
identifies the checkout observed during the documentation audit only; it is not
established as the tested baseline. Installed-host changed-Python behavior
remains pending the controlled acceptance above. Do not perform a restart or
live check without authorization.

Native-memory evidence is an isolated 64-cycle controlled comparison, not a
portable regression command or proof of native allocator attribution. Harnesses
and sanitized curves remain outside the repository in the managed evidence
bundle `ComfyUI-LLMClient-docs-20261126-020258/native-memory-evidence/`.
The bundle contains `cpu_compare_scoped.py`, `cpu_curve_scoped.py`,
`cpu_curve_summary.py`, `continuation/cpu-curve-per.json`, and
`continuation/cpu-curve-reuse.json` (no nested `llmchk` directory).
`docs/development/architecture.md` summarizes comparable measurements and
cautions. Reproduction depends on the existing host installation and local
model; do not invent a generic command or rerun against a live host as part of
ordinary tests.
