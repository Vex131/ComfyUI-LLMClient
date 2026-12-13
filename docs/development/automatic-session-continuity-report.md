# Automatic session continuity correction

Date: 2026-12-13. **Implemented; automated, installed-host and bounded live Strata
continuity checks pass. Acceptance is blocked on the required live logging
performance evidence.** Unsupported provider
capabilities and real-provider throughput certification are not claimed.
No Git staging or commits, automatic service restarts, provider cache clearing,
or inference-server configuration changes are authorized or performed.

## 1. Implementation summary

The session socket continues the active conversation. Memory controls persistence,
not cache tracking. A connected empty system prompt inherits; a nonempty prompt
establishes or replaces custom instructions. Compatibility remains advisory.

## 2. Cache policy removal

Generate no longer exposes the selectable policy. The execution boundary accepts
and discards only the obsolete `cache_policy` keyword for legacy API callers.
Its value cannot disable tracking or require a cache hit. Unknown execution
keywords remain errors. The underlying signed continuation mechanism is retained.

## 3. Legacy workflow migration

`web/modules/generate-layout.mjs` restores named values and supported positional
layouts while discarding the recognized legacy trailing value. Type-validated
candidates cover canonical/image-labels-last, complete/omitted linked widget
values and null placeholders. Only values common to viable candidates are used
when ambiguous; missing/ambiguous fields use defaults and the raw save is retained
as migration metadata rather than guessing shifts.
Linked input slots are not renumbered. Current serialization contains no policy
widget. Values omitted entirely from ambiguous legacy positional saves cannot be
reconstructed; connected inputs and named values remain authoritative.

## 4. Effective system instruction representation

The authenticated canonical entry gains `instructions` version 2 with `custom`,
`operational`, `protocol`, and `effective` strings. The effective string must equal
their ordered concatenation; each string is limited to 1 MiB. Version 1 (without
the protocol component) remains accepted. `core/instructions.py` validates this
contract; `core/session_transport.py` applies it to authenticated inputs. Direct
and Agent capture stable leading instructions in their request-building paths,
not by copying the latest run record or a transient request.
No credentials, registry objects, authorization capabilities or physical KV tensors
are serialized. Existing HMAC authentication and transport limits remain.

## 5. System prompt inheritance rules

| Connection | Prompt | Custom instructions |
| --- | --- | --- |
| None | Empty | None |
| None | Supplied | Supplied |
| Session | Empty | Inherited |
| Session | Identical | Unchanged |
| Session | Different | Replaced |

The connected `system_prompt_input` still overrides the editor, including when its
value is empty. Legacy standalone persistent loading is not given new implicit
instruction inheritance. Run records remain historical, not the authoritative
active instruction source.

## 6. Hidden instruction audit and disposition

| Instruction | Disposition and purpose |
| --- | --- |
| Generic Agent role | Removed; the extension must not invent a behavioral role |
| Asset search | Relocated to tool descriptions; preserves metadata/untrusted-data safety |
| Workflow inspection | Tool description and request-local workflow context; not persistent custom instructions |
| Document search | Relocated from dynamic system text to `tools/features/documents.py`; evidence remains untrusted |
| JSON output | Included once as operational guidance by Direct/schema_messages; native enforcement, validation and repair preserved |
| JSON tool protocol | Required syntax retained for non-native calling, only for currently available tools |
| Agent iteration/finalization | Execution-local; must not leak into inherited canonical history |
| JSON repair/rejected attempts | Execution-local; not exported as active instructions or successful history |
| Context compaction | Execution-local summary request; canonical history preserved |
| Compacted-summary warning | Retained in checkpoint request views: summaries are untrusted and may be incomplete; not custom system instructions |
| Full-document/file reference wrapper | Retained as request-local untrusted reference data; filenames/contents cannot become authoritative instructions |
| Workflow facts | Current request only; not stored as persistent system instructions |
| Workflow security/historical-inspection guidance | Retained request-locally when current or historical inspection requires it; earlier runs are not current facts |
| Native tool history projection markers | Retained only in outbound text projections; explicitly data, not instructions, and never a new tool invocation |
| Tool permission events | Current registry remains authoritative; inherited history cannot grant access |

Source anchors: `tools/features/{search_assets,workflow,documents}.py` contain the
tool guidance; the same definitions feed schemas, discovery and details.
`core/agent/engine.py` owns JSON tool syntax (`_react_messages`), JSON schema
guidance (`schema_messages`), budget finalization and repair. The generic role
and obsolete registration-level system guidance were removed from
`core/generation/agent.py` and `tools/registration.py`. Context summary instructions
remain in `core/context.py`; workflow security/inspection context remains in
`core/workflow/context.py`. No security control is replaced by a prompt.
`core/context.py` also retains the untrusted summary/file wrappers;
`engine.project_native_history` retains the corresponding historical tool-data
markers. These representation-only additions do not become custom instructions.

Text JSON guidance is retained even with native structured output because generic
OpenAI-compatible enforcement can reject/fall back and Agent intermediate/final
representations differ. Local validation and the existing repair/failure rules
remain authoritative. Guidance is not recursively inherited: each node inherits
the custom component and reconciles current schema/protocol exactly once.

## 7. Agent Config compatibility

Every node chooses its own Direct/Agent mode and current authorization. Sampling,
memory and iteration budget alone must not invalidate an otherwise identical
provider-facing prefix. Tool schemas, protocol, reasoning and structured output
are compared at the request boundary. Agent/multiple-request physical continuity
remains conservatively unverified. Version-3 continuation descriptors contain
bounded keyed digests for model, tool representation, format, reasoning and system
components; versions 1/2 remain parseable. Mode alone is absent from the new
configuration hash. Missing lifecycle evidence is unavailable, not confirmed
eviction; an observed changed epoch is `provider_lifecycle_changed`.

## 8. Automatic continuation and fallback

Known incompatibility invalidates the advisory boundary, not canonical history.
The current valid request proceeds without cache clearing or a cache-miss retry.
Provider-measured reuse, confirmed zero cached input, structural incompatibility
and unavailable evidence remain distinct. A new safe Direct boundary is exported
after successful single-request generation.

## 9. Memory and instruction provenance

OFF/OFF stays temporary; OFF/ON promotes eligible temporary history; ON/OFF keeps
the identity but does not write the downstream turn; ON/ON appends revision-safely.
ON/OFF/ON retains all active turns while storing only eligible turns. A temporary
instruction replacement travels downstream without writing storage. A subsequent
successful ON turn records its active instructions durably, even if the
intermediate OFF turn itself is omitted. Metadata referencing omitted history
must not be stored as though that history were present.

## 10. Context management

Instruction resolution precedes compatibility signatures and context planning.
Explicit changes discard incompatible checkpoints/anchors. Canonical history,
capacity enforcement, compaction, measured accounting and safe promotion remain.
Cached tokens still occupy the context window. No compaction is suppressed to
improve cache measurements.

## 11. Console logging implementation

The existing execution-local `Reporter` logs lifecycle events and the same
`RunStats` accounting used by node output. INFO covers start, inheritance, context
processing, first token, compaction, completed tools, completion and durable
commit. WARNING covers known incompatibility and provider-measured zero cached
input; ERROR covers genuine failure; interruption is INFO.

Each log has a bounded node label and eight-character execution correlation ID.
Headless executions also receive a reporter without WebSocket delivery. Nested
tracking reuses the current reporter. No new subscriptions or background logging
threads are created. DEBUG progress is checked only on existing streaming updates
and emitted at most once every ten seconds; no per-chunk log is emitted.

## 12. Logging privacy and performance

No prompt, response, reasoning, image, complete arguments/results, session envelope
or raw descriptor is logged. Provider URLs are reduced to hostnames; public
identity labels are bounded and control characters removed. Arbitrary provider
error text and arbitrary cache-reason strings are never printed.

Final summaries reuse existing accounting, including compatible provider cache
measurements, without extra tokenization or provider requests. Unknown metrics
remain N/A; estimates retain their marker. Headless logging does not feed an
additional streaming token estimator.

`tests/benchmark_inference_logging.py` measures bounded synthetic reporter CPU
cost with logging hooks suppressed, INFO, and DEBUG separately. Final measured
results (15 trials, 10,000 synthetic headless chunks each): hooks-suppressed
baseline 4.172 ms, INFO 4.502 ms (+0.330 ms), DEBUG 5.434 ms (+1.262 ms), including
ten simulated periodic DEBUG opportunities per trial. Artifact:
`artifacts/inference-logging-performance.json`. This is not real-provider throughput or console/disk-latency
certification, and cannot establish the 2% live-throughput requirement.

A separate real-provider comparison completed 18 measured requests plus warmup
with 2,048 output tokens and all six baseline/INFO/DEBUG ordering permutations.
The same client/RunStats ran without a Reporter for the pre-logging headless
baseline; the other modes used their actual reporters with an own-process file
handler. Aggregate decode throughput was 262.31 / 251.82 / 256.49 tok/s:
INFO **−4.00%**, DEBUG **−2.22%** versus baseline. Synchronous event handling
occupied at most 0.110% of decode time. Output hashes differed despite identical
inputs, seed and counts; runs were too short to prove periodic DEBUG behavior.
These observations **do not meet or establish** the ≤2% criterion and do not
isolate logging from model-output/scheduling variability. Evidence:
`artifacts/inference-logging-live.json`.

A stricter 4,096-token native-schema fixed-output attempt stopped during warmup:
the provider stream produced no usage record, and the initial script raised
`AttributeError: 'NoneType' object has no attribute 'get'`. No comparable trials
were obtained. The script now records an explicit blocked outcome for missing
warmup usage rather than that exception; this diagnostic-only change was compiled,
not rerun against the provider. The failed attempt's managed job is
`e27e81d3-987e-44ca-a8f6-c2d07ded0b38`. No cause or native-schema capability
conclusion is inferred from missing usage. **The performance requirement remains
unverified.** No host/server configuration was changed.

## 13. Automated regression results

| Command | Result |
| --- | --- |
| `C:\Users\ahmed\ComfyUI\venv\Scripts\python.exe -m unittest discover -s tests -q` | 685 run; OK, one credential-manager opt-in skip; 37.390 s |
| `node --test tests/*.cjs` | 98 passed after R-001 migration fix |
| Python `compileall` across source and tests | Passed |
| Frontend source syntax | 16 files passed; changed migration also parsed by final Node aggregate |
| `git diff --check` | Passed; CRLF conversion warnings only |

The frontend aggregate initially caught an obsolete test expecting `disabled` to
remain a current cache status. It now verifies that obsolete status becomes
unknown and separately preserves reason sanitization. The final migration-expanded
aggregate has 98 passing tests. No
unrelated tests were removed or weakened. HTTP fixture tests check actual
leading messages, inherited/replaced instructions, all modes, legacy policy
values, model changes, measured misses and exactly one request per ordinary turn.

## 14. Installed-host verification after restart

After full suites and the resolved R-001 review finding, the actual question tool
asked the required restart question. The user chose **Restarted — continue
verification**. No process was automatically stopped/restarted.

At `http://127.0.0.1:8189`, `/object_info/LLMGenerate` excluded the policy from
every input category and preserved the session STRING socket and four outputs.
The queue was empty. The served migration/status/session module bytes matched
the working files exactly (SHA-256 values in
`artifacts/automatic-session-continuity-host.json`).
Chrome in an isolated context independently loaded those modules and both
LLMClient extensions.

Native browser node configure/serialize exercised **12 positional migration cases**:
all three values, both layout orders, full/omitted early converted reasoning
widgets, retained session/reasoning links and reloads. Named values remained
authoritative. The initial synthetic migration attempt mistakenly retained the
host's named defaults while changing only positional values; it correctly restored
the names. Removing those named overrides for positional-only cases passed.

The real-model image workflow used the shared instruction/schema from the example:
WRITE → stock 64×64 EmptyImage → REVIEW → CORRECT. B/C editors stayed empty,
all six canonical messages and the image survived, and final JSON had
`positive`, `negative`, `review` with nonempty corrected prompts. This proves
conversation/image continuity, not diffusion quality. Actual live footer draws
retained context/capacity, output/speed and measured cache rows; serialization
geometry remained unchanged. A second queue through normal `graphToPrompt`
capture confirmed B/C **Temporary session** labels and policy-free serialization.
Only six disposable nodes were removed; the ten preexisting nodes remained.
The owned browser tab was closed.

Evidence: `artifacts/automatic-session-continuity-browser-{migration,image,repeat,cleanup}.json`.
This is bounded native configure/serialization and repeated execution coverage,
not an exhaustive full-page/tab/undo lifecycle matrix.

The actual installed console emitted one start/first-token/completion per
observed image execution, six lines each. Known replacement and Agent changes
and durable commits were observed. No synthetic prompt, image data or response
payload appeared in those correlated console lines.
Evidence: `artifacts/automatic-session-continuity-console.json`, with log line
anchors in `C:\Users\ahmed\ComfyUI\user\comfyui_8189.log`.

## 15. Live Strata cache-reuse measurements

The updated opt-in benchmark leaves the downstream system prompt empty, uses
distinct native/chained nonces, and assesses actual provider cache counts using
the existing conservative eligible-prefix lower bound. Authenticated runtime
properties report **Strata 0.1.77**, model
`qwen4-35b-a3b-ud-q6_k_xl-ple-bf16`; health reports image support and 262,144
context capacity. Capacity is not a maximum-context certification.

| Eligible inherited input | Downstream input | Provider cached | New | Eligible reuse lower bound | Native lower bound | TTFT | Provider prompt time |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4,881 | 4,903 | 4,882 | 21 | **99.5698%** | 99.5697% | 0.0950 s | 79.1 ms |
| 19,341 | 19,363 | 19,342 | 21 | **99.8914%** | 99.8914% | 0.0914 s | 73.3 ms |

Both native initial requests reported zero cached input. The lower bound is
`max(0, cached - (downstream_input - eligible_input)) / eligible_input`; it does
not assign every measured cached token to the inherited portion. Both trials
exceed 95% and match the prior approximately 99% result. These are prompt/KV
accounting fields, not MoE expert-cache metrics.

Command (exit 0, 26 s):

```text
C:\Users\ahmed\ComfyUI\venv\Scripts\python.exe tests/qualify_session_continuity.py --host http://127.0.0.1:8189 --provider http://100.84.76.75:18086/v1 --model qwen4-35b-a3b-ud-q6_k_xl-ple-bf16 --targets 4096 16384 --extended --session-dir C:\Users\ahmed\ComfyUI\user\llmclient\sessions --artifact artifacts/automatic-session-continuity-live.json
```

An earlier run also passed both primary reuse trials but stopped at a behavioral
replacement assertion because its latest user directive still said “Reply OK”
while the replacement system said NEW. The model returned OK despite the
correct replaced metadata and a fully reprocessed request. The test was corrected
to ask for the active system's answer without that contradictory user directive;
the NEW assertions were retained and passed. No backend changes or additional
restart were needed. No physical-cache issue was hidden by relaxing an assertion.

## 16. Explicit system replacement

The four-node live sequence preserved 2/4/6/8 canonical messages and
A/A/B/B custom instructions. C obeyed NEW, logged the specific replacement warning
and completed despite structural incompatibility. C reported **19,401 input,
0 cached, 19,401 new**. D left its system editor empty, obeyed NEW and reported
**19,434 input, 19,402 cached, 32 new**. The zero measurement does not assert
physical eviction; it demonstrates this request's accounting.

## 17. Agent Config transitions

All four Direct/Agent mode combinations passed live with current tools disabled.
In the four-Agent configuration sequence, an iteration-only change remained
unavailable/unverified rather than invalidated; changing authorized asset tools
and then protocol/tool configuration emitted `agent_configuration_changed` and
continued successfully. Custom instructions remained inherited, and no Agent
descriptor falsely claimed a verified physical boundary. Live tools were not
requested for this evidence; current authorization, historical non-dispatch and
necessary JSON protocol behavior have HTTP/registry fixture regressions.

The live memory matrix OFF/OFF, OFF/ON, ON/OFF, ON/ON and ON/OFF/ON retained
4/4/4/4/6 active messages with respectively none/4/2/4/4 saved messages. Saved
identity matched the first ON node; live descriptors stayed out of files.
Only invocation-created identities were inspected and cleaned through the
existing session API. Temporary instruction provenance itself is covered by
the dedicated automated persistence tests, not a separate live storage trial.
Legacy API values `prefer`, `require`, `disabled` each executed successfully and
exported automatic boundaries on the restarted host.

## 18. Independent review

Independent read-only review examined migration, instruction metadata and actual
requests, hidden guidance, authorization, persistence/context provenance, signed
transport, privacy, overhead and regressions. It reused the aggregate evidence.

**R-001 (major):** an early converted widget omitted from positional values could
shift the fixed-index layout discriminator and silently misassign later values,
including assigning a policy string to `image_labels`. Corrected with validated
candidate-layout resolution and regressions for early/multiple converted widgets,
omitted values, null placeholders, both layout orders, all policy values and
reloads. The independent reviewer rechecked this delta and returned **pass for
code-fixture acceptance**, marking R-001 resolved with no remaining findings.
Final installed/live evidence review supported the bounded continuity, host,
migration, replacement, memory, mode and console observations, with R-001 resolved.
It returned **blocked** solely because the synthetic logging benchmark cannot
establish the requested ≤2% real-provider throughput overhead. This is missing
evidence, not a measured regression. The subsequent real-provider comparison and
failed fixed-output attempt are recorded in §12; neither closes that requirement.
`tests/benchmark_inference_logging_live.py` changes only its own process logging
and never reconfigures the installed host/server.

## 19. Remaining limitations and blockers

The required ≤2% live logging throughput evidence is outstanding. Final acceptance
is **blocked/partial**, despite passing bounded continuity checks.
Unsupported atomic retention, physical unload/restore, model-server configuration,
maximum-context and multimodal physical-cache certification are not prerequisites
for ordinary best-effort generation and are not claimed. The synthetic logging
measurements do not certify ≤2% real-provider throughput overhead. Live timings
are bounded trials, not latency distributions or isolation from every external
provider workload. Exhaustive browser lifecycle and standalone legacy-session
live-storage matrices were not repeated; their regression coverage is not such
certification.
