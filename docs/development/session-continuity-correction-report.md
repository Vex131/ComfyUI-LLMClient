# Session continuity correction report

> Historical evidence from the earlier correction. The selectable policy and
> repeated downstream system-prompt configuration described below are retired;
> see `automatic-session-continuity-report.md` for current automatic behavior.
> Historical measurements and restart observations are not current-host evidence.

Date: 2026-12-12. **Corrections implemented; bounded Strata live reuse passes.
Overall acceptance remains partial for the limitations below.**
The original session-inheritance implementation was already staged. Corrections
are kept separately in the working tree; no staging, commit, push or destructive
Git action is authorized or performed.

## 1. Executive summary

R-001 corrects pending inheritance/fallback selection through intermediary nodes.
R-002 preserves compatible context metadata during complete empty-target
promotion. R-003 adds bounded live prefix tracking and truthful provider cache
accounting through the existing signed session sockets. Physical provider reuse
requires separate live evidence; automated fixtures alone do not resolve R-003.

**Conversation continuity does not automatically guarantee physical
inference-state continuity.**

## 2. R-001 implementation and verification

`web/modules/sessions.mjs` preserves a valid independent selector, traverses
recognized reroute/exact STRING-preview chains, and leaves arbitrary producers
pending without guessing their identity. Memory-enabled pending nodes can choose
a labeled fallback target. Persistent runtime identity overrides the fallback
without overwriting it. Disconnect restores the independent selection. Reroute
rewiring invalidates stale display and queued results.

Headless execution creates a fresh target if local selection is omitted;
malformed nonempty IDs still fail existing validation. Signed runtime identity,
not frontend graph inspection, governs persistence.

Focused frontend: `node --test tests/test_generate_ui.cjs`: 19 passed, including
root's exact-preview-chain delta. Focused installed-browser evidence is in §18;
the complete lifecycle matrix remains unqualified.

## 3. R-002 implementation and verification

Complete temporary history promoted into a previously empty destination retains
checkpoint, measured anchor, generation/Agent/JSON compatibility and workflow
metadata. The destination creation time remains its own. Normal receiving-request
validation runs afterward; inherited metadata is not implicitly trusted.

Nonempty destination history remains canonical and eligible turns append once;
metadata for the combined history is conservatively invalidated. ON → OFF → ON
retains the temporary turn in active history but excludes it and corresponding
metadata from persistent files.

`tests/test_session_promotion.py`, `tests/test_context_boundary.py` and
`tests/test_session_examples.py`: 20 tests passed together. The real fixture
compactor reuses its checkpoint on promotion without another summary request.
These are deterministic provider fixtures, not physical KV measurements.

## 4. R-003 architecture

`core/continuation.py` observes provider-facing requests through the shared
transport, using execution-local state and a bounded signed descriptor. Canonical
history and existing context metadata remain separate. No parallel session store,
cache node, second output, raw KV serialization or unbounded conversation registry
is introduced.

## 5. Provider capabilities and authoritative references

The following upstream contracts are capability research, not installed-version
certification:

| Provider | Supported evidence/limitations |
| --- | --- |
| Strata | Automatic resident/checkpoint prefix reuse; Chat Completions upstream reports inclusive `prompt_tokens` and `prompt_tokens_details.cached_tokens`. Exact token-and-picture compatibility and configured budgets matter. Expert-cache hits are unrelated. Prefix pinning hints are not atomic cache-only guarantees. Unload clears engine/cache state. |
| llama.cpp | Automatic prompt-prefix caching and documented slot mechanisms; `timings.cache_n`/`prompt_n` have provider-specific meanings. No slot is allocated, saved, erased or overwritten by this correction. Router unload is not cache-preserving certification. |
| NInfer | Upstream documents prefix reuse and `input_tokens_details.cached_tokens`; installed version/accounting equivalence remain unknown. No native continuation/restore capability is invented. |
| vLLM | APC depends on server configuration; cache blocks may be evicted. Existing sleep/wake integration resets prefix cache and does not establish cache restoration. |
| Generic | Unknown stays unknown. Standard payloads are preserved; no undocumented provider-specific fields are sent. |

References:

* [Strata HTTP conversion and usage](https://github.com/niko1221/strata/blob/main/terminal/serve/server.py).
* [Strata cache configuration, token/picture matching and vision](https://github.com/niko1221/strata/blob/main/docs/DETAILS.md).
* [Strata resident hybrid-engine prefix protocol](https://github.com/niko1221/strata/blob/main/engine/src/q4lite/q4_serve.hpp).
* [llama.cpp server contract](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md).
* [llama.cpp timing implementation](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/server-common.cpp).
* [NInfer serving API](https://github.com/iamwavecut/ninfer-all/blob/master/docs/serving.md).
* [vLLM APC](https://github.com/vllm-project/vllm/blob/main/docs/features/automatic_prefix_caching.md),
  [sleep](https://github.com/vllm-project/vllm/blob/main/docs/features/sleep_mode.md)
  and [metrics](https://github.com/vllm-project/vllm/blob/main/docs/design/metrics.md).

Read-only installed health at port 18086 reports Strata, loaded
`qwen4-35b-a3b-ud-q6_k_xl-ple-bf16`, Qwen4, images enabled and 262,144 context.
Unauthenticated properties/models require authentication; version/openapi endpoints
do not identify a build. Python/3.13.7 in an HTTP header is not a Strata version.
Subsequent authenticated `/props` reports **engine_version 0.1.77** and service
`strata`. Exact source build, active cache settings and quantization internals
remain unverified.

## 6. Session transport contract

Existing version-1 signed envelopes remain accepted. The optional live descriptor
is allowlisted and validated inside the authenticated entry. Absence means no
known live boundary, not an invalid canonical conversation. Old code that does not
recognize the optional descriptor must re-execute upstream after upgrading; no
durable session-file migration is required. Process restart invalidates runtime
signatures as before.

Live fields contain keyed identity/configuration/prefix digests, bounded counts
and observed epoch information, not credentials or request histories. They are
excluded from persistent memory.

## 7. Request prefixes and instruction handling

Compare actual outbound representation, not message counts alone. A structural
match is unverified token compatibility. System, tools, response-format guidance,
reasoning, historical calls/results and images can affect the prefix. Sampling
temperature, seed and output length alone do not invalidate it.

No automatic system-to-user conversion or obsolete-system retention is used.
Changed leading instructions stay authoritative and invalidate structural
continuity. The updated image recipe explicitly defines all stages in a stable
system instruction, with stage selection in new user messages and identical JSON
guidance; this is a deliberate application contract, not an authority-equivalent
replacement for distinct system policies.

## 8. Direct/Agent compatibility

All four combinations preserve canonical history and current tool authorization.
Request projection or added/removed schemas may lose provider-prefix compatibility.
Rejected output and request-only repair/finalization content are not reintroduced
to improve caching. Completed-boundary descriptor coverage is fixture-qualified
only to the extent recorded by the final tests below.

## 9. Continuation policy

`prefer` defaults to best-effort compatible automatic reuse with truthful status.
`require` rejects before generation: no adapter currently supplies a verified
atomic fail-on-cache-miss guarantee. This is an explicit unsupported strict
contract, not a preflight handle check that hides eviction races.
`disabled` leaves canonical inheritance and provider automatic caching intact
without explicit live tracking. No expensive cache-miss retry is introduced.

## 10. Memory and persistence

The previous OFF/OFF, OFF/ON, ON/OFF, ON/ON and ON/OFF/ON semantics remain.
First promotion is the existing temporary-prefix persistence exception. Live cache
state is independent of persistent names; shortening persisted history after
omitted turns cannot claim the full active prefix on reload. Revision and digest
checks remain before inference and eligible appends remain transactional.

## 11. Context integration

Inherited checkpoints/anchors pass normal compatibility validation. Compaction
may legitimately change the provider prefix while preserving canonical history.
Cached input still contributes to current context utilization. Token estimates,
usage anchors, compacted context and physical cached-token measurements are not
interchangeable.

## 12. Provider cache accounting

Only understood provider-reported cache fields produce measured cached/new input
or hit rates. Missing, contradictory or unknown fields remain unverified.
Expert-cache, reasoning and speculative counters are not prompt-cache evidence.
Statistics belong to the current Generate node, not the upstream run.

## 13. Frontend status

The existing bounded/throttled execution footer renders cache status and measured
counts when space allows without increasing serialized geometry or polling.
Malformed or unsupported cache claims are downgraded to unverified. Reasons are
bounded text, not session/request payloads.

## 14. Unload and restoration

Current adapters do not implement safely restorable per-conversation inference
state. Unload invalidates observed live state, preserves canonical conversation
and still performs requested resource release. No actual unload/restore experiment
is authorized implicitly; no inference server is restarted or configured.

## 15. Branching and concurrency

Logical snapshots remain immutable and persistent conflicts remain revision-safe.
Automatic prefix reuse does not imply exclusive residency. No mutable provider
handle is advanced or shared across branches; evictions/external requests remain
possible and cannot be advertised as guaranteed hits.

## 16. Backward compatibility

Unified Generate, STRING session sockets/output order, canonical data, current
tool grants, context capacity enforcement and conservative ComfyUI output-cache
fingerprinting remain. Provider KV caching is separate from ComfyUI node caching.
No dependency, saved-session migration or inference-server configuration change
is required.

## 17. Automated regression results

Focused promotion/context/example checks: **20 passed**.
Frontend worker's complete suite: **94 passed**, before root's recognized-preview
chain delta; that delta's 19-test focused suite passed.
Final aggregate:

| Check | Result |
| --- | --- |
| `C:\Users\ahmed\ComfyUI\venv\Scripts\python.exe -m unittest discover -s tests -q` | 666 run, OK, one credential-manager opt-in skip; 38.801 s |
| `node --test tests/*.cjs` | 94 passed |
| Full source/test `python -m compileall -q ...` | Passed |
| `git diff --check` and `git diff --cached --check` | Passed; working-copy CRLF warnings only |

The final evidence-provenance, contradiction and cache-write fixes passed a
71-test focused gate before the aggregate above. No real-provider evidence is
included in these results.

## 18. Installed-host verification after restart

The actual question tool requested a restart after full tests and independent
code review. The user selected **Restarted — continue verification.**
Independent `/object_info/LLMGenerate` then exposed `cache_policy` with
`prefer/require/disabled`, existing STRING session socket and output order.
The queue was empty. Real completed runtime events contained the corrected cache
and measured-input fields. Port 8189 is the verified host; 8188 refuses connections.
No host was automatically stopped/restarted.

Current served `sessions.mjs` and `execution-status.mjs` contained the corrected
markers. An isolated Chrome context loaded both LLMClient extensions. On newly
created disposable nodes, an arbitrary StringConcatenate source displayed an
editable **Fallback: New Session (source pending)**. An exact LLMTextPreview chain
from a memory-enabled Generate displayed **Inherited: New Session (pending,
read-only)**. Disconnect restored the independent selection unchanged. Only the
four created nodes were removed; preexisting nodes were not cleared. Evidence:
`artifacts/session-continuity-browser.json`. Full reload/reroute/queued-result and
cache-footer visual matrices were not independently repeated in the installed
browser; their deterministic regression coverage is not a visual certification.

## 19–21. Native baseline, chained continuation and long-context performance

`tests/qualify_session_continuity.py` completed successfully against the restarted
host and authenticated Strata. Native and connected cases used distinct early
nonces with equal-length content, no cache clearing or unload, and the same model,
stable instructions, output limit and reasoning setting. These are single-trial
measurements, not controlled latency distributions.

| Provider/version | Model/quantization | Initial context | Eligible prefix | Downstream input | Verified cached | Newly evaluated | Eligible reuse | TTFT | Prompt duration | Native comparison | Outcome |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Strata 0.1.77 | Qwen4 UD-Q6_K_XL PLE BF16 | 4,878 | 4,878 | 4,900 | 4,879 | 21 | ≥99.57% | 1.180 s | 103.5 ms | ≥99.57%, 21 new; TTFT 0.179 s | PASS, bounded reuse |
| Strata 0.1.77 | Qwen4 UD-Q6_K_XL PLE BF16 | 19,339 | 19,339 | 19,361 | 19,340 | 21 | ≥99.89% | 0.084 s | 64.0 ms | ≥99.89%, 21 new; TTFT 0.165 s | PASS, bounded reuse |

Both native initial requests reported zero cached tokens. Eligible reuse above
is the conservative lower bound `(cached - all noneligible input) / eligible`,
not an assertion that every measured cached token belongs to the inherited
portion. Provider usage and timings, compatible signed boundaries and isolated
test content jointly support this bounded physical-cache claim.

Command:
`C:\Users\ahmed\ComfyUI\venv\Scripts\python.exe tests/qualify_session_continuity.py --host http://127.0.0.1:8189 --provider http://100.84.76.75:18086/v1 --model qwen4-35b-a3b-ud-q6_k_xl-ple-bf16 --targets 4096 16384 --extended --session-dir C:\Users\ahmed\ComfyUI\user\llmclient\sessions`

Exit 0; artifact `artifacts/session-continuity-live.json`. Five memory chains
OFF/OFF, OFF/ON, ON/OFF, ON/ON, ON/OFF/ON preserved 4/4/4/4/6 active messages
and respectively no file, 4/2/4/4 saved messages. Fresh test identities were cleaned
through the existing session API. All four Direct/Agent transitions preserved
four canonical messages with tool permissions disabled. A stock 64×64 EmptyImage
fixture survived inheritance in canonical content; this is not a multimodal
prefix-reuse performance certification.

Actual provider metrics, monotonic timings and approximate target sizes are
labeled separately in the artifact. Session transport was profiled separately
below. The ≥95% eligible-prefix claim is restricted to the two measured text
trials; no ≤2% throughput-overhead claim is made. Vision-prefix and unloaded-state
behavior require their own evidence.

Transport-only CPU fixture, five trials with `tracemalloc` enabled:

| Approximate text target | Synthetic image | Transport bytes | Pack/unpack median | Observe median | Traced peak |
| --- | --- | ---: | ---: | ---: | ---: |
| 4K | no | 18,639 | 0.456 ms | 0.250 ms | 127,866 B |
| 16K | no | 72,694 | 0.717 ms | 0.330 ms | 446,341 B |
| 64K | no | 288,975 | 2.835 ms | 0.840 ms | 1,636,191 B |
| 4K | yes | 186,731 | 3.125 ms | 1.199 ms | 1,045,124 B |
| 16K | yes | 240,785 | 3.221 ms | 0.858 ms | 1,290,856 B |
| 64K | yes | 457,066 | 4.527 ms | 1.207 ms | 2,323,733 B |

Each live descriptor was **339 bytes**. These text targets are rough construction
sizes, not tokenizer measurements, and the image payload is synthetic. Evidence:
`artifacts/session-continuity-transport.json`, generated by
`tests/benchmark_session_continuity.py`. These are not GPU, provider-prefill,
long-capacity transport-limit or throughput certifications.

## 22. Independent review

Independent review returned **pass for code-fixture acceptance** after rechecks:

* **RC-001:** identical native/chained prompts could warm the chained cache.
  Resolved with distinct equal-length nonces before the long evidence content.
* **RC-002:** naive cache/initial-context ratios could accept contradictory usage,
  unrelated cached suffixes or native-count fallback denominators. Resolved by
  requiring compatible completed provider usage, preserving measured-input
  provenance in bounded events, and using a conservative inherited-cache lower
  bound after subtracting the entire noneligible suffix. Native and chained cases
  must both satisfy the threshold. Negative fixtures cover each failure mode.
* Root additionally corrected newly evaluated input to include cache writes and
  suppressed incompatible cached counts in live events.

The reviewer reused focused/full test evidence rather than rerunning unchanged
suites. The final aggregate passed after the last telemetry correction. Final
live evidence received a separate independent **pass for the bounded cache-reuse
claim**: both Direct-to-Direct text trials exceeded 95% by the conservative
lower-bound calculation, with isolated native baselines also passing. The
reviewer confirmed that overall qualification is partial outside those trials.
The browser artifact records recognized-preview/disconnect behavior; the
unknown-producer observation is parent browser-tool evidence, not independently
recorded in that artifact.

## 23. Remaining limitations and environmental blockers

* Strict atomic continuation and unload/restore are unsupported by current adapters.
* Strata 0.1.77 physical reuse is qualified only for the measured text cases;
  exact build/cache settings remain unknown.
* Same-name model/configuration changes and external cache eviction are not
  guaranteed observable before best-effort dispatch.
* Near-capacity long-context, multimodal cache reuse, unload/restore, full installed
  browser lifecycle/visual matrices and ≤2% avoidable-throughput overhead remain
  unqualified. In particular the small chained TTFT was slower than native;
  provider prompt timings alone cannot remove scheduling/transport uncertainty.
* The task was interrupted by user abort, then explicitly resumed in LLMClient;
  partial edits were preserved, not silently reverted or committed.
