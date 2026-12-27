# Architecture

The extension uses an explicit ComfyUI entry point, registered node/tool
catalogs, shared core behavior and service modules. The layout below reflects
the current implementation; provider capability differences remain real.

## Runtime layout and dependency direction

```text
__init__.py, config.py
api/routes.py
core/
  generation/{preparation.py,direct.py,agent.py}
  agent/{engine.py,policy.py}
  context.py, memory.py, session_runtime.py, stats.py, execution_events.py, security/credstore.py
  workflow/{workflow.py,schemas.py,graph.py,traversal.py,reporting.py,configured.py,
            context.py,frontend.py,profiles.py}
  protocol.py
nodes/                    ComfyUI node adapters and registry
providers/                client facade, transport, discovery, state, accounting, errors, capabilities, lifecycle
  adapters/               llama.cpp, Strata and vLLM protocol operations
services/                 documents, assets, extraction, structured_output, images, platform, web*
tools/
  registry.py, registration.py
  features/{definition.py, workflow.py, documents.py, ...}
web/llmclient.js, web/register.mjs, web/nodes/, web/shared/, web/modules/
resources/ tests/ docs/ examples/
```

`__init__.py` is the extension entry point. `nodes/registry.py` explicitly
registers twenty-one public node classes (plus the internal extraction adapter); adding an importable class alone does not
register a node. `api/routes.py` owns the ten HTTP endpoints. Workflow-profile resources remain under
`resources/workflow_profiles/manifest.json`.

The dependency direction is adapters to shared contracts: `nodes/generate.py`
adapts the Generate node to `core/generation/preparation.py` and the direct or
agent generation path. Shared normalization, system/history preparation,
workflow context, media, sampling, document references, and fingerprints are
prepared once; provider, image, document, structured-output and tool-registry
services remain shared services. Tool feature handlers use
`ToolContext` and service references, not Agent-node internals. `core/agent/engine.py`
owns the shared native/JSON/fallback tool loop. `tools/registry.py` owns
definition lookup, authorization, availability, validation, result/resource
limits and dispatch. `tools/registration.py` owns registration strategy,
advertised names, schema representation, stable guidance and invocation-boundary
compatibility. Provider HTTP transport remains separate from tool definitions. `providers/client.py`
keeps the public facade and common streaming retry/validation orchestration.
Adapters never import the facade; discovery and accounting share one cache in
`state.py`, and vLLM sleep state belongs only to its adapter. The facade passes
explicit transport/count hooks to lower-level functions, preserving existing
call signatures and test substitution points. Generic/OpenAI-compatible
requests use shared capability and transport functions rather than redundant adapters.
Avoid introducing one-off per-strategy wrapper packages or a second dispatcher.

The deployed frontend loader is a single generated `web/llmclient.js` entry.
Run `python tools/build_frontend.py` after editing the local `.mjs` sources;
`python tools/build_frontend.py --check` detects a stale bundle. This avoids
independent module caching and Windows `.mjs` MIME failures. `web/register.mjs` collects the feature
catalog and `web/nodes/layouts.mjs` owns the ordered feature plan for each node.
Only the node-layout dispatcher and the global Vault panel register with the host.
Registration failures are reported per feature rather than aborting the entire
catalog; the browser console exposes `globalThis.__LLMClientFrontend` for
startup diagnosis.
`web/shared/lifecycle.mjs` composes Generate lifecycle hooks while preserving
the original callback and its return value. Feature implementations remain in
`web/modules/`.

`web/modules/misc.mjs` grows both pattern-extract editors from their declarations.
At the prompt boundary it preserves the normal node's first twelve and typed
node's first sixteen direct output indices. Further fields are rewritten to
registered, dev-only `LLMExtractOutput` adapters with fixed, genuine output types.
The source node parses once and carries all values in an immutable
`LLM_EXTRACTED_FIELDS` bundle. Adapters select a value and block unused types;
missing-field policies apply to direct and routed outputs alike. No global
schema mutation, wildcard types, or executor-validation overrides are used.
Workflow JSON keeps the editor's native sockets; exported API prompts include
the execution-only adapters.

Native Node Help pages live in `web/docs/<registered-node-ID>.md`, under the
extension's `WEB_DIRECTORY`. ComfyUI loads and renders these Markdown files;
the extension adds no help widgets, custom dialogs or alert handlers.
Keep node-level help focused on practical in-editor usage and maintain schema
input/output tooltips alongside it.

Preserve current node IDs, sockets and ordering when editing node schemas. New
workflows use `LLMRagConfigV3` (displayed as LLM RAG Config) with typed modality
configuration nodes. The original `LLMRagConfig` and `LLMMediaSources` are
deprecated but retain their exact registered IDs and compatibility contracts;
the original RAG schema/execute behavior, including native verification, is
unchanged. This preserves old editor and API graphs without automatic rewriting.
Practical
extension steps are maintained here so the architecture guide remains useful
without separate how-to documents.

## Execution status boundary

### Canonical session boundary

`nodes/generate.py` always executes against an entry with the existing memory
meaning, even when persistence is disabled. `core/session_transport.py` owns the
versioned allowlisted entry envelope and process-local authentication. Transport
provenance is separate from saved canonical data and tracks persistent revision,
pending temporary turns eligible for promotion. `core/session_runtime.py` holds
bounded process-local temporary snapshots keyed by the stable hidden node owner
and local selection, with per-owner serialization. Without a connected session,
memory-OFF runs start fresh instead of loading saved history or inheriting a
prior temporary snapshot; a successful run replaces that node's temporary
snapshot, which the next memory-ON run may promote. Successful persistent commits
release the temporary snapshot. There is no disk recovery-draft store.

`core/memory.py` retains async lock/atomic replacement/deletion semantics and checks
expected revisions before persistent continuation. Generation appends only after
successful validation; the node publishes a session output only after its commit
succeeds. Persistent storage appends eligible turn deltas, never blindly replaces
saved messages with execution-local history. Context metadata is excluded when
it would reference omitted history. Direct/agent request projection does not
rewrite canonical tool history.

`core/session_media.py` extracts exact inline image content into SHA-256-addressed,
per-session sidecars, deduplicates repeated references within the saved entry,
and reconstructs the original content on load. This is a storage representation,
not lossy media processing. The signed runtime envelope scopes continuation
provenance and persistent identity; graph-level session references are not used
as authority.

Generate listing/deletion is global within the current user storage, retaining
legacy owner/session paths and identifiers. Read-only loading restores media
without rewriting history. Legacy chat/agent listings remain owner-scoped.

`web/modules/sessions.mjs` owns pending graph hints and bounded confirmed runtime
metadata, separately from the serialized global selection and stable node owner.
Duplicate node-owner repair never changes that selection. Session data is never
included in execution-status events. Saved workflows gain the optional input
without shifting existing links. Generate fingerprints conservatively invalidate:
the installed host supplies no complete graph or linked output values at that
boundary. Other node caches and provider prompt caches are unaffected.

### Live inference-prefix boundary

`core/continuation.py` provides an execution-local compatibility descriptor inside
the existing signed envelope, not a second session store. The shared provider
transport observes the final outbound representation after compatibility
transformations. Descriptors use process-keyed scope/configuration/prefix digests
and bounded counts; they never contain credentials, raw KV, connections or another
copy of image history. Durable memory excludes the live descriptor.

Empty-target temporary promotion preserves context metadata before the ordinary
receiving-request validator. Nonempty merges invalidate context reuse
conservatively. Active provider continuity is independent of session naming and
persistence, while omitted temporary turns still prevent corresponding metadata
from being persisted.

Structural compatibility is advisory, not token identity or resident-cache proof.
Observed provider discovery epochs and unload invalidation can reject stale
descriptors, but do not make an external restart or eviction race impossible.
Continuity is automatic and best-effort with or without memory. Cache incompatibility or unavailable
provider support alone never fails generation. Measured cache accounting remains
separate from structural compatibility.

With a connected session, an empty system prompt inherits the active instruction,
and a nonempty one replaces it. Current mode, configuration and tool grants remain
independent and take priority over cache reuse. Changed
leading instructions, tool/JSON/reasoning representation, repairs, finalization,
compaction and multimodal projection are checked at the provider-facing boundary.
The implementation does not inject undocumented continuation fields, allocate
shared mutable slots, clear unrelated caches or park/restore raw inference state.
Current resource adapters do not promise cache-preserving unload. See
[provider capability and qualification status](#provider-capability-and-qualification-status)
for capability references and measured qualification; generic OpenAI
compatibility is not evidence of KV continuity.

`core/execution_events.py` owns Generate's execution-scoped metadata reporter,
versioned snapshots, routing, throttling and bounded delivery. The Generate
entry point owns its lifecycle through configuration, generation and memory
persistence. Stage instrumentation follows actual direct/agent work and the
authorized tool-dispatch boundary; provider streaming remains single-consumer.
`RunStats` supplies normalized usage to live accounting without changing final
statistics output fields. Count endpoints do not count as generated usage.

Installed ComfyUI task-local execution context supplies prompt/node identity;
the matching running queue item supplies immutable captured client ownership.
Do not use mutable `PromptServer.client_id` or broadcast when ownership is
unknown. The installed `send_sync` queue has no delivery backpressure, so the
reporter uses targeted asynchronous delivery on the host loop with coalescing
and a bounded in-flight send instead of accumulating metric callbacks.

Reporting invariants: cache statistics are current/latest-request measurements,
not aggregates; unknown values are never fabricated as zero and partial cache
hits display as ">99.9%" instead of rounding to 100%; context figures reflect
the latest non-compaction request input; Steps excludes compaction; eligible-
prefix reuse has its own denominator and requires compatible boundary evidence;
MoE expert-cache hits are not presented as prompt reuse. The retry logical
purpose is captured before the compatibility loop and the first-token log
excludes compaction retries. The bounded ≤2% avoidable logging/monitoring
overhead target remains INCONCLUSIVE: every attempt so far failed to certify
it, and no attempt may present observational timings as a throughput claim.

`web/modules/execution-status.mjs` owns runtime presentation and submission-to-
node-instance routing. It keeps runtime data outside serialization and uses a
shared event listener set and elapsed-time timer. The native Live stats Boolean
precedes the runtime widget. A shared width-dependent layout defines section
geometry, drawing clips and the `renderingSize` extension; the widget reserves
that extension only during host arrangement, so multiline controls retain their
durable allocation. No browser persistence, durable-size fallback or
global serialization patch is introduced. See the
[measurement and lifecycle contract](../execution-status.md).

### Execution-local debugging

`LLMDebugConfig` is a typed configuration producer, not an engine or global
service. Generate's optional `debug` input is resolved before the tracking
decorator initializes its reporter. Explicit Debug Config is the sole
source of optional logging preferences. No connection means routine logging OFF.

Logging, bounded profiling and optional final-outbound system tracing belong to
the current execution. `live_stats_interval` accepts 0.1–10.0 seconds (default
1.0). The optional effective-prompt trace is bounded (2,048 characters) and can
disclose confidential instruction content in local logs; redaction cannot catch
unmarked secrets, and there is no INFO-level fallback for host log filters.
Shared configs do not share mutable reporter state.
They never enter canonical history, memory, continuation descriptors, compatibility
hashes or provider payloads. Shared request-boundary instrumentation covers Direct,
Agent, compaction, repair and finalization without another provider request.
Live OFF plus no Debug Config retains the minimal monitoring path and terminal
notification; correctness-critical accounting and persistence remain active.

Current named preferences preserve Live stats;
the optional debug socket must not renumber existing linked inputs. The canvas
renderer initializes section state explicitly and separates logical context,
request cache and generation measurements, retaining only the logical
context-capacity bar. Internal continuation
reasons remain available for diagnostics but not ordinary canvas or stats output.

## Workflow inspection boundary

`WorkflowInspection` remains the public facade and retains the request counter,
profile metadata cache and fingerprint. `schemas.py` owns the shared read-only
allowlists and validation helpers; both frontend projection and execution graph
sanitization consume those contracts without importing the inspection facade.
`graph.py` creates one bounded sanitized snapshot. `traversal.py` walks that
snapshot; `reporting.py` constructs execution reports; `configured.py` merges
inactive/configured frontend evidence with executable evidence. These helpers
receive the existing inspection object and do not create parallel caches or
retain raw prompts. Keep executable evidence authoritative and retain the same
limits, fingerprint representation and privacy policy when extending reports.
`core/protocol.py` is shared by the agent and workflow context so direct workflow
awareness no longer imports the agent execution engine. Runtime imports use canonical modules.

## Extending frontend behavior

The `LLMTextPreview` node is implemented by `nodes/text_preview.py`; its
frontend behavior is isolated in `web/modules/text-preview.mjs`. The preview
module keeps execution output in node-owned UI state and does not put output
text into widget values, workflow serialization, or prompt serialization.
`NodeOutput` still passes the original string through unchanged. The visible
preview is bounded independently from the passthrough: see the
[Text Preview guide](../text-preview.md) for limits and measured acceptance.

Add a focused ES module under `web/modules/` and export `register(context)`.
Register a feature descriptor through `context.registerFeature`, rather than
registering another independent node-created hook with ComfyUI. For example:

```js
export function register(context) {
    context.registerFeature({
        name: "LLMClient.Example",
        nodeCreated(node) {
            if (node.comfyClass !== "ExampleText") return;
            // Add behavior for this node only.
        },
    });
}
```

Import and invoke its registration function in `web/register.mjs`. Add its
feature name (without the `LLMClient.` prefix) to the appropriate ordered
node plan in `web/nodes/layouts.mjs`. Do not register extra global node-created
hooks or duplicate a feature in a plan. The shared registration catalog is also
used by frontend tests. Use `hookNode` from `web/shared/lifecycle.mjs` for
composing before/after node callbacks, especially on Generate, so the native
callback runs once and lifecycle order is explicit. Keep widget values and
serialization unchanged; the owner determines feature installation order.

Regenerate the entry with `python tools/build_frontend.py` and run
`python tools/build_frontend.py --check`. Run `node --test tests/*.cjs` and the recursive frontend syntax check described
in the testing guide. Add tests through the production registration path when
multiple features interact, not only isolated feature tests. Preserve existing
node IDs, sockets, widget ordering and auto-grow behavior.

## Shared contracts and ownership

| Responsibility | Owner |
| --- | --- |
| Node registration and orchestration | `nodes/registry.py`, `nodes/*.py` |
| Provider streaming and stable public API | `providers/client.py` |
| Provider URL/auth/HTTP primitives, discovery, cache, usage, errors and request policy | `providers/{transport,discovery,state,accounting,errors,capabilities}.py` |
| Resource lifecycle and engine-specific commands | `providers/lifecycle.py`, `providers/adapters/` |
| Shared context estimates, native-count planning, anchor compatibility and compaction | `core/context.py` |
| Completed inference statistics and existing usage anchor lifecycle | `core/stats.py` |
| Agent protocol loop and generation-boundary recovery | `core/agent/engine.py` |
| Execution-local grants and tool dispatch | `tools/registry.py`, `tools/registration.py` |
| Document discovery, extraction, path checks and compatibility facade | `services/documents.py` |
| Unified mixed-file discovery, source-relative metadata and direct attachment routing | `services/file_sources.py`, `services/documents.py`, `services/images.py` |
| Model profiles, embedding/reranking, residency and query cache | `services/retrieval/{models,embeddings,reranking,runtime,cache}.py` |
| Passage segmentation, SQLite collections, leased indexing and ranked search | `services/retrieval/{chunking,storage,indexing,search}.py` |
| Native retrieval configuration and source adaptation | `services/retrieval/native.py`, `nodes/rag.py` |
| Modality-specific native RAG settings and audio preparation policy | `nodes/rag_modalities.py`, `nodes/audio_config.py`, `services/audio_config.py` |
| Trusted retrieval settings, storage policy and media processing | `services/retrieval/{settings,storage_policy,media,native_media,multimodal}.py` |
| Shared text/media evidence selection and authorized Agent media handoff | `services/retrieval/evidence.py`, `core/retrieval_dispatch.py` |
| External retrieval transport and trusted operator policy | `api/retrieval.py`, `services/retrieval/provider.py` |
| Image batch preparation and bounded encoding | `services/images.py` |
| Restricted JSON Schema parsing and response validation | `services/structured_output.py` |
| Persistent transcript/checkpoint semantics | `core/memory.py` and node orchestration |
| Credential stores | `core/security/credstore.py` |
| Shared tool-protocol parsing | `core/protocol.py` |
| Workflow inspection lifecycle, profile cache and fingerprint | `core/workflow/workflow.py` |
| Workflow bounds, allowlists and schema/value validation | `core/workflow/schemas.py` |
| Execution graph sanitization and bounded traversal | `core/workflow/{graph,traversal}.py` |
| Execution reports, configured branch evidence and frontend projection | `core/workflow/{reporting,configured,frontend}.py` |

Direct and agent Generate paths share context accounting; there is no second token engine,
measurement database, parser or session implementation. Provider prompt usage
measures a completed outbound request, while the next request may differ. Reuse
requires a compatible digest of the actual outbound prefix, tools and model
scope. A measured prefix plus estimated suffix is still approximate. See
[Context and memory](../context-and-memory.md).

Provider native counting is a bounded optional accounting path on the final
transformed Chat request. Compatibility retries count the transformed retry
again; successful counts may be cached only for the unchanged final request.
The asynchronous count has a two-second timeout and short per-model cooldowns
after failure; failure or unsupported shapes use the local fallback. It never
replaces completed usage or creates a usage anchor. Only a validated equivalent
authoritative count can hard-reject a final request against the target/physical
limit plus explicit output reservation; estimates cannot. The proactive buffer
is not a hard limit. Count-proven overflow shares eligible history recovery with
provider-confirmed overflow, without replaying Agent tools.
Fresh provider/model/auth/URL metadata discovery runs before compactor planning,
independently of count representability. Explicit `max_context` takes precedence
within known serving capacity; `-1` uses reliable capacity or stays unknown.

Structured responses are validated by `services/structured_output.py`, shared
by both Generate paths. Provider streaming remains in `providers/client.py`; conservative native-format
selection lives in `providers/capabilities.py`. Native formatting is an optional request
capability, not a claim that an arbitrary compatible server enforces decoding.
Image normalization/encoding is shared through `services/images.py` and does
not import generation-node orchestration. `services/image_config.py` owns the
explicit IMAGE settings: `max_megapixels=0` preserves dimensions, positive
values cap each image's pixel area in millions of pixels without upscaling, and
`image_labels=true` labels only multi-image explicit batches. Generate has no
duplicate labels setting. Wire encoding is internal lossless PNG with alpha;
source-file formats are not properties of IMAGE tensors. Video timestamps and
inherited media are independent of these settings. `services/media_resize.py`
provides the shared aspect-preserving area fit for IMAGE and VIDEO planning,
calibration and encoding. It floors dimensions within the pixel budget, never
upscales, and adds no padding or alignment requirement. Old pixel-based
configuration shapes are rejected, not translated. See [Structured output](../structured-output.md)
and [Multiple images](../multiple-images.md).

Supported native request paths are deliberately narrow:

* **llama.cpp** has a candidate `/v1/chat/completions/input_tokens` path using the
  same payload, including media. Multimodal authority requires an explicitly
  verified capability for the current instance; its name alone is insufficient. The older
  `/apply-template` plus `/tokenize` route is not forced; special-token behavior
  is a caveat.
* **Strata** counts `/v1/messages/count_tokens` only for its validated text,
  tool, history and explicit reasoning conversion. Media is not exact because
  visual expansion occurs in generation; unsupported formats, forced tools or
  unknown shapes fall back.
* **vLLM** uses structured `/tokenize` text counting. Reasoning mapping is
  advisory, not authoritative, because the running version/parser is not
  verified. Tools and response formats fall back. Its selected model's
  `max_model_len` supplies reliable capacity metadata.
* Other APIs do not imply conversion: OpenAI Responses and Anthropic Messages
  counters are not cross-API substitutes for this Chat client. NInfer's installed
  Messages/Responses parsers have no verified Chat mapping, so they fall back.
  No generic speculative counting endpoint is used.

Shared visual planning uses `providers/accounting.py` through the existing context
estimator and video `token_estimator` callback, not a second video tokenizer.
Complete equivalent native counts take precedence over conservative empirical
profiles and generic fallback. Exact transmitted dimensions and default inline-PNG
preprocessing isolate compatible evidence; different encodings or explicit
incompatible detail settings retain generic accounting.
Generic and passive-observation estimates are advisory only. Video fitting
charges token costs only for dimensions with compatible saved production probe
bounds and a baseline without uncalibrated visual inputs, without extrapolating
to uncalibrated dimensions. Whole-request estimates
remain advisory even when the current video has calibrated costs.
Authoritative complete native counts and frame/byte resource gates remain enforced.

`calibrate_frame_tokens` authorizes bounded production probes only while attaching
new VIDEO. Probes contain fixed minimal text and representative actual frames,
never conversation history, tools or the user's instructions. They do not enter
sessions or final-request usage statistics. Matched controls, repetition and image
count scaling validate observations, but do not themselves prove context occupancy.
The supported service's documented usage semantics are also required; unqualified
adapters remain **UNVERIFIED** with a debug/status reason, not silently trusted from
a model name. Automatic provider qualification remains **PARTIAL**.

Completed-input capabilities live in provider adapters, separately from native
count eligibility. The inspected Strata Qwen4 0.1.77 API is selected from matching
health/props/status model, engine/build, enabled vision and template metadata.
It reports occupied expanded input inclusive of cached positions; cached usage
is a subset, not additional context. Raw totals and cache aliases are reconciled
before calibration normalization. A text-only counter is not a visual contract.
Unknown engines/families remain generic. The legacy benchmark trust grant is not
consulted by production probe or persistent-estimate eligibility.

Validated numeric estimates use a bounded transactional SQLite cache alongside
the existing application provider cache. Identity covers endpoint, model,
available revision information, exact dimensions, preprocessing and accounting
version. Metadata refresh and application restart do not themselves invalidate
compatible profiles. Unknown revisions have a shorter lifetime; an undetectable
same-name model or processor replacement can temporarily leave an estimate stale.
The Strata serving identity includes engine/accounting-contract version and the
template digest, not discovery generation. Unknown/partial revisions expire in
three days, fully known model and processor revisions in 30 days. A negative
cache lookup is not retained across calibration, so separately created estimators
use a new profile in the same request. Isolated probes store the maximum complete
single-frame input plus 20%, retaining wrapper/text uncertainty per frame.
No prompts, credentials, media or sessions enter this runtime cache. Empirical
values retain a margin and never become exact tokenizer formulas.

The transcript is append-oriented; compaction changes its request view via a
checkpoint rather than destructively replacing saved history. Direct attachments
and automatic workflow context are request-only. Compaction can summarize eligible
older complete turns, never the active exchange or mandatory current references.
Provider-overflow recovery is bounded at the generation boundary so completed
Agent tool side effects are not replayed.

## Compatibility, identity and ownership

Legacy imports for relocated provider/core/service modules must resolve to the
same Python module object. Parallel copies would split caches, locks, singleton
registries and test patches. `tests/test_architecture.py` verifies representative
module identity, public node ordering, API paths and resource location.

The document service owns one lazy process-wide CPU executor, shared even across
compatibility/package imports through a module in `sys.modules`. It is a
single-thread worker with a maximum of 16 running/queued submissions. The worker
does not retain a ComfyUI event loop, per-request future, session data or
embedding model. Each caller bridges its own loop through weak references.
Cancellation skips queued callables where possible, but keeps admission occupied
until the physical queued item drains; running native work completes normally.
Over-admission fails explicitly. Exceptions and cancellation release slots when
the executor item completes; Python's executor shutdown hook joins the thread at
process exit. This lifecycle addresses repeated per-execution loop/thread churn;
it does not identify native allocator ownership.

Native GPU inference uses an explicitly GPU-enabled retrieval runtime; external
provider inference defaults to CPU; external GPU requires explicit operator
exclusive-mode/model authorization. This is process-local admission,
not host-wide coordination with rendering or other processes. Never treat
offline CPU results as GPU qualification. Direct-file mode does not initialize
embeddings. The compatibility facade's vector/chunk LRU has independent byte and
entry budgets; eviction drops only its cache reference, not an active caller or
durable collection.

Retrieval leases keep the loaded backend only in the residency entry, not in a
loader local across inference. Eviction drops that reference before garbage
collection/cache cleanup. Cancellation observed immediately after loading uses
the same eviction path before releasing admission. Callers must drop their own
backend references before exiting a lease. Cleanup does not clear process-wide
cuBLAS workspaces or reset the CUDA context: shared library workspace can remain
allocated without a resident retrieval model.

### Retrieval service boundary

Node and HTTP adapters share model inference, segmentation, storage, search,
execution-policy resolution and optional text evidence verification. The
external raw-input embedding contract does not insert native query instructions.
Registry keys are distinct from display labels and model paths; only trusted
operator configuration binds external keys to local models. Loading is local-only
with remote model code disabled.

Retrieval settings are optional. Without an override, the resolver checks
`~/.config/comfyui-llmclient/retrieval-settings.json` (or
`%XDG_CONFIG_HOME%/comfyui-llmclient/retrieval-settings.json` when
`XDG_CONFIG_HOME` is set); `COMFYUI_LLMCLIENT_RETRIEVAL_SETTINGS` explicitly
selects another file. Missing settings use built-in defaults. A malformed
explicit file, an unknown configured instance, or invalid settings fail closed.
An `instances` map is selected by the running ComfyUI port; shared top-level
settings are merged with that instance's overrides. Execution profiles expose
named device/precision choices, but physical GPU routing remains operator-only:
GPU profiles require both a CUDA device and expected GPU UUID, and callers cannot
send either physical selector. These restrictions are distinct from defaults;
operator defaults and model restrictions are resolved centrally for both node
and HTTP requests.

Legacy native RAG verification classifies bounded text candidates as supporting,
contradictory, contextual, topically related, unrelated or ambiguous. Native
workflows choose either a named trusted profile or a separate provider/model
bound to an operator-isolated resource profile; verification never implicitly
reuses Generate's provider. The standalone HTTP `POST /llmclient/v1/verify`
accepts `{query, candidates, config}` and permits only a named profile marked
`external_enabled`. Verification is text-only, sends candidate text to the
configured generation provider, and does not alter retrieval storage or write
inference results there. A successful label or quoted substring is not a
guarantee of factual truth. Failed or malformed responses are unqualified, not
rejections; only a successful result can select candidates, and successful
selection may be empty. Runtime identity is reported as unattested; offline
fixtures do not qualify a live provider or model.

Ordinary hybrid retrieval and optional reranking do not enter the verifier.
The shared verifier reuses provider structured-output policy through optional
trusted-profile `json_enforcement`; external callers cannot force provider
capabilities. One syntactic/schema recovery may reuse the same lease and
generation deadline only after confirmed remote completion. Incomplete streams
or transport uncertainty prohibit recovery. Local validation never manufactures
quotes or changes classifications. See the
[API contract](../retrieval-api.md#structured-output-diagnostics-and-recovery)
for diagnostic and recovery semantics.

Integrated collection search retrieves ranked primary passages before applying
the final context budget. It prepares the largest whole-candidate prefix that
fits verification input bounds, reports omitted coverage, and never truncates
candidate text. After verification, accepted primaries are budgeted before
neighbor expansion. Neighbors are scoped to the same document revision, page
and section, are marked `evidence_role=context` and
`verification.status=not_assessed`, and never invoke the verifier for expansion.
If already assessed in the primary shortlist, a neighbor instead retains its own
assessment with `independently_assessed=true`. Finalization
rechecks the active index and original passage rows after the asynchronous
verifier call; a changed revision fails closed. Strict policy additionally
requires meaningful exact quotes for supporting/contradictory labels, but does
not establish truth.

Verification admission is process-wide per normalized provider endpoint:
defaults are concurrency 1, four waiters and a five-second wait; operator
ceilings are 8, 64 and 60 seconds respectively. Uncertain remote failures,
timeouts and in-flight cancellation quarantine the endpoint until process restart.
The operator must first confirm uncertain remote work has stopped. Pre-generation
cancellation releases admission without quarantine. This
limits local reuse after uncertainty; it is not cross-process isolation.

External service enablement and operation categories are independent of access
mode. Legacy configurations retain token authentication and credential references.
Explicit anonymous/proxy modes use one nonselectable shared namespace and cannot
grant administrative access. The inspected host does not expose a verified
authenticated principal; its client-selected profile header is not identity.
Proxy mode relies on an authenticating deployment boundary that prevents direct
origin access, not trusted client headers. Embedding-only HTTP calls never open
collection storage.

SQLite schema version 6 stores collection manifests, extracted page text, build
checkpoints, binary float vectors, media manifests/derivatives and FTS5 terms.
Every store operation is owner-scoped; document revisions are membership-bound
to the owning collection, and ready indexes match a collection revision.
Build publication uses a transaction and an expiring ownership token; each batch
checks ownership and source revision before commit. A partial build is never a
ready index. Exact semantic search scans bounded blocks instead of loading every
persisted collection into memory. Hybrid search combines ranks, not raw scores.
Native context assembly and API transport preserve original passage text.

Lexical FTS5 search snapshots are cached in RAM by database, owner, collection
and immutable build identity; they are reconstructable and never persisted as
global search state. The optional disk tier uses a persistent SQLite admission
lock whose OS lock is released on process exit; a legacy lock file blocks
admission and is not automatically removed. Run only processes using the same
admission protocol against a cache directory. Disk snapshots use bounded
oldest-first admission eviction and explicit bounded expiry cleanup; snapshot
access timestamps are coalesced. Cleanup only removes expired staging files
whose names identify that cache root. RAM cache readers remain valid during
reentrant eviction or clear, and the shared cache is cleared at host/interpreter
shutdown. Native disposable stores share a connection owner across configured
views; last-view release closes the connection. Host cleanup stops retention,
drops cached views and closes remaining owners under their operation locks.
Ephemeral native retrieval keeps SQLite in memory.
Persistent modes are explicit and retain source text independently of RAM eviction. Native collections use a
reserved owner namespace distinct from external token namespaces. Existing
extraction owns PDF coverage, Unicode, archive limits and path containment; the
retrieval layer does not replace those safeguards. Query caches are in-memory
derived data, not session storage. No generation model participates in embedding,
ranking or index construction.

Trusted operator settings are loaded from the file named by
`COMFYUI_LLMCLIENT_RETRIEVAL_SETTINGS`; invalid explicit settings fail closed.
Storage selectors resolve only approved IDs or custom paths inside operator-
approved roots. An external request may select an approved storage ID using
`?storage=id`, never an arbitrary path. Strict model identity rehashes model
content; `immutable_revision` can use a pinned SHA-256 only when the operator
enforces a read-only installation. The configured digest is metadata, not
cryptographic proof that files remained immutable.

Storage retention is opt-in: `storage.retention_interval_seconds` defaults to
zero (disabled), and `retention_batch_size` defaults to 100 (maximum 1000).
Opening a persistent store registers a worker, with at most 64 database workers
per process. Each interval removes at most that many obsolete ready builds
whose revision is older than the collection revision and which are neither
active nor pinned, plus at most that many unreferenced payloads. Cascading
membership deletion can touch more rows than the build count. SQLite read
transactions preserve active search snapshots across processes; a busy or
unavailable database is retried later. Workers open existing databases only,
never delete collections or source documents, and stop through
`maintenance.stop()` or interpreter shutdown. Cached snapshots and owned,
expired staging files are also cleaned in bounded batches. Existing older lock
files are not automatically removed; mixed admission protocols must not share
a performance directory.

The database quota includes observed database and SQLite sidecar files, with a
conservative pre-commit page-plus-sidecar estimate. Logical source/document and
vector limits cover embedded media as well as text; media derivatives are
represented in the database. The filesystem free-space floor is checked at
database commits, temporary reservations and cache admission. Temporary byte
reservations are process-local estimates, not a cross-process quota. Resource
accounting reports observed database/sidecar and snapshot sizes separately from
page, logical media/document and temporary-reservation estimates, and groups
configured roots by filesystem without walking or counting external originals.
These are not complete physical allocation or cross-process reservation
measurements; an unavailable configured root fails closed instead of being
recreated. SQLite may reuse freed pages rather than shrink files.
These application counters and filesystem observations do not measure
cumulative application write traffic, physical allocation or SSD/NAND writes;
file-size changes cannot establish physical storage wear.

Media support remains **PARTIAL**: image/text and audio/text adapters,
sampled-frame retrieval, shared mixed-evidence selection, and opt-in visual
Agent handoff exist, but live CLIP/SigLIP/CLAP and provider qualification is
pending. Native audio preparation is bounded and ephemeral-only; current
generation adapters do not transport audio. Video `include_audio` defaults off
and can prepare available file/component audio for retrieval, but image-only
components cannot recover a soundtrack. No transcription selector is exposed
by the native workflow; transcription is conditional on actual backend support,
not a blanket Whisper capability. No automatic OCR/caption model or temporal
video representation is built in. Full source video bytes are still read
eagerly under a byte cap before sampled frame extraction.

## Extending the node catalog

Implement a node in its own `nodes/<feature>.py` module using the ComfyUI V3
schema API. The public ID returned by `define_schema().node_id` is the workflow
contract; keep it stable after release. Example:

```python
from comfy_api.latest import io

class ExampleText(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="ExampleText",
            display_name="Example Text",
            category="LLM Client",
            inputs=[io.String.Input("text", default="")],
            outputs=[io.String.Output("text")],
        )

    @classmethod
    def execute(cls, text):
        return io.NodeOutput(text)
```

Explicitly import and append its class in `nodes/registry.py`'s
`NODE_CLASSES` tuple. Importing a module does not register a node; there is no
separate display-name registry. Keep existing IDs and input/output names and
order unchanged. When changing a current schema, verify both named widget serialization and prompt/API serialization. Obsolete inputs and graphs are unsupported; do not convert them automatically. Add tests for schema/registration,
execution, saved-workflow compatibility and frontend behavior. Do not register
demo classes in production.

Node modules adapt host inputs and outputs; shared behavior belongs in core,
provider or service owners. For file fingerprints or other filesystem work,
use bounded/off-event-loop operations and fail closed when freshness is unknown.
Runtime modules and tests import canonical owners directly. Retired import aliases are not shipped. `CanonicalImports` in `tests/test_architecture.py` enforces this
boundary. It is not a claim that all runtime dependencies form a strict DAG. `tests/test_architecture.py`,
`tests/test_registration_scenarios.py` and the current frontend tests are
relevant starting points.

## Extending the tool catalog

Define a `ToolDefinition` in `tools/features/<feature>.py`, then explicitly
export it in `tools/features/__init__.py`, preserving the existing regular-tool
order and computing regular/discovery name tuples from the catalog. A minimal
definition illustrates the metadata contract:

```python
from .definition import ToolDefinition

def _handle(registry, args, session):
    return {"text": args["text"]}

DEFINITION = ToolDefinition(
    name="echo_text",
    description="Return the supplied text.",
    properties={"text": {"type": "string", "maxLength": 2000}},
    required=("text",),
    handler=_handle,
    group="assets",
    permission="assets_tool",
    guidance="Use for a short text echo.",
)
```

Definitions describe name, user/model-facing description, typed properties,
required arguments, handler, grouping, permission key, service dependencies,
guidance and result policy/limits. Handlers receive `(registry, args, session)`
and obtain resources from the immutable execution-local `ToolContext`; do not
capture mutable global services. Use an existing permission key only when its
meaning matches. For example, `assets_tool`, `web_tool` and `workflow_tool` are
existing toggles; document search depends on an available `index`, not a new
assets/document toggle. Tool implementation and registration are separate:
`tools/registry.py` validates enabled permission/dependencies, arguments,
resource limits, result bounds and invocation at execution time.

`tools/registration.py` chooses schemas and guidance, and binds public calls
to precisely the schemas exposed for this execution. Registration strategy
(`dynamic`, `static`, `discovery`) is distinct from invocation protocol
(`native`, `json`, `auto`). Dynamic advertises enabled/available regular tools;
static can advertise disabled regular schemas; discovery exposes its discovery
tools, which enumerate only authorized/available regular tools. An advertised
schema never grants permission. In auto mode, native-tool incompatibility may
fall back to JSON, but both routes use the same public exposure gate and
registry dispatch. Do not add per-tool branches in the engine or a parallel
strategy dispatcher.

Discovery's public `execute_tool` is constrained to its advertised discovery
surface. Its implementation calls the registry's internal
`dispatch_regular`, which rejects discovery recursion and still performs
authorization, availability, argument validation, limits and interruption
handling. Do not expose the unrestricted registry dispatcher to model calls.
Argument types, required keys, enum/range/string bounds and additional-property
policy are checked centrally. Oversized arguments/results return a bounded
resource-limit outcome, not silent truncation.

Add focused tests for schema shape and explicit catalog export, available and
disabled permissions, missing dependencies, dynamic/static/discovery
advertisement, public calls to exposed versus unexposed tools, discovery
execution and recursion rejection, invalid arguments, handler errors,
oversized arguments/results, cancellation and native/JSON/auto behavior. See
[`Agent tools: schema registration and invocation`](../agent-tools.md#schema-registration-and-invocation)
for the user-facing mode contract.

## Checkpoint, authorization and measurement compatibility

Do not collapse three different compatibility decisions into one signature:

* **Checkpoint representation** describes the basis on which a summary was
  formed. Registration strategy, protocol mode, base instructions and advertised
  schemas affect it. A change that changes those inputs may require invalidating
  the checkpoint while preserving raw transcript messages.
* **Authorization** is always recalculated from current execution grants. An old
  policy event, summary, cached schema or successful historical call cannot
  authorize current execution. A permission-only change can leave an otherwise
  compatible checkpoint reusable when the represented catalog/guidance is
  unchanged; it must still update the execution's current grant state. If
  availability changes advertised schemas or guidance, representation can change
  as well.
* **Usage-anchor compatibility** is an independent check over provider/model/
  reasoning scope, tools and the actual outbound-prefix digest. A checkpoint
  being reusable does not make an old measured token count compatible with a
  changed request. Current authorization changes discard the old usage anchor;
  only a matching request representation can reuse measured prompt usage.

Keep these contracts distinct in migration logic and tests. Never use a
checkpoint signature as a permission check, or a usage digest as evidence that
the provider saw the same request.

## Sampled-frame video subsystem

`nodes/video_config.py` produces the optional `LLM_VIDEO_CONFIG` connection;
`services/video_config.py` validates the current configuration contract, while
`services/{video_sampling,video_analysis,video_content,video}.py` own temporal
grids, visual primitives, selection, decoding and projection. `web/modules/video-config.mjs`
owns method/unit/policy-linked controls and current named widget serialization. Sampling defaults to
`fixed_fps`, has no configured frame cap, supports original resolution
with `max_megapixels=0`, defaults to a 0.5 MP per-frame ceiling, and applies
explicit overflow policies. Spatial reduction uses `min_megapixels` as its area
floor; planning, qualified calibration probes and encoding use identical fitted
dimensions. Old video configuration shapes are rejected.

Shared generation preparation resolves serving capacity and plans the full
baseline request plus output reserve and uncertainty/management margin before
video decode. When compaction is enabled, eligible history is compacted first.
Preparation runs in an async worker; equivalent provider counting can inspect a
complete prepared candidate before conservative fitting. Counter fallback or
authoritative overflow can require bounded policy-permitted re-preparation;
completed tool effects are never replayed. Media fitting uses shared conservative
visual accounting, including compatible qualified calibration or generic fallback,
not a universal tokenizer. An authoritative equivalent
complete-request count takes precedence over a larger estimate, and the final
transformed provider request remains a separate gate. Text-only counters are not
promoted to authoritative multimodal counters. Prepared sampled frames contain immutable PNG
bytes and timing/diagnostic metadata; no decoder handle, tensor, audio reference
or filesystem path survives preparation. Sampled frames are ordinary canonical
image content: there are no native video fields, audio transport or raw PTS.

Invariants that regressions protect:

* Video preparation settings are excluded from the provider-continuation
  signature, so settings-only changes do not invalidate inherited request
  prefixes. Nested configuration is deep-validated at preparation boundaries.
  Only current settings are accepted.
* Budget resolution is ordered and fail-closed: resolve available capacity and
  baseline context before decoding; encode references once; count projected
  history; apply applicable current-turn and provider image limits; apply the
    selected overflow policy; reserve wire bytes; and retain final complete-
  request gates. Current sampling methods are All Frames, fixed temporal
  (`fixed_fps` with FPS/interval units) and Uniform Count. They select
  existing source frames and never interpolate.
  Unqualified content-aware modes and their sensitivity controls are removed;
  no runtime aliases or workflow conversions are provided. Reusable classical
  analysis primitives are not evidence of a supported intelligent sampler.
  Video preparation uses the optimized CPU media stack; no dedicated GPU
  processor, decoder selector, device admission or video VRAM reservation remains.
  Provider GPU inference is independent of media preparation.
* The decoder transfers and deletes each packet list and frame in `finally`;
  intermediate state is id-to-plane-bytes scalars, never frame references.
* The projected-image policy applies to outgoing request projections, not the
  canonical transcript; media compacted away does not make a text-only request
  incompatible with its session.
* Eligible single-file temporal requests use verified nearest-PTS sparse seeks
  with decoder preroll and a safe sequential fallback. Other file/composed
  processing uses a temporary disk-backed SQLite index and CPU previews,
  with automatic cleanup and host-memory-aware allocation
  checks rather than arbitrary cumulative frame/source-duration caps. Current
  turn/provider/context, payload, serialized-request/session and temporary-disk
  resources remain relevant. Audio is never demuxed; HDR/float frames and
  multi-frame packets fail rather than tone-map or guess; there is no duration
  fallback; private host fields are version-qualified, so a ComfyUI/PyAV upgrade
  requires re-audit. Maintained user-facing resource and source behavior lives in
  the [sampled-frame video guide](../video-support.md).

## Provider capability and qualification status

Capability statements distinguish three values: confirmed supported, confirmed
unsupported, and unknown-unverified. Native video support is never inferred from
model family, vision capability or an HTTP 200 response.

* **Sampled-frame video** is implemented; current qualification remains **PARTIAL**
  until current release gates complete. **Native provider video** is **DEFERRED**
  and not implemented: explicit `native` still fails. **Audio** is outside scope
  and never demuxed or transmitted.
* The Phase 4 native-provider investigation is **blocked at investigation**;
  resumption requires a positively established runtime, a video-capable
  model/encoder, a documented contract, enforceable limits and truthful
  accounting. Strata upstream: PR #1327 closed unmerged and #1609 open; issue
  #9027 reports a silent `video_url` drop with HTTP 200 (external, not
  reproduced here). llama.cpp merged a `video_url` alias upstream but installed
  builds are unverified, and its `/props` endpoint can autoload on a router, so
  probes must skip it. vLLM/NInfer have no configured endpoints; documentation
  is not installed support.
* Session-continuity cache contracts are capability research, not installed
  certification: Strata (resident/checkpoint prefix reuse; inclusive
  `prompt_tokens` plus `cached_tokens` details; expert-cache hits unrelated;
  prefix pinning is not an atomic cache-only guarantee; unload clears cache
  state), llama.cpp (automatic prompt-prefix caching; `timings.cache_n`/
  `prompt_n` are provider-specific; this extension never allocates, saves,
  erases or overwrites a slot), NInfer (documented prefix reuse and
  `input_tokens_details.cached_tokens`; installed equivalence unknown), vLLM
  (APC depends on server configuration; sleep/wake resets prefix cache), and
  generic OpenAI-compatible servers (unknown stays unknown; standard payloads
  only).
* Live-qualified physical cache reuse exists only for one historical Strata
  installation: bounded text trials with a conservative ≥95% eligible-prefix
  reuse lower bound. Every other provider/configuration is fixture- or
  research-based. Agent physical continuity, near-capacity long context,
  multimodal prefix reuse, unload/restore, full installed browser matrices and
  the ≤2% overhead target remain unqualified. See [testing](testing.md#live-qualified-session-continuity)
  for the dated qualification record. Historical video PASS results are not
  current verification of the V2 redesign.

## Documentation maintenance

Maintain one concise authoritative guide per behavior; merge useful how-to
instructions into the owner guide instead of leaving duplicate or obsolete
manuals. Before editing a contract, inspect its source and regression tests,
record the observable behavior and limitations, and update links from neighboring
docs. Preserve practical extension examples and stable contracts, not task
chronology. Consolidate temporary findings into authoritative docs before
integration; do not add permanent per-task reports or publish personal absolute
paths, secrets, raw private documents or logs. The testing guide records exact
commands and distinguishes automated evidence from environmental acceptance.

## CPU memory evidence and limits

The isolated comparison used the same installed model, synthetic collection,
query, CPU device and index lifecycle in fresh processes, then performed 64
equivalent retrievals across separate `asyncio.run` boundaries. Units below are
decimal MB (bytes / 1,000,000):

| Mode / cycle | RSS MB | Private MB | Threads | Handles |
| --- | ---: | ---: | ---: | ---: |
| Per-execution / 1 | 858.776 | 2547.540 | 92 | 377 |
| Per-execution / 64 | 1156.268 | 2993.857 | 785 | 1763 |
| Reusable / 1 | 858.640 | 2545.414 | 82 | 364 |
| Reusable / 64 | 863.871 | 2550.514 | 82 | 364 |

Across the final 16 reusable samples, RSS was 862.802–863.871 MB and private
memory 2550.509568–2550.513664 MB; threads/handles stayed 82/364. The
per-execution final 16 instead rose to 1086.075–1156.268 MB RSS,
2892.190–2993.857 MB private, 620–785 threads and 1433–1763 handles. Median
final-16 latency was 0.33625 s per-execution and 0.3306 s reusable. All requests
succeeded; weak references to per-operation models were dead and Python tensor
counts/bytes were identical (3 objects / 20 bytes). Neither the 3 GiB RSS nor
1 GiB incremental-private guard fired.

This supports a bounded reusable-worker curve for this isolated workload and
shows thread/handle growth in the per-execution comparison. It does not attribute
the native allocation, prove that a Python/model leak exists, or establish
post-change installed-host boundedness. A synthetic harness stubs unused ComfyUI
CPU model-management imports to avoid creating a second GPU context. Model
release or garbage collection alone is not a native-memory acceptance criterion.

Reproducibility artifacts are preserved outside the repository in the managed
evidence bundle `ComfyUI-LLMClient-docs-20261126-020258`, under
`native-memory-evidence/`. It contains `cpu_compare_scoped.py`,
`cpu_curve_scoped.py`, `cpu_curve_summary.py`,
`continuation/cpu-curve-per.json`, and
`continuation/cpu-curve-reuse.json`; the curves contain 64 samples per mode.
The original harness source layout and the backup-bundle layout differ. These
are environment-specific harnesses and curves, not portable project commands:
they depend on the existing host installation, model weights and Windows
process counters. No private absolute host path is part of this guide.
