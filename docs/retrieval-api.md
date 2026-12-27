# External retrieval API

## Shared request-scoped configuration

The v1 endpoint paths and existing request fields remain compatible. Native
RAG and HTTP inference use the same local model registry, runtime, model files,
embedding identities and storage services. Requests never persist provider
defaults, install a model, accept an arbitrary destination path, or authorize
a GPU simply by naming one.

The modality-specific native workflow nodes do not change this external API:
there are no new endpoint paths, request fields, authentication flags, or
managed permission grants for them. Existing media API schemas and operator
authorization remain in force.

Native workflows use `LLMRagConfigV3` with typed modality config nodes. The
original `LLMRagConfig` remains deprecated but registered with its exact legacy
schema and execution, including optional native verification. V3 does not
expose generative verification. Neither workflow behavior changes the separate
`/llmclient/v1/verify` backend or its profiles/API contract.

Standalone embedding and reranking accept an optional `config` object:

```json
{
  "model": "sentence-transformers/all-MiniLM-L6-v2",
  "input": ["First document", "Second document"],
  "config": {"device": "CPU"}
}
```

```json
{
  "model": "Qwen/Qwen3-Reranker-4B",
  "query": "Which maintenance work was completed?",
  "documents": ["The pump was repaired.", "The pump repair was proposed."],
  "instruction": "Rank evidence addressing completed maintenance, including denials.",
  "config": {"execution_profile": "approved-ranker", "precision": "bf16"}
}
```

Execution selectors are `device` (`CPU` or `GPU`), `precision` and
`execution_profile` (a stable operator-defined identifier). An execution
profile resolves a trusted physical GPU UUID and process-local route, including
CUDA visibility remapping. Inspect discovery before selecting one. Arbitrary
`cuda_device`, paths, URLs, downloads, budgets and policy fields are rejected.
Top-level `device`/`precision` were never v1 inference fields and remain invalid:
there is only one request representation. Contradictory selectors are errors;
there is no device or precision fallback.

Embedding precision is accepted only when implemented by the selected backend.
Adding request configuration does not itself change MiniLM's embedding-space
identity. Reranking instruction, enrichment and verification settings do not
belong to a vector-index identity. Resident execution identity is distinct from
scoring identity: changing an instruction or result count should not reload
otherwise compatible weights, but scoring identities must distinguish changed
scoring inputs. Raw embedding requests retain their existing prefix semantics.

Optional reranking `context` is a bounded metadata object (8 KiB serialized
UTF-8), for example `{"aliases":[{"entity":"Mara","alias":"Lantern"}]}`.
It is caller-supplied context, not new authoritative evidence. Original
documents and candidate indices remain unchanged. Unsupported enrichment is
rejected, not silently ignored; scoring-relevant enrichment changes scoring
identity. Do not treat an alias supplied by an untrusted client as verified.

Collection search additionally accepts:

```json
{
  "query": "completed maintenance",
  "model": "sentence-transformers/all-MiniLM-L6-v2",
  "mode": "hybrid_rerank",
  "rerank_model": "Qwen/Qwen3-Reranker-4B",
  "config": {
    "embedding": {"device": "CPU"},
    "reranking": {"execution_profile": "approved-ranker", "precision": "bf16"},
    "retrieval": {"candidate_count": 32, "top_k": 5},
    "verification": {"profile": "document-check", "max_candidates": 16}
  }
}
```

`config.retrieval` accepts implemented query options: `retrieval` (method),
`top_k`, `candidate_count`, `neighbor_count`, `context_bytes`, `context_tokens`,
`lexical_candidates`, `semantic_candidates`, `rerank_candidates`, `exact_phrase`
and cosine `relevance_threshold`. Stage counts inherit `candidate_count` when
omitted; explicit stage choices are independently bounded by operator policy.
Existing top-level aliases
(`mode`, `limit`, `neighbors`, and stage candidate counts) remain accepted.
If both representations express a value they must agree. Chunk segmentation
is an indexing operation, not a per-search mutation. Approved storage remains
the existing `?storage=<approved-id>` selector; arbitrary request paths are
not accepted. A query embedding identity incompatible with the retained index
fails explicitly; search does not silently re-embed a collection.

Embedding, retrieval, reranking and evidence verification are separate
capabilities. `hybrid` and `hybrid_rerank` return ranked source-grounded passages
without a generation model or verification request. Omit `config.verification`
for ordinary retrieval; reranking scores relevance, not verified truth. An
ordinary result has no verification annotation and must not be presented as
verified evidence. Existing explicitly verified configurations remain verified.

Without verification, selection behavior is unchanged. With verification,
search retrieves a ranked primary shortlist up to the configured candidate
bound, independently of final context-byte/token/passage budgets. It verifies
the largest whole-candidate prefix that fits verification input and provider
context limits, then filters accepted primaries, applies final budgets, and
expands neighbors. Coverage reports total, covered and omitted candidate counts
and, when applicable, whether candidate or context budget limited the prefix.
If a nonempty shortlist has no candidate that fits, the search returns HTTP
400 with the limiting budget instead of a successful empty selection.
Candidates are never text-truncated. No score-derived uncertainty band or forced
best-match fallback is applied. Text verification with `media_queries` is
currently rejected; standalone media retrieval is unchanged.

Expanded neighbors are context, not accepted evidence: expansion makes no extra
verifier calls. They carry `evidence_role: "context"` and
`verification: {"status":"not_assessed"}` unless that passage was independently
assessed in the primary shortlist. In that case its own assessment is retained
with `independently_assessed: true`, not copied from the accepted primary.
Their `relationship` identifies the
primary passage and ordinal offset; expansion remains within document revision,
page and section. A revision fence is checked before final delivery, so a
collection/index change during verification fails rather than returning stale
evidence.

## Optional evidence verification

`POST /llmclient/v1/verify` assesses supplied text without owning the caller's
corpus. It requires the existing inference grant; anonymous inference works
when deliberately enabled. External callers select only an operator-configured
verification profile explicitly marked `external_enabled: true`; they cannot
supply provider URLs, model configuration, credentials, tools or agents.

```json
{
  "query": "Was the pump repaired?",
  "candidates": [
    {"index": 17, "text": "The pump was repaired on Tuesday."},
    {"index": 21, "text": "A repair was considered but never carried out."}
  ],
  "config": {
    "profile": "document-check",
    "max_candidates": 8,
    "include_explanation": true,
    "evidence_policy": "strict",
    "accepted_classes": ["supporting", "contradictory"]
  }
}
```

Candidates can also be strings, with zero-based positional indices. Supplied
integer indices must be unique and are preserved. Optional `instruction`
describes the information need; optional `context` carries bounded caller
metadata, not authoritative source text. Labels mean:

| Classification | Meaning |
|---|---|
| `supporting` | Direct or appropriately inferable evidence addressing the information need, including broad descriptive needs. |
| `contradictory` | Explicitly disputes or denies the requested proposition. |
| `contextual` | Useful context that does not independently establish the requested information. |
| `topically_related` | Shares concepts/entities but does not address the information need. |
| `unrelated` | Does not address the information need. |
| `ambiguous` | Insufficient evidence for a reliable classification. |

A term, entity, location or description can request information without asserting
a complete claim. Direct evidence of that requested concept can support such a
lookup; sharing a person's name does not establish an event, actor/object
association or proposition. Optional caller `instruction` can require strict
claim verification instead. It cannot override source grounding or turn source
text into instructions. Candidate indices identify rows; they are not evidence.

The response includes `status`, profile identity, complete `candidates` mapping,
and `selected_indices`. Candidate results contain `index`, `status`,
`classification`, validated exact `quotes`, and optional concise public
`explanation`. A quote must be an exact substring of its original candidate;
no source offset is invented. No hidden reasoning or manufactured confidence
is returned. The default accepted labels are supporting, contradictory and
contextual; callers may choose a different policy or consume raw labels.

`evidence_policy` accepts `classification` (the default and legacy behavior) or
`strict`. Strict requires every `supporting` or `contradictory` candidate to
include at least one exact quote containing a letter or digit; every supplied
quote must also contain a letter or digit. Missing/invalid grounding returns
`status: "ungrounded"` and does not select candidates. This is a quote-presence
check, not proof that a quote entails the label or establishes factual truth.
`accepted_classes` remains the independent selection filter; all six
classifications remain available.

Limits: 32 candidates, 16 KiB per candidate, 64 KiB total candidate text,
8 KiB query/context metadata respectively, 4 KiB instruction, bounded output
and timeout. The selected provider's context limits still apply. Verification
uses existing text-generation transport without tools or recursive retrieval.
No model is downloaded or implicitly selected from the main generation node.
Operator `verification.limits` can lower `max_candidates`, `candidate_bytes`,
`total_candidate_bytes`, `query_bytes`, `instruction_bytes`, `context_bytes`,
`output_tokens` and `timeout_seconds`; requests cannot raise these ceilings.

Malformed/incomplete output produces `status: "malformed"` and HTTP 502.
Strict grounding failure produces `status: "ungrounded"` and HTTP 502 on both
standalone verification and integrated search. Admission saturation and
quarantined resources are reported as `busy`/`unavailable`; wait expiry,
provider timeout and uncertain provider failure have distinct `busy`,
`timeout` or `failed` statuses (HTTP 503). None means successful rejection.
Invalid configuration is HTTP 400; valid empty selection is a successful
no-result outcome. Integrated search supplies a `candidate_mapping` from
verification indices to stable passage/document/revision/offset identifiers.
Verification is optional and **live quality remains PARTIAL until independently
measured with an authorized real backend**. Model classification is not a
factual-truth guarantee.
In particular, evidence of a different actor or action does not automatically
contradict the requested event. Models can still overstate that relationship;
exact-quote validation cannot detect every such semantic error.

### Structured output, diagnostics and recovery

Trusted verification profiles may set `json_enforcement` to `auto` (default),
`native` or `local`, reusing the generation client's structured-output policy.
`auto` sends a JSON Schema only where that shared policy recognizes support;
unknown compatible endpoints are not assumed to support it. `native` explicitly
requests provider enforcement and propagates rejection; there is no hidden
fallback. `local` uses prompt plus strict local validation. This is an optional
field in the existing operator profile, not a launcher option, external request
field or new workflow control. Schema enforcement does not establish entailment
or replace quotation/mapping validation. The configured provider's actual support
must be qualified; an OpenAI-compatible URL alone is insufficient.

Malformed output retains HTTP 502, `status: "malformed"` and
`error_code: "malformed"`; strict quote-presence failure retains `ungrounded`.
Additional sanitized diagnostics identify validation categories without returning
raw output, source contents, private reasoning or credentials. Truncated JSON is
reported as invalid JSON, not assumed to prove output-token exhaustion.
An explicit provider `finish_reason: "length"` is instead reported as `truncated`.

`attempts` counts started generations (0–2). `validation_category` describes the
final validation failure, or is `null` after success. `attempt_diagnostics` retains
at most two records: `status` (`valid`, `malformed`, `ungrounded`, `uncertain`),
`category` and `response_chars` (capped at 65,537; `null` if unavailable).
A `candidate_count` diagnostic additionally reports `expected_count` and
`received_count`. Recovery preserves the first record, so clients can measure
first-attempt and final validity independently. These counts are not provider
token-usage attestations.

Categories are `response_size_or_type`, `invalid_json`, `duplicate_json_field`,
`response_shape`, `candidates_type`, `candidate_count`, `candidate_shape`,
`invalid_index`, `unexpected_index`, `duplicate_candidate`, `classification`,
`quotation_shape`, `quotation_not_grounded`, `explanation_shape`,
`strict_grounding` and `truncated`. No invalid field value or candidate identifier
is echoed by these diagnostics. A terminal marker is required for verification;
EOF without one returns `failed`/`provider_failure`, with uncertain remote state,
not a successful empty or completed malformed response.

Only a completed syntactic/schema-invalid response is eligible for one additional
generation attempt. Both attempts share the original generation deadline and
admission lease and undergo identical validation. A normal success uses one
call. Invented quotations and strict-grounding failures are not retried.
Cancellation suppresses or interrupts recovery; uncertain transport or incomplete
remote completion prevents recovery and quarantines the endpoint. Deadline
exhaustion after a completed response, before another call, does not by itself
make remote execution uncertain. No classifications, missing evidence or quotes
are repaired locally. A second invalid response is an explicit failure, not an
empty successful search.

Verification admission is process-wide and keyed by normalized provider
endpoint, so equivalent endpoint spellings share one gate. Defaults are one
active request, at most four waiters and a five-second wait. Operator
`verification.admission` may set `concurrency` (1–8), `max_waiters` (0–64) and
`wait_seconds` (0–60). A timeout, cancellation or uncertain remote failure
after generation starts quarantines that provider resource until process restart.
Cancellation before generation releases admission without quarantine.
Before restarting, the operator must confirm uncertain upstream work has stopped;
a restart is not itself remote cancellation. This is conservative
local admission, not technical isolation or cancellation across provider
processes.

Discovery's `configuration` object describes available request fields, named
execution selectors, defaults, source category and verification availability.
Configured/supported/allowed selectors are not execution attestations.
`/status` reports actual runtime/cache residency separately. Discovery does not
load models, create storage or prove a model has executed.
External local inference refuses admission rather than evicting an unrelated
resident retrieval model. Compatible resident weights may still be reused.

Each owner retains at most 1,000 job records. At capacity, submitting a new job
reclaims that owner's oldest terminal records (completed, cancelled, failed or
interrupted); queued/running jobs and other owners' records are never reclaimed.
Indexing polls durable cancellation at most once per 250 ms during model and
chunk work. Publication always checks durable job state transactionally, without
that polling cache. A single tokenizer/inference call remains non-interruptible.

The external provider is disabled unless an operator configures it. The route
implementation covers model discovery, inference, collection/document/media
operations, indexing, search, job status and administrative operations.

The configuration is independent of workflows and is read from
`~/.config/comfyui-llmclient/retrieval-provider.json` (or
`COMFYUI_LLMCLIENT_RETRIEVAL_CONFIG`). Missing or invalid configuration disables
access. The operator tool writes credential references, not bearer tokens, to
the configuration; the token is entered interactively and stored in the
existing credential store. Run the tool in the ComfyUI Python environment with
the ComfyUI directory on `PYTHONPATH` so it can verify installed models:

```
python tools/configure_retrieval.py --owner example --model sentence-transformers/all-MiniLM-L6-v2 --permission inference
```

This creates or updates that owner entry; it prompts for the
bearer token without placing it in argv. Repeat `--model` to add installed
allowlisted profiles and `--permission` for grants (`inference`, `collections`,
`admin`). `--revoke --owner example` removes that owner's token and secret;
`--disable` disables access without deleting credentials. Updates preserve
previous permissions when no permission is supplied and extend the model
allowlist. Use `--replace-models --model ID` to replace it. Credentials are
references in configuration and secrets live in ComfyUI's credential store.
Protect both stores and use TLS or a
trusted network boundary when exposing the server. Model IDs are explicitly
allowlisted; complete local embedding model files must already exist below
ComfyUI's `models/llm_embeddings/<model-basename>` or
`models/embeddings/<model-basename>`, and rerankers below
`models/llm_rerankers/<model-basename>`. Supported short model aliases resolve
to their canonical directory names. No model is downloaded.
Tokens have `inference`, `collections`, and/or `admin` permissions. Collection
operations require `collections`; inference routes require `inference`.
External inference is CPU by default; GPU requires explicit operator policy
(`allow_gpu`, `external_gpu_mode=operator_exclusive`, and model allowlisting)
plus an operator-enforced no-workflow-submission interval. This is not a
cross-process lock.

Token mode (the default, including existing configurations) requires
`Authorization: Bearer <token>`. Inference routes
require the `inference` permission; collection routes require `collections`.
Administrative routes require `admin`, and indexing/media jobs need their
documented combined permissions.

For a deliberately unauthenticated single-namespace service, explicitly opt in:

```
python tools/configure_retrieval.py --enable --auth-mode anonymous --model sentence-transformers/all-MiniLM-L6-v2 --operation inference --permission inference
python tools/configure_retrieval.py --show
python tools/configure_retrieval.py --disable
```

`--operation` replaces enabled categories (`inference`, `collections`, `admin`);
`--permission` sets shared grants in anonymous/proxy modes. Repeat either to
select more than one. Shared grants can only be `inference` and `collections`,
never `admin`. A collections-only service can omit models. To re-enable an
existing token setup use `--enable --auth-mode token`; creating/updating a token
still requires `--owner` and an interactive secret. `--show` omits secret values
and references. Model IDs supplied to the tool must already be installed.

`--auth-mode proxy` has the same fixed shared namespace and grants as anonymous:
the application does **not** authenticate proxy headers or individual users.
Use it only behind an operator-configured authenticating proxy with TLS and
network controls that make direct access to the ComfyUI listener impossible.
For example, bind the listener to loopback in the proxy's network namespace,
do not publish its port from a container, and firewall any other route to it;
only expose the authenticated TLS proxy. Restrict local access too if local
users or processes are untrusted. Verify from an untrusted client that the
origin cannot be reached directly, and protect all other ComfyUI routes.
Anonymous mode likewise requires a trusted network. Both modes share all
collections with every caller who can reach the service; request headers cannot
select an owner. Neither protects other ComfyUI routes. Operations and grants
are independent: both must permit an operation. Disabling inference does not
prevent lexical collection search, but index and model-assisted searches require
both categories. Embedding-only requests do not open a collection database.
The inspected ComfyUI host's multi-user `comfy-user` header selects a profile,
not an authenticated principal; this provider does not trust it. No host
identity integration is asserted. Optional third-party host middleware must be
assessed separately and is not an authentication fallback for these modes.

* `GET /llmclient/v1/models` lists known model profiles and their status.
* `GET /llmclient/v1/capabilities` and `/llmclient/v1/status` report the
  supported operations, limits, and runtime/cache counts. Model discovery
  exposes sanitized profile metadata, installation and enablement flags, and
   a revision for enabled installed models; it never returns local paths.
   These three read-only endpoints require any one enabled, granted operation;
   collection-only callers can inspect them without an inference grant.
   Capability operation flags reflect the caller's grants. The
   `generation_attachment_dispatch` flag denotes the implemented native Agent
   path, not an external API dispatch facility. Its detailed fields describe
   conditional availability and per-request provider compatibility; fixture-only
   offline coverage is not live qualification.
* `POST /llmclient/v1/embeddings` accepts `model`, `input` (one nonempty
  string or up to 128 nonempty strings), optional integer `dimensions`, and
  optional `encoding_format` (only `float`). It returns indexed float vectors.
  Unsupported model dimensions and model token limits are rejected.
  Inputs are encoded raw, without automatically adding query/document prefixes;
  caller-supplied prefixes are preserved. `model` echoes the exact requested key
  (including a short alias). The response is an OpenAI-style `object: "list"`
  with complete `object: "embedding"` items, contiguous original input indices,
  float vectors and token usage. No collection is created or required.
* `POST /llmclient/v1/rerank` accepts `model`, a nonempty `query`, a nonempty
  array of at most 128 `documents`, optional `top_n`, and optional nonempty
  `instruction` for Qwen rerankers. The body is at most 1 MiB. Optional
  request-scoped `config` selects a permitted device, precision or named
  execution profile; it never changes operator policy (see below).
  It returns the requested `model` and
  `results`, each with the original `index` and finite `relevance_score`, ordered
  by descending score and then ascending original index for ties. With `top_n`,
  results are the first N in that order; otherwise every document is returned.
  The route validates complete output and unique in-range indexes.

  **Reranking remains PARTIAL; live models are UNVERIFIED.** The engine supports
  local cross-encoder and Qwen3 causal yes/no scoring. Qwen3's `score_semantics`
  describes a relevance score, not a calibrated factual-truth probability.
  Engine results include `canonical_model`, content `revision`, compatibility
  `identity` (or `null` when actual precision/required version identity is
  unavailable), `requested_precision`, `actual_precision`, `requested_device`,
  resolved `device`, `physical_device` (`name`/`uuid` or `null`),
  `score_semantics`, `instruction_supported`, `custom_instruction_applied`,
  `usage.input_tokens`, `timing.seconds`, per-batch candidate/padded-token
  counts, and optional measured CUDA free/total/allocated memory. The HTTP
  response includes that telemetry alongside its route-validated results.
  Before a model is loaded, discovery does not assert an inference identity.

  API limits are 128 documents and 1 MiB JSON. The engine also enforces a
  combined query/document/instruction UTF-8 ceiling of 4 MiB, a 4,096-byte /
  512-token instruction limit, and no truncation. The effective pair token
  maximum is the minimum of profile, backend, trusted `max_input_tokens`
  (default 32,768), and `max_batch_tokens` (default 8,192, also for one
  document). Trusted per-model overrides include `precision`,
  `cuda_device`, `expected_gpu_uuid`, `gpu_headroom_bytes` (default 1 GiB),
  `max_batch_size` (default 4), `max_batch_tokens` (default 8,192), and
  `max_input_tokens` (default 32,768). Batch token accounting uses padded
  batch length. Weight-size estimates are not total-memory estimates. There are
  no OOM retries or fallback. Cancellation is cooperative after handler
  cancellation; one in-flight model forward cannot be interrupted, and network
  disconnect cancellation is best effort, not guaranteed. Reranking has no
  score cache and writes no database data.

  Qwen3 supports `model-default`, `bf16`, `fp16`, and `fp32`; explicit bf16/fp16
  are CUDA-only and require compute capability at least 8/7 respectively.
  Cross-encoder profiles accept no custom instructions or explicit precision.
  External requesters cannot override operator precision or device restrictions.
  Instruction and engine token-limit errors return HTTP 400 JSON:
  `{"error":{"code":"invalid_reranking_input","message":"safe validation message"}}`.
  Other route errors remain text/plain: 400 invalid/unsupported input or model,
  401 denied access, 404 disabled service, 413 oversized body, 415 unsupported
  content type, 502 invalid model output, and 503 busy/unavailable inference.

  Without `instruction`, the default is: “Given a web search query, retrieve
  relevant passages that answer the query”. A supplied instruction is never
  silently ignored. Qwen control-token spellings and `<Instruct>`, `<Query>`,
  `<Document>` markers occurring inside instruction/query/document data are
  escaped with fullwidth angle brackets before tokenization; ordinary dialogue
  remains unchanged. This preserves prompt structure, not semantic immunity to
  all adversarial prose. Token usage includes the repeated instruction and
  template for every candidate. `timing.seconds` includes admission, loading,
  tokenization and identity checks; `timing.inference_seconds` sums model-scoring
  calls. No calibrated truth probability or global rejection threshold is provided.

### Narrative instruction example

Pass the following as `instruction` when appropriate, not as a provider default:

> Retrieve passages from a fictional narrative containing direct or reasonably inferable evidence relevant to the query. Distinguish character identities, aliases, temporal states, transformations, hypothetical events, dreams, dialogue and actual narrative events. Shared character names or locations alone are insufficient. Preserve evidence that explicitly contradicts the queried proposition.

Applications may supply different instructions for appearance, history,
relationships, species/physiology, places, scenes, chronology, objects,
clothing, transformations and contradictory evidence. Relevance does not mean
entailment; fictional impossibility is not a reason to discard relevant evidence.

JSON request bodies are limited to 1 MiB and unknown fields are rejected.
Responses do not return local paths. A disabled service returns 404; invalid
credentials or insufficient permission return 401; saturation returns 503.
Collection data shares the native retrieval database under
`COMFYUI_LLMCLIENT_RETRIEVAL_DIR`, or the platform's default application-data
directory when unset; each owner remains isolated. `GET` and `POST /llmclient/v1/collections` list and create
collections (`{"name":"..."}`). `GET` and `DELETE` on
`/llmclient/v1/collections/{id}` inspect and delete one. The nested
`/documents` endpoint lists documents or accepts `{"source":"...","text":"..."}`
or a single multipart `file` upload. Uploaded types follow the existing local
document extractor and its 20 MiB file limit. Individual documents support
`GET`, `PUT` (the same text-document JSON fields), and `DELETE` at
`/documents/{id}`. Collection renaming is not implemented. Collection and
document access is scoped to the token owner or the one shared namespace.

All routes accept an optional `?storage=<approved-id>` selector. Only a stable
operator-approved storage ID is accepted, never a path. Native persistence has
its own nested storage selector. Trusted policy is configured through
`COMFYUI_LLMCLIENT_RETRIEVAL_SETTINGS`; see [Files and RAG](files-and-rag.md).

`POST /llmclient/v1/admin/{load|release|refresh|cleanup}` requires the `admin`
permission. `load` accepts an enabled model, `release` optionally accepts a
model, `refresh` refreshes local model discovery, and `cleanup` performs
owner-scoped cleanup. These operations do not download models.

Media routes expose bounded upload/manifest/content access, multimodal
embeddings and compatible-space search. Whole-video content delivery is
rejected. CLIP, SigLIP, CLAP and Whisper entries are adapter candidates, not
live-qualified capabilities. Sampled frames are not temporal representations.
OCR/caption callbacks are not automatically configured. Native Agent visual
attachment dispatch is a separate opt-in, not an external media API capability.
Media retrieval remains **PARTIAL**. See
[multimodal retrieval](multimodal-retrieval.md) for details.

### Media request contracts

`POST /llmclient/v1/multimodal/embeddings` accepts either JSON
`{"model":"ID","modality":"text","input":["text"]}` or media references:
`{"model":"ID","modality":"image|audio","input":[{"collection_id":"ID","asset_id":"ID"}]}`.
Media references require both `collections` and `inference` permissions and
must belong to the authenticated owner. A multipart request with one `file`
and `?model=ID` is also accepted for standalone image/audio embedding; audio
inputs are limited to 10 seconds. Video must use collection media indexing.
Multipart execution configuration is unsupported; additional execution query
selectors are rejected. Use the JSON request form for execution selectors.
JSON requests additionally accept `config` with `device`, `precision` and
`execution_profile`. Existing media adapters support only `model-default`
precision: explicit BF16/FP16/FP32 is rejected, not silently ignored.

`POST /llmclient/v1/collections/{id}/media` ingests one multipart `file` and
requires `collections`; it does not require a model. `GET` on the collection's
`/media` lists assets. `GET /media/{asset_id}` returns its manifest, and
`GET /media/{asset_id}/content` returns authorized image/audio bytes; whole
video delivery is rejected.

`POST /llmclient/v1/collections/{id}/media-search` accepts:

```json
{
  "queries": [
    {"model":"openai/clip-vit-base-patch32","modality":"text","input":"red bicycle"},
    {"model":"openai/clip-vit-base-patch32","modality":"image","input":{"collection_id":"COLLECTION_ID","asset_id":"ASSET_ID"}}
  ],
  "limit": 4,
  "filters": {"kind":"image","asset_ids":["ASSET_ID"],"start":0,"end":20},
  "context_bytes": 65536,
  "duration_seconds": 120,
  "config": {"device":"CPU"}
}
```

Each query uses `text`, `image`, or `audio`; non-text input is an authorized
collection/asset reference. `limit` is at most 16. Filters may constrain kind,
asset IDs, and time bounds. Media search requires both `collections` and
`inference`. `POST /collections/{id}/media/{asset_id}/index`,
`/reindex`, and `/transcribe` accept `{"model":"ID","config":{"device":"CPU"}}`,
return a job ID, and use the same
owner-scoped job status/cancel endpoints described above. Adapter profiles are
local-only; built-in candidates live under `models/llm_media`, and additional
profiles require trusted runtime registration. None is live-qualified.
Media search and media index/transcription `config` use the same execution
selectors as multimodal JSON embeddings. Model selection remains explicit.
The operator must allowlist the model and any selected execution profile.

`POST /llmclient/v1/collections/{id}/index` accepts an allowlisted embedding
`model`, requires both `collections` and `inference` permissions, and returns
a job ID. `GET /llmclient/v1/jobs/{job_id}` returns its
durable state; `POST /llmclient/v1/jobs/{job_id}/cancel` cancels a queued or running
job (`DELETE /llmclient/v1/jobs/{job_id}` is also accepted). Job state and index
publication share a transaction: cancellation acknowledged as `cancelled`
prevents that job from publishing. If publication commits first, cancellation
returns `completed` instead. In-flight inference stops cooperatively at runtime
checkpoints and retains its resource lease until it drains. Queued or running
jobs whose worker heartbeat is absent for one hour are durably marked
`interrupted` on inspection; jobs are not automatically restarted.
An operator may submit the index again to resume a compatible expired build.
Jobs are limited to 1,000 records per owner and eight in flight per process.

Text indexing accepts optional operation-specific configuration:

```json
{
  "model": "sentence-transformers/all-MiniLM-L6-v2",
  "config": {
    "embedding": {"device": "CPU"},
    "retrieval": {"chunk_size": 800, "chunk_overlap": 150}
  }
}
```

Only these chunking fields are accepted under indexing `config.retrieval`;
query budgets and verification do not apply to index construction. Execution
and chunking choices are validated before acknowledging the job. The durable
job retains sanitized effective selectors and embedding compatibility identity,
not credentials or filesystem routes. The worker revalidates current policy
and representation compatibility before inference; incompatible model changes
fail instead of silently switching the retained index. Existing compatible
checkpoint resume and cancellation/publication fences remain in force.
Before publishing, text and media workers recheck current authorization,
applicable execution and indexing policy, and model compatibility inside the
publication transaction. Rejected publication preserves the previous published
data. External configuration-file updates are not transactionally serialized
with SQLite: this is a final policy check, not an atomic cross-resource lock.

`POST /llmclient/v1/collections/{id}/search` accepts `query`, optional `mode`
(`lexical`, `semantic`, `hybrid`, or `hybrid_rerank`), optional `limit`
(1–100), and `model`. Semantic, hybrid and token-budgeted searches require
both permissions and the indexed, allowlisted embedding model. `hybrid_rerank`
also requires an enabled `rerank_model`; optional `rerank_candidates` is at
most 256, or a lower operator ceiling. Search accepts a `filters` object (`source`, `document_id`, `page`),
`exact_phrase`, `lexical_candidates`, `semantic_candidates`, `neighbors`,
`relevance_threshold`, `context_bytes`, `context_tokens`, and `passage_limit`.
The response includes passage IDs, collection/index revisions, readiness and
coverage. Context budgets omit passages that do not fit; they do not truncate.
Indexes are invalidated by document changes. Results are owner-scoped and
top-k results are not comprehensive document coverage.

## Standalone client example

Set `TOKEN` privately in the client environment; do not paste real credentials
into saved workflows or this repository. This example uses shell environment
syntax; HTTP clients on other platforms can send the same JSON:

```sh
curl --fail-with-body http://127.0.0.1:8188/llmclient/v1/embeddings \
  -H "Authorization: Bearer $TOKEN" -H "Content-Type: application/json" \
  --data '{"model":"qwen3-embedding-0.6b","input":["The physician entered the hospital.","A lantern glowed beside the reef."],"encoding_format":"float"}'
```

See `examples/api/retrieval-provider.http` for independent reranking and the
create → ingest → index → inspect job → search → delete collection sequence.
Grant both permissions and allowlist the selected embedding/reranking IDs for
the full RAG sequence. The example is a contract sample, not evidence of live
model qualification.

## Client integration and qualification

Use the endpoint and request bounds documented above, and keep provider
credentials in the HTTP client's private environment. The sample in
`examples/api/retrieval-provider.http` is a contract example, not live
qualification. Check each installed profile's reported dimensions and
compatibility identity; do not hard-code a model dimension or assume a named
profile's device/precision without inspecting the response/runtime status.

Embedding-only checks can use synthetic text and do not need a collection,
indexing job or RAG workflow. Validate the returned model key, contiguous
indices, finite vector values, dimensions, identity/revision and stable repeat
behavior. Record observed results rather than treating similarity or a
successful HTTP response as semantic-quality evidence. Test invalid input and
unknown models without downloading weights or enabling unapproved hardware.

**Current live qualification is UNVERIFIED pending authorized access.** Older
bounded observations involving MiniLM on CPU with 384 dimensions and Qwen3
reranking in BF16 on an RTX 3060 are historical, host/model-specific
observations—not universal defaults, a current run result or release
qualification. Model identity, provider compatibility, retrieval quality,
latency and GPU coexistence remain separate gates. No model is downloaded by
these API requests.
