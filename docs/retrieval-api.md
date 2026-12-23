# External retrieval API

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
  array of at most 128 `documents`, and optional `top_n`.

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
  "duration_seconds": 120
}
```

Each query uses `text`, `image`, or `audio`; non-text input is an authorized
collection/asset reference. `limit` is at most 16. Filters may constrain kind,
asset IDs, and time bounds. Media search requires both `collections` and
`inference`. `POST /collections/{id}/media/{asset_id}/index`,
`/reindex`, and `/transcribe` accept `{"model":"ID"}`, return a job ID, and use the same
owner-scoped job status/cancel endpoints described above. Adapter profiles are
local-only; built-in candidates live under `models/llm_media`, and additional
profiles require trusted runtime registration. None is live-qualified.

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

`POST /llmclient/v1/collections/{id}/search` accepts `query`, optional `mode`
(`lexical`, `semantic`, `hybrid`, or `hybrid_rerank`), optional `limit`
(1–100), and `model`. Semantic, hybrid and token-budgeted searches require
both permissions and the indexed, allowlisted embedding model. `hybrid_rerank`
also requires an enabled `rerank_model`; optional `rerank_candidates` is at
most 100. Search accepts a `filters` object (`source`, `document_id`, `page`),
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

## Illustria activation and CPU qualification

Illustria can reuse its existing ComfyUI provider connection. In trusted
anonymous mode use **no additional LLMClient token**. If that connection traverses
an authenticating host/proxy, retain its existing authentication; do not replace
it with a new credential. This repository has no authoritative current Illustria
adapter source: the client limits below are the previously supplied envelope,
not a newly verified Illustria contract.

| Adapter setting | Value |
| --- | --- |
| ComfyUI base URL | `http://100.84.76.75:8189` (confirm updated instance) |
| Embedding endpoint | `/llmclient/v1/embeddings` |
| Registered model | `sentence-transformers/all-MiniLM-L6-v2` |
| Dimensions | Profile default 384; confirm actual response, do not override |
| Authentication | None in explicitly enabled trusted anonymous mode; otherwise existing host/proxy boundary or optional LLMClient bearer mode |
| Conservative client envelope | At most 16 strings, 1,200 UTF-8 bytes each, 16,384 aggregate bytes; approximately 30-second timeout |
| Input policy | Raw strings, including caller prefixes, preserved |
| Compatibility identity | Response `identity` binds model content/profile/input policy; persist with client index and rebuild on change; `revision` identifies installed model content |
| Qualification | Offline fixtures are not live inference or semantic recall evidence |

### Coordinated activation (operator only)

Source edits here do not update the running remote instance. Before activation,
confirm which ComfyUI process serves port 8189, its custom-node checkout and
Python environment. Compare the corrective checkout's hashes to the deployed
files (`Get-FileHash` or `git diff` on each host); node registration alone does
not identify the code revision. Obtain deployment/restart authorization first.
Back up any existing collection database **consistently**, including committed
WAL contents, before an authorized migration; copying only a live `.sqlite3`
file is not sufficient. Embedding-only qualification must not open collections,
run indexing, or require a retrieval database.

In PowerShell **on the confirmed target host**, use the actual ComfyUI and
custom-node paths (the sample paths below describe the known local checkout,
not an assumed remote installation):

```powershell
$ComfyRoot = 'C:\Users\ahmed\ComfyUI'
$PluginRoot = 'C:\Users\ahmed\Documents\ComfyUI-LLMClient'
$Python = Join-Path $ComfyRoot 'venv\Scripts\python.exe'
$env:PYTHONPATH = $ComfyRoot
Set-Location $PluginRoot
& $Python tools/configure_retrieval.py --enable --auth-mode anonymous --replace-models --model sentence-transformers/all-MiniLM-L6-v2 --operation inference --permission inference
& $Python tools/configure_retrieval.py --show
```

These commands change operator configuration: do not run them as part of a
read-only inspection. Ensure the service process reads the same provider config
path (`COMFYUI_LLMCLIENT_RETRIEVAL_CONFIG` if explicitly set), account, installed
model root and settings file. CPU is the external default; remove any explicit
GPU override/allowlist for this model or set its trusted
`runtime.model_overrides` entry to `{"device":"CPU"}`. Do not overwrite an
existing settings file wholesale. Configuration is read per request, but new
Python source requires an authorized reload/restart. No RAG workflow is needed.

To enable collections explicitly, repeat the command with both
`--operation inference --operation collections --permission inference --permission collections`.
To disable inference but retain lexical collections, use
`--enable --operation collections --permission collections`.
To disable the external service entirely:

```powershell
& $Python tools/configure_retrieval.py --disable
```

Proxy authentication uses `--auth-mode proxy` only with a genuinely
authenticating reverse proxy and an inaccessible direct origin. Use the existing
proxy URL/credentials rather than an unprotected listener address in that case.
Token references and stored secrets are retained when switching modes.

### Discovery (no model inference)

After authorized activation, confirm source identity and CPU routing before
inference. Keep response evidence sanitized; do not save headers or credentials:

```powershell
$Base = 'http://100.84.76.75:8189'
$Headers = @{} # Trusted anonymous mode. Otherwise reuse existing host-auth headers privately.
Invoke-RestMethod "$Base/object_info/LLMRagConfig" -Headers $Headers -TimeoutSec 30
Invoke-RestMethod "$Base/object_info/LLMMediaSources" -Headers $Headers -TimeoutSec 30
Invoke-RestMethod "$Base/llmclient/v1/models" -Headers $Headers -TimeoutSec 30
Invoke-RestMethod "$Base/llmclient/v1/capabilities" -Headers $Headers -TimeoutSec 30
Invoke-RestMethod "$Base/llmclient/v1/status" -Headers $Headers -TimeoutSec 30
```

Expected: both native nodes registered, MiniLM installed and enabled, model
device CPU, and anonymous administrative capability false. Disabled endpoints
return 404; do not infer a registration failure solely from that response.
An anonymous POST to `/llmclient/v1/admin/load` with an invalid/unallowlisted model
must return 401 without loading anything. Do not exercise actual model release,
cleanup or configuration mutation to test the protection.

### Inference (separate explicit authorization required)

Authorize **one installed MiniLM model on CPU, synthetic strings only**, after
confirming the host is available. Do not download weights, use a GPU or load a
reranker. This request is the first actual model invocation:

```powershell
$Model = 'sentence-transformers/all-MiniLM-L6-v2'
function Get-Embedding($Inputs) {
    $Body = @{model=$Model; input=$Inputs; encoding_format='float'} | ConvertTo-Json -Depth 5 -Compress
    Invoke-RestMethod "$Base/llmclient/v1/embeddings" -Method Post -Headers $Headers -ContentType 'application/json; charset=utf-8' -Body ([Text.Encoding]::UTF8.GetBytes($Body)) -TimeoutSec 30
}
$Clock = [Diagnostics.Stopwatch]::StartNew()
$Single = Get-Embedding @('A cat rests on a sofa.')
$Clock.Stop()
$ColdSeconds = $Clock.Elapsed.TotalSeconds
$Texts = @('A cat rests on a sofa.', 'A kitten sleeps on a couch.', 'The submarine crossed the ocean.')
$Clock.Restart()
$Batch = Get-Embedding $Texts
$Clock.Stop()
$WarmSeconds = $Clock.Elapsed.TotalSeconds
$Repeat = Get-Embedding $Texts
$Prefix = Get-Embedding @('query: A cat rests on a sofa.')
```

Validate every response: `object=list`, exact `$Model`, contiguous indices in
input order, exactly 384 finite numeric values per vector, and nonempty stable
`identity` and `revision`. Compare the first batch vector with `$Single.data[0].embedding`
and repeated vectors (small numeric tolerance); compare cosine similarity for
the similar pair versus the unrelated string and report the observations, not a
guaranteed quality score. Record cold/warm/request latency, response UTF-8 bytes,
status before/after and configured model residency. A model may unload after
each call under on-demand policy: that is not a contract failure.

Also test a bounded 16-string request within Illustria's envelope, caller prefixes
as both single and batch inputs, and rejected empty input, unknown model and
incompatible dimensions. Record actual status/error responses. Do not force
384 through a model profile that reports another dimension. Reject redirects
and HTML login pages rather than treating them as embedding JSON.

Example request (fixture contract, **not a verified live response**):

```json
{"model":"sentence-transformers/all-MiniLM-L6-v2","input":["A cat rests on a sofa."],"encoding_format":"float"}
```

The response contains `object: "list"`, the exact model key, `identity`, `revision`,
`data: [{"object":"embedding","index":0,"embedding":[...]}]`, and `usage`.
Full live vectors should not be copied into ordinary documentation.
No current live response is supplied until authorized qualification succeeds.
Illustria must separately confirm its current adapter limits and conduct its
realistic-story evaluation. Its **90% recall gate is unchanged and unqualified**;
provider interoperability does not establish recall.
