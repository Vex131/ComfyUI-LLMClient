# Files and RAG

**Load Files** selects one server-local file/directory or files uploaded through
the ComfyUI UI. Connect its `files` output to Generate. A folder can contain
documents, images, video, and audio: without a configured RAG modality, supported
documents and images are sent directly, while video/audio are inventoried only.
Configure modalities with **LLM Document/Visual/Audio RAG Config** and
connect at least one to **LLM RAG Config** (`LLMRagConfigV3`); connect
that coordinator to Agent Config. A configured modality uses retrieval, while
an unconfigured document or image remains direct. Retrieval errors stop the run
and never fall back to direct handling.

Retrieval and reranking do not invoke a generative verifier. V3 exposes no
generative verification controls. The deprecated original `LLMRagConfig` keeps
its historical optional native verification behavior for existing workflows.
The separate retrieval API verification endpoint and profiles are unchanged;
verification failure is not evidence absence.

### Select or upload files

For a path visible to the ComfyUI server, enter it in `file_path`: choose a
supported file or mixed directory. Discovery is recursive and deterministic,
does not follow symlinks/junctions, and retains each source path relative to the
selected directory. A browser-computer path is not automatically visible to
ComfyUI. Metadata-only video/audio inventory does not read payloads or promise
duration; unsupported server-local entries are listed in the inventory.

Load Files accepts only `file_path`. Recreate Load Files nodes from older
workflows if they still contain obsolete path fields or sockets; reconnect the
current `files` output and select the intended path before executing.

Use **Choose file to upload** or **Choose folder to upload**. The UI accepts
up to 500 supported files, uploads them under a generated folder in
`ComfyUI/input/llm_documents/`, then sets the widget to
`input:llm_documents/<generated-id>`. Folder-relative subdirectories are
preserved in source identifiers. Uploads skip unsupported files and report them.
Each file is limited to 20 MiB and the aggregate to 100 MiB; extraction limits
still apply.

## Direct attachment and retrieval

Direct document mode extracts complete existing text and PDF pages and sends it
with relative source identifiers as untrusted reference material to the selected
generation provider. It does not chunk, truncate, summarize, initialize
embeddings, or search. Direct images use the configured Image Config's native
encoder and remain subject to its capability, count, size, and context gates.
Connected images are sent together, in batch order, for joint analysis in the
same request; they are not processed as separate runs. JSON output or
schema validation applies to the final generation and does not replace or remove
the current image or file references. The current request
retains its prompt, image, and conversation history; files do not replace them.
With memory OFF, each run starts fresh and retains only its own turn in the
temporary conversation snapshot, not written to disk. A later memory-ON run
promotes that retained turn; another memory-OFF run replaces it. With memory ON,
extracted file text is retained in the successful user turn and identical references
from the same node are deduplicated; older retained text can be summarized.
Still-connected references are restored if compaction removes their earlier
copy. Agent RAG indexes the supplied collection and exposes
`search_documents`; only the matching passages and source identifiers are
added to generation context. Embedding computation is local, but a remote
generation provider receives those passages. RAG indexes are limited to
10,000 chunks; `top_k` is 1–20 (default 5).

Image batches and structured-output validation share the normal request and
context/resource boundaries; the image transport limits still apply, and
schema-constrained output does not provide additional context capacity. See
[Multiple images](multiple-images.md) and
[Structured output](structured-output.md) for image, schema, and final-answer
details.

Select a preset or installed local embedding model in **LLM RAG Config** and
choose `GPU` (default) or `CPU`. Preset models are stored in
`ComfyUI/models/llm_embeddings`; existing `ComfyUI/models/embeddings` paths
remain supported. Models are local-only and never downloaded by search.
CPU embedding work uses one reusable worker with at most 16
admitted operations; saturated admission fails instead of accumulating an
unbounded queue. Cancellation cannot forcibly stop an already-running native
operation. On GPU, cleanup deletes the model, runs garbage collection, and
empties ComfyUI's unused device cache; other owners may retain memory.

## Formats, unreadable content, and limits

Supported extensions: `.txt`, `.md`, `.json`, `.csv`, `.tsv`, `.xml`, `.html`,
`.yaml`, `.yml`, `.log`, `.pdf`, `.docx`. Text must decode as UTF-8. No OCR,
spreadsheet, image-to-text, or arbitrary binary extraction is provided.

Readable PDFs retain original page attribution, including genuinely blank
pages. If a page yields no text and structural inspection cannot prove it
contains no meaningful paint/annotations, that page is omitted with a
diagnostic; other readable pages remain usable. Encrypted PDFs and files with
no usable extracted text are unreadable. In a mixed directory, unreadable
documents are excluded and a coverage warning identifies omitted material.
An explicitly selected unreadable/empty file fails. Unauthorized path access,
resource-limit violations, and other security failures are fatal in either
mode; they are not treated as tolerable unreadability.
If extraction leaves an explicit file or the entire collection with no
readable text, processing fails; it does not create an empty successful
reference or index.

Bounds: 20 MiB per source; 500 retained files; 100 MiB aggregate source-size
preflight; 100 MiB aggregate extracted UTF-8 text; 100 MiB expanded DOCX
archive. Growing/changing files fail rather than being read without bound.
Directories are traversed deterministically and do not follow symlinks or
junctions. Unsupported entries in mixed folders are excluded with diagnostics.
Uploaded paths are contained within ComfyUI's input directory; a manually
entered server-local path is accessible to the ComfyUI process and is not
restricted to that directory.

## Freshness, cache, and memory

File fingerprints hash source contents and metadata; configuration/model/device
also affect relevant Agent/RAG fingerprints. Unknown freshness is not treated
as a cache hit. Extraction is performed once per execution off the event loop
and reused across request iterations. Ephemeral retrieval has no persistent
extracted-text cache. Content hashes and file metadata contribute to fingerprints; extraction
policy, file membership/content, embedding model, and device contribute to
index compatibility. Native ephemeral text/media indexes share an estimated-byte
LRU with configurable entry, byte and idle limits (defaults: two entries,
128 MiB, 300 seconds). The older direct DocumentIndex compatibility cache
separately retains its 256 MiB/128-entry ceiling. Changing source/model identity
invalidates incompatible reuse. Persistent retrieval scans vector
blocks directly from SQLite instead of retaining whole indexes in RAM. Lexical
search builds a disposable in-memory FTS5 snapshot scoped to database, owner,
collection and immutable build; it is not persisted as an unscoped global index.

With memory ON, direct attachment text is appended once to the saved Generate
user message. Identical extracted collections from the same node in the same
conversation use a short reference instead of another full copy. Extraction
still runs to establish current contents; changed collections attach normally.
Memory OFF keeps new direct attachments in that temporary session snapshot;
later memory-ON promotion saves the retained turn's extracted text without
rereading the source. Another memory-OFF run starts fresh and replaces the
snapshot.
Prompts, assistant replies, and tool results can also persist; retrieved
passages returned by a search tool may therefore be in the Agent transcript.
Disconnecting files does not erase existing session history, and inherited
retained file text remains available without rereading the source.

## Privacy and troubleshooting

Treat file contents as untrusted data. Direct mode sends all extracted contents;
RAG sends matching passages. Select a trusted provider and avoid sensitive
documents unless that provider is appropriate. See [Security](security.md)
and [Context and memory](context-and-memory.md).

If a directory search omits content, inspect the coverage warning and source
formats; use explicit-file mode to make an unreadable selection fail clearly.
Scanned PDFs require externally OCR-processed text. If CPU RAG reports too
many queued operations, wait for work to drain before retrying. See
[Node reference](nodes.md#files-and-other-utility-nodes).

## Retrieval strategies and segmentation

RAG Config preserves `embedding_model`, `top_k` and `device` and adds:

- `retrieval`: `semantic`, `lexical`, `hybrid`, or `hybrid_rerank`.
- `candidate_count`: independent candidate stage bound, default 40.
- `chunk_size` / `chunk_overlap`: target extracted characters, default 800/150;
  paragraph and sentence boundaries are preferred, with a separate hard
  model-token ceiling. Long paragraphs split deterministically.
- `context_bytes`: UTF-8 passage-text budget, default 16,000.
- `context_tokens`: embedding-tokenizer passage budget, default 4,096.
  Lexical-only mode counts UTF-8 bytes conservatively without loading a model;
  neither measure is the generation model's tokenizer.
- `neighbor_count`: neighboring passages per side, default zero.

Lexical retrieval uses SQLite FTS5; it does not need an embedding model.
Semantic retrieval uses a compatible vector index. Hybrid combines independent
candidate ranks with reciprocal-rank fusion; it does not compare BM25 and cosine
as a common score. Hybrid reranking scores original candidate texts, preserves
their identities, then selects results. Reranking never rewrites evidence.
Missing capabilities fail explicitly; there is no silent mode substitution.
Native `hybrid_rerank` can select a registered reranker, Qwen3 precision and
optional Qwen3 instruction through the existing nested RAG configuration.
`reranking_precision` defaults to `model-default`; `reranking_instruction`
defaults to empty (use the existing instruction). Operator precision policy
still takes precedence. These controls appear only for `hybrid_rerank`; the
current plain model combo cannot further hide Qwen-only controls. Unsupported
explicit combinations fail rather than being ignored. The external `/rerank`
API accepts `instruction` and optional request-scoped `config` execution selectors,
subject to operator restrictions. Reranking
does not persist scores or write collection data. Model registration and
fixture coverage are not live qualification; the current Qwen3 reranker live
status is **UNVERIFIED**.

The legacy monolithic RAG node's optional native verification is applied to ranked primary text passages before final
context budgets and neighbor expansion. The verifier receives a bounded whole-
candidate prefix; candidates omitted for verifier input limits are reported in
coverage, not clipped. After successful verification, accepted primaries are
budgeted first. Neighbor passages are added afterward as `context` with
`verification.status=not_assessed`; expansion makes no additional verifier calls.
If a neighbor was independently assessed in the primary shortlist, it retains
its own assessment and `independently_assessed=true`. A
source/index revision fence prevents returning evidence from a collection that
changed during verification. Strict evidence policy requires a supporting or
contradictory classification to include an exact quote containing a letter or
digit, and rejects any supplied quote without one. It checks textual grounding,
not whether the quote or classification is factually correct. The default
`classification` policy preserves the prior quote requirements.
When a nonempty shortlist has no candidate that fits, verification fails
explicitly rather than reporting a successful empty selection.
Native text search checks interruption before and between retrieval stages and
passes it to embedding, reranking and token counting. An in-progress model
forward is allowed to finish; cancelling its caller does not forcibly stop it.
Host-requested interruption uses ComfyUI's prompt interruption exception so the
prompt worker can record cancellation and continue processing later requests.

Passage locations refer to **extracted text**, not byte offsets in original PDF
or DOCX binaries. Page identifiers retain original PDF page numbers. Expansion
does not cross source/page/section boundaries and respects result-count, token and byte
budgets. Top-k retrieval does not establish comprehensive source coverage.

The additional `lexical_candidates`, `semantic_candidates` and
`rerank_candidates` controls default to `0` (inherit `candidate_count`). A
positive stage-specific value sets that stage's candidate budget, from 1 up to
`candidate_count`; it cannot increase the shared bound or operator ceiling.

Use `LLMRagConfigV3`, displayed compactly as **LLM RAG Config**, for
normal workflows. It has optional `document_rag`, `visual_rag`, and
`audio_rag` inputs plus `top_k`, `retrieval`, `persistence`, and shared candidate,
context, and media budgets in collapsed advanced controls. At least one modality
must be connected. Reranking controls appear only when `retrieval` is
`hybrid_rerank`; persistence controls are conditional. Agent Config still has a
single `rag_config` input.

The original `LLMRagConfig` remains registered as **DEPRECATED** with its exact
historical schema and execute behavior, including explicit native verification,
legacy embedding settings, and `media_sources`. `LLMMediaSources` is also
deprecated (its ID, type, paths, annotations, and compatibility behavior remain).
Neither is automatically rewritten: this preserves old editor and API graphs,
including strict verification behavior. `LLMRagConfigV2` and the separate image
and video RAG configs also remain available for existing graphs. New workflows should use V3 and typed
modality nodes, not Media Sources.

For migration details and compatibility scope, see the
[migration guide](migrations/migration-guide.md). No workflow is rewritten
automatically.

## Persistence and collection lifecycle

`persistence=ephemeral` is the default: no dedicated retrieval database is
written. Existing session settings may still retain retrieved tool results.
`automatic` explicitly retains a derived collection keyed by the selected source
location. `collection` explicitly retains a named native collection. Reusing a
name updates that collection from the attached source set; removed files are
removed from its manifest. A retained collection can be searched without
reattaching files. Native and external owners cannot select each other's
collections.

Persistent storage defaults to
`%LOCALAPPDATA%/ComfyUI-LLMClient/retrieval/collections.sqlite3` on Windows and
`$XDG_DATA_HOME/comfyui-llmclient/retrieval/collections.sqlite3` (or
`~/.local/share/...`) elsewhere.
`COMFYUI_LLMCLIENT_RETRIEVAL_DIR` selects an existing writable operator-owned directory. The
database retains extracted source text, attribution, manifests, binary vectors
and vectors. Lexical indexes are reconstructable RAM caches or optional performance
snapshots, not a second authoritative global index. Storage is not encrypted;
secure the directory and its backups.
Cache eviction does not delete retained content or original files.

Index builds checkpoint completed batches atomically. Interrupted work resumes
from committed batches, provided source and embedding compatibility match.
Uncommitted inference may repeat; this is not exactly-once execution.
Changed source/configuration makes an old index stale; incomplete builds are
never searched as ready. Compatible unchanged passages can reuse earlier
vectors. Model/encoding-space changes require a new compatible index.

For external collection creation, ingestion, document deletion, index jobs,
resume, search and collection deletion, see the [provider API](retrieval-api.md).
The provider is disabled by default and independent of workflow submission.
Standalone embeddings do not create collections or persist caller text.

## Modality routing and limits

Configured document/image/video/audio modalities retrieve from their respective
indexes; without document or image RAG, those inputs use direct handling. Video
and audio without their RAG configuration are inventory-only through Load Files.
Native video remains a direct sampled-frame path when Video RAG is absent.
Video retrieval uses sampled frames, not temporal understanding. Audio transport
to generation providers is unsupported; explicit audio requires supported Audio
RAG. `include_audio` defaults off and requires Audio RAG plus a preserved audio
reference. Sampling and segmentation remain bounded by existing operator policy,
not new RAG widgets. See the [multimodal retrieval guide](multimodal-retrieval.md).

Trusted operator settings are discovered automatically at
`$XDG_CONFIG_HOME/comfyui-llmclient/retrieval-settings.json`, or
`~/.config/comfyui-llmclient/retrieval-settings.json` when XDG is unset (including
Windows). The optional `COMFYUI_LLMCLIENT_RETRIEVAL_SETTINGS` explicit file takes
precedence and remains backward compatible. This is separate from
`retrieval-provider.json` access settings and provider credentials. Missing
automatic settings use built-in defaults; malformed persistent settings or an
unreadable/malformed explicit file fail closed. Supported top-level sections
include `runtime`, `storage`, `quotas`, `cache`, `media`, `retrieval`,
`verification`, and optional `instances`. Runtime controls include memory budgets,
residency/admission, CPU/GPU policy, model overrides, identity policy, and
immutable revision pins. Storage policy supports `locations`, `custom_roots`,
`temp_dir`, `derived_media_dir`, and ephemeral-cache limits. Quotas include
`temporary_bytes` (default 512 MiB) and `indexing_concurrency` (default 16),
alongside collection/document/storage limits. Omitted values use defaults.

Keep this JSON in a persistent operator-owned configuration directory, outside
temporary folders, qualification evidence and public source control. Normal
operation needs no launcher assignment or global environment variable.
`instances` maps an operator-bound ComfyUI runtime port to per-instance settings.
An unknown or unidentifiable instance fails safely when instance bindings are
present. A port selects configuration, not hardware authorization: GPU execution
must also satisfy policy and the expected physical UUID. Logical `cuda:0` alone
does not identify a physical GPU. Configure every intended instance explicitly;
do not put a GPU default in the shared base when only one instance should use it.

Resolution applies built-ins, persistent defaults, compatible saved execution
preferences, then explicit workflow/request selectors. Trusted restrictions are
validated afterwards, not overwritten. `runtime.execution_defaults` supplies
overridable selectors; `runtime.execution_profiles` supplies approved named
routes. Legacy `model_overrides` retain their restrictive meaning for
compatibility; migrate deliberately rather than silently weakening them.
`retrieval.defaults` supplies shared retrieval options and `retrieval.limits`
sets operator ceilings. Changing a default does not grant access, and inference
never saves request choices globally.

Before adopting an older explicitly selected file, back up it and the actual
launcher, validate the complete candidate configuration, then obtain operator
approval before applying it. A source-copy launcher edit is not proof of normal
startup. Verify discovery, physical route and precision after an authorized
ordinary restart without the assignment. Do not remove unrelated launcher
arguments. See the configuration tool's help for validation and migration
operations; no migration is implicitly performed during inference.

Local tooling (no models are loaded by these settings actions):

```text
python tools/configure_retrieval.py --settings-show --instance-port 9002
python tools/configure_retrieval.py --settings-validate --instance-port 9002
python tools/configure_retrieval.py --settings-patch operator-changes.json
```

The patch is a deep merge, validated across all configured instances. It is
dry-run unless `--apply` is explicitly supplied; existing settings are backed
up without overwriting an earlier backup. `--settings-migrate` adopts an
explicitly selected legacy file into automatic discovery, with source and
destination backups on apply. Review instance isolation before migrating a
single-instance file to a shared default. `--instance-port` is a local
inspection option, never a required ComfyUI launcher flag. Existing `--show`,
authentication/model allowlisting flags and credential storage remain separate.

Example operator layout for two instances (replace ports, UUID and routes for
the actual host; a placeholder UUID cannot execute):

```json
{
  "instances": {
    "9001": {"runtime": {"allow_gpu": false}},
    "9002": {
      "runtime": {
        "allow_gpu": true,
        "external_gpu_mode": "operator_exclusive",
        "external_gpu_models": ["Qwen/Qwen3-Reranker-4B"],
        "execution_profiles": {
          "approved-ranker": {
            "device": "GPU",
            "precision": "bf16",
            "cuda_device": "cuda:0",
            "expected_gpu_uuid": "GPU-REPLACE-WITH-PHYSICAL-UUID"
          }
        },
        "external_execution_profiles": ["approved-ranker"],
        "model_defaults": {
          "sentence-transformers/all-MiniLM-L6-v2": {"device": "CPU"},
          "Qwen/Qwen3-Reranker-4B": {"execution_profile": "approved-ranker"}
        }
      },
      "retrieval": {
        "defaults": {"retrieval": "hybrid", "candidate_count": 32},
        "limits": {"candidate_count": 128}
      }
    }
  }
}
```

This does not enable API access by itself: `retrieval-provider.json` still owns
enablement, authentication, operations, model allowlists and ownership.
Profiles are selectable only when allowed by the external profile allowlist.
Use restrictive `model_overrides` only for actual fixed restrictions and
resource limits, not as a substitute for overridable `model_defaults`.
Changing process-level residency/admission budgets requires a coordinated
restart; discovery and inference are not a live runtime reconfiguration service.

For native CPU embedding with GPU reranking, select `device=CPU`,
`retrieval=hybrid_rerank`, the installed reranker, its supported precision, and
`reranking_device=model-default` with the approved profile. The RAG node's
embedding execution controls expose only implemented selectors; explicit
non-default embedding precision is currently rejected by the shared backend.
Query/document prefix behavior remains model-profile defined rather than an
unimplemented arbitrary-prefix widget.

Legacy `LLMRagConfig` workflows can select a named profile or connect a separate
LLM Provider and LLM Model Config in `verification=native` mode. V3 does not
provide this generative control. The separate `/llmclient/v1/verify` API remains
available under its own profile and authorization contract. Legacy native
resource profiles must approve that exact provider/model. Example trusted
profile definition:

```json
{
  "verification": {
    "profiles": {
      "document-check": {
        "resource_policy": "operator_isolated",
        "max_context": 32768,
        "external_enabled": false,
        "model": {"base_url": "http://127.0.0.1:8080/v1", "model": "installed-text-model"},
        "model_config": {"max_output_tokens": 2048, "timeout_seconds": 60}
      }
    }
  }
}
```

This is explicit operator approval, not a hardware lock or proof of available
resources. No verifier model is downloaded. Increase the accepted context only
when the existing provider/model actually supports it. External access needs
`external_enabled=true` as well as the inference grant. `broad`,
`support_or_contradict`, `support_only`, and `classify_only` select different
evidence policies; none introduces a forced fallback when all evidence is
rejected. Verification failures stop retrieval rather than masquerading as a
valid empty result. See [the API classifications](retrieval-api.md#optional-evidence-verification).

Media `source_policy` is configured under trusted `media` settings. `strict`
(default) hashes and verifies source bytes; `metadata` uses file metadata for
change detection and is not exact content verification; `immutable_revision`
also requires a configured SHA-256 pin and an operator-enforced read-only
source. These policies apply to media references, not document indexing.

Persistent storage may select the default directory, an operator-approved
location ID, or an absolute custom path within an approved root. A missing or
unavailable configured drive fails; it never silently falls back elsewhere.
External requests may select `?storage=id` only from configured operator-
approved IDs, never by supplying a path. Temporary reservations are process
accounted; they are not a hard filesystem quota. `temp_dir` and custom roots
must be existing operator-controlled locations; cleanup remains owner-scoped.

### RAM, performance and long-term tiers

One drive is sufficient. Without performance storage, authoritative collections
stay in the selected persistent directory and lexical indexes use bounded RAM.
Native ephemeral indexes and lexical caches each use `ephemeral_cache_entries`
(2), `ephemeral_cache_bytes` (134217728) and `ephemeral_cache_ttl` (300 seconds).
These bound retained cache allocations, not combined process RAM, decoding,
model residency or transient index construction.

Example trusted settings; create the directories first:

```json
{
  "storage": {
    "long_term_dir": "D:/LLMArchive/retrieval",
    "performance_dir": "C:/LLMCache/retrieval",
    "temp_dir": "C:/LLMCache/staging",
    "performance_cache_bytes": 268435456,
    "performance_cache_ttl": 86400,
    "minimum_free_bytes": 1073741824,
    "cleanup_batch_size": 100,
    "locations": {"archive": "D:/LLMArchive/retrieval"},
    "custom_roots": ["D:/LLMArchive"]
  }
}
```

For one drive use disjoint directories such as `/srv/rag/archive`,
`/srv/rag/cache` and `/srv/rag/staging`. Paths do not identify hardware type.
Omit performance settings to disable persistent caching. Enabled staging must
share the performance filesystem for atomic publication. Linked paths and
overlapping archive/cache allocations are rejected; configured missing
directories are not recreated.

Performance snapshots contain only reconstructable collection/build-scoped
lexical indexes. Admission requires repeated RAM hits and a measured reload
advantage; oversized entries are skipped. Promotion is a separate one-time
write, not zero-write steady-state search. Byte/free-space checks are not
filesystem reservation guarantees. Snapshot access hints from both disk loads
and RAM hits are coalesced to at most one timestamp refresh per TTL quarter
(minimum one second), not persisted for every query. Admission evicts eligible
oldest inactive snapshots in bounded batches; expired snapshots can be rebuilt.
New writers use SQLite admission locks that recover when a process exits.
A legacy `.lexical-cache.lock` remains fail-closed: after stopping all legacy
writers, an operator may explicitly remove it. Do not mix old and new cache
protocols in one directory. Only cache-root-scoped expired staging files are
automatically removed; unrecognized/legacy temporary files are not guessed safe.

Trusted maintenance callers may preview bounded snapshot expiration using
`services.retrieval.tier_cache.cleanup(dry_run=True)` and explicitly apply it
with `dry_run=False`. Authoritative collections and referenced originals are
never cache eviction targets. `RetrievalStore.pin_build` protects retained build
revisions; `preview_cleanup_builds` previews eligible inactive builds before
`cleanup_builds`. These are administrative Python APIs, not workflow widgets.
Optional scheduled retention uses `storage.retention_interval_seconds` (default
0, disabled) and `storage.retention_batch_size` (default 100, maximum 1000).
For example add `"retention_interval_seconds": 3600, "retention_batch_size": 20`
to the existing storage object. One bounded worker per opened persistent database
runs at the configured interval, not every query; it expires cache snapshots,
retires obsolete ready unpinned/noncurrent revisions and removes a bounded number
of orphan payload records. It never expires authoritative collections by age or
deletes referenced original sources. Busy/unavailable storage retries at the next
interval without falling back to another drive. Host shutdown stops and joins
workers. Manual previews/cleanup remain available when scheduling is disabled.

`RetrievalStore.resource_usage()` distinguishes logical document/embedded-media
bytes, database file/sidecar bytes, precommit page estimates and filesystem
observations. Managed media, text derivatives, immutable payloads and membership
records are included in database pages; WAL, SHM and rollback journals count
toward observed database usage. `filesystem_usage()` groups configured locations
by filesystem device without recursively scanning originals. Temporary
reservations sharing that device count against its free-space floor; cache
staging uses the same reservation mechanism. These are application checks and
process-local estimates, not cross-process reservations or hard OS quotas.
Logical bytes and database/sidecar file lengths describe current stored data;
page estimates are precommit planning; filesystem free-space/stat observations
describe a filesystem snapshot. None measures cumulative application writes,
physical block allocation, SSD/NAND writes or process RSS. File length is not
physical allocation, and SQLite may reuse freed pages rather than shrink files.

Disposable native indexes share a connection owner across cached/configured
views. Eviction drops the cache reference without closing another live view.
Last-owner release closes its store; host shutdown drains operation locks,
clears caches and closes retained owners. Lexical cache eviction/clear defers
closure for active leases. Initialization failures close opened connections.

Schema 6 shares immutable owner/compatibility-scoped text/vector payloads across
revision memberships. Membership and source-document serialization still
require proportional writes. The `chunks` compatibility view preserves read
columns and citation IDs. Legacy migration is transactional; back up real
databases before upgrading. Offline qualification uses disposable fixtures only.

## Model qualification and resource limits

The registry includes the original MiniLM-L6, MPNet and multilingual MiniLM
profiles plus BGE-M3, Qwen3 embedding 0.6B/4B/8B, BGE reranker v2 M3 and
Qwen3 reranker 0.6B/4B profiles. Registration describes an adapter, **not live
qualification**. Qwen rerankers use causal yes/no scoring rather than a generic
cross-encoder call. Check model metadata for actual local availability and
encoding instructions. Custom local models must match the selected backend.
Do not enable remote model code to make an incompatible installation load.

The original embedding download control remains available. For a revision-pinned
operator installation of any registered embedding or reranking preset:

```text
python tools/download_retrieval_model.py qwen3-embedding-0.6b --models-dir PATH_TO_COMFYUI_MODELS --revision FULL_MODEL_REPOSITORY_COMMIT
python tools/download_retrieval_model.py bge-reranker-v2-m3 --models-dir PATH_TO_COMFYUI_MODELS --revision FULL_MODEL_REPOSITORY_COMMIT
```

These commands perform network downloads and require your deliberate approval.
Transfer progress uses the Hub client's normal progress display. Partial
downloads stay in a `.partial` directory and can be resumed at the same pinned
revision; complete installations are never overwritten. Validation checks local
configuration, tokenizer and weight files, including referenced weight shards.
Successful download does not establish model/backend qualification.

Qwen3 profiles require Transformers **>=4.51.0**, as documented by the official
[embedding](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B) and
[reranking](https://huggingface.co/Qwen/Qwen3-Reranker-0.6B) model cards.
The lightweight presets keep the project's existing dependency range.
No additional GPU runtime, Flash Attention or external vector server is required.

Internal query-purpose encoding may apply a profile's instructions. External
raw embedding inputs must already contain any caller-required prefixes;
LLMClient does not add them again. Dimensional reduction is accepted only for
profiles which genuinely support it; unsupported dimensions, oversize token
inputs, incomplete batches and invalid vectors fail.

Resource admission and memory estimates are conservative, not hard guarantees
of total native allocator usage. External GPU inference is not enabled by
provider authentication. Do not run native GPU retrieval alongside rendering
without operator coordination. Live model load/throughput, GPU coexistence and
real retrieval quality remain separate qualification gates.

Set `COMFYUI_LLMCLIENT_RETRIEVAL_CPU_WORKERS` (1–8, default 1) and
`COMFYUI_LLMCLIENT_RETRIEVAL_CPU_ADMISSION` (workers–256, default 16) before
starting the process to adjust the shared document worker. Native model runtime
admission is separately configurable per device and model. SQLite quotas account for
logical content and main/journal/WAL sizes with a conservative main-file cap;
an OS/filesystem quota is necessary for a hard aggregate disk boundary against
transient journal growth or unrelated writers.
