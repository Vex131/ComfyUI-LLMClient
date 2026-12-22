# Files and RAG

**Load Files** selects one server-local file/directory or files uploaded through
the ComfyUI UI. Connect its `files` output to Generate. Without an Agent Config
and RAG setup, Generate sends files as complete direct references; it does not
perform retrieval.
direct attachment. Agent uses direct attachment if files are connected and
Agent Config has no RAG config; a valid connected RAG config selects retrieval.
Invalid RAG configuration or retrieval failure stops the run—it never silently
falls back to direct mode.

### Select or upload files

For a path already visible to the ComfyUI server, enter it in `file_path`:
choose one supported file or a directory. Directory discovery is recursive
and deterministic, skips symlinks/junctions, and retains each source path
relative to the selected directory. A path on the browser computer is not
automatically visible to ComfyUI.

Load Files accepts only `file_path`. Recreate Load Files nodes from older
workflows if they still contain obsolete path fields or sockets; reconnect the
current `files` output and select the intended path before executing.

Use **Choose file to upload** or **Choose folder to upload**. The UI accepts
multiple supported files, uploads them under a generated folder in
`ComfyUI/input/llm_documents/`, then sets the widget to
`input:llm_documents/<generated-id>`. Folder-relative subdirectories are
preserved in source identifiers. Unsupported files are skipped and reported.
The UI caps selection at 500 files and 20 MiB each; server-side aggregate and
extraction limits still apply.

## Direct attachment and retrieval

Direct mode extracts complete readable text and sends it with relative source
identifiers as untrusted reference material to the selected generation
provider. It does not chunk, truncate, summarize, initialize embeddings, or
search. Connected images are sent together, in batch order, for joint analysis
in the same request; they are not processed as separate runs. JSON output or
schema validation applies to the final generation and does not replace or remove
the current image or file references. The current request
retains its prompt, image, and conversation history; files do not replace them.
With memory OFF, new direct file references are retained in the temporary
conversation, not written to disk. Enabling memory later promotes them along
with the pending conversation. With memory ON, extracted
file text is retained in the successful user turn and identical references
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
`ComfyUI/models/llm_embeddings`. The model is loaded for indexing/search and
released afterward; a bounded cache can retain up to two indexes/vectors, not
model weights. CPU embedding work uses one reusable worker with at most 16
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
and reused across request iterations. There is no persistent extracted-text
cache. Content hashes and file metadata contribute to fingerprints; extraction
policy, file membership/content, embedding model, and device contribute to
index compatibility. The index cache is capped at two and changing any of
those inputs invalidates reuse. RAG vectors may remain cached, but model
weights do not.

With memory ON, direct attachment text is appended once to the saved Generate
user message. Identical extracted collections from the same node in the same
conversation use a short reference instead of another full copy. Extraction
still runs to establish current contents; changed collections attach normally.
Memory OFF keeps new direct attachments in the temporary session snapshot;
later promotion saves their extracted text without rereading the source.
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
