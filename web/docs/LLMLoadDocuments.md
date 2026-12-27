# Load Files

Select files for **LLM Generate**. Connect output `files` (`LLM_DOCUMENTS`) to Generate's `files` input.

## Inputs

| Input ID | Default | Description |
| --- | --- | --- |
| `file_path` | Empty; optional | A server-visible file or directory path. Use the node's upload controls for files on the browser computer. |

## Outputs

| Output ID | Type | Description |
| --- | --- | --- |
| `files` | `LLM_DOCUMENTS` | Selected file collection for Generate. |

## Example

```text
Load Files.files → LLM Generate.files
```

Select a server-local file/directory or upload supported files (up to 500 files,
20 MiB each, 100 MiB aggregate), then connect `files` to Generate. Mixed folder
discovery preserves relative names/stat freshness and does not follow
symlinks/junctions. Without document RAG, complete existing document text/PDF
pages and supported images use direct handling; folder video/audio are
metadata-only inventory with no duration promise. Unsupported server-local
entries are inventoried; uploads skip unsupported files and report them. A
configured modality uses retrieval; explicit retrieval errors never fall back.

For files already on the server, enter an absolute file/directory path.
Uploads use a contained path such as:

```text
input:llm_documents/<generated-id>
```

The upload controls fill this value automatically. Folder discovery is
recursive, preserves relative source names and does not follow symlinks/junctions.

## Limitations and common mistakes

Supported readable extensions include TXT, Markdown, JSON, CSV/TSV, XML, HTML, YAML, LOG, PDF and DOCX. There is no OCR or spreadsheet extraction. A browser-local path is not automatically visible to the ComfyUI server. Unsupported/unreadable items in a directory may be omitted with coverage warnings; an explicitly selected unreadable file fails. Treat document content as untrusted and disclose it only to an appropriate provider.

Text must be UTF-8. Limits include 20 MiB per source, 500 retained files,
100 MiB aggregate source preflight and extracted text, and 100 MiB expanded
DOCX contents. If no readable text remains, the run fails. Use externally
OCR-processed text for scanned PDFs; direct attachments are not silently
truncated to fit the model's context.
