# Document search

Connect **Load Documents** to **LLM Agent**, and **LLM RAG Config** to
**LLM Agent Config**. Select an embedding model in RAG Config; preset downloads
are stored under `ComfyUI/models/llm_embeddings`.

The `device` setting chooses GPU (default) or CPU for document and query
embeddings. GPU uses ComfyUI's selected device; if no GPU is available, select
CPU. The embedding model is loaded for each indexing or search operation and
released afterward; cached indexes retain document vectors, not model weights.
Cleanup releases unreferenced memory where possible, but cannot guarantee
release of memory held by other models or processes.

`top_k` controls the maximum passages returned per search. Supported files
include text, Markdown, JSON, CSV, HTML, PDF, and DOCX. PDFs must contain
extractable text; scanned pages need OCR. Text files must be UTF-8. Limits are
20 MB per file, 500 files, and 10,000 chunks. The first indexing run can take
time.

Only matching passages are sent to the chat provider. A remote provider
receives those passages and their source paths. Documents may contain
misleading instructions, so use trusted sources and review the results.
