"""Local document ingestion and semantic retrieval for the agent."""
import hashlib
import gc
import asyncio
import contextvars
import concurrent.futures
import io
import logging
import os
import threading
import sys
import stat
import types
import zipfile
import weakref
from collections import OrderedDict
from pathlib import Path

TEXT_EXTENSIONS = {".txt", ".md", ".json", ".csv", ".tsv", ".xml", ".html", ".yaml", ".yml", ".log"}
SUPPORTED = TEXT_EXTENSIONS | {".pdf", ".docx"}
MAX_FILE_BYTES = 20 * 1024 * 1024
MAX_FILES = 500
MAX_COLLECTION_BYTES = 100 * 1024 * 1024
MAX_EXTRACTED_BYTES = 100 * 1024 * 1024
MAX_CHUNKS = 10000
PRESET_MODELS = {
    "Small | MiniLM-L6-v2 | 23M params | ~91 MB": "sentence-transformers/all-MiniLM-L6-v2",
    "Medium | MPNet-base-v2 | 109M params | ~438 MB": "sentence-transformers/all-mpnet-base-v2",
    "Multilingual | MiniLM-L12-v2 | 118M params | ~485 MB": "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
}
if __package__:
    from .retrieval.models import MODEL_PROFILES, install_model, media_model_aliases, media_model_options, media_model_status_aliases
else:
    # The executor's import-identity regression loads this facade by file path.
    # Resolve its registry canonically rather than creating a second registry.
    from services.retrieval.models import MODEL_PROFILES, install_model, media_model_aliases, media_model_options, media_model_status_aliases

for _profile in MODEL_PROFILES.values():
    if _profile.kind == "embedding" and _profile.id not in PRESET_MODELS.values():
        PRESET_MODELS["{} | {} params | {}".format(
            _profile.display_name, _profile.parameters, _profile.approximate_size)] = _profile.id
DIRECT_MODEL = "Local path / local model"
_index_cache = OrderedDict()
_index_lock = threading.Lock()
MAX_CACHED_INDEXES = 128
MAX_INDEX_CACHE_BYTES = 256 * 1024 * 1024
_index_cache_statistics = {"hits": 0, "misses": 0, "evictions": 0}
EXTRACTION_POLICY_VERSION = 4
DOWNLOADED_SUFFIX = " | Downloaded"

# A process-wide state also covers ComfyUI's
# package-qualified import. The worker is created lazily and Python's executor
# shutdown hook joins it at interpreter exit.
_cpu_state = sys.modules.setdefault("_llmclient_document_cpu_executor", types.ModuleType(
    "_llmclient_document_cpu_executor"))
if not hasattr(_cpu_state, "lock"):
    _cpu_state.__dict__.setdefault("lock", threading.Lock())


async def run_cpu_task(function, *args):
    """Run bounded CPU embedding work on one reusable worker across event loops."""
    with _cpu_state.lock:
        if not hasattr(_cpu_state, "executor"):
            try:
                from .retrieval.settings import load_settings
            except ImportError:
                # This module also supports the repository's file-only test
                # loader; production imports always have the service package.
                configured = {"cpu_workers": 1, "cpu_admission": 16}
            else:
                configured = load_settings()["runtime"]
            workers = int(os.environ.get("COMFYUI_LLMCLIENT_RETRIEVAL_CPU_WORKERS",
                                         str(configured["cpu_workers"])))
            admitted = int(os.environ.get("COMFYUI_LLMCLIENT_RETRIEVAL_CPU_ADMISSION",
                                          str(configured["cpu_admission"])))
            if not 1 <= workers <= 8 or not workers <= admitted <= 256:
                raise ValueError("Invalid retrieval CPU worker/admission limits.")
            _cpu_state.executor = concurrent.futures.ThreadPoolExecutor(
                max_workers=workers, thread_name_prefix="llm-document-cpu")
            _cpu_state.slots = threading.BoundedSemaphore(admitted)
        executor, slots = _cpu_state.executor, _cpu_state.slots
    if not slots.acquire(blocking=False):
        raise RuntimeError("Too many queued CPU document embedding operations.")
    cancelled = threading.Event()
    loop = asyncio.get_running_loop()
    bridge = loop.create_future()
    loop_ref, bridge_ref = weakref.ref(loop), weakref.ref(bridge)

    context = contextvars.copy_context()

    def invoke():
        if not cancelled.is_set():
            return context.run(function, *args)

    def completed(source):
        slots.release()
        try:
            value, error = source.result(), None
        except BaseException as exc:
            value, error = None, exc
        target_loop = loop_ref()
        if target_loop is None or target_loop.is_closed():
            return

        def deliver():
            target = bridge_ref()
            if target is None or target.done():
                return
            if error is None:
                target.set_result(value)
            else:
                target.set_exception(error)

        try:
            target_loop.call_soon_threadsafe(deliver)
        except RuntimeError:
            # The originating loop can close between the check and scheduling.
            pass

    try:
        future = executor.submit(invoke)
    except BaseException:
        slots.release()
        raise
    future.add_done_callback(completed)
    try:
        return await bridge
    except asyncio.CancelledError:
        # Keep the source work item admitted until the worker actually drains it.
        cancelled.set()
        if bridge.done() and not bridge.cancelled():
            bridge.exception()
        raise


def model_root():
    import folder_paths
    return Path(folder_paths.models_dir) / "llm_embeddings"


def model_options():
    root = model_root()
    installed = []
    preset_names = {repo.split("/")[-1] for repo in PRESET_MODELS.values()}
    for directory in (root, root.parent / "embeddings"):
        if directory.is_dir():
            for path in sorted(directory.iterdir()):
                if (path.is_dir() and (path / "config.json").is_file()
                        and not path.name.endswith(".partial")
                        and not (directory == root and path.name in preset_names)):
                    installed.append("Installed: {}/{}".format(directory.name, path.name))
    presets = []
    for label, repo in PRESET_MODELS.items():
        model = root / repo.split("/")[-1]
        if repo.startswith("sentence-transformers/"):
            complete = all((model / name).is_file() for name in ("config.json", "modules.json",
                                                                  "model.safetensors", "tokenizer_config.json"))
        else:
            from .retrieval.models import installation_status
            complete = installation_status(model)
        presets.append(label + (DOWNLOADED_SUFFIX if complete else ""))
    return [DIRECT_MODEL] + presets + installed


def model_aliases():
    options = set(model_options())
    aliases = {}
    for label, repo in PRESET_MODELS.items():
        current = label + DOWNLOADED_SUFFIX if label + DOWNLOADED_SUFFIX in options else label
        aliases[label] = current
        aliases[label + DOWNLOADED_SUFFIX] = current
    return aliases


def resolve_model(selection, direct_path):
    if selection == DIRECT_MODEL:
        return direct_path
    if selection.endswith(DOWNLOADED_SUFFIX):
        selection = selection[:-len(DOWNLOADED_SUFFIX)]
    if selection in PRESET_MODELS:
        return str(model_root() / PRESET_MODELS[selection].split("/")[-1])
    if selection.startswith("Installed: "):
        name = selection[len("Installed: "):]
        parts = name.split("/")
        if len(parts) != 2 or parts[0] not in ("llm_embeddings", "embeddings") or not parts[1] \
                or Path(parts[1]).name != parts[1] or parts[1] in (".", ".."):
            raise ValueError("Invalid installed embedding model name.")
        return str(model_root().parent / parts[0] / parts[1])
    raise ValueError("Unknown embedding model selection in LLM RAG Config. Refresh the browser "
                     "and choose an available model.")


def resolve_document_path(path):
    if not isinstance(path, str) or not path.strip():
        raise ValueError("Provide a document file or directory path.")
    if not path.startswith("input:"):
        return path
    import folder_paths
    root = Path(folder_paths.get_input_directory()).resolve()
    relative = path[len("input:"):]
    candidate = root / relative
    for part in (candidate, *candidate.parents):
        if part == root:
            break
        if _link_or_junction(part):
            raise ValueError("Uploaded document paths must not traverse symbolic links or junctions.")
    resolved = candidate.resolve()
    if not relative or not resolved.is_relative_to(root):
        raise ValueError("Invalid uploaded document path.")
    return str(resolved)


def descriptor_path(descriptor):
    if not isinstance(descriptor, dict) or set(descriptor) != {"file_path"}:
        raise ValueError("Invalid files descriptor: expected only file_path.")
    return descriptor["file_path"]


def document_fingerprint(path):
    try:
        files = _documents(resolve_document_path(path))
        sizes = _source_sizes(files)
        result = []
        for file, size in zip(files, sizes):
            before = file.stat()
            if before.st_size != size:
                raise ValueError("Document changed during reading.")
            digest = hashlib.sha256()
            with file.open("rb") as handle:
                remaining = size
                while remaining:
                    block = handle.read(min(1024 * 1024, remaining))
                    if not block:
                        raise ValueError("Document changed during reading.")
                    digest.update(block)
                    remaining -= len(block)
                if handle.read(1):
                    raise ValueError("Document changed during reading.")
            after = file.stat()
            if (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns, before.st_ctime_ns) != (
                    after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns, after.st_ctime_ns):
                raise ValueError("Document changed during reading.")
            result.append((str(file.resolve()), digest.hexdigest()))
        # Excluded membership affects the coverage notice, but its contents do
        # not. NUL cannot occur in a filesystem path, so this cannot collide
        # with a supported file's resolved-path fingerprint.
        result.extend(("\0excluded:" + name, reason) for name, reason in files.excluded)
        return tuple(result)
    except (OSError, ValueError):
        return float("nan")


def model_fingerprint(model_path):
    if not model_path:
        return float("nan")
    model = Path(model_path).expanduser().resolve()
    if not model.is_dir():
        return float("nan")
    try:
        files = []
        for path in sorted(model.rglob("*")):
            if not path.is_file():
                continue
            before = path.stat()
            digest = hashlib.sha256()
            with path.open("rb") as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(block)
            after = path.stat()
            if (before.st_size, before.st_mtime_ns, before.st_ctime_ns) != (
                    after.st_size, after.st_mtime_ns, after.st_ctime_ns):
                return float("nan")
            files.append((str(path.relative_to(model)), after.st_size,
                          after.st_mtime_ns, digest.hexdigest()))
        return (str(model), tuple(files))
    except OSError:
        return float("nan")


def index_fingerprint(document_path, model_path):
    documents = document_fingerprint(document_path) if document_path else float("nan")
    model = model_fingerprint(model_path)
    if isinstance(documents, float) or isinstance(model, float):
        return float("nan")
    return (EXTRACTION_POLICY_VERSION, documents, model)


def load_index(document_path, model_path, device="GPU"):
    if device not in ("GPU", "CPU"):
        raise ValueError("Embedding device must be GPU or CPU.")
    key = index_fingerprint(document_path, model_path)
    if isinstance(key, float):
        return DocumentIndex(resolve_document_path(document_path), model_path, device=device)
    key = (key, device)
    with _index_lock:
        if key in _index_cache:
            _index_cache_statistics["hits"] += 1
            _index_cache.move_to_end(key)
            return _index_cache[key]
        _index_cache_statistics["misses"] += 1
        index = DocumentIndex(resolve_document_path(document_path), model_path, device=device)
        if (index_fingerprint(document_path, model_path), device) != key:
            raise ValueError("Documents or embedding model changed during indexing. Run again.")
        if _index_size(index) > MAX_INDEX_CACHE_BYTES:
            return index
        _index_cache[key] = index
        while (len(_index_cache) > MAX_CACHED_INDEXES or
               sum(_index_size(value) for value in _index_cache.values()) > MAX_INDEX_CACHE_BYTES):
            _index_cache.popitem(last=False)
            _index_cache_statistics["evictions"] += 1
        return index


def _index_size(index):
    vectors = getattr(index, "vectors", None)
    return (int(getattr(vectors, "nbytes", 0)) +
            sum(sum(len(str(part).encode("utf-8")) for part in chunk) + 256
                for chunk in getattr(index, "chunks", ())) + 512)


def index_cache_status():
    with _index_lock:
        return dict(_index_cache_statistics, entries=len(_index_cache),
                    estimated_bytes=sum(_index_size(value) for value in _index_cache.values()),
                    max_bytes=MAX_INDEX_CACHE_BYTES, max_entries=MAX_CACHED_INDEXES)


class DocumentFiles(list):
    def __init__(self, files, excluded=()):
        super().__init__(files)
        self.excluded = list(excluded)


def _documents(path):
    if not isinstance(path, str) or not path.strip():
        raise ValueError("Provide a document file or directory path.")
    path = Path(path).expanduser()
    try:
        path_stat = path.stat()
    except FileNotFoundError:
        raise ValueError("Document path does not exist on the ComfyUI server: {}. "
                         "For files on another computer, use Choose folder to upload.".format(path)) from None
    if any(_link_or_junction(part) for part in (path, *path.parents)):
        raise ValueError("Document paths must not be symbolic links.")
    if stat.S_ISREG(path_stat.st_mode):
        if path.suffix.lower() not in SUPPORTED:
            raise ValueError("Unsupported document type: {}".format(path.suffix))
        return DocumentFiles([path])
    if not stat.S_ISDIR(path_stat.st_mode):
        raise ValueError("Document path must be a file or directory.")
    candidates = []
    def fail_walk(error):
        raise error

    for current, directories, names in os.walk(path, followlinks=False, onerror=fail_walk):
        directories[:] = [name for name in directories if not _link_or_junction(Path(current, name))]
        for name in names:
            candidate = Path(current, name)
            if not _link_or_junction(candidate) and stat.S_ISREG(candidate.stat().st_mode):
                candidates.append(candidate)
    candidates.sort()
    files = [p for p in candidates if p.suffix.lower() in SUPPORTED]
    excluded = [p.relative_to(path).as_posix() for p in candidates if p.suffix.lower() not in SUPPORTED]
    if excluded:
        logging.getLogger(__name__).warning("Excluded %d unsupported files: %s", len(excluded),
                                            ", ".join(ascii(name) for name in excluded))
    if len(files) > MAX_FILES:
        raise ValueError("Document directory exceeds the {} file limit.".format(MAX_FILES))
    if not files:
        raise ValueError("No supported documents found in {}.".format(path))
    return DocumentFiles(files, ((name, "unsupported type") for name in excluded))


def _link_or_junction(path):
    return path.is_symlink() or (hasattr(path, "is_junction") and path.is_junction())


def _source_sizes(files):
    sizes = [file.stat().st_size for file in files]
    if any(size > MAX_FILE_BYTES for size in sizes):
        raise ValueError("Document exceeds 20 MB.")
    if sum(sizes) > MAX_COLLECTION_BYTES:
        raise ValueError("Document collection exceeds the 100 MB limit.")
    return sizes


# Content-stream operators that cannot by themselves put visible marks on a page.
BLANK_PAGE_STATE_OPS = frozenset({
    b"q", b"Q", b"cm", b"w", b"J", b"j", b"M", b"d", b"ri", b"i", b"gs",
    b"CS", b"cs", b"SC", b"SCN", b"sc", b"scn", b"G", b"g", b"RG", b"rg", b"K", b"k",
    b"m", b"l", b"c", b"v", b"y", b"h", b"re", b"W", b"W*", b"n",
    b"BT", b"ET", b"Tc", b"Tw", b"Tz", b"TL", b"Tf", b"Tr", b"Ts",
    b"Td", b"TD", b"Tm", b"T*", b"BMC", b"BDC", b"EMC", b"MP", b"DP",
})
# Paint operators and which colour channels they consume: 1 fill, 2 stroke.
BLANK_PAGE_PAINT_OPS = {b"f": 1, b"f*": 1, b"S": 2, b"s": 2, b"B": 3, b"B*": 3, b"b": 3, b"b*": 3}
BLANK_PAGE_COLOUR_OPS = {b"g": 1, b"G": 1, b"rg": 3, b"RG": 3, b"k": 4, b"K": 4}


def _white_colour(op, operands):
    """True only when the colour operator is known to set an all-white colour."""
    try:
        values = [float(operand) for operand in operands]
    except (TypeError, ValueError):
        return False
    target = 0.0 if op in (b"k", b"K") else 1.0
    return len(values) == BLANK_PAGE_COLOUR_OPS[op] and all(value == target for value in values)


def _neutral_blend(page, operands, current):
    """True when a gs operand cannot change the blend mode away from /Normal."""
    if len(operands) != 1 or not isinstance(operands[0], str):
        return False
    resources = page.get("/Resources")
    states = resources.get_object().get("/ExtGState") if resources is not None else None
    state = states.get_object().get(operands[0]) if states is not None else None
    if state is None:
        return False
    state = state.get_object()
    if not isinstance(state, dict):
        return False
    if "/BM" not in state:
        return current
    return state.get("/BM") == "/Normal"


def _blank_page_operations(page, operations):
    """True when an empty-text page can only ever paint invisibly white marks.

    PDF colours start black, so paint is only invisible when the evaluated
    colour was set to white (DeviceGray 1, DeviceRGB 1 1 1, or DeviceCMYK
    zeros) under normal blending, where white stays white at any alpha.
    Unresolvable graphics states, unknown colours, or unknown operators keep
    the page fail-closed as potentially meaningful content.
    """
    stack = []
    fill_white = stroke_white = False
    blend_neutral = True
    for operands, op in operations:
        if op == b"q":
            stack.append((fill_white, stroke_white, blend_neutral))
        elif op == b"Q":
            if not stack:
                return False
            fill_white, stroke_white, blend_neutral = stack.pop()
        elif op in (b"g", b"rg", b"k"):
            fill_white = _white_colour(op, operands)
        elif op in (b"G", b"RG", b"K"):
            stroke_white = _white_colour(op, operands)
        elif op in (b"cs", b"sc", b"scn"):
            fill_white = False
        elif op in (b"CS", b"SC", b"SCN"):
            stroke_white = False
        elif op == b"gs":
            blend_neutral = _neutral_blend(page, operands, blend_neutral)
        elif op in BLANK_PAGE_PAINT_OPS:
            channels = BLANK_PAGE_PAINT_OPS[op]
            if (not blend_neutral or (channels & 1 and not fill_white)
                    or (channels & 2 and not stroke_white)):
                return False
        elif op not in BLANK_PAGE_STATE_OPS:
            return False
    return True


def _pages(path, expected_size=None):
    before = path.stat()
    if expected_size is not None and before.st_size != expected_size:
        raise ValueError("Document changed during reading. Run again.")
    if before.st_size > MAX_FILE_BYTES:
        raise ValueError("Document exceeds 20 MB: {}".format(path))
    with path.open("rb") as handle:
        data = handle.read(before.st_size + 1)
    after = path.stat()
    if (len(data) != before.st_size or
            (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns, before.st_ctime_ns) !=
            (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns, after.st_ctime_ns)):
        raise ValueError("Document changed during reading. Run again.")
    if len(data) > MAX_FILE_BYTES:
        raise ValueError("Document exceeds 20 MB: {}".format(path))
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        from pypdf import PdfReader
        from pypdf.errors import PdfReadError
        try:
            reader = PdfReader(io.BytesIO(data))
        except PdfReadError as exc:
            raise UnreadableDocument("Cannot extract PDF {} ({}).".format(
                path.name, type(exc).__name__), "malformed PDF") from None
        if reader.is_encrypted:
            raise UnreadableDocument("Encrypted PDF is not supported: {}".format(path), "encrypted PDF")
        pages = DocumentPages()
        total = 0
        skipped = []
        for i, page in enumerate(reader.pages, 1):
            try:
                text = page.extract_text() or ""
            except PdfReadError:
                skipped.append(i)
                continue
            if not text.strip():
                # Only positively non-painting pages are blank. Unknown operators,
                # XObjects, text-showing operations, annotations and visible paint
                # may contain meaningful content, even if extraction is empty; paint
                # that is provably invisible (white on an empty white page under
                # normal blending) still counts as blank.
                try:
                    contents = page.get_contents()
                    blank = (not page.get("/Annots") and
                             (contents is None or _blank_page_operations(page, contents.operations)))
                except PdfReadError:
                    skipped.append(i)
                    continue
                if not blank:
                    skipped.append(i)
                    continue
            total += len(text.encode("utf-8"))
            if total > MAX_EXTRACTED_BYTES:
                raise ValueError("Extracted document text exceeds the 100 MB limit.")
            pages.append(("page {}".format(i), text))
        if skipped:
            logging.getLogger(__name__).warning(
                "PDF %s has %d unreadable pages (%s); OCR may be needed.",
                ascii(path.name), len(skipped), ", ".join(map(str, skipped[:20])) +
                (" ..." if len(skipped) > 20 else ""))
        pages.skipped_pages = tuple(skipped)
        return pages
    if suffix == ".docx":
        from docx import Document
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            if sum(item.file_size for item in archive.infolist()) > MAX_EXTRACTED_BYTES:
                raise ValueError("Expanded DOCX exceeds the 100 MB limit.")
        from docx.opc.exceptions import PackageNotFoundError
        from lxml.etree import XMLSyntaxError
        try:
            doc = Document(io.BytesIO(data))
        except (PackageNotFoundError, XMLSyntaxError) as exc:
            raise UnreadableDocument("Cannot extract malformed DOCX {} ({}).".format(
                path.name, type(exc).__name__), "malformed DOCX") from None
        except KeyError as exc:
            # python-docx reports missing mandatory OPC parts as KeyError.
            if not (len(exc.args) == 1 and isinstance(exc.args[0], str) and
                    (exc.args[0].startswith("There is no item named ") or
                     exc.args[0].startswith("no content type for partname "))):
                raise
            raise UnreadableDocument("Cannot extract malformed DOCX {}.".format(path.name),
                                     "malformed DOCX") from None
        from docx.table import Table
        from docx.text.paragraph import Paragraph

        def contents(container, element):
            for child in element.iterchildren():
                if child.tag.endswith("}p"):
                    yield Paragraph(child, container).text
                elif child.tag.endswith("}tbl"):
                    table = Table(child, container)
                    for row in table.rows:
                        for cell in row.cells:
                            yield from contents(cell, cell._tc)

        paragraphs = list(contents(doc, doc.element.body))
        seen_parts = set()
        for section in doc.sections:
            for area in (section.header, section.first_page_header, section.even_page_header,
                         section.footer, section.first_page_footer, section.even_page_footer):
                if area.is_linked_to_previous:
                    continue
                part = area.part
                if part.partname not in seen_parts:
                    seen_parts.add(part.partname)
                    paragraphs.extend(contents(area, area._element))
        return [("", "\n".join(paragraphs))]
    try:
        return [("", data.decode("utf-8-sig"))]
    except UnicodeDecodeError:
        raise UnreadableDocument("Cannot read document {} as UTF-8 text. Save it as UTF-8 and try again."
                                 .format(path), "invalid UTF-8") from None


class UnreadableDocument(ValueError):
    """A document cannot provide usable text, rather than a policy failure."""
    def __init__(self, message, reason="unreadable content"):
        super().__init__(message)
        self.reason = reason


class DocumentPages(list):
    skipped_pages = ()


class DocumentCollection(list):
    """List-compatible extracted documents with non-text coverage metadata."""
    def __init__(self):
        super().__init__()
        self.skipped_pages = []
        self.excluded = []

    def coverage_notice(self):
        page_count = sum(len(pages) for _, pages in self.skipped_pages)
        if not page_count and not self.excluded:
            return ""
        return ("Document coverage: {} unavailable page(s), {} excluded document(s); "
                "their contents were not supplied.".format(page_count, len(self.excluded)))


def extract_documents(path, *, source_files=None):
    """Read complete documents once, returning relative source names and pages."""
    resolved = Path(resolve_document_path(path)).expanduser()
    files = _documents(str(resolved)) if source_files is None else DocumentFiles(source_files)
    is_directory = stat.S_ISDIR(resolved.stat().st_mode)
    root = resolved if is_directory else resolved.parent
    sizes = _source_sizes(files)
    total = 0
    result = DocumentCollection()
    result.excluded.extend(files.excluded)
    for file, size in zip(files, sizes):
        try:
            pages = _pages(file, size)
            if not any(text.strip() for _, text in pages):
                raise UnreadableDocument("No extractable text in {}. Scanned PDFs require OCR.".format(
                    file.relative_to(root).as_posix()), "no extractable text")
        except (UnreadableDocument, zipfile.BadZipFile) as exc:
            if not is_directory:
                if isinstance(exc, UnreadableDocument):
                    raise
                raise UnreadableDocument("Cannot extract document {} ({}).".format(
                    file.name, type(exc).__name__)) from None
            reason = exc.reason if isinstance(exc, UnreadableDocument) else "malformed DOCX"
            result.excluded.append((file.relative_to(root).as_posix(), reason))
            continue
        total += sum(len(text.encode("utf-8")) for _, text in pages)
        if total > MAX_EXTRACTED_BYTES:
            raise ValueError("Extracted document collection exceeds the 100 MB limit.")
        result.append((file.relative_to(root).as_posix(), pages))
        if getattr(pages, "skipped_pages", ()):
            result.skipped_pages.append((file.relative_to(root).as_posix(), pages.skipped_pages))
    if result.excluded or result.skipped_pages:
        logging.getLogger(__name__).warning(
            "Document coverage: %d readable files, %d readable text sections, %d excluded files, "
            "%d unavailable pages; exclusions: %s",
            len(result), sum(bool(text.strip()) for _, pages in result for _, text in pages),
            len(result.excluded), sum(len(pages) for _, pages in result.skipped_pages),
            ", ".join("{} ({})".format(ascii(name), reason) for name, reason in result.excluded))
    if not result:
        raise UnreadableDocument("No extractable text in document collection. Scanned PDFs require OCR.")
    return result


def _chunks(text, size=800, overlap=150):
    text = text.strip()
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            boundary = text.rfind(" ", start + size // 2, end)
            if boundary > start:
                end = boundary
        part = text[start:end].strip()
        if part:
            yield part
        if end == len(text):
            break
        start = max(start + 1, end - overlap)


class DocumentIndex:
    def __init__(self, path, model_path, model=None, device="GPU"):
        if not model_path and model is None:
            raise ValueError("In LLM RAG Config, select an embedding model or enter a local "
                             "Sentence Transformers model directory.")
        self.chunks = []
        documents = extract_documents(path)
        self.coverage_notice = documents.coverage_notice()
        self.model_path = model_path
        self.device = device
        self.model = model
        if model is None:
            if not Path(model_path).expanduser().is_dir():
                raise ValueError("Embedding model directory not found. In LLM RAG Config, "
                                 "download the selected model or choose a valid local directory.")
            from .retrieval.native import embedding_engine
            from .retrieval.chunking import chunk_document
            engine = embedding_engine()
            model_id = engine.register_local(model_path)
            import numpy as np
            with engine.session(model_id, device=device, purpose="document") as session:
                for source, pages in documents:
                    for number, (location, text) in enumerate(pages, 1):
                        for chunk in chunk_document([{"page": number, "text": text}], session.count,
                                                    session.max_tokens):
                            self.chunks.append((source, location, chunk["text"]))
                            if len(self.chunks) > MAX_CHUNKS:
                                raise ValueError("Document collection exceeds the {} chunk limit.".format(MAX_CHUNKS))
                vectors = []
                for start in range(0, len(self.chunks), 128):
                    result = session.embed(model_id, [c[2] for c in self.chunks[start:start + 128]])
                    vectors.extend(item["embedding"] for item in result["data"])
                self.vectors = np.asarray(vectors, dtype=np.float32)
            return
        for source, pages in documents:
            for location, text in pages:
                for chunk in _chunks(text):
                    self.chunks.append((source, location, chunk))
                    if len(self.chunks) > MAX_CHUNKS:
                        raise ValueError("Document collection exceeds the {} chunk limit.".format(MAX_CHUNKS))
        if not self.chunks:
            raise ValueError("No extractable text found. Scanned PDFs require OCR before indexing.")
        import numpy as np
        self.vectors = np.asarray(self._encode([c[2] for c in self.chunks]))

    def _encode(self, texts, purpose="document"):
        if self.model is not None:
            return self.model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        from .retrieval.native import embedding_engine
        engine = embedding_engine()
        model = engine.register_local(self.model_path)
        result = engine.embed(model, texts, purpose=purpose,
                              device=self.device)
        return [item["embedding"] for item in result["data"]]

    async def search_async(self, query, top_k=5):
        return await run_cpu_task(self.search, query, top_k)

    def search(self, query, top_k=5):
        if not isinstance(query, str) or not query.strip():
            return "Provide a non-empty search query."
        import numpy as np
        vector = np.asarray(self._encode([query], purpose="query")[0])
        scored = []
        for index, score in enumerate(self.vectors @ vector):
            if np.isfinite(score):
                scored.append((score, index))
        scored.sort(reverse=True)
        results = []
        for score, index in scored[:top_k]:
            source, location, text = self.chunks[index]
            results.append("[{}{} | similarity {:.3f}]\n{}".format(
                source, ", " + location if location else "", score, text))
        answer = "\n\n".join(results) or "No matching document passages."
        return self.coverage_notice + "\n\n" + answer if self.coverage_notice else answer
