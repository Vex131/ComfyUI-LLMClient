import os
import math
import io
import sys
import tempfile
import unittest
import weakref
import asyncio
import errno
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

# Import the native extension outside patch.dict(sys.modules): rollback would
# otherwise unload it, and NumPy cannot be initialized twice on Python 3.13.
import numpy as np  # noqa: F401

from services import documents as rag


class FakeModel:
    max_seq_length = 256

    @staticmethod
    def tokenizer(texts, **kwargs):
        return {"input_ids": [[1] * (len(text.split()) + 2) for text in texts]}

    def encode(self, texts, **kwargs):
        return [[1.0, 0.0] if "apple" in text.lower() else [0.0, 1.0] for text in texts]


def model_fixture(directory):
    """Minimal local installation manifest; inference remains explicitly fake."""
    for name in ("config.json", "tokenizer.json"):
        Path(directory, name).write_text("{}", encoding="utf-8")
    Path(directory, "model.safetensors").write_bytes(b"offline-fixture-not-weights")


class DocumentSearchTests(unittest.TestCase):
    def setUp(self):
        # These four cases certify the explicit on-demand policy. Production
        # defaults now retain idle models; residency reuse has separate tests.
        if self._testMethodName in {
                "test_embedding_model_is_released_after_index_and_query",
                "test_model_released_when_encoding_fails",
                "test_encode_device_and_cleanup_without_retaining_model",
                "test_encode_cleans_cache_on_failure"}:
            from services.retrieval import native
            from services.retrieval.embeddings import EmbeddingEngine
            from services.retrieval.models import ModelRegistry
            from services.retrieval.runtime import ModelRuntime
            runtime = ModelRuntime(allow_gpu=True, residency="on_demand")
            isolated = patch.object(native, "_ENGINE", EmbeddingEngine(
                registry=ModelRegistry(), runtime=runtime))
            isolated.start()
            self.addCleanup(isolated.stop)
            self.addCleanup(runtime.release)

    def test_mixed_pdf_page_77_is_skipped_and_later_text_is_retrievable(self):
        from pypdf import PdfWriter
        from pypdf.generic import DictionaryObject, NameObject, DecodedStreamObject
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory, "a-mixed.pdf")
            writer = PdfWriter()
            def text_page(writer, text):
                page = writer.add_blank_page(width=300, height=300)
                font = DictionaryObject({NameObject("/Type"): NameObject("/Font"),
                                         NameObject("/Subtype"): NameObject("/Type1"),
                                         NameObject("/BaseFont"): NameObject("/Helvetica")})
                page[NameObject("/Resources")] = DictionaryObject({
                    NameObject("/Font"): DictionaryObject({NameObject("/F1"): font})})
                stream = DecodedStreamObject()
                stream.set_data(b"BT /F1 12 Tf 10 100 Td (" + text.encode("ascii") + b") Tj ET")
                page[NameObject("/Contents")] = stream
            for i in range(1, 77):
                text_page(writer, "readable page number " + str(i))
            page = writer.add_blank_page(width=300, height=300)
            stream = DecodedStreamObject()
            stream.set_data(b"0 0 20 20 re f")
            page[NameObject("/Contents")] = stream
            text_page(writer, "apple after page seventy seven")
            writer.write(str(path))
            for name, text in (("b.pdf", "later banana"), ("c.pdf", "later cherry")):
                other = PdfWriter()
                text_page(other, text)
                other.write(str(Path(directory, name)))
            encrypted = PdfWriter()
            text_page(encrypted, "private")
            encrypted.encrypt("secret")
            encrypted.write(str(Path(directory, "d-encrypted.pdf")))
            scanned = PdfWriter()
            scanned.add_blank_page(width=300, height=300)
            scanned.write(str(Path(directory, "e-scanned.pdf")))
            Path(directory, "f-malformed.docx").write_bytes(b"bad zip")
            class SourceModel:
                def encode(self, texts, **kwargs):
                    return [[float(word in text.lower()) for word in ("apple", "banana", "cherry")]
                            for text in texts]
            with self.assertLogs(level="WARNING") as logs:
                documents = rag.extract_documents(directory)
                index = rag.DocumentIndex(directory, "", model=SourceModel())
            self.assertTrue(any("77" in line for line in logs.output))
            self.assertEqual(len(documents), 3)
            self.assertEqual(len(documents[0][1]), 77)
            self.assertEqual([loc for loc, _ in documents[0][1]], [
                "page " + str(i) for i in list(range(1, 77)) + [78]])
            for i, (_, text) in enumerate(documents[0][1][:76], 1):
                self.assertIn("readable page number " + str(i), text)
            self.assertIn("apple after page seventy seven", documents[0][1][-1][1])
            self.assertIn("later banana", documents[1][1][0][1])
            self.assertIn("later cherry", documents[2][1][0][1])
            self.assertEqual(documents.skipped_pages, [("a-mixed.pdf", (77,))])
            self.assertEqual(len(documents.excluded), 3)
            self.assertIn("page 78", index.search("apple", 1))
            self.assertIn("a-mixed.pdf", index.search("apple", 1))
            self.assertIn("b.pdf, page 1", index.search("banana", 1))
            self.assertIn("c.pdf, page 1", index.search("cherry", 1))
            self.assertIn("1 unavailable page(s), 3 excluded document(s)", index.search("apple", 1))
            with self.assertRaisesRegex(rag.UnreadableDocument, "Encrypted"):
                rag.extract_documents(str(Path(directory, "d-encrypted.pdf")))

    def test_directory_skips_only_categorized_unreadable_documents(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "good.txt").write_text("apple", encoding="utf-8")
            (root / "bad.txt").write_bytes(b"\xff")
            with self.assertLogs(level="WARNING") as logs:
                self.assertEqual(rag.extract_documents(directory), [("good.txt", [("", "apple")])])
            self.assertTrue(any("bad.txt" in line for line in logs.output))
            with patch.object(rag, "_pages", side_effect=MemoryError):
                with self.assertRaises(MemoryError):
                    rag.extract_documents(directory)
            with patch.object(rag, "_pages", side_effect=RuntimeError("bug")):
                with self.assertRaisesRegex(RuntimeError, "bug"):
                    rag.extract_documents(directory)
            with patch.object(rag, "_pages", side_effect=OSError(28, "disk full")):
                with self.assertRaises(OSError):
                    rag.extract_documents(directory)
            for error in (PermissionError(errno.EACCES, "denied"),
                          PermissionError(errno.EPERM, "denied"), asyncio.CancelledError()):
                with patch.object(rag, "_pages", side_effect=error):
                    with self.assertRaises(type(error)):
                        rag.extract_documents(directory)
            def failed_walk(path, **kwargs):
                kwargs["onerror"](PermissionError(errno.EACCES, "denied"))
                return iter(())
            with patch.object(rag.os, "walk", side_effect=failed_walk):
                with self.assertRaises(PermissionError):
                    rag.extract_documents(directory)
            original_stat = Path.stat
            def denied_stat(path, *args, **kwargs):
                if path.name == "good.txt":
                    raise PermissionError(errno.EACCES, "denied")
                return original_stat(path, *args, **kwargs)
            with patch.object(Path, "stat", denied_stat):
                with self.assertRaises(PermissionError):
                    rag.extract_documents(directory)

    def test_malformed_docx_parser_and_no_readable_collection(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory, "bad.docx")
            with zipfile.ZipFile(path, "w") as archive:
                archive.writestr("[Content_Types].xml", "<not-closed")
            with self.assertRaises(rag.UnreadableDocument):
                rag.extract_documents(str(path))
            with self.assertLogs(level="WARNING"):
                with self.assertRaisesRegex(rag.UnreadableDocument, "No extractable text"):
                    rag.extract_documents(directory)
            Path(directory, "good.txt").write_text("good", encoding="utf-8")
            with self.assertLogs(level="WARNING") as logs:
                result = rag.extract_documents(directory)
            self.assertEqual(result.excluded, [("bad.docx", "malformed DOCX")])
            self.assertTrue(any("malformed DOCX" in line for line in logs.output))

    def test_index_cache_includes_extraction_policy_version(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory, "data.txt")
            source.write_text("apple", encoding="utf-8")
            model = Path(directory, "model")
            model.mkdir()
            rag._index_cache.clear()
            try:
                with patch.object(rag, "DocumentIndex", side_effect=[object(), object()]) as make:
                    first = rag.load_index(str(source), str(model), "CPU")
                    self.assertIs(first, rag.load_index(str(source), str(model), "CPU"))
                    with patch.object(rag, "EXTRACTION_POLICY_VERSION", rag.EXTRACTION_POLICY_VERSION + 1):
                        self.assertIsNot(first, rag.load_index(str(source), str(model), "CPU"))
                    self.assertEqual(make.call_count, 2)
            finally:
                rag._index_cache.clear()

    def test_unsupported_membership_refreshes_cached_coverage(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            docs = root / "documents"
            docs.mkdir()
            source = docs / "readable.txt"
            source.write_text("apple", encoding="utf-8")
            model = root / "model"
            model.mkdir()
            excluded = docs / "ignored.bin"
            original_open = Path.open
            def checked_open(path, *args, **kwargs):
                if path == excluded:
                    raise AssertionError("unsupported file contents must not be read")
                return original_open(path, *args, **kwargs)
            real_index = rag.DocumentIndex
            def build(path, model_path, device):
                return real_index(path, model_path, model=FakeModel(), device=device)
            rag._index_cache.clear()
            try:
                with patch.object(rag, "DocumentIndex", side_effect=build) as make:
                    initial_fingerprint = rag.document_fingerprint(str(docs))
                    first = rag.load_index(str(docs), str(model), "CPU")
                    self.assertEqual(first.coverage_notice, "")
                    self.assertIs(first, rag.load_index(str(docs), str(model), "CPU"))
                    excluded.write_bytes(b"not a document")
                    with patch.object(Path, "open", checked_open), self.assertLogs(level="WARNING"):
                        added_fingerprint = rag.document_fingerprint(str(docs))
                        second = rag.load_index(str(docs), str(model), "CPU")
                        self.assertIs(second, rag.load_index(str(docs), str(model), "CPU"))
                    self.assertNotEqual(initial_fingerprint, added_fingerprint)
                    self.assertIsNot(first, second)
                    self.assertIn("1 excluded document(s)", second.search("apple"))
                    excluded.write_bytes(b"different content, same exclusion")
                    with patch.object(Path, "open", checked_open), self.assertLogs(level="WARNING"):
                        self.assertEqual(added_fingerprint, rag.document_fingerprint(str(docs)))
                        self.assertIs(second, rag.load_index(str(docs), str(model), "CPU"))
                    excluded.unlink()
                    self.assertEqual(initial_fingerprint, rag.document_fingerprint(str(docs)))
                    third = rag.load_index(str(docs), str(model), "CPU")
                    self.assertIsNot(second, third)
                    self.assertEqual(third.coverage_notice, "")
                    self.assertIs(third, rag.load_index(str(docs), str(model), "CPU"))
                    self.assertEqual(make.call_count, 2)
                    self.assertEqual(len(rag.document_fingerprint(str(source))), 1)
            finally:
                rag._index_cache.clear()

    def test_unsupported_membership_change_during_indexing_rejects_cache(self):
        with tempfile.TemporaryDirectory() as directory:
            docs = Path(directory, "documents")
            docs.mkdir()
            (docs / "readable.txt").write_text("apple", encoding="utf-8")
            model = Path(directory, "model")
            model.mkdir()
            def build(*args, **kwargs):
                (docs / "late.bin").write_bytes(b"ignored")
                return object()
            rag._index_cache.clear()
            try:
                with patch.object(rag, "DocumentIndex", side_effect=build), self.assertLogs(level="WARNING"):
                    with self.assertRaisesRegex(ValueError, "changed during indexing"):
                        rag.load_index(str(docs), str(model), "CPU")
                self.assertFalse(rag._index_cache)
            finally:
                rag._index_cache.clear()

    def test_pdf_page_parse_failure_skips_only_that_page(self):
        from pypdf.errors import PdfReadError
        def failed():
            raise PdfReadError("bad page")
        reader = SimpleNamespace(is_encrypted=False, pages=[
            SimpleNamespace(extract_text=failed),
            SimpleNamespace(extract_text=lambda: "", get_contents=failed),
            SimpleNamespace(extract_text=lambda: "apple after failure"),
        ])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory, "broken.pdf")
            path.write_bytes(b"fake")
            with patch("pypdf.PdfReader", return_value=reader), self.assertLogs(level="WARNING"):
                pages = rag.extract_documents(str(path))[0][1]
                self.assertEqual(pages, [("page 3", "apple after failure")])
                index = rag.DocumentIndex(str(path), "", model=FakeModel())
            self.assertIn("page 3", index.search("apple"))

    def test_real_pdf_blank_pages_preserve_numbering_for_direct_and_rag(self):
        from pypdf import PdfWriter
        from pypdf.generic import DictionaryObject, NameObject, DecodedStreamObject

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory, "pages.pdf")
            writer = PdfWriter()
            writer.add_blank_page(width=300, height=300)
            text_page = writer.add_blank_page(width=300, height=300)
            font = DictionaryObject({NameObject("/Type"): NameObject("/Font"),
                                     NameObject("/Subtype"): NameObject("/Type1"),
                                     NameObject("/BaseFont"): NameObject("/Helvetica")})
            text_page[NameObject("/Resources")] = DictionaryObject({
                NameObject("/Font"): DictionaryObject({NameObject("/F1"): font})})
            stream = DecodedStreamObject()
            stream.set_data(b"BT /F1 12 Tf 10 100 Td (apple readable evidence) Tj ET")
            text_page[NameObject("/Contents")] = stream
            blank = writer.add_blank_page(width=300, height=300)
            stream = DecodedStreamObject()
            # Graphics/text setup and a path discarded with n do not paint.
            stream.set_data(b"q 1 0 0 1 0 0 cm BT /F1 12 Tf ET 0 0 20 20 re n Q")
            blank[NameObject("/Contents")] = stream
            writer.write(str(path))
            result = rag.extract_documents(str(path))
            pages = result[0][1]
            self.assertEqual([p[0] for p in pages], ["page 1", "page 2", "page 3"])
            self.assertEqual(pages[0][1], "")
            self.assertIn("readable evidence", pages[1][1])
            self.assertEqual(pages[2][1], "")
            index = rag.DocumentIndex(str(path), "", model=FakeModel())
            self.assertEqual(len(index.chunks), 1)
            self.assertEqual(index.chunks[0][:2], ("pages.pdf", "page 2"))
            with patch.object(rag, "MAX_EXTRACTED_BYTES", 3):
                with self.assertRaisesRegex(ValueError, "100 MB"):
                    rag.extract_documents(str(path))
            writer.encrypt("private")
            writer.write(str(path))
            with self.assertRaisesRegex(ValueError, "Encrypted PDF"):
                rag.extract_documents(str(path))

    def test_pdf_invisible_white_paint_pages_count_as_blank(self):
        from pypdf import PdfWriter
        from pypdf.generic import (DictionaryObject, NameObject, NumberObject, DecodedStreamObject)

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory, "white-paint.pdf")
            writer = PdfWriter()
            # A converted-fiction generator emits blank pages that clip the page
            # and fill a rectangle with opaque white: invisible on empty paper.
            page = writer.add_blank_page(width=300, height=300)
            page[NameObject("/Resources")] = DictionaryObject({
                NameObject("/ExtGState"): DictionaryObject({NameObject("/G3"): DictionaryObject({
                    NameObject("/BM"): NameObject("/Normal"),
                    NameObject("/ca"): NumberObject(1)})})})
            stream = DecodedStreamObject()
            stream.set_data(b"q 0.24 0 0 -0.24 0 792 cm 150 150 2250 3000 re W* n "
                            b"q 3.125 0 0 3.125 150 -227850 cm 1 1 1 RG 1 1 1 rg /G3 gs "
                            b"0 0 720 597260 re f Q Q")
            page[NameObject("/Contents")] = stream
            text_page = writer.add_blank_page(width=300, height=300)
            font = DictionaryObject({NameObject("/Type"): NameObject("/Font"),
                                     NameObject("/Subtype"): NameObject("/Type1"),
                                     NameObject("/BaseFont"): NameObject("/Helvetica")})
            text_page[NameObject("/Resources")] = DictionaryObject({
                NameObject("/Font"): DictionaryObject({NameObject("/F1"): font})})
            stream = DecodedStreamObject()
            stream.set_data(b"BT /F1 12 Tf 10 100 Td (apple readable evidence) Tj ET")
            text_page[NameObject("/Contents")] = stream
            # White can also be selected as CMYK zeros, and with no gs at all.
            page = writer.add_blank_page(width=300, height=300)
            stream = DecodedStreamObject()
            stream.set_data(b"1 1 1 rg 0 0 20 20 re f 0 0 0 0 k 30 30 5 5 re f")
            page[NameObject("/Contents")] = stream
            writer.write(str(path))
            result = rag.extract_documents(str(path))
            self.assertEqual([loc for loc, _ in result[0][1]], ["page 1", "page 2", "page 3"])
            self.assertEqual(result[0][1][0][1], "")
            self.assertIn("readable evidence", result[0][1][1][1])
            self.assertEqual(result.skipped_pages, [])
            index = rag.DocumentIndex(str(path), "", model=FakeModel())
            self.assertEqual(index.coverage_notice, "")
            self.assertNotIn("unavailable page", index.search("apple"))

    def test_pdf_non_extractable_paint_annotations_and_scans_fail_closed(self):
        from pypdf import PdfWriter
        from pypdf.generic import (ArrayObject, DictionaryObject, NameObject,
                                  NumberObject, DecodedStreamObject)

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory, "scanned.pdf")
            for kind in ("vector", "image", "annotation", "unknown", "blank",
                         "white then colour", "non-normal blend", "unknown gs", "black stroke"):
                with self.subTest(kind=kind):
                    writer = PdfWriter()
                    page = writer.add_blank_page(width=300, height=300)
                    stream = DecodedStreamObject()
                    if kind == "image":
                        image = DecodedStreamObject()
                        image.set_data(b"\0\0\0")
                        image.update({NameObject("/Type"): NameObject("/XObject"),
                                      NameObject("/Subtype"): NameObject("/Image"),
                                      NameObject("/Width"): NumberObject(1),
                                      NameObject("/Height"): NumberObject(1),
                                      NameObject("/ColorSpace"): NameObject("/DeviceRGB"),
                                      NameObject("/BitsPerComponent"): NumberObject(8)})
                        page[NameObject("/Resources")] = DictionaryObject({
                            NameObject("/XObject"): DictionaryObject({NameObject("/Im0"): image})})
                        stream.set_data(b"q 100 0 0 100 0 0 cm /Im0 Do Q")
                    elif kind == "annotation":
                        page[NameObject("/Annots")] = ArrayObject([DictionaryObject({
                            NameObject("/Subtype"): NameObject("/Text")})])
                    elif kind == "unknown":
                        stream.set_data(b"mystery")
                    elif kind == "vector":
                        stream.set_data(b"0 0 20 20 re f")
                    elif kind == "white then colour":
                        stream.set_data(b"1 1 1 rg 1 0 0 rg 0 0 20 20 re f")
                    elif kind == "non-normal blend":
                        page[NameObject("/Resources")] = DictionaryObject({
                            NameObject("/ExtGState"): DictionaryObject({NameObject("/G"): DictionaryObject({
                                NameObject("/BM"): NameObject("/Difference")})})})
                        stream.set_data(b"1 1 1 rg /G gs 0 0 20 20 re f")
                    elif kind == "unknown gs":
                        stream.set_data(b"1 1 1 rg /Nope gs 0 0 20 20 re f")
                    elif kind == "black stroke":
                        stream.set_data(b"1 1 1 rg 0 0 0 RG 0 0 20 20 re B")
                    page[NameObject("/Contents")] = stream
                    writer.write(str(path))
                    # Entirely blank PDFs are still rejected: no readable evidence.
                    for extract in (lambda: rag.extract_documents(str(path)),
                                    lambda: rag.DocumentIndex(str(path), "", model=FakeModel())):
                        with self.assertRaisesRegex(ValueError, "OCR") as error:
                            extract()

    def test_complete_extraction_uses_relative_names_and_rejects_empty_member(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "sub").mkdir()
            text = "long text\n" * 1000
            (root / "sub" / "a.txt").write_bytes(text.encode("utf-8"))
            (root / "ignored.bin").write_bytes(b"ignored")
            self.assertEqual(rag.extract_documents(directory), [("sub/a.txt", [("", text)])])
            (root / "empty.md").write_text("", encoding="utf-8")
            with self.assertLogs("services.documents", level="WARNING"):
                self.assertEqual(rag.extract_documents(directory), [("sub/a.txt", [("", text)])])

    def test_collection_cap_and_descriptor_conflicts(self):
        with tempfile.TemporaryDirectory() as directory:
            Path(directory, "a.txt").write_text("1234", encoding="utf-8")
            with patch.object(rag, "MAX_COLLECTION_BYTES", 3):
                with self.assertRaisesRegex(ValueError, "100 MB"):
                    rag.extract_documents(directory)
                with patch.object(Path, "open", side_effect=AssertionError("must not read content")):
                    self.assertTrue(math.isnan(rag.document_fingerprint(directory)))
        self.assertEqual(rag.descriptor_path({"file_path": "x"}), "x")
        with self.assertRaisesRegex(ValueError, "expected only file_path"):
            rag.descriptor_path({"document_path": "x"})
        with self.assertRaisesRegex(ValueError, "expected only file_path"):
            rag.descriptor_path({"file_path": "a", "document_path": "b"})

    def test_nested_docx_and_expansion_limit(self):
        from docx import Document
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory, "nested.docx")
            doc = Document()
            doc.add_paragraph("outer")
            doc.sections[0].header.paragraphs[0].text = "header"
            cell = doc.add_table(rows=1, cols=1).cell(0, 0)
            cell.text = "cell"
            cell.add_table(rows=1, cols=1).cell(0, 0).text = "nested"
            doc.save(path)
            text = rag.extract_documents(str(path))[0][1][0][1]
            self.assertIn("outer", text)
            self.assertIn("cell", text)
            self.assertIn("nested", text)
            self.assertIn("header", text)
            with patch.object(rag, "MAX_EXTRACTED_BYTES", 10):
                with self.assertRaisesRegex(ValueError, "Expanded DOCX"):
                    rag.extract_documents(str(path))

    def test_pdf_pages_empty_and_read_change_are_detected(self):
        class Reader:
            is_encrypted = False
            pages = [SimpleNamespace(extract_text=lambda: "first"),
                     SimpleNamespace(extract_text=lambda: "second")]

            def __init__(self, stream):
                pass

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory, "a.pdf")
            path.write_bytes(b"fake")
            with patch.dict(sys.modules, {"pypdf": SimpleNamespace(PdfReader=Reader)}):
                self.assertEqual(rag.extract_documents(str(path)),
                                 [("a.pdf", [("page 1", "first"), ("page 2", "second")])])
                unreadable = SimpleNamespace(extract_text=lambda: "", get=lambda key: None,
                                             get_contents=lambda: SimpleNamespace(operations=[([], b"Do")]))
                with patch.object(Reader, "pages", [unreadable]):
                    with self.assertRaisesRegex(ValueError, "OCR"):
                        rag.extract_documents(str(path))
                with patch.object(Reader, "pages", [SimpleNamespace(extract_text=lambda: "first"),
                                                     unreadable]):
                    with self.assertLogs(level="WARNING"):
                        pages = rag.extract_documents(str(path))[0][1]
                    self.assertEqual(pages[0], ("page 1", "first"))
            lengths = []
            class GrowingFile(io.BytesIO):
                def read(self, size=-1):
                    lengths.append(size)
                    return super().read(size)

            with patch.object(Path, "open", return_value=GrowingFile(b"fake" + b"changed")):
                with self.assertRaisesRegex(ValueError, "changed during"):
                    rag.extract_documents(str(path))
            self.assertEqual(lengths, [5])

    def test_source_and_extracted_limits_and_file_count(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "a.txt").write_text("abcd", encoding="utf-8")
            (root / "b.txt").write_text("efgh", encoding="utf-8")
            with patch.object(rag, "MAX_FILES", 1):
                with self.assertRaisesRegex(ValueError, "file limit"):
                    rag.extract_documents(directory)
            with patch.object(rag, "MAX_FILE_BYTES", 3):
                with self.assertRaisesRegex(ValueError, "20 MB"):
                    rag.extract_documents(directory)
            with patch.object(rag, "MAX_EXTRACTED_BYTES", 7):
                with self.assertRaisesRegex(ValueError, "Extracted document collection"):
                    rag.extract_documents(directory)

    def test_directory_junctions_are_pruned_and_explicit_paths_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            linked = root / "junction"
            linked.mkdir()
            (linked / "hidden.txt").write_text("outside", encoding="utf-8")
            (root / "kept.txt").write_text("inside", encoding="utf-8")
            original = rag._link_or_junction
            with patch.object(rag, "_link_or_junction", side_effect=lambda p: p == linked or original(p)):
                self.assertEqual(rag.extract_documents(directory), [("kept.txt", [("", "inside")])])
                with self.assertRaisesRegex(ValueError, "symbolic links"):
                    rag.extract_documents(str(linked / "hidden.txt"))

    def test_invalid_text_encoding_has_actionable_error(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory, "bad.txt")
            path.write_bytes(b"\xff")
            with self.assertRaisesRegex(ValueError, "UTF-8"):
                rag.DocumentIndex(str(path), "", model=FakeModel())

    def test_missing_embedding_model_has_config_guidance(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory, "document.txt")
            path.write_text("some text", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "LLM RAG Config"):
                rag.DocumentIndex(str(path), str(Path(directory, "missing")))

    def test_vector_search_filters_nonfinite_and_keeps_tie_order(self):
        class Model:
            def encode(self, texts, **kwargs):
                if len(texts) == 1 and texts[0] == "query":
                    return [[1.0, 0.0]]
                return [[1.0, 0.0], [float("nan"), 0.0], [1.0, 0.0]]
        with tempfile.TemporaryDirectory() as directory:
            for name in ("a", "b", "c"):
                Path(directory, name + ".txt").write_text(name, encoding="utf-8")
            index = rag.DocumentIndex(directory, "", model=Model())
            result = index.search("query")
            self.assertNotIn("b.txt", result)
            self.assertLess(result.index("c.txt"), result.index("a.txt"))

    def test_search_ranks_sources_and_handles_empty_query(self):
        with tempfile.TemporaryDirectory() as directory:
            Path(directory, "one.txt").write_text("Apple trees grow fruit.", encoding="utf-8")
            Path(directory, "two.json").write_text('{"topic": "bananas"}', encoding="utf-8")
            index = rag.DocumentIndex(directory, "", model=FakeModel())
            result = index.search("apple", 1)
            self.assertIn("one.txt", result)
            self.assertIn("Apple trees", result)
            self.assertNotIn("two.json", result)
            self.assertIn("non-empty", index.search(""))

    def test_rejects_empty_path_and_unsupported_file(self):
        with self.assertRaisesRegex(ValueError, "document file"):
            rag.DocumentIndex("", "", model=FakeModel())
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory, "test.doc")
            path.write_text("legacy")
            with self.assertRaisesRegex(ValueError, "Unsupported"):
                rag.DocumentIndex(str(path), "", model=FakeModel())

    def test_chunk_overlap_and_empty_collection(self):
        chunks = list(rag._chunks("a" * 1600))
        self.assertGreater(len(chunks), 1)
        self.assertEqual(chunks[0][-150:], chunks[1][:150])
        with tempfile.TemporaryDirectory() as directory:
            Path(directory, "empty.txt").write_text("", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "No extractable text"):
                rag.DocumentIndex(directory, "", model=FakeModel())

    def test_missing_model_path(self):
        with tempfile.TemporaryDirectory() as directory:
            Path(directory, "doc.txt").write_text("text", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "LLM RAG Config"):
                rag.DocumentIndex(directory, str(Path(directory, "missing")))

    def test_model_discovery_and_safe_selection(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory, "llm_embeddings")
            existing = Path(directory, "embeddings", "retriever")
            existing.mkdir(parents=True)
            (existing / "config.json").write_text("{}", encoding="utf-8")
            with patch.object(rag, "model_root", return_value=root):
                self.assertIn("Installed: embeddings/retriever", rag.model_options())
                self.assertEqual(rag.resolve_model("Installed: embeddings/retriever", ""), str(existing))
                self.assertEqual(rag.resolve_model(rag.DIRECT_MODEL, "local"), "local")
                with self.assertRaises(ValueError):
                    rag.resolve_model("Installed: embeddings/../secret", "")

    def test_downloaded_preset_marked_only_when_complete(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory, "llm_embeddings")
            label, repo = next(iter(rag.PRESET_MODELS.items()))
            model = root / repo.split("/")[-1]
            model.mkdir(parents=True)
            with patch.object(rag, "model_root", return_value=root):
                (model / "config.json").write_text("{}")
                self.assertNotIn(label + rag.DOWNLOADED_SUFFIX, rag.model_options())
                for name in ("modules.json", "model.safetensors", "tokenizer_config.json"):
                    (model / name).write_text("test")
                self.assertIn(label + rag.DOWNLOADED_SUFFIX, rag.model_options())
                self.assertNotIn(label, rag.model_options())
                old_installed = "Installed: llm_embeddings/" + model.name
                self.assertNotIn(old_installed, rag.model_options())
                self.assertNotIn(old_installed, rag.model_aliases())
                self.assertEqual(rag.model_aliases()[label], label + rag.DOWNLOADED_SUFFIX)
                self.assertEqual(rag.resolve_model(label + rag.DOWNLOADED_SUFFIX, ""), str(model))
                with self.assertRaises(ValueError):
                    rag.resolve_model("[Downloaded] " + label, "")

    def test_fingerprint_changes_with_file(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory, "doc.txt")
            path.write_text("first", encoding="utf-8")
            before = rag.document_fingerprint(str(path))
            path.write_text("different content", encoding="utf-8")
            self.assertNotEqual(before, rag.document_fingerprint(str(path)))

    def test_uploaded_path_is_contained(self):
        with tempfile.TemporaryDirectory() as directory:
            folder_paths = SimpleNamespace(get_input_directory=lambda: directory)
            with patch.dict(sys.modules, {"folder_paths": folder_paths}):
                self.assertEqual(rag.resolve_document_path("input:docs/a.txt"),
                                 str(Path(directory, "docs", "a.txt").resolve()))
                with self.assertRaises(ValueError):
                    rag.resolve_document_path("input:../outside.txt")

    def test_index_reused_and_rebuilt_when_content_changes(self):
        with tempfile.TemporaryDirectory() as directory:
            docs = Path(directory, "documents")
            docs.mkdir()
            file = docs / "first.txt"
            file.write_text("alpha", encoding="utf-8")
            model = Path(directory, "model")
            model.mkdir()
            (model / "config.json").write_text("{}", encoding="utf-8")
            rag._index_cache.clear()
            with patch.object(rag, "DocumentIndex", side_effect=lambda *args, **kwargs: object()) as build:
                first = rag.load_index(str(docs), str(model))
                self.assertIs(first, rag.load_index(str(docs), str(model)))
                self.assertEqual(build.call_count, 1)
                stat = file.stat()
                file.write_text("bravo", encoding="utf-8")
                os.utime(file, ns=(stat.st_atime_ns, stat.st_mtime_ns))
                second = rag.load_index(str(docs), str(model))
                self.assertIsNot(first, second)
                (docs / "new.json").write_text("{}", encoding="utf-8")
                third = rag.load_index(str(docs), str(model))
                self.assertIsNot(second, third)
                (docs / "new.json").unlink()
                self.assertIs(rag.load_index(str(docs), str(model)), second)
                (model / "config.json").write_text('{"changed":true}', encoding="utf-8")
                self.assertIsNot(rag.load_index(str(docs), str(model)), second)
                self.assertEqual(build.call_count, 4)

    def test_embedding_model_is_released_after_index_and_query(self):
        with tempfile.TemporaryDirectory() as directory:
            model_fixture(directory)
            path = Path(directory, "doc.txt")
            path.write_text("apple", encoding="utf-8")
            references = []
            devices = []
            cleanup = []

            class Model(FakeModel):
                def __init__(self, path, device, **kwargs):
                    devices.append(device)
                    references.append(weakref.ref(self))

            management = SimpleNamespace(get_torch_device=lambda: "cuda:0",
                                         soft_empty_cache=lambda: cleanup.append(True))
            modules = {"sentence_transformers": SimpleNamespace(SentenceTransformer=Model),
                       "comfy": SimpleNamespace(model_management=management),
                       "comfy.model_management": management}
            with patch.dict(sys.modules, modules):
                index = rag.DocumentIndex(str(path), directory, device="GPU")
                self.assertIsNone(references[-1]())
                self.assertIn("apple", index.search("apple"))
                self.assertIsNone(references[-1]())
                self.assertEqual(devices, ["cuda:0", "cuda:0"])
                self.assertEqual(len(cleanup), 2)
                rag.DocumentIndex(str(path), directory, device="CPU")
                self.assertEqual(devices[-1], "cpu")
                self.assertEqual(len(cleanup), 2)

    def test_model_released_when_encoding_fails(self):
        with tempfile.TemporaryDirectory() as directory:
            model_fixture(directory)
            path = Path(directory, "doc.txt")
            path.write_text("apple", encoding="utf-8")
            cleanup = []
            class Model(FakeModel):
                def __init__(self, *args, **kwargs):
                    pass
                def encode(self, *args, **kwargs):
                    raise ValueError("encode failed")
            management = SimpleNamespace(get_torch_device=lambda: "cuda:0",
                                         soft_empty_cache=lambda: cleanup.append(True))
            with patch.dict(sys.modules, {"sentence_transformers": SimpleNamespace(SentenceTransformer=Model),
                                         "comfy": SimpleNamespace(model_management=management),
                                         "comfy.model_management": management}):
                with self.assertRaisesRegex(ValueError, "encode failed"):
                    rag.DocumentIndex(str(path), directory)
            self.assertEqual(cleanup, [True])

    def test_encode_device_and_cleanup_without_retaining_model(self):
        instances = []
        calls = []
        class Model(FakeModel):
            def __init__(self, path, device, **kwargs):
                calls.append((path, device, kwargs))
                instances.append(weakref.ref(self))
            def encode(self, texts, **kwargs):
                return [[1.0]]
        management = SimpleNamespace(get_torch_device=lambda: "cuda:0",
                                     soft_empty_cache=lambda: calls.append("cleanup"))
        modules = {"sentence_transformers": SimpleNamespace(SentenceTransformer=Model),
                   "comfy": SimpleNamespace(model_management=management),
                   "comfy.model_management": management}
        index = object.__new__(rag.DocumentIndex)
        index.model = None
        with tempfile.TemporaryDirectory() as directory, patch.dict(sys.modules, modules):
            model_fixture(directory)
            index.model_path = directory
            for device in ("GPU", "CPU"):
                index.device = device
                self.assertEqual(index._encode(["query"]), [[1.0]])
                self.assertIsNone(instances[-1]())
            self.assertEqual(calls[0][1], "cuda:0")
            self.assertEqual(calls[1], "cleanup")
            self.assertEqual(calls[2][1], "cpu")
            self.assertEqual(len(calls), 3)
            management.get_torch_device = lambda: "cpu"
            index.device = "GPU"
            with self.assertRaisesRegex(RuntimeError, "Select CPU"):
                index._encode(["query"])

    def test_encode_cleans_cache_on_failure(self):
        calls = []
        class Model(FakeModel):
            def __init__(self, *args, **kwargs):
                pass
            def encode(self, *args, **kwargs):
                raise ValueError("encode failed")
        management = SimpleNamespace(get_torch_device=lambda: "cuda:0",
                                     soft_empty_cache=lambda: calls.append("cleanup"))
        index = object.__new__(rag.DocumentIndex)
        index.model = None
        index.device = "GPU"
        with tempfile.TemporaryDirectory() as directory, patch.dict(sys.modules, {"sentence_transformers": SimpleNamespace(SentenceTransformer=Model),
                                      "comfy": SimpleNamespace(model_management=management),
                                      "comfy.model_management": management}):
            model_fixture(directory)
            index.model_path = directory
            with self.assertRaisesRegex(ValueError, "encode failed"):
                index._encode(["query"])
        self.assertEqual(calls, ["cleanup"])

    def test_index_cache_distinguishes_embedding_devices(self):
        with tempfile.TemporaryDirectory() as directory:
            docs = Path(directory, "doc.txt")
            docs.write_text("text", encoding="utf-8")
            model = Path(directory, "model")
            model.mkdir()
            rag._index_cache.clear()
            with patch.object(rag, "DocumentIndex", side_effect=lambda *args, **kwargs: object()) as build:
                gpu = rag.load_index(str(docs), str(model))
                cpu = rag.load_index(str(docs), str(model), "CPU")
                self.assertIsNot(gpu, cpu)
                self.assertIs(gpu, rag.load_index(str(docs), str(model), "GPU"))
                self.assertEqual(build.call_count, 2)
                with self.assertRaisesRegex(ValueError, "GPU or CPU"):
                    rag.load_index(str(docs), str(model), "bad")


if __name__ == "__main__":
    unittest.main()
