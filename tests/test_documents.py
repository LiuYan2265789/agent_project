import pytest
from pypdf import PdfWriter

from utils.file_handler import load_document


def test_duplicate_upload_update_after_4kb_and_delete(store):
    prefix = "a" * 5000
    first = store.ingest("notes.txt", (prefix + " old value").encode())
    initial_count = store.store._collection.count()
    repeated = store.ingest("notes.txt", (prefix + " old value").encode())
    assert repeated["status"] == "unchanged"
    assert store.store._collection.count() == initial_count
    updated = store.ingest("notes.txt", (prefix + " new value").encode())
    assert updated["status"] == "updated"
    assert updated["version"] != first["version"]
    assert all(doc.metadata["version"] == updated["version"] for doc in store.search("value", [first["document_id"]]))
    assert store.store._collection.count() == updated["chunks"]
    assert not (store.root / first["path"]).exists()
    store.delete_document(first["document_id"])
    assert store.list_documents() == []
    assert store.search("value", [first["document_id"]]) == []
    assert store.store._collection.count() == 0
    assert not (store.root / updated["path"]).exists()


def test_scope_filter_and_read_isolation(store):
    first = store.ingest("first.md", b"The first project takes two weeks.")
    second = store.ingest("second.txt", b"The second project takes four weeks.")
    docs = store.search("project", [first["document_id"]])
    assert docs and all(doc.metadata["source"] == "first.md" for doc in docs)
    assert {doc.metadata["source"] for doc in store.search("project", [first["document_id"], second["document_id"]])} == {"first.md", "second.txt"}
    assert store.search("project", []) == []
    with pytest.raises(ValueError, match="范围"):
        store.read_document(second["document_id"], [first["document_id"]])


def test_failed_update_keeps_previous_document(store, monkeypatch):
    first = store.ingest("notes.txt", b"original text")
    add_documents = store.store.add_documents
    def fail(*args, **kwargs):
        add_documents(*args, **kwargs)
        raise RuntimeError("simulated embedding failure")
    monkeypatch.setattr(store.store, "add_documents", fail)
    with pytest.raises(RuntimeError, match="embedding failure"):
        store.ingest("notes.txt", b"changed text")
    assert store.list_documents()[0]["version"] == first["version"]
    assert store.read_document(first["document_id"], [first["document_id"]])[0].page_content == "original text"
    assert len(list(store.upload_dir.iterdir())) == 1
    assert store.store._collection.count() == first["chunks"]


def test_reopen_persisted_documents(store):
    from rag.vector_store import VectorStore
    first = store.ingest("persisted.md", b"persistent contents")
    reopened = VectorStore(root=store.root, embeddings=store._embeddings)
    assert reopened.list_documents()[0]["document_id"] == first["document_id"]
    assert reopened.search("contents", [first["document_id"]])[0].page_content == "persistent contents"


def test_empty_text_path_sanitization_and_full_read_limit(store):
    with pytest.raises(ValueError, match="可索引"):
        store.ingest("empty.txt", b"   ")
    assert store.list_documents() == []
    record = store.ingest("../../safe.md", b"hello")
    assert record["name"] == "safe.md"
    assert (store.root / record["path"]).resolve().is_relative_to(store.upload_dir.resolve())
    large = store.ingest("long.txt", b"x" * 30001)
    with pytest.raises(ValueError, match="30000"):
        store.read_document(large["document_id"], [large["document_id"]])


def test_full_read_preserves_all_text_and_pdf_page_number(store, tmp_path):
    record = store.ingest("full.txt", ("opening\n" + "middle " * 500 + "\nending").encode())
    docs = store.read_document(record["document_id"], [record["document_id"]])
    assert "opening" in docs[0].page_content and "ending" in docs[0].page_content
    assert "page" not in docs[0].metadata
    # PDF 使用真实文本页，不把 PDF 的零基页码暴露给用户。
    from io import BytesIO
    buffer = BytesIO()
    from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject
    pdf = PdfWriter()
    font = DictionaryObject({NameObject("/Type"): NameObject("/Font"), NameObject("/Subtype"): NameObject("/Type1"), NameObject("/BaseFont"): NameObject("/Helvetica")})
    for text in ("first page", "second page"):
        page = pdf.add_blank_page(width=612, height=792)
        page[NameObject("/Resources")] = DictionaryObject({NameObject("/Font"): DictionaryObject({NameObject("/F1"): pdf._add_object(font)})})
        stream = DecodedStreamObject()
        stream.set_data(f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET".encode())
        page[NameObject("/Contents")] = pdf._add_object(stream)
    pdf.write(buffer)
    path = tmp_path / "pages.pdf"
    path.write_bytes(buffer.getvalue())
    pages = load_document(path, "pages.pdf")
    assert [doc.metadata["page"] for doc in pages] == [1, 2]
