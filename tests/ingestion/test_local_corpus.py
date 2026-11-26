"""Local corpus indexing without PostgreSQL, on synthetic workspace files."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from config.workspace import init_workspace, load_workspace, validate_config
from ingestion.local_corpus import (
    CorpusPathError,
    LocalCorpus,
    citation,
    document_id_for,
)
from permissions.policy import PermissionAuthorizer, PermissionDenied, PermissionPolicy


def _workspace(root: Path, datasets: list[str]) -> tuple[Any, PermissionAuthorizer]:
    config = validate_config({"schema_version": 1, "permissions": {"datasets": datasets}})
    workspace = init_workspace(root, config)
    return workspace, PermissionAuthorizer(PermissionPolicy(workspace.config))


def _corpus(root: Path, datasets: list[str], **kwargs: Any) -> LocalCorpus:
    workspace, authorizer = _workspace(root, datasets)
    return LocalCorpus(workspace, authorizer, **kwargs)


def _reopen(root: Path, **kwargs: Any) -> LocalCorpus:
    workspace = load_workspace(root)
    return LocalCorpus(workspace, PermissionAuthorizer(PermissionPolicy(workspace.config)), **kwargs)


def _pdf(text: str) -> bytes:
    safe = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    content = f"BT /F1 12 Tf 72 72 Td ({safe}) Tj ET\n".encode("ascii")
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>",
        b"<< /Length %d >>\nstream\n" % len(content) + content + b"endstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for index, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out.extend(f"{index} 0 obj\n".encode("ascii"))
        out.extend(body)
        out.extend(b"\nendobj\n")
    xref = len(out)
    out.extend(f"xref\n0 {len(objects) + 1}\n".encode("ascii"))
    out.extend(b"0000000000 65535 f \n")
    for offset in offsets[1:]:
        out.extend(f"{offset:010d} 00000 n \n".encode("ascii"))
    out.extend(f"trailer << /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode("ascii"))
    return bytes(out)


def test_registers_and_indexes_a_local_text_document(tmp_path: Path) -> None:
    root = tmp_path / "ws"
    notes = root / "notes"
    notes.mkdir(parents=True)
    source = notes / "alpha.txt"
    source.write_text("Introduction\nThe alpha particle token is local.\n", encoding="utf-8")
    corpus = _corpus(root, ["notes/alpha.txt"])

    recorded = corpus.register_document("notes/alpha.txt")

    assert recorded.outcome == "indexed"
    assert recorded.status == "indexed"
    assert recorded.document_id == document_id_for("notes/alpha.txt")
    assert recorded.chunk_count >= 1
    inspected = corpus.inspect(recorded.document_id)
    assert inspected["origin"] == "user_supplied"
    assert inspected["source_path"] == "notes/alpha.txt"
    assert inspected["chunks"][0]["section"] == "Introduction"
    assert inspected["chunks"][0]["page_start"] is None
    assert "alpha particle token" in inspected["chunks"][0]["text"]
    listed = corpus.list_documents()
    assert listed[0]["document_id"] == recorded.document_id
    assert "chunks" not in listed[0]
    assert "alpha particle token" not in json.dumps(listed)


def test_retrieval_citation_keeps_source_and_location(tmp_path: Path) -> None:
    root = tmp_path / "ws"
    papers = root / "papers"
    papers.mkdir(parents=True)
    (papers / "note.pdf").write_bytes(_pdf("alphaunique token"))
    corpus = _corpus(root, ["papers/note.pdf"])
    recorded = corpus.register_document("papers/note.pdf")

    found = corpus.search("alphaunique")

    assert recorded.status == "indexed"
    assert found["status"] == "matched"
    assert found["retrieval"] == "bm25"
    hit = found["results"][0]
    assert hit["retrieval_method"] == "bm25"
    cited = citation(hit)
    assert cited["document_id"] == recorded.document_id
    assert cited["paper_id"] == recorded.document_id
    assert cited["chunk_id"] == hit["chunk_id"]
    assert cited["source_path"] == "papers/note.pdf"
    assert cited["source_sha256"] == hashlib.sha256((papers / "note.pdf").read_bytes()).hexdigest()
    assert cited["page_start"] == 1 and cited["page_end"] == 1
    assert cited["section"] is None
    assert "alphaunique token" in cited["quote"]
    assert cited["origin"] == "user_supplied"


def test_unchanged_document_is_not_ingested_again(tmp_path: Path) -> None:
    root = tmp_path / "ws"
    (root / "notes").mkdir(parents=True)
    (root / "notes" / "alpha.txt").write_text("alpha particle token stays put.\n", encoding="utf-8")
    corpus = _corpus(root, ["notes/alpha.txt"], chunk_size=40, overlap=0)
    calls: list[str] = []
    original = corpus._store

    def counted(record: dict[str, Any]) -> None:
        calls.append(record["status"])
        original(record)

    corpus._store = counted  # type: ignore[method-assign]
    first = corpus.register_document("notes/alpha.txt")
    assert calls == ["indexing", "indexed"]
    chunk_ids = [chunk["chunk_id"] for chunk in corpus.inspect(first.document_id)["chunks"]]
    calls.clear()
    second = corpus.register_document("notes/alpha.txt")

    assert second.outcome == "unchanged"
    assert second.document_id == first.document_id
    assert second.source_sha256 == first.source_sha256
    assert calls == []
    assert [chunk["chunk_id"] for chunk in corpus.inspect(first.document_id)["chunks"]] == chunk_ids


def test_a_changed_source_keeps_its_id_and_replaces_chunks(tmp_path: Path) -> None:
    root = tmp_path / "ws"
    source = root / "notes"
    source.mkdir(parents=True)
    file = source / "alpha.txt"
    file.write_text("alpha particle token version one.\n", encoding="utf-8")
    corpus = _corpus(root, ["notes/alpha.txt"])
    first = corpus.register_document("notes/alpha.txt")
    old_ids = [chunk["chunk_id"] for chunk in corpus.inspect(first.document_id)["chunks"]]
    file.write_text("beta particle token version two is different.\n", encoding="utf-8")

    second = corpus.register_document("notes/alpha.txt")
    inspected = corpus.inspect(first.document_id)

    assert second.document_id == first.document_id
    assert second.outcome == "indexed"
    assert second.source_sha256 != first.source_sha256
    assert inspected["source_sha256"] == hashlib.sha256(file.read_bytes()).hexdigest()
    new_ids = [chunk["chunk_id"] for chunk in inspected["chunks"]]
    assert new_ids
    assert set(old_ids).isdisjoint(new_ids)
    assert corpus.search("beta")["results"][0]["chunk_id"] == new_ids[0]
    assert all(hit["chunk_id"] not in old_ids for hit in corpus.search("beta")["results"])


def test_removal_drops_one_document_and_leaves_other_files(tmp_path: Path) -> None:
    root = tmp_path / "ws"
    notes = root / "notes"
    notes.mkdir(parents=True)
    (notes / "alpha.txt").write_text("alpha particle token.\n", encoding="utf-8")
    (notes / "beta.txt").write_text("beta particle token.\n", encoding="utf-8")
    unrelated = root / "unrelated.bin"
    corpus = _corpus(root, ["notes/alpha.txt", "notes/beta.txt"])
    alpha = corpus.register_document("notes/alpha.txt")
    beta = corpus.register_document("notes/beta.txt")
    unrelated.write_bytes(b"keep-me")

    removed = corpus.remove(alpha.document_id)

    assert removed.outcome == "removed"
    assert (notes / "alpha.txt").read_text(encoding="utf-8") == "alpha particle token.\n"
    assert unrelated.read_bytes() == b"keep-me"
    assert [item["document_id"] for item in corpus.list_documents()] == [beta.document_id]
    assert corpus.search("beta")["status"] == "matched"
    assert corpus.search("alpha")["status"] == "no_results"
    beta_file = root / ".arc" / "corpus" / "documents" / f"{beta.document_id}.json"
    assert beta_file.is_file()
    assert "beta particle token" in beta_file.read_text(encoding="utf-8")


def test_unsupported_format_and_extraction_failure_are_not_indexed(tmp_path: Path) -> None:
    root = tmp_path / "ws"
    notes = root / "notes"
    notes.mkdir(parents=True)
    (notes / "blob.bin").write_bytes(b"SECRETBIN")
    (notes / "empty.pdf").write_bytes(_blank_pdf())
    reads: list[str] = []
    original = Path.read_bytes

    def spy(self: Path) -> bytes:
        reads.append(self.name)
        return original(self)

    corpus = _corpus(root, ["notes", "notes/blob.bin", "notes/empty.pdf", "notes/note.txt"])
    (notes / "note.txt").write_text("listed text token.\n", encoding="utf-8")
    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setattr(Path, "read_bytes", spy)
    try:
        rejected = corpus.register_document("notes/blob.bin")
        assert "blob.bin" not in reads
        failed = corpus.register_document("notes/empty.pdf")
        directory = corpus.register_directory("notes")
    finally:
        monkeypatch.undo()

    assert rejected.outcome == "unsupported"
    assert rejected.error == "supported documents are .txt, .md and .pdf"
    assert failed.outcome == "failed"
    assert failed.status == "failed"
    assert corpus.inspect(failed.document_id)["status"] == "failed"
    assert corpus.inspect(failed.document_id)["chunks"] == []
    assert "SECRETBIN" not in json.dumps(corpus.list_documents())
    indexed = [item for item in directory if item.outcome == "indexed"]
    assert any(item.source_path == "notes/note.txt" for item in indexed)
    assert any(item.source_path == "notes/blob.bin" and item.outcome == "unsupported" for item in directory)


def test_a_directory_child_without_a_grant_is_not_read(tmp_path: Path) -> None:
    root = tmp_path / "ws"
    notes = root / "notes"
    notes.mkdir(parents=True)
    (notes / "public.txt").write_text("public token.\n", encoding="utf-8")
    (notes / "private.txt").write_text("PRIVATE_TOKEN\n", encoding="utf-8")
    reads: list[str] = []
    original = Path.read_bytes

    def spy(self: Path) -> bytes:
        reads.append(self.name)
        return original(self)

    corpus = _corpus(root, ["notes", "notes/public.txt"])
    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setattr(Path, "read_bytes", spy)
    try:
        results = corpus.register_directory("notes")
    finally:
        monkeypatch.undo()

    assert "private.txt" not in reads
    refused = [item for item in results if item.source_path == "notes/private.txt"]
    assert refused[0].outcome == "refused"
    assert "PRIVATE_TOKEN" not in json.dumps(corpus.list_documents())
    assert corpus.search("public")["status"] == "matched"


def test_empty_corpus_and_unknown_query_are_explicit(tmp_path: Path) -> None:
    root = tmp_path / "ws"
    (root / "notes").mkdir(parents=True)
    (root / "notes" / "alpha.txt").write_text("alpha particle token.\n", encoding="utf-8")
    corpus = _corpus(root, ["notes/alpha.txt"])

    assert corpus.search("alpha") == {"status": "empty", "retrieval": "bm25", "results": []}
    corpus.register_document("notes/alpha.txt")
    missed = corpus.search("zzzzqqqq")
    assert missed == {"status": "no_results", "retrieval": "bm25", "results": []}


def test_traversal_and_ungranted_paths_are_refused(tmp_path: Path) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    secret = outside / "secret.txt"
    secret.write_text("SECRET_OUTSIDE\n", encoding="utf-8")
    root = tmp_path / "ws"
    notes = root / "notes"
    notes.mkdir(parents=True)
    (notes / "alpha.txt").write_text("alpha particle token.\n", encoding="utf-8")
    corpus = _corpus(root, ["notes/alpha.txt"])
    reads: list[Path] = []
    original = Path.read_bytes

    def spy(self: Path) -> bytes:
        reads.append(self)
        return original(self)

    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setattr(Path, "read_bytes", spy)
    try:
        with pytest.raises(CorpusPathError) as traversal:
            corpus.register_document("../outside/secret.txt")
        with pytest.raises(PermissionDenied) as denied:
            corpus.register_document("notes/missing.txt")
    finally:
        monkeypatch.undo()

    assert "SECRET_OUTSIDE" not in str(traversal.value)
    assert denied.value.decision.reason == "no_grant"
    assert reads == []
    assert not (root / ".arc").exists()


def test_a_symlink_is_not_indexed(tmp_path: Path) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    secret = outside / "secret.txt"
    secret.write_text("SECRET_OUTSIDE\n", encoding="utf-8")
    root = tmp_path / "ws"
    notes = root / "notes"
    notes.mkdir(parents=True)
    try:
        (notes / "linked.txt").symlink_to(secret)
    except (OSError, NotImplementedError):
        pytest.skip("creating a symbolic link is not permitted here")
    corpus = _corpus(root, ["notes/linked.txt"])
    with pytest.raises(CorpusPathError):
        corpus.register_document("notes/linked.txt")
    index = root / ".arc" / "corpus"
    index_text = ""
    if index.exists():
        index_text = "\n".join(path.read_text(encoding="utf-8") for path in index.rglob("*") if path.is_file())
    assert "SECRET_OUTSIDE" not in index_text


def test_hashes_chunk_identity_and_order_are_stable(tmp_path: Path) -> None:
    root = tmp_path / "ws"
    source = root / "notes" / "alpha.txt"
    source.parent.mkdir(parents=True)
    text = ("alpha " * 30) + ("beta " * 30)
    source.write_text(text, encoding="utf-8")
    corpus = _corpus(root, ["notes/alpha.txt"], chunk_size=40, overlap=0)
    recorded = corpus.register_document("notes/alpha.txt")
    inspected = corpus.inspect(recorded.document_id)
    chunks = inspected["chunks"]

    assert recorded.source_sha256 == hashlib.sha256(source.read_bytes()).hexdigest()
    assert [chunk["ordinal"] for chunk in chunks] == list(range(1, len(chunks) + 1))
    assert [chunk["chunk_id"] for chunk in chunks] == sorted(chunk["chunk_id"] for chunk in chunks)
    for chunk in chunks:
        assert chunk["text_sha256"] == hashlib.sha256(chunk["text"].encode("utf-8")).hexdigest()
        assert chunk["chunk_id"].endswith(chunk["text_sha256"][:16])
    again = _reopen(root, chunk_size=40, overlap=0)
    assert again.inspect(recorded.document_id)["chunks"] == chunks
    assert again.corpus_fingerprint() == corpus.corpus_fingerprint()
    assert again.register_document("notes/alpha.txt").outcome == "unchanged"


def test_restricted_redistribution_does_not_store_chunk_text(tmp_path: Path) -> None:
    root = tmp_path / "ws"
    (root / "notes").mkdir(parents=True)
    (root / "notes" / "secret.txt").write_text("restricted corpus passage.\n", encoding="utf-8")
    corpus = _corpus(root, ["notes/secret.txt"])
    recorded = corpus.register_document(
        "notes/secret.txt",
        licence={"name": "AllRightsReserved", "terms": "no redistribute", "redistribution": "restricted"},
    )
    inspected = corpus.inspect(recorded.document_id)
    assert inspected["licence"]["redistribution"] == "restricted"
    assert inspected["chunks"]
    assert all("text" not in chunk for chunk in inspected["chunks"])
    assert all(chunk.get("text_omitted") is True for chunk in inspected["chunks"])
    exported = corpus.export_document(recorded.document_id)
    assert exported["full_text_included"] is False
    hits = corpus.search("restricted corpus")
    assert hits["results"] == []
    assert hits["status"] in {"empty", "no_results"}


def test_supplied_licence_is_kept_and_unknown_metadata_stays_unknown(tmp_path: Path) -> None:
    root = tmp_path / "ws"
    (root / "notes").mkdir(parents=True)
    (root / "notes" / "alpha.txt").write_text("alpha particle token.\n", encoding="utf-8")
    (root / "notes" / "beta.txt").write_text("beta particle token.\n", encoding="utf-8")
    corpus = _corpus(root, ["notes/alpha.txt", "notes/beta.txt"])
    unknown = corpus.register_document("notes/alpha.txt")
    known = corpus.register_document(
        "notes/beta.txt",
        title="Synthetic note",
        authors=["Ada"],
        published_at="2020-01-02",
        licence={"name": "CC-BY-4.0", "terms": "attribution required", "redistribution": "permitted"},
    )

    unknown_record = corpus.inspect(unknown.document_id)
    assert unknown_record["attribution"] == {"title": None, "authors": None, "published_at": None}
    assert unknown_record["licence"] == {"name": None, "terms": None, "redistribution": "unknown"}
    withheld = corpus.export_document(unknown.document_id)
    assert withheld["full_text_included"] is False
    assert withheld["source_copy_allowed"] is False
    assert withheld["source_bytes_included"] is False
    assert "text" not in withheld["chunks"][0]
    assert "alpha particle token" not in json.dumps(withheld)

    known_record = corpus.inspect(known.document_id)
    assert known_record["attribution"]["title"] == "Synthetic note"
    assert known_record["attribution"]["authors"] == ["Ada"]
    assert known_record["licence"]["redistribution"] == "permitted"
    exported = corpus.export_document(known.document_id)
    assert exported["full_text_included"] is True
    assert exported["licence"]["name"] == "CC-BY-4.0"
    assert "beta particle token" in exported["chunks"][0]["text"]
    assert exported["origin"] == "user_supplied"


def test_an_interrupted_index_is_not_reported_as_indexed(tmp_path: Path) -> None:
    root = tmp_path / "ws"
    (root / "notes").mkdir(parents=True)
    (root / "notes" / "alpha.txt").write_text("alpha particle token.\n", encoding="utf-8")
    corpus = _corpus(root, ["notes/alpha.txt"])
    original = corpus._store

    def interrupt(record: dict[str, Any]) -> None:
        if record["status"] == "indexed":
            raise RuntimeError("interrupted before the indexed record is stored")
        original(record)

    corpus._store = interrupt  # type: ignore[method-assign]
    with pytest.raises(RuntimeError, match="interrupted"):
        corpus.register_document("notes/alpha.txt")

    reloaded = _reopen(root)
    document_id = document_id_for("notes/alpha.txt")
    inspected = reloaded.inspect(document_id)
    assert inspected["status"] == "indexing"
    assert inspected["chunks"] == []
    assert reloaded.search("alpha")["status"] == "empty"


def test_hits_remain_citable_by_the_existing_evidence_ids(tmp_path: Path) -> None:
    from agents.research_graph import _citation_ids

    root = tmp_path / "ws"
    (root / "notes").mkdir(parents=True)
    (root / "notes" / "alpha.txt").write_text("alpha particle token.\n", encoding="utf-8")
    corpus = _corpus(root, ["notes/alpha.txt"])
    recorded = corpus.register_document("notes/alpha.txt")
    found = corpus.search("alpha")
    envelope = {"ok": True, "tool": "retrieve_evidence", "result": {"ok": True, "found": True, "evidence": found["results"]}}

    cited = _citation_ids([envelope])

    assert recorded.document_id in cited
    assert found["results"][0]["chunk_id"] in cited


def test_a_failing_extractor_does_not_mark_the_document_indexed(tmp_path: Path) -> None:
    root = tmp_path / "ws"
    papers = root / "papers"
    papers.mkdir(parents=True)
    (papers / "note.pdf").write_bytes(_pdf("alphaunique token"))

    def explode(path: Path) -> dict[str, Any]:
        raise ValueError("SECRETTEXT should not be stored")

    corpus = _corpus(root, ["papers/note.pdf"], extract_pdf=explode)
    failed = corpus.register_document("papers/note.pdf")
    inspected = corpus.inspect(failed.document_id)

    assert failed.outcome == "failed"
    assert inspected["status"] == "failed"
    assert inspected["chunks"] == []
    stored = (root / ".arc" / "corpus" / "documents" / f"{failed.document_id}.json").read_text(encoding="utf-8")
    assert "SECRETTEXT" not in stored
    assert corpus.search("alphaunique")["status"] == "empty"


def _blank_pdf() -> bytes:
    import io

    from pypdf import PdfWriter

    writer = PdfWriter()
    writer.add_blank_page(width=72, height=72)
    buffer = io.BytesIO()
    writer.write(buffer)
    return buffer.getvalue()
