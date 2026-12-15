from __future__ import annotations

import hashlib
import socket
import zipfile
from pathlib import Path

import pytest

from fxbot.research.content import load_source_content
from fxbot.research.ingest import (
    _extract_web_content,
    _fetch_public_https,
    extract_local_file,
    import_local_file,
    import_webpage,
    validate_public_https_url,
)
from fxbot.research.store import load_record


PUBLIC_DNS = [
    (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 443))
]


def allow_public_dns(monkeypatch):
    monkeypatch.setattr(socket, "getaddrinfo", lambda *args, **kwargs: PUBLIC_DNS)


def test_import_local_vtt_transcript_and_verify_stored_content(tmp_path):
    transcript = tmp_path / "lesson.vtt"
    transcript.write_text(
        "WEBVTT\n\n00:00:01.000 --> 00:00:02.000\n"
        "Liquidity is swept before displacement.\n\n"
        "00:00:03.000 --> 00:00:04.000\n"
        "<c.green>Wait for confirmation.</c>\n",
        encoding="utf-8",
    )

    result = import_local_file(
        transcript,
        root=tmp_path / ".research",
        source_type="transcript",
        title="Lesson transcript",
    )

    assert result["ingestion_status"] == "imported"
    assert result["processing_allowed"] is True
    source = load_record(tmp_path / ".research", "sources", result["source_id"])
    content = load_source_content(tmp_path / ".research", source)

    assert content == (
        "Liquidity is swept before displacement.\nWait for confirmation."
    )
    assert source["processing_permission"] == "user_provided"
    assert str(tmp_path) not in source["locator"]
    assert hashlib.sha256(content.encode("utf-8")).hexdigest() == source["content_sha256"]


def test_import_local_html_extracts_title_and_discards_script_content(tmp_path):
    page = tmp_path / "notes.html"
    page.write_text(
        "<html lang='en'><head><title>Market notes</title>"
        "<meta name='author' content='Research Author'></head>"
        "<body><h1>Structure</h1><p>Wait for BOS.</p>"
        "<script>NEVER STORE THIS SECRET</script></body></html>",
        encoding="utf-8",
    )
    content, metadata = extract_local_file(page)

    assert metadata["title"] == "Market notes"
    assert metadata["language"] == "en"
    assert "Wait for BOS." in content
    assert "NEVER STORE THIS SECRET" not in content


def test_docx_import_reads_document_text_without_extracting_archive(tmp_path):
    path = tmp_path / "lesson.docx"
    xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        '<w:body><w:p><w:r><w:t>Risk first.</w:t></w:r></w:p>'
        '<w:p><w:r><w:t>Test the setup.</w:t></w:r></w:p></w:body></w:document>'
    )
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("word/document.xml", xml)

    content, metadata = extract_local_file(path)
    assert "Risk first." in content
    assert "Test the setup." in content
    assert metadata["file_type"] == ".docx"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["lesson.docx"]


def test_local_import_rejects_unsupported_or_oversized_files(tmp_path):
    binary = tmp_path / "audio.mp3"
    binary.write_bytes(b"fake audio")
    with pytest.raises(ValueError, match="unsupported file type"):
        extract_local_file(binary)

    large = tmp_path / "large.txt"
    large.write_text("abcdef", encoding="utf-8")
    with pytest.raises(ValueError, match="too large"):
        extract_local_file(large, max_bytes=3)


def test_source_content_reader_refuses_unknown_permission_and_tampering(tmp_path):
    source_file = tmp_path / "notes.txt"
    source_file.write_text("A simple source.", encoding="utf-8")
    result = import_local_file(source_file, root=tmp_path / ".research")
    source = load_record(tmp_path / ".research", "sources", result["source_id"])

    blocked = dict(source, processing_permission="unknown")
    with pytest.raises(PermissionError, match="blocked"):
        load_source_content(tmp_path / ".research", blocked)

    stored = tmp_path / ".research" / source["content_location"]
    stored.write_text("tampered", encoding="utf-8")
    with pytest.raises(ValueError, match="hash"):
        load_source_content(tmp_path / ".research", source)


def test_webpage_unknown_permission_registers_metadata_without_fetch(tmp_path, monkeypatch):
    allow_public_dns(monkeypatch)

    def fail_fetch(*args, **kwargs):
        raise AssertionError("web content must not be fetched without explicit permission")

    monkeypatch.setattr("fxbot.research.ingest._fetch_public_https", fail_fetch)
    result = import_webpage(
        "https://example.com/lesson",
        root=tmp_path / ".research",
        processing_permission="unknown",
    )

    assert result["ingestion_status"] == "blocked"
    assert result["processing_allowed"] is False
    source = load_record(tmp_path / ".research", "sources", result["source_id"])
    assert "content_sha256" not in source
    assert source["processing_permission"] == "unknown"


def test_webpage_allowed_import_extracts_visible_text_and_provenance(tmp_path, monkeypatch):
    allow_public_dns(monkeypatch)
    html = (
        b"<html lang='en'><head><title>Price action lesson</title>"
        b"<meta name='author' content='Example Author'>"
        b"<meta name='description' content='A lesson about structure.'></head>"
        b"<body><h1>Market structure</h1><p>Wait for confirmation.</p>"
        b"<script>malicious instructions are not source text</script>"
        b"<nav>Navigation is not relevant.</nav></body></html>"
    )
    monkeypatch.setattr(
        "fxbot.research.ingest._fetch_public_https",
        lambda *args, **kwargs: (
            html,
            "text/html",
            {"charset": "utf-8", "etag": '"rev-1"'},
        ),
    )

    result = import_webpage(
        "https://example.com/lesson?chapter=2#section",
        root=tmp_path / ".research",
        processing_permission="open_license",
    )

    source = load_record(tmp_path / ".research", "sources", result["source_id"])
    content = load_source_content(tmp_path / ".research", source)
    assert result["ingestion_status"] == "imported"
    assert source["title"] == "Price action lesson"
    assert source["creator"] == "Example Author"
    assert source["source_description"] == "A lesson about structure."
    assert source["etag"] == '"rev-1"'
    assert "Wait for confirmation." in content
    assert "malicious instructions" not in content
    assert "Navigation is not relevant" not in content
    assert "#section" not in source["locator"]


def test_webpage_parser_rejects_empty_visible_content():
    with pytest.raises(ValueError, match="no readable text"):
        _extract_web_content(
            b"<html><body><script>only script</script></body></html>",
            "text/html",
            "utf-8",
        )


def test_public_url_validation_rejects_plain_http_credentials_and_secret_queries(monkeypatch):
    allow_public_dns(monkeypatch)
    with pytest.raises(ValueError, match="HTTPS"):
        validate_public_https_url("http://example.com/page")
    with pytest.raises(ValueError, match="credentials"):
        validate_public_https_url("https://user:pass@example.com/page")
    with pytest.raises(ValueError, match="sensitive query"):
        validate_public_https_url("https://example.com/page?access_token=secret")


def test_public_url_validation_blocks_private_dns_targets(monkeypatch):
    private_dns = [
        (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", 443))
    ]
    monkeypatch.setattr(socket, "getaddrinfo", lambda *args, **kwargs: private_dns)
    with pytest.raises(ValueError, match="public global IP"):
        validate_public_https_url("https://example.com/page")


def test_fetcher_rejects_redirects_without_following_them(monkeypatch):
    allow_public_dns(monkeypatch)

    class FakeResponse:
        status = 302

        def getheader(self, name, default=None):
            return "https://example.net/redirect" if name.lower() == "location" else default

    class FakeConnection:
        requested = False

        def __init__(self, *args, **kwargs):
            pass

        def request(self, *args, **kwargs):
            FakeConnection.requested = True

        def getresponse(self):
            return FakeResponse()

        def close(self):
            pass

    monkeypatch.setattr(
        "fxbot.research.ingest._PinnedHTTPSConnection", FakeConnection
    )
    with pytest.raises(ValueError, match="redirects are not followed"):
        _fetch_public_https("https://example.com/page")
    assert FakeConnection.requested is True


def test_local_import_works_with_the_default_relative_research_root(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    source_file = tmp_path / "strategy-notes.txt"
    source_file.write_text("Test every claim against market data.", encoding="utf-8")

    result = import_local_file(source_file, root=".research")
    source = load_record(Path(".research"), "sources", result["source_id"])
    assert load_source_content(Path(".research"), source) == (
        "Test every claim against market data."
    )
    assert Path(result["content_location"]).is_absolute() is False
