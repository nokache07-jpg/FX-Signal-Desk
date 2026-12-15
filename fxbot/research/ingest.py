"""Permission-aware importers for local research files and public HTTPS pages.

Imported source text is stored outside Git-tracked research metadata. Remote fetching
uses pinned public IPs, strict size/time limits, HTTPS only and no redirects.
"""
from __future__ import annotations

import hashlib
import html
import http.client
import ipaddress
import os
import re
import socket
import ssl
import tempfile
import zipfile
from datetime import datetime, timezone
from email.message import Message
from html.parser import HTMLParser
from pathlib import Path
from typing import Any
from urllib.parse import parse_qsl, quote, urlencode, urlsplit
from xml.etree import ElementTree as ET

from .models import PROCESSABLE_PERMISSIONS, SOURCE_TYPES, stable_source_id
from .store import save_record


DEFAULT_MAX_BYTES = 5 * 1024 * 1024
DEFAULT_WEB_MAX_BYTES = 2 * 1024 * 1024
DEFAULT_TIMEOUT_SECONDS = 12
_ALLOWED_TEXT_SUFFIXES = {
    ".txt", ".md", ".markdown", ".rst", ".csv", ".json",
    ".srt", ".vtt", ".html", ".htm", ".docx", ".pdf",
}
_SENSITIVE_QUERY_KEYS = {
    "token", "access_token", "auth", "authorization", "password",
    "passwd", "secret", "signature", "sig", "api_key", "apikey",
    "session", "sessionid", "jwt", "code", "credential",
    "client_secret", "oauth_token", "x-amz-signature",
    "x-amz-credential", "x-amz-security-token",
}


def _normalise_text(value: str) -> str:
    if not isinstance(value, str):
        raise ValueError("extracted source content must be text")
    value = value.replace("\ufeff", "").replace("\x00", "")
    value = value.replace("\r\n", "\n").replace("\r", "\n")
    value = "".join(ch for ch in value if ch in "\n\t" or ord(ch) >= 32)
    lines = [line.rstrip() for line in value.split("\n")]
    value = "\n".join(lines)
    value = re.sub(r"\n{3,}", "\n\n", value)
    value = value.strip()
    if not value:
        raise ValueError("no readable text was extracted from the source")
    return value


class _HTMLTextExtractor(HTMLParser):
    """Extract visible body text and basic document metadata without executing content."""

    _DROP = {"script", "style", "noscript", "svg", "canvas", "iframe", "nav",
             "footer", "header", "aside", "form", "button", "template"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.title_parts: list[str] = []
        self.text_parts: list[str] = []
        self.meta: dict[str, str] = {}
        self._title = False
        self._in_body = False
        self._drop_tag: str | None = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        values = {key.lower(): (value or "").strip() for key, value in attrs}
        if tag == "meta":
            key = (values.get("name") or values.get("property") or "").lower()
            content = values.get("content", "")
            if key and content and key not in self.meta:
                self.meta[key] = content
        if tag == "html" and values.get("lang"):
            self.meta.setdefault("language", values["lang"])
        if tag == "title":
            self._title = True
        if tag == "body":
            self._in_body = True
        if tag in self._DROP and self._drop_tag is None:
            self._drop_tag = tag
        if self._in_body and self._drop_tag is None and tag in {
            "p", "div", "li", "br", "tr", "h1", "h2", "h3", "h4", "section"
        }:
            self.text_parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag == "title":
            self._title = False
        if tag == "body":
            self._in_body = False
        if self._drop_tag == tag:
            self._drop_tag = None
        if self._in_body and self._drop_tag is None and tag in {
            "p", "div", "li", "tr", "h1", "h2", "h3", "h4", "section"
        }:
            self.text_parts.append("\n")

    def handle_data(self, data: str) -> None:
        if self._title:
            self.title_parts.append(data)
        elif self._in_body and self._drop_tag is None:
            self.text_parts.append(data)

    def result(self) -> tuple[str, dict[str, str]]:
        raw_title = " ".join(self.title_parts).strip()
        title = _normalise_text(raw_title) if raw_title else ""
        body = _normalise_text(" ".join(self.text_parts))
        return body, {"title": title, **self.meta}


def _extract_subtitles(text: str) -> str:
    """Remove SRT/VTT sequence numbers, timestamps, WEBVTT headers and tags."""
    rows = []
    for line in text.splitlines():
        value = line.strip()
        if not value or value.upper() == "WEBVTT" or value.startswith("NOTE "):
            continue
        if re.fullmatch(r"\d+", value):
            continue
        if "-->" in value:
            continue
        if value.startswith(("Kind:", "Language:", "X-TIMESTAMP-MAP=")):
            continue
        value = re.sub(r"<[^>]*>", "", value)
        value = html.unescape(value)
        if value:
            rows.append(value)
    return _normalise_text("\n".join(rows))


def _extract_docx(path: Path, *, max_bytes: int) -> str:
    try:
        with zipfile.ZipFile(path) as archive:
            info = archive.getinfo("word/document.xml")
            if info.file_size > max_bytes:
                raise ValueError("DOCX document XML exceeds the extraction limit")
            xml = archive.read("word/document.xml")
    except (KeyError, zipfile.BadZipFile) as exc:
        raise ValueError("invalid DOCX file or missing document body") from exc
    try:
        root = ET.fromstring(xml)
    except ET.ParseError as exc:
        raise ValueError("DOCX document XML is invalid") from exc
    pieces = []
    for node in root.iter():
        local_name = node.tag.rsplit("}", 1)[-1]
        if local_name == "t" and node.text:
            pieces.append(node.text)
        elif local_name in {"p", "tab", "br"}:
            pieces.append("\n")
    return _normalise_text("".join(pieces))


def _extract_pdf(path: Path) -> str:
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise ValueError(
            "PDF text extraction needs the optional 'pypdf' package. "
            "Install it with: pip install pypdf"
        ) from exc
    try:
        reader = PdfReader(str(path), strict=True)
        if reader.is_encrypted:
            raise ValueError("encrypted PDFs are not supported")
        if len(reader.pages) > 500:
            raise ValueError("PDF exceeds the 500-page extraction limit")
        text = "\n\n".join(page.extract_text() or "" for page in reader.pages)
    except Exception as exc:
        if isinstance(exc, ValueError):
            raise
        raise ValueError(f"could not extract PDF text: {type(exc).__name__}") from exc
    return _normalise_text(text)


def extract_local_file(
    path: str | Path,
    *,
    max_bytes: int = DEFAULT_MAX_BYTES,
) -> tuple[str, dict[str, Any]]:
    """Extract text from explicitly supplied text, subtitle, HTML, DOCX or PDF files."""
    source_path = Path(path).expanduser()
    if not source_path.exists() or not source_path.is_file():
        raise FileNotFoundError(f"source file does not exist or is not a file: {source_path}")
    suffix = source_path.suffix.lower()
    if suffix not in _ALLOWED_TEXT_SUFFIXES:
        raise ValueError(
            f"unsupported file type {suffix or '(no extension)'}; supported: "
            + ", ".join(sorted(_ALLOWED_TEXT_SUFFIXES))
        )
    if max_bytes <= 0 or max_bytes > DEFAULT_MAX_BYTES:
        raise ValueError(f"max_bytes must be between 1 and {DEFAULT_MAX_BYTES} bytes")
    size = source_path.stat().st_size
    if size > max_bytes:
        raise ValueError(f"source file is too large ({size} bytes; limit {max_bytes})")

    if suffix == ".docx":
        content = _extract_docx(source_path, max_bytes=max_bytes)
    elif suffix == ".pdf":
        content = _extract_pdf(source_path)
    else:
        with source_path.open("rb") as stream:
            raw = stream.read(max_bytes + 1)
        if len(raw) > max_bytes:
            raise ValueError(f"source file exceeds {max_bytes} byte limit")
        try:
            decoded = raw.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise ValueError("source file must be UTF-8 text") from exc
        if suffix in {".srt", ".vtt"}:
            content = _extract_subtitles(decoded)
        elif suffix in {".html", ".htm"}:
            parser = _HTMLTextExtractor()
            parser.feed(decoded)
            parser.close()
            content, meta = parser.result()
            return content, meta | {"file_name": source_path.name, "file_type": suffix}
        else:
            content = _normalise_text(decoded)

    content = _normalise_text(content)
    if len(content.encode("utf-8")) > max_bytes:
        raise ValueError(f"extracted source text exceeds {max_bytes} byte limit")
    return content, {
        "file_name": source_path.name,
        "file_type": suffix,
    }


def _save_content(root: str | Path, content: str) -> tuple[str, str]:
    """Store imported text by content hash using an atomic write."""
    content = _normalise_text(content)
    raw = content.encode("utf-8")
    digest = hashlib.sha256(raw).hexdigest()
    root_path = Path(root).expanduser().resolve()
    directory = root_path / "content"
    directory.mkdir(parents=True, exist_ok=True)
    if directory.resolve().parent != root_path.resolve():
        raise ValueError("research content directory must be a direct child of the research root")
    directory = directory.resolve()
    path = directory / f"{digest}.txt"
    if path.exists():
        if path.is_symlink() or not path.is_file():
            raise ValueError("existing content-hash path is not a regular file")
        if path.stat().st_size != len(raw):
            raise ValueError("existing content-hash file failed integrity verification")
        existing = path.read_bytes()
        if hashlib.sha256(existing).hexdigest() != digest:
            raise ValueError("existing content-hash file failed integrity verification")
    else:
        handle, temporary = tempfile.mkstemp(prefix=".source.", suffix=".tmp", dir=directory)
        try:
            with os.fdopen(handle, "wb") as stream:
                stream.write(raw)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, path)
        except Exception:
            try:
                os.unlink(temporary)
            except OSError:
                pass
            raise
    return digest, path.relative_to(root_path).as_posix()


def import_local_file(
    path: str | Path,
    *,
    root: str | Path = ".research",
    source_type: str = "transcript",
    title: str | None = None,
    creator: str | None = None,
    language: str | None = None,
    max_bytes: int = DEFAULT_MAX_BYTES,
) -> dict[str, Any]:
    """Import a user-supplied file, storing its text privately and its metadata in the registry."""
    if source_type not in SOURCE_TYPES:
        raise ValueError(f"unsupported source_type: {source_type}")
    source_path = Path(path).expanduser()
    content, extracted_meta = extract_local_file(source_path, max_bytes=max_bytes)
    display_title = title or extracted_meta.get("title") or source_path.stem
    digest, content_location = _save_content(root, content)
    # Never put the user's absolute local path into metadata that may later be published.
    locator = f"local-file://{source_path.name}#sha256={digest}"
    source_id = stable_source_id(locator, display_title)
    record = {
        "source_type": source_type,
        "title": display_title,
        "locator": locator,
        "source_id": source_id,
        "processing_permission": "user_provided",
        "ingestion_status": "imported",
        "creator": creator or extracted_meta.get("author") or None,
        "language": language or extracted_meta.get("language") or None,
        "content_sha256": digest,
        "content_location": content_location,
        "content_chars": len(content),
        "file_type": extracted_meta.get("file_type"),
        "imported_from": "local_file",
    }
    record = {key: value for key, value in record.items() if value is not None}
    saved = save_record(root, "sources", record)
    return {
        "source_id": source_id,
        "title": display_title,
        "ingestion_status": "imported",
        "processing_allowed": True,
        "content_sha256": digest,
        "content_chars": len(content),
        "content_location": content_location,
        "saved_to": str(saved),
    }


def validate_public_https_url(url: str) -> tuple[str, str, str]:
    """Validate an HTTPS URL and resolve a public destination IP for a pinned request."""
    if not isinstance(url, str) or not url.strip():
        raise ValueError("URL must be a non-empty string")
    parsed = urlsplit(url.strip())
    if parsed.scheme.lower() != "https":
        raise ValueError("only HTTPS URLs are accepted")
    if not parsed.hostname or parsed.username or parsed.password:
        raise ValueError("URL host is missing or credentials are not allowed")
    try:
        port = parsed.port or 443
    except ValueError as exc:
        raise ValueError("URL has an invalid port") from exc
    if port != 443:
        raise ValueError("only the standard HTTPS port 443 is accepted")
    try:
        literal = ipaddress.ip_address(parsed.hostname)
        host = str(literal)
        addresses = [literal]
    except ValueError:
        host = parsed.hostname.encode("idna").decode("ascii").lower().rstrip(".")
        if host in {"localhost", "localhost.localdomain"} or host.endswith(".localhost"):
            raise ValueError("local hostnames are not allowed")
        try:
            resolved = socket.getaddrinfo(host, 443, type=socket.SOCK_STREAM)
        except OSError as exc:
            raise ValueError(f"could not resolve public source host: {host}") from exc
        addresses = []
        for item in resolved:
            try:
                addresses.append(ipaddress.ip_address(item[4][0].split("%", 1)[0]))
            except ValueError:
                continue
    unique = list(dict.fromkeys(addresses))
    if not unique or any(not address.is_global for address in unique):
        raise ValueError("source host must resolve only to public global IP addresses")
    query_items = parse_qsl(parsed.query, keep_blank_values=True)
    if any(key.lower() in _SENSITIVE_QUERY_KEYS for key, _ in query_items):
        raise ValueError("URL contains a sensitive query parameter; remove credentials before importing")
    path = quote(parsed.path or "/", safe="/%:@!$&'()*+,;=-._~")
    query = urlencode(query_items, doseq=True)
    if query:
        path += "?" + query
    return host, str(unique[0]), path


class _PinnedHTTPSConnection(http.client.HTTPSConnection):
    """HTTPS connection that connects to a checked IP while preserving TLS verification."""

    def __init__(self, host: str, pinned_ip: str, *, timeout: float) -> None:
        super().__init__(host, port=443, timeout=timeout, context=ssl.create_default_context())
        self._pinned_ip = pinned_ip

    def connect(self) -> None:
        raw = socket.create_connection((self._pinned_ip, 443), self.timeout)
        try:
            self.sock = self._context.wrap_socket(raw, server_hostname=self.host)
        except Exception:
            raw.close()
            raise


def _fetch_public_https(
    url: str,
    *,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
    max_bytes: int = DEFAULT_WEB_MAX_BYTES,
) -> tuple[bytes, str, dict[str, str]]:
    """Fetch one public HTTPS response. Redirects and non-text responses are rejected."""
    if timeout <= 0 or timeout > 30:
        raise ValueError("timeout must be between 0 and 30 seconds")
    if max_bytes <= 0 or max_bytes > 10 * 1024 * 1024:
        raise ValueError("max_bytes must be between 1 byte and 10 MiB")
    host, ip, path = validate_public_https_url(url)
    connection = _PinnedHTTPSConnection(host, ip, timeout=timeout)
    host_header = f"[{host}]" if ":" in host else host
    try:
        connection.request(
            "GET",
            path,
            headers={
                "Host": host_header,
                "User-Agent": "KFX-ResearchBot/1.0 (source importer; no tracking)",
                "Accept": "text/html,text/plain;q=0.9",
                "Accept-Encoding": "identity",
                "Connection": "close",
            },
        )
        response = connection.getresponse()
        if response.status != 200:
            raise ValueError(f"source server returned HTTP {response.status}; redirects are not followed")
        content_type = response.getheader("Content-Type", "application/octet-stream")
        message = Message()
        message["content-type"] = content_type
        mime = message.get_content_type().lower()
        if mime not in {"text/html", "text/plain"}:
            raise ValueError(f"unsupported webpage content type: {mime}")
        length = response.getheader("Content-Length")
        if length:
            try:
                declared_length = int(length)
            except ValueError as exc:
                raise ValueError("invalid Content-Length header") from exc
            if declared_length < 0:
                raise ValueError("invalid Content-Length header")
            if declared_length > max_bytes:
                raise ValueError(f"web source exceeds {max_bytes} byte limit")
        chunks = bytearray()
        while True:
            block = response.read(min(65536, max_bytes + 1 - len(chunks)))
            if not block:
                break
            chunks.extend(block)
            if len(chunks) > max_bytes:
                raise ValueError(f"web source exceeds {max_bytes} byte limit")
        metadata = {
            "content_type": mime,
            "charset": message.get_content_charset() or "utf-8",
        }
        for header, key in (("Last-Modified", "last_modified"), ("ETag", "etag")):
            value = response.getheader(header)
            if value:
                metadata[key] = value[:500]
        return bytes(chunks), mime, metadata
    finally:
        connection.close()


def _extract_web_content(raw: bytes, mime: str, charset: str) -> tuple[str, dict[str, str]]:
    try:
        decoded = raw.decode(charset, errors="replace")
    except LookupError:
        decoded = raw.decode("utf-8", errors="replace")
    if mime == "text/plain":
        return _normalise_text(decoded), {}
    parser = _HTMLTextExtractor()
    try:
        parser.feed(decoded)
        parser.close()
        return parser.result()
    except ValueError:
        # Preserve meaningful validation errors such as an empty visible document.
        raise
    except Exception as exc:
        raise ValueError(f"could not parse webpage HTML: {type(exc).__name__}") from exc


def import_webpage(
    url: str,
    *,
    root: str | Path = ".research",
    processing_permission: str = "unknown",
    title: str | None = None,
    creator: str | None = None,
    language: str | None = None,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
    max_bytes: int = DEFAULT_WEB_MAX_BYTES,
) -> dict[str, Any]:
    """Register webpage metadata; fetch and store text only with explicit permission."""
    if processing_permission not in {
        "unknown", "public_domain", "open_license", "licensed",
        "permission_granted", "restricted", "user_provided",
    }:
        raise ValueError("unsupported processing permission")
    host, _, _ = validate_public_https_url(url)
    parsed = urlsplit(url.strip())
    # Store a cleaned URL, never credentials or sensitive query parameters.
    safe_query = urlencode(parse_qsl(parsed.query, keep_blank_values=True), doseq=True)
    display_host = f"[{host}]" if ":" in host else host
    locator = f"https://{display_host}{parsed.path or '/'}"
    if safe_query:
        locator += "?" + safe_query

    if processing_permission not in PROCESSABLE_PERMISSIONS:
        display_title = title or host
        source_id = stable_source_id(locator, display_title)
        record = {
            "source_type": "webpage",
            "title": display_title,
            "locator": locator,
            "source_id": source_id,
            "processing_permission": processing_permission,
            "ingestion_status": "blocked",
            "notes": (
                "Metadata registered only. Content was not fetched because processing "
                "permission is unknown or restricted."
            ),
            "creator": creator,
            "language": language,
            "imported_from": "web_url",
        }
        record = {key: value for key, value in record.items() if value is not None}
        saved = save_record(root, "sources", record)
        return {
            "source_id": source_id,
            "title": display_title,
            "ingestion_status": "blocked",
            "processing_allowed": False,
            "saved_to": str(saved),
            "message": "Source registered without fetching. Record a valid processing permission before importing content.",
        }

    raw, mime, response_meta = _fetch_public_https(
        url, timeout=timeout, max_bytes=max_bytes
    )
    content, page_meta = _extract_web_content(
        raw, mime, response_meta.get("charset", "utf-8")
    )
    if len(content.encode("utf-8")) > max_bytes:
        raise ValueError(f"extracted webpage text exceeds {max_bytes} byte limit")
    display_title = title or page_meta.get("title") or page_meta.get("og:title") or host
    description = page_meta.get("description") or page_meta.get("og:description")
    page_creator = creator or page_meta.get("author") or page_meta.get("article:author")
    digest, content_location = _save_content(root, content)
    source_id = stable_source_id(locator, f"{display_title}:{digest}")
    record = {
        "source_type": "webpage",
        "title": display_title,
        "locator": locator,
        "source_id": source_id,
        "processing_permission": processing_permission,
        "ingestion_status": "imported",
        "creator": page_creator,
        "language": language or page_meta.get("language"),
        "content_sha256": digest,
        "content_location": content_location,
        "content_chars": len(content),
        "content_type": mime,
        "source_description": description,
        "retrieved_at": datetime.now(timezone.utc).isoformat(),
        "imported_from": "web_url",
        "etag": response_meta.get("etag"),
        "last_modified": response_meta.get("last_modified"),
    }
    record = {key: value for key, value in record.items() if value is not None}
    saved = save_record(root, "sources", record)
    return {
        "source_id": source_id,
        "title": display_title,
        "ingestion_status": "imported",
        "processing_allowed": True,
        "content_sha256": digest,
        "content_chars": len(content),
        "content_location": content_location,
        "saved_to": str(saved),
        "content_type": mime,
    }
