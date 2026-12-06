"""Small security helpers shared by the REST and A2A interfaces."""

from __future__ import annotations

import base64
import binascii
import hmac
import os
import re
from uuid import uuid4

MAX_UPLOAD_BYTES = 25 * 1024 * 1024
ALLOWED_UPLOAD_EXTENSIONS = {".csv", ".xls", ".xlsx"}


def is_valid_api_key(provided: str | None, expected: str | None) -> bool:
    """Fail closed when either the presented or configured key is missing."""
    if not provided or not expected:
        return False
    return hmac.compare_digest(provided.encode("utf-8"), expected.encode("utf-8"))


def build_upload_target(upload_dir: str, session_id: str, original_filename: str) -> tuple[str, str]:
    """Return a confined, unique upload path and a display title."""
    if not isinstance(session_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", session_id):
        raise ValueError("Invalid session ID.")

    if not isinstance(original_filename, str) or not original_filename.strip():
        raise ValueError("A filename is required.")

    normalized = original_filename.replace("\\", "/").split("/")[-1]
    extension = os.path.splitext(normalized)[1].lower()
    if extension not in ALLOWED_UPLOAD_EXTENSIONS:
        raise ValueError("Only CSV, XLS, and XLSX files are supported.")

    stem = os.path.splitext(normalized)[0]
    safe_stem = re.sub(r"[^A-Za-z0-9_-]+", "_", stem).strip("_")[:60] or "tickets"
    stored_name = f"{session_id}_{uuid4().hex}_{safe_stem}{extension}"
    os.makedirs(upload_dir, exist_ok=True)
    target = os.path.abspath(os.path.join(upload_dir, stored_name))
    root = os.path.abspath(upload_dir)
    if os.path.commonpath([root, target]) != root:
        raise ValueError("Invalid upload destination.")

    display_title = re.sub(r"[_-]+", " ", stem).strip().title() or "Ticket Analysis"
    return target, display_title


def decode_base64_upload(encoded: str, max_bytes: int = MAX_UPLOAD_BYTES) -> bytes:
    """Decode a base64 payload with strict alphabet and size validation."""
    if isinstance(encoded, bytes):
        try:
            encoded = encoded.decode("ascii")
        except UnicodeDecodeError as exc:
            raise ValueError("File content must be valid base64.") from exc
    if not isinstance(encoded, str) or not encoded:
        raise ValueError("File content is required.")
    # Reject oversized encoded data before allocating the decoded buffer.
    if len(encoded) > ((max_bytes + 2) // 3) * 4 + 4:
        raise ValueError("Upload exceeds the maximum allowed size.")
    try:
        decoded = base64.b64decode(encoded, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ValueError("File content must be valid base64.") from exc
    if len(decoded) > max_bytes:
        raise ValueError("Upload exceeds the maximum allowed size.")
    return decoded


def validate_read_only_sql(query: str) -> str:
    """Allow one SELECT statement for analytics; reject writes and multiple statements."""
    import sqlparse

    if not isinstance(query, str) or not query.strip():
        raise ValueError("A non-empty SQL query is required.")
    statements = [statement for statement in sqlparse.parse(query) if str(statement).strip()]
    if len(statements) != 1 or statements[0].get_type().upper() != "SELECT":
        raise ValueError("Only one read-only SELECT statement is permitted.")
    return query.strip().rstrip(";").strip()
