import base64
import os

import pytest

from security_utils import (
    MAX_UPLOAD_BYTES,
    build_upload_target,
    decode_base64_upload,
    is_valid_api_key,
)


def test_api_key_validation_fails_closed():
    assert is_valid_api_key("secret", "secret")
    assert not is_valid_api_key(None, "secret")
    assert not is_valid_api_key("secret", None)
    assert not is_valid_api_key(None, None)
    assert not is_valid_api_key("wrong", "secret")


@pytest.mark.parametrize("session_id", ["../outside", "a/b", "..", ""])
def test_upload_target_rejects_path_traversal_session_ids(tmp_path, session_id):
    with pytest.raises(ValueError):
        build_upload_target(str(tmp_path), session_id, "tickets.csv")


@pytest.mark.parametrize("filename", ["../../evil.csv", r"..\..\evil.csv", "tickets.csv"])
def test_upload_target_confines_path_and_sanitizes_filename(tmp_path, filename):
    target, title = build_upload_target(str(tmp_path), "session_123", filename)
    assert os.path.commonpath([str(tmp_path.resolve()), target]) == str(tmp_path.resolve())
    assert target.endswith(".csv")
    assert title


def test_upload_target_rejects_unsupported_extensions(tmp_path):
    with pytest.raises(ValueError):
        build_upload_target(str(tmp_path), "session_123", "payload.exe")


def test_base64_upload_decodes_valid_data():
    content = b"ticket_id,summary\n1,login failed\n"
    assert decode_base64_upload(base64.b64encode(content).decode()) == content


def test_base64_upload_rejects_invalid_content():
    with pytest.raises(ValueError):
        decode_base64_upload("not base64!")


def test_base64_upload_enforces_size_limit():
    payload = base64.b64encode(b"x" * (MAX_UPLOAD_BYTES + 1)).decode()
    with pytest.raises(ValueError):
        decode_base64_upload(payload)


@pytest.mark.parametrize("query", [
    "SELECT * FROM ticket_data",
    "WITH recent AS (SELECT * FROM ticket_data) SELECT * FROM recent",
    "-- comment\nSELECT count(*) FROM ticket_data;",
])
def test_read_only_sql_accepts_select_queries(query):
    from security_utils import validate_read_only_sql

    assert validate_read_only_sql(query).upper().startswith(("SELECT", "WITH"))


@pytest.mark.parametrize("query", [
    "UPDATE ticket_data SET status = 'closed'",
    "DELETE FROM ticket_data",
    "DROP TABLE ticket_data",
    "SELECT 1; DELETE FROM ticket_data",
    "SELECT 1; SELECT 2",
    "",
])
def test_read_only_sql_rejects_writes_and_multiple_statements(query):
    from security_utils import validate_read_only_sql

    with pytest.raises(ValueError):
        validate_read_only_sql(query)


def test_base64_upload_accepts_ascii_bytes():
    content = b"small upload"
    encoded = base64.b64encode(content)
    assert decode_base64_upload(encoded) == content
