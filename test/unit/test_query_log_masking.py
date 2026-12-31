#!/usr/bin/env python
from __future__ import annotations

import logging
import uuid
from unittest.mock import MagicMock

from snowflake.connector.connection import SnowflakeConnection
from snowflake.connector.converter import SnowflakeConverter
from snowflake.connector.cursor import SnowflakeCursor

# Set so the tests below check each call site itself, not the default-on
# SecretMaskingFilter attached to the connector loggers.
_DISABLE_LOG_SECRET_MASKING_ENV = "SNOWFLAKE_DISABLE_LOG_SECRET_MASKING"

_AWS_KEY_ID = "AKIAIOSFODNN7EXAMPLE"
_AWS_SECRET_KEY = "wJalrXUtnFEMIabcdefghij1234567890ABCDEFGH"
_CREDENTIALS_SQL = (
    "COPY INTO t FROM 's3://b/p' CREDENTIALS=("
    f"AWS_KEY_ID='{_AWS_KEY_ID}' "
    f"AWS_SECRET_KEY='{_AWS_SECRET_KEY}')"
)


class _FakeConnection(SnowflakeConnection):
    def __init__(self):
        self._log_max_query_length = 10240
        self._reuse_results = None
        self._rest = MagicMock()


def _format(query: str, max_len: int = 10240) -> str:
    """Call _format_query_for_log on a bare connection shell (no network).

    _format_query_for_log only depends on log_max_query_length.
    """
    conn = SnowflakeConnection.__new__(SnowflakeConnection)
    conn._log_max_query_length = max_len
    return conn._format_query_for_log(query)


def test_format_query_for_log_masks_password():
    # SNOW-3675590: SQL text reaching the logs must be masked at the source.
    out = _format("SELECT 'password=SuperSecret123' AS demo")
    assert "SuperSecret123" not in out
    assert "password=****" in out


def test_format_query_for_log_masks_aws_credentials():
    sql = (
        "COPY INTO t FROM 's3://b/p' CREDENTIALS=("
        "AWS_KEY_ID='AKIAIOSFODNN7EXAMPLE' "
        "AWS_SECRET_KEY='wJalrXUtnFEMIabcdefghij1234567890ABCDEFGH')"
    )
    out = _format(sql)
    assert "AKIAIOSFODNN7EXAMPLE" not in out
    assert "wJalrXUtnFEMIabcdefghij1234567890ABCDEFGH" not in out
    assert "AWS_KEY_ID='****'" in out
    assert "AWS_SECRET_KEY='****'" in out


def test_format_query_for_log_masks_sas_signature():
    out = _format("CREATE STAGE s URL='azure://x?sv=2021&sig=abcdef0123456789abcdef'")
    assert "abcdef0123456789abcdef" not in out
    assert "sig=****" in out


def test_format_query_for_log_leaves_innocuous_sql_untouched():
    out = _format("SELECT 1")
    assert out == "SELECT 1"


def test_format_query_for_log_still_truncates():
    out = _format("SELECT " + "a" * 50, max_len=20)
    assert out.endswith("...")
    assert len(out) == 23  # 20 chars + "..."


def test_lazy_query_log_defers_masking_until_str():
    # SNOW-3675590: the lazy wrapper must mask exactly when (and only when) it is
    # stringified, so DEBUG-disabled call sites pay no masking cost.
    from snowflake.connector.connection import _LazyQueryLog

    calls = []

    def fake_format(query: str) -> str:
        calls.append(query)
        return "MASKED"

    lazy = _LazyQueryLog(fake_format, "SELECT 'password=SuperSecret123'")
    # constructing the wrapper must not mask
    assert calls == []
    # str() triggers the masking and returns its result
    assert str(lazy) == "MASKED"
    assert calls == ["SELECT 'password=SuperSecret123'"]


def test_format_query_for_log_lazy_masks_on_str():
    conn = SnowflakeConnection.__new__(SnowflakeConnection)
    conn._log_max_query_length = 10240
    lazy = conn._format_query_for_log_lazy("SELECT 'password=SuperSecret123'")
    rendered = str(lazy)
    assert "SuperSecret123" not in rendered
    assert "password=****" in rendered


def test_cancel_query_debug_log_masks_sql(caplog, monkeypatch):
    # SNOW-3675590: _cancel_query logged the raw SQL text it aborts.
    monkeypatch.setenv(_DISABLE_LOG_SECRET_MASKING_ENV, "true")
    conn = _FakeConnection()
    with caplog.at_level(logging.DEBUG, logger="snowflake.connector.connection"):
        conn._cancel_query(_CREDENTIALS_SQL, uuid.uuid4())

    assert "_cancel_query sql=[" in caplog.text
    assert _AWS_KEY_ID not in caplog.text
    assert _AWS_SECRET_KEY not in caplog.text
    assert "AWS_SECRET_KEY='****'" in caplog.text
    # the abort request itself still carries the original SQL text
    assert conn._rest.request.call_args[0][1]["sqlText"] == _CREDENTIALS_SQL


def test_cursor_cancel_query_debug_log_masks_sql(caplog, monkeypatch):
    # SNOW-3675590: the cursor's timeout cancel logged the raw SQL text.
    monkeypatch.setenv(_DISABLE_LOG_SECRET_MASKING_ENV, "true")
    conn = _FakeConnection()
    cursor = SnowflakeCursor(conn)
    cursor._sequence_counter = 1
    cursor._request_id = uuid.uuid4()
    with caplog.at_level(logging.DEBUG, logger="snowflake.connector"):
        cursor._SnowflakeCursor__cancel_query(_CREDENTIALS_SQL)

    assert "canceled. " in caplog.text
    assert _AWS_KEY_ID not in caplog.text
    assert _AWS_SECRET_KEY not in caplog.text
    assert conn._rest.request.call_args[0][1]["sqlText"] == _CREDENTIALS_SQL


def test_cursor_execute_debug_log_masks_sql(caplog, monkeypatch):
    # SNOW-3675590: cursor.execute logged the query text before running it.
    monkeypatch.setenv(_DISABLE_LOG_SECRET_MASKING_ENV, "true")
    conn = _FakeConnection()
    conn._paramstyle = "pyformat"
    conn._interpolate_empty_sequences = False
    conn.converter = SnowflakeConverter()
    cursor = SnowflakeCursor(conn)
    sent = []

    def fake_execute_helper(query, **kwargs):
        sent.append(query)
        return {"success": True, "data": {}}

    cursor._execute_helper = fake_execute_helper
    cursor._init_result_and_meta = lambda data: None
    with caplog.at_level(logging.DEBUG, logger="snowflake.connector.cursor"):
        cursor.execute(_CREDENTIALS_SQL)

    assert "query: [" in caplog.text
    assert _AWS_KEY_ID not in caplog.text
    assert _AWS_SECRET_KEY not in caplog.text
    # the query sent to the server is left untouched
    assert sent == [_CREDENTIALS_SQL]
