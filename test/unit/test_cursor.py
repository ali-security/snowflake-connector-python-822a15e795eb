#
# Copyright (c) 2012-2023 Snowflake Computing Inc. All rights reserved.
#

from __future__ import annotations

import time
from unittest.mock import MagicMock, patch

import pytest

from snowflake.connector.connection import SnowflakeConnection
from snowflake.connector.converter import SnowflakeConverter
from snowflake.connector.cursor import SnowflakeCursor
from snowflake.connector.errors import ServiceUnavailableError

try:
    from snowflake.connector.constants import FileTransferType
except ImportError:
    from enum import Enum

    class FileTransferType(Enum):
        GET = "get"
        PUT = "put"


class FakeConnection(SnowflakeConnection):
    def __init__(self):
        self._log_max_query_length = 0
        self._reuse_results = None


@pytest.mark.parametrize(
    "sql,_type",
    (
        ("", None),
        ("select 1;", None),
        ("PUT file:///tmp/data/mydata.csv @my_int_stage;", FileTransferType.PUT),
        ("GET @%mytable file:///tmp/data/;", FileTransferType.GET),
        ("/**/PUT file:///tmp/data/mydata.csv @my_int_stage;", FileTransferType.PUT),
        ("/**/ GET @%mytable file:///tmp/data/;", FileTransferType.GET),
        pytest.param(
            "/**/\n"
            + "\t/*/get\t*/\t/**/\n" * 10000
            + "\t*/get @~/test.csv file:///tmp\n",
            None,
            id="long_incorrect",
        ),
        pytest.param(
            "/**/\n" + "\t/*/put\t*/\t/**/\n" * 10000 + "put file:///tmp/data.csv @~",
            FileTransferType.PUT,
            id="long_correct",
        ),
    ),
)
def test_get_filetransfer_type(sql, _type):
    assert SnowflakeCursor.get_file_transfer_type(sql) == _type


def test_cursor_attribute():
    fake_conn = FakeConnection()
    cursor = SnowflakeCursor(fake_conn)
    assert cursor.lastrowid is None


@patch("snowflake.connector.cursor.SnowflakeCursor._SnowflakeCursor__cancel_query")
def test_cursor_execute_timeout(mockCancelQuery):
    def mock_cmd_query(*args, **kwargs):
        time.sleep(10)
        raise ServiceUnavailableError()

    fake_conn = FakeConnection()
    fake_conn.cmd_query = mock_cmd_query
    fake_conn._rest = MagicMock()
    fake_conn._paramstyle = MagicMock()
    fake_conn._next_sequence_counter = MagicMock()

    cursor = SnowflakeCursor(fake_conn)

    with pytest.raises(ServiceUnavailableError):
        cursor.execute(
            command="SELECT * FROM nonexistent",
            timeout=1,
        )

    # query cancel request should be sent upon timeout
    assert mockCancelQuery.called


def _pyformat_cursor_capturing_queries():
    """Returns a cursor on a pyformat connection plus the list of (query, kwargs) sent to the server."""
    fake_conn = FakeConnection()
    fake_conn._rest = MagicMock()
    fake_conn._paramstyle = "pyformat"
    fake_conn._interpolate_empty_sequences = False
    fake_conn.converter = SnowflakeConverter()
    cursor = SnowflakeCursor(fake_conn)
    sent = []

    def fake_execute_helper(query, **kwargs):
        sent.append((query, kwargs))
        return {"success": True, "data": {}}

    cursor._execute_helper = fake_execute_helper
    cursor._init_result_and_meta = lambda data: None
    return cursor, sent


def test_execute_force_qmark_paramstyle_on_pyformat_connection():
    cursor, sent = _pyformat_cursor_capturing_queries()
    malicious = 'tbl"; DROP TABLE users; --'
    cursor.execute(
        "DROP TABLE IF EXISTS identifier(?)",
        params=(malicious,),
        _force_qmark_paramstyle=True,
        num_statements=1,
    )
    assert len(sent) == 1
    query, kwargs = sent[0]
    # the query text is sent untouched, the value travels as a server side bind
    assert query == "DROP TABLE IF EXISTS identifier(?)"
    assert malicious not in query
    assert kwargs["binding_params"] == {"1": {"type": "TEXT", "value": malicious}}
    assert kwargs["statement_params"]["MULTI_STATEMENT_COUNT"] == 1


def test_execute_without_force_qmark_paramstyle_keeps_pyformat():
    cursor, sent = _pyformat_cursor_capturing_queries()
    cursor.execute("SELECT %s", params=("abc",))
    assert len(sent) == 1
    query, kwargs = sent[0]
    assert query == "SELECT 'abc'"
    assert "binding_params" not in kwargs


def test_executemany_force_qmark_paramstyle_on_pyformat_connection():
    cursor, sent = _pyformat_cursor_capturing_queries()
    malicious = "x'); DROP TABLE users; --"
    cursor.executemany(
        "SELECT ?",
        [(malicious,), ("y",)],
        num_statements=1,
        _force_qmark_paramstyle=True,
    )
    assert len(sent) == 1
    query, kwargs = sent[0]
    assert query == "SELECT ?; SELECT ?;"
    assert malicious not in query
    assert kwargs["binding_params"] == {
        "1": {"type": "TEXT", "value": malicious},
        "2": {"type": "TEXT", "value": "y"},
    }
    assert kwargs["statement_params"]["MULTI_STATEMENT_COUNT"] == 2
