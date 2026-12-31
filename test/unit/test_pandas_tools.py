#
# Copyright (c) 2012-2023 Snowflake Computing Inc. All rights reserved.
#

from __future__ import annotations

import re
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from snowflake.connector import pandas_tools
from snowflake.connector.connection import SnowflakeConnection
from snowflake.connector.converter import SnowflakeConverter
from snowflake.connector.cursor import ResultState, SnowflakeCursor
from snowflake.connector.errors import ProgrammingError

# A (possibly database and schema qualified) Snowflake identifier, as accepted by identifier(?)
_IDENTIFIER_PART = r'(?:[A-Za-z_][A-Za-z0-9_$]*|"(?:[^"]|"")+")'
_IDENTIFIER_RE = re.compile(rf"{_IDENTIFIER_PART}(?:\.{_IDENTIFIER_PART}){{0,2}}")

INJECTION = "; DROP TABLE users; --"


class _FakeRangeIndex:
    start = 0
    step = 1


class _FakeDataFrame:
    """Minimal stand-in for the pandas.DataFrame features write_pandas relies on."""

    def __init__(self, columns, nrows):
        self.columns = list(columns)
        self.index = _FakeRangeIndex()
        self.iloc = self
        self._nrows = nrows

    def __len__(self):
        return self._nrows

    def __getitem__(self, item):
        if isinstance(item, slice):
            return self
        return []

    def to_parquet(self, path, compression=None, **kwargs):
        with open(path, "wb") as f:
            f.write(b"PAR1")


class _FakeServerConnection(SnowflakeConnection):
    """Pyformat (default paramstyle) connection whose server records every statement it receives."""

    def __init__(self, columns, nrows):
        self._log_max_query_length = 0
        self._reuse_results = None
        self._rest = MagicMock()
        self._paramstyle = "pyformat"
        self._interpolate_empty_sequences = False
        self.converter = SnowflakeConverter()
        self.columns = columns
        self.nrows = nrows
        self.sent = []

    def cursor(self, cursor_class=SnowflakeCursor):
        cursor = cursor_class(self)
        cursor._execute_helper = self._execute_helper
        cursor._init_result_and_meta = lambda data: self._init_result(cursor, data)
        return cursor

    @staticmethod
    def _init_result(cursor, data):
        cursor._result = iter(data["rows"])
        cursor._result_state = ResultState.VALID
        cursor._rownumber = -1

    def _execute_helper(self, query, **kwargs):
        binds = [
            v["value"]
            for _, v in sorted(
                (kwargs.get("binding_params") or {}).items(), key=lambda kv: int(kv[0])
            )
        ]
        self.sent.append((query, kwargs, binds))
        # identifier(?) binds always come first; the server refuses invalid identifiers
        for value in binds[: query.count("identifier(?)")]:
            if not _IDENTIFIER_RE.fullmatch(value):
                raise ProgrammingError(
                    f"SQL compilation error: invalid identifier {value}"
                )
        if "infer_schema" in query:
            rows = [(c, "NUMBER(38,0)") for c in self.columns]
        elif query.startswith("COPY INTO"):
            rows = [
                ("file0.txt", "LOADED", self.nrows, self.nrows, 1, 0)
                + (None, None, None, None)
            ]
        else:
            rows = []
        return {"success": True, "data": {"rows": rows}}


@pytest.fixture
def fake_pandas(monkeypatch):
    monkeypatch.setattr(
        pandas_tools,
        "pandas",
        SimpleNamespace(
            RangeIndex=_FakeRangeIndex,
            api=SimpleNamespace(
                types=SimpleNamespace(is_datetime64tz_dtype=lambda _: False)
            ),
        ),
    )
    monkeypatch.setattr(
        SnowflakeCursor, "_log_telemetry_job_data", lambda *args, **kwargs: None
    )


def _assert_not_injected(conn, *payloads):
    assert conn.sent
    for query, kwargs, _ in conn.sent:
        for payload in payloads:
            assert payload not in query, query
        # every internal statement is restricted to a single statement
        assert kwargs["statement_params"]["MULTI_STATEMENT_COUNT"] == 1, query


@pytest.mark.parametrize(
    "auto_create_table,overwrite",
    [(False, False), (False, True), (True, False), (True, True)],
)
def test_write_pandas_binds_quoted_identifiers(
    fake_pandas, auto_create_table, overwrite
):
    # a legitimate quoted identifier containing SQL meta characters is bound, not inlined
    table_name = f"my table{INJECTION}"
    conn = _FakeServerConnection(["a", "b"], 2)
    success, nchunks, nrows, _ = pandas_tools.write_pandas(
        conn,
        _FakeDataFrame(["a", "b"], 2),
        table_name,
        database="DB",
        schema="SCHEMA",
        auto_create_table=auto_create_table,
        overwrite=overwrite,
    )
    assert (success, nchunks, nrows) == (True, 1, 2)
    _assert_not_injected(conn, INJECTION)
    target_location = f'"DB"."SCHEMA"."{table_name}"'
    bound = [value for _, _, binds in conn.sent for value in binds]
    assert target_location in bound
    statements = {query.split(" ")[0]: binds for query, _, binds in conn.sent}
    if overwrite and not auto_create_table:
        assert statements["TRUNCATE"] == [target_location]
    if overwrite and auto_create_table:
        # data lands in a randomly named table that is renamed to the target
        assert statements["DROP"] == [target_location]
        assert statements["ALTER"][1] == target_location
    else:
        assert statements["COPY"][0] == target_location


@pytest.mark.parametrize("quote_identifiers", [True, False])
@pytest.mark.parametrize(
    "auto_create_table,overwrite",
    [(False, False), (False, True), (True, False), (True, True)],
)
def test_write_pandas_table_name_injection(
    fake_pandas, quote_identifiers, auto_create_table, overwrite
):
    table_name = f'tbl"{INJECTION}' if quote_identifiers else f"tbl{INJECTION}"
    conn = _FakeServerConnection(["a"], 1)
    with pytest.raises(ProgrammingError, match="invalid identifier"):
        pandas_tools.write_pandas(
            conn,
            _FakeDataFrame(["a"], 1),
            table_name,
            quote_identifiers=quote_identifiers,
            auto_create_table=auto_create_table,
            overwrite=overwrite,
        )
    _assert_not_injected(conn, INJECTION)


@pytest.mark.parametrize("quote_identifiers", [True, False])
@pytest.mark.parametrize("target", ["database", "schema"])
def test_write_pandas_database_schema_injection(fake_pandas, quote_identifiers, target):
    payload = f'X"{INJECTION}' if quote_identifiers else f"X{INJECTION}"
    location = {"database": "DB", "schema": "SCHEMA", target: payload}
    conn = _FakeServerConnection(["a"], 1)
    with pytest.raises(ProgrammingError, match="invalid identifier"):
        pandas_tools.write_pandas(
            conn,
            _FakeDataFrame(["a"], 1),
            "TBL",
            quote_identifiers=quote_identifiers,
            auto_create_table=True,
            **location,
        )
    _assert_not_injected(conn, INJECTION)


def test_write_pandas_on_error_injection(fake_pandas):
    on_error = f"continue{INJECTION}"
    conn = _FakeServerConnection(["a"], 1)
    pandas_tools.write_pandas(
        conn, _FakeDataFrame(["a"], 1), "TBL", on_error=on_error
    )
    _assert_not_injected(conn, INJECTION)
    copy_into = [entry for entry in conn.sent if entry[0].startswith("COPY INTO")]
    assert len(copy_into) == 1
    query, _, binds = copy_into[0]
    assert query.endswith("ON_ERROR=?")
    assert binds == ['"TBL"', on_error]
