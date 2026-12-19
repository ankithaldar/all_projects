#!/usr/bin/env python
# -*- coding: utf-8 -*-

'''Regression and contract tests for run_etl_in_levels.py.

The first group pins the four bugs that used to be live in the runner:

* dry-run and failure rows never reaching the progress table,
* Ctrl-C cancelling the asyncio tasks but not the BigQuery jobs,
* ``ConfigResolver.resolve`` labelling every error as a run-config error,
* ``Any`` / ``Optional`` / ``Set`` used in annotations without being imported.

The second group pins the batch ``run_id`` and SQLite resume ledger contract:
ID generation and validation, canonical config hashing, ledger durability and
error handling, resume behaviour through ``Orchestrator.run()``, dry-run
guarantees, ``mark_done`` failure handling, and the banner / CLI surface.

The third-party dependencies are stubbed out, so this runs without
google-cloud-bigquery, PyYAML, structlog and rich installed.
'''

from __future__ import annotations

import asyncio
import copy
import re
import sqlite3
import sys
import time
import types
import typing as t
from contextlib import closing
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pytest


# ---------- Dependency stubs ----------------------------------------------------


def _make_logger() -> t.Any:
  '''Build a discarding structlog stand-in.'''

  def _noop(*unused_args: t.Any, **unused_kwargs: t.Any) -> None:
    return None

  return types.SimpleNamespace(
    debug=_noop,
    info=_noop,
    warning=_noop,
    warn=_noop,
    error=_noop,
    critical=_noop,
    exception=_noop,
  )


class _RecordingConsole:  # pylint: disable=too-few-public-methods
  '''Stand-in for rich.console.Console that records what it prints.'''

  def __init__(self) -> None:
    self.printed: list[tuple[tuple[t.Any, ...], dict[str, t.Any]]] = []

  def print(self, *args: t.Any, **kwargs: t.Any) -> None:
    '''Record one print call.'''
    self.printed.append((args, kwargs))


def _install_stubs() -> None:
  '''Register minimal stand-ins for the third-party packages.'''
  if 'structlog' not in sys.modules:
    structlog = types.ModuleType('structlog')
    structlog.configure = lambda *a, **kw: None
    structlog.get_logger = lambda *a, **kw: _make_logger()
    structlog.make_filtering_bound_logger = lambda *a, **kw: None
    stdlib = types.ModuleType('structlog.stdlib')
    stdlib.add_log_level = lambda *a, **kw: None
    dev = types.ModuleType('structlog.dev')
    dev.ConsoleRenderer = lambda *a, **kw: None
    structlog.stdlib = stdlib  # type: ignore[attr-defined]
    structlog.dev = dev  # type: ignore[attr-defined]
    sys.modules['structlog'] = structlog
    sys.modules['structlog.stdlib'] = stdlib
    sys.modules['structlog.dev'] = dev

  if 'yaml' not in sys.modules:
    yaml_mod = types.ModuleType('yaml')
    yaml_mod.safe_load = lambda *a, **kw: {}
    sys.modules['yaml'] = yaml_mod

  if 'google.cloud.bigquery' not in sys.modules:
    google = types.ModuleType('google')
    cloud = types.ModuleType('google.cloud')
    bq = types.ModuleType('google.cloud.bigquery')

    class _Client:  # pylint: disable=too-few-public-methods
      '''Stand-in for bigquery.Client.'''

      def __init__(self, project: t.Optional[str] = None) -> None:
        self.project = project

    bq.Client = _Client  # type: ignore[attr-defined]
    bq.QueryJob = object  # type: ignore[attr-defined]
    cloud.bigquery = bq  # type: ignore[attr-defined]
    google.cloud = cloud  # type: ignore[attr-defined]
    sys.modules.setdefault('google', google)
    sys.modules['google.cloud'] = cloud
    sys.modules['google.cloud.bigquery'] = bq

  if 'rich.table' not in sys.modules:
    rich = types.ModuleType('rich')
    for name in ('console', 'live', 'panel', 'table', 'text'):
      setattr(rich, name, types.ModuleType(f'rich.{name}'))

    class _Table:  # pylint: disable=too-few-public-methods
      '''Stand-in for rich.table.Table.'''

      def __init__(self, title: str = '') -> None:
        self.title = title
        self.columns: list[str] = []
        self.rows: list[tuple[str, ...]] = []

      def add_column(self, name: str) -> None:
        self.columns.append(name)

      def add_row(self, *values: str) -> None:
        self.rows.append(values)

    class _Live:
      '''Stand-in for rich.live.Live: a no-op context manager.'''

      def __init__(self, *args: t.Any, **kwargs: t.Any) -> None:
        self.args = args
        self.kwargs = kwargs

      def __enter__(self) -> '_Live':
        return self

      def __exit__(self, *unused_exc_info: t.Any) -> bool:
        return False

    class _Panel:
      '''Stand-in for rich.panel.Panel.'''

      def __init__(self, renderable: t.Any, title: str = '') -> None:
        self.renderable = renderable
        self.title = title

      @classmethod
      def fit(cls, renderable: t.Any, title: str = '') -> '_Panel':
        '''Mirror Panel.fit by wrapping `renderable` with a title.'''
        return cls(renderable, title)

    class _Text:  # pylint: disable=too-few-public-methods
      '''Stand-in for rich.text.Text.'''

      def __init__(self, text: str, style: t.Optional[str] = None) -> None:
        self.plain = text
        self.style = style

    rich.console.Console = _RecordingConsole  # type: ignore[attr-defined]
    rich.live.Live = _Live  # type: ignore[attr-defined]
    rich.panel.Panel = _Panel  # type: ignore[attr-defined]
    rich.table.Table = _Table  # type: ignore[attr-defined]
    rich.text.Text = _Text  # type: ignore[attr-defined]
    sys.modules.setdefault('rich', rich)
    sys.modules['rich.console'] = rich.console
    sys.modules['rich.live'] = rich.live
    sys.modules['rich.panel'] = rich.panel
    sys.modules['rich.table'] = rich.table
    sys.modules['rich.text'] = rich.text


_install_stubs()

sys.path.insert(0, str(Path(__file__).resolve().parent))

# Stubs must exist before the module under test is imported.
import run_etl_in_levels as rtl  # noqa: E402  pylint: disable=wrong-import-position


# pylint: disable=protected-access


# ---------- Helpers -------------------------------------------------------------

RUN_ID_PATTERN = r'^run-[0-9]{8}T[0-9]{6}Z-[0-9a-f]{6}$'


def _write_sql(directory: Path, name: str = 'query.sql') -> Path:
  '''Write a placeholder-free SQL file and return its path.'''
  sql_path = directory / name
  sql_path.write_text('SELECT 1\n')
  return sql_path


def _seed(ledger: t.Any, batch_id: str, config_key: str, level: int, sql_path: Path) -> None:
  '''Record one completed job directly in the ledger.'''
  ledger.mark_done(batch_id, config_key, level, str(sql_path))


def _resume_config(label: str = 'cfg_a') -> dict[str, t.Any]:
  '''Build a minimal JSON-serializable run config for resume tests.'''
  return {
    'run_id': label,
    'billing_project': 'test-project',
    'max_retries': 0,
    'max_backoff_seconds': 0,
  }


class FakeJob:
  '''Stand-in for a submitted BigQuery job, recording every interaction.'''

  def __init__(self) -> None:
    self.cancel_count = 0
    self.result_count = 0
    self.total_bytes_processed = 123
    self.slot_millis = 456
    self.started = datetime.now(timezone.utc)
    self.ended = self.started + timedelta(seconds=1)

  def cancel(self) -> bool:
    '''Record a cancel request and report success.'''
    self.cancel_count += 1
    return True

  def result(self) -> None:
    '''Record the blocking wait for the job result.'''
    self.result_count += 1

  def done(self) -> bool:
    '''Report a running job so the tracker skips the cost refresh.'''
    return False


class FakeBigQueryClient:
  '''Stand-in for bigquery.Client that records every submitted query.'''

  def __init__(self, project: t.Optional[str] = None) -> None:
    self.project = project
    self.queries: list[dict[str, t.Any]] = []

  def query(
    self,
    sql: str,
    job_id: t.Optional[str] = None,
    project: t.Optional[str] = None,
  ) -> FakeJob:
    '''Record the submission and return a fake job.'''
    self.queries.append({'sql': sql, 'job_id': job_id, 'project': project})
    return FakeJob()


class FailingBigQueryClient(FakeBigQueryClient):
  '''Fake client that fails submissions matching `failing_stem`.

  An empty `failing_stem` fails every submission, which is how a level-0
  failure is produced without a real backend.
  '''

  failing_stem = ''

  def query(
    self,
    sql: str,
    job_id: t.Optional[str] = None,
    project: t.Optional[str] = None,
  ) -> FakeJob:
    '''Record the attempt, then fail unless another stem was requested.'''
    if self.failing_stem and self.failing_stem not in (job_id or ''):
      return super().query(sql, job_id=job_id, project=project)
    self.queries.append({'sql': sql, 'job_id': job_id, 'project': project})
    raise RuntimeError('BigQuery unavailable')


class RecordingLogger:
  '''structlog stand-in that records every log call for assertions.'''

  # pylint: disable=too-few-public-methods

  def __init__(self) -> None:
    self.calls: list[tuple[str, str, dict[str, t.Any]]] = []

  def __getattr__(self, level: str) -> t.Callable[..., None]:
    '''Return a recorder for any log level the module under test uses.'''
    def _record(event: str, *unused_args: t.Any, **fields: t.Any) -> None:
      self.calls.append((level, event, fields))
    return _record

  def event_fields(self, event: str) -> dict[str, t.Any]:
    '''Return the fields logged with the first call to `event`.'''
    for unused_level, logged_event, fields in self.calls:
      if logged_event == event:
        return fields
    raise AssertionError(f'{event!r} was never logged; got {[call[1] for call in self.calls]}')


class StopMain(Exception):
  '''Raised by a stubbed dependency to unwind main() inside a test.'''


class RecordingLedger:
  '''Ledger stand-in that records calls instead of touching SQLite.'''

  def __init__(self, events: t.Optional[list[str]] = None) -> None:
    self.events = events if events is not None else []
    self.completed_calls: list[str] = []
    self.mark_done_calls: list[tuple[t.Any, ...]] = []

  def completed(self, batch_id: str) -> set[tuple[str, int, str]]:
    '''Return no completed pairs while recording the call.'''
    self.completed_calls.append(batch_id)
    return set()

  def mark_done(self, batch_id: str, config_key: str, level: int, sql_path: str) -> None:
    '''Record one completion, optionally in the shared event log.'''
    self.events.append('mark_done')
    self.mark_done_calls.append((batch_id, config_key, level, sql_path))


class FailingLedger:
  '''Ledger stand-in whose mark_done always fails like a broken database.'''

  def __init__(self) -> None:
    self.mark_done_calls = 0

  def completed(self, unused_batch_id: str) -> set[tuple[str, int, str]]:
    '''Return no completed pairs.'''
    return set()

  def mark_done(
    self,
    unused_batch_id: str,
    unused_config_key: str,
    unused_level: int,
    unused_sql_path: str,
  ) -> None:
    '''Count the attempt and fail.'''
    self.mark_done_calls += 1
    raise rtl.LedgerError('ledger write failed')


def _install_fake_client(monkeypatch: pytest.MonkeyPatch) -> None:
  '''Point the module's BigQuery client at the recording fake.'''
  monkeypatch.setattr(rtl.bigquery, 'Client', FakeBigQueryClient)


def _make_runner(
  dry_run: bool,
  client: t.Any = None,
  batch_id: str = 'run-test',
  config_key: str = 'a' * 64,
  ledger: t.Any = None,
  **cfg: t.Any,
) -> rtl.BQRunner:
  '''Build a runner, defaulting to fakes for the client and ledger.'''
  return rtl.BQRunner(  # pylint: disable=unexpected-keyword-arg
    client=client,
    cfg=rtl.Config(cfg),
    batch_id=batch_id,
    config_key=config_key,
    ledger=ledger if ledger is not None else RecordingLedger(),
    global_sem=asyncio.Semaphore(10),
    dry_run=dry_run,
    universal_time=None,
  )


def _make_orchestrator(
  batch_id: str,
  run_configs: list[dict[str, t.Any]],
  level_map: dict[int, list[str]],
  ledger: t.Any,
  dry_run: bool = False,
  max_concurrency: int = 2,
) -> t.Any:
  '''Build an Orchestrator against the stubbed BigQuery client.'''
  return rtl.Orchestrator(  # pylint: disable=unexpected-keyword-arg
    project_id='test-project',
    batch_id=batch_id,
    run_configs=run_configs,
    level_map=level_map,
    dry_run=dry_run,
    max_concurrency=max_concurrency,
    universal_time=None,
    ledger=ledger,
  )


# ---------- Batch ID generation and validation ----------------------------------


def test_generate_run_id_matches_the_documented_format() -> None:
  '''An auto-generated ID is timestamped, suffixed and unique per call.'''
  run_ids = {rtl.generate_run_id() for _ in range(5)}

  assert len(run_ids) == 5
  for run_id in run_ids:
    assert re.fullmatch(RUN_ID_PATTERN, run_id), run_id


def test_resolve_batch_id_generates_an_id_when_none_is_supplied() -> None:
  '''No --run_id means a fresh generated batch ID.'''
  assert re.fullmatch(RUN_ID_PATTERN, rtl.resolve_batch_id(None))


def test_resolve_batch_id_strips_surrounding_whitespace() -> None:
  '''Surrounding whitespace is trimmed, not rejected.'''
  assert rtl.resolve_batch_id(' run-abc\n') == 'run-abc'
  assert rtl.resolve_batch_id('\t run-abc \n') == 'run-abc'


@pytest.mark.parametrize('supplied', ['run-abc', 'A.b_c:d', 'r' * 64])
def test_resolve_batch_id_accepts_valid_ids(supplied: str) -> None:
  '''The documented charset and the 64-character boundary are accepted.'''
  assert rtl.resolve_batch_id(supplied) == supplied


@pytest.mark.parametrize(
  'supplied',
  [
    '',
    '   ',
    '\t\n',
    'run\nid',
    '\x1b[31mrun',
    'run-\u0661',
    'r\u00fcn',
    'run id',
    'r' * 65,
  ],
)
def test_resolve_batch_id_rejects_invalid_ids(supplied: str) -> None:
  '''Empty, control, unicode, whitespace and over-long IDs are refused.'''
  with pytest.raises(rtl.ConfigurationError):
    rtl.resolve_batch_id(supplied)


# ---------- Canonical config hashing --------------------------------------------


def test_canonical_json_is_independent_of_dict_order() -> None:
  '''Insertion order must not change the canonical form or the config key.'''
  left = {'b': 2, 'a': {'y': [1, 2], 'x': 'v'}}
  right = {'a': {'x': 'v', 'y': [1, 2]}, 'b': 2}

  assert rtl.canonical_json(left) == rtl.canonical_json(right)
  assert rtl.config_key(left) == rtl.config_key(right)
  assert rtl.canonical_json({'b': 1, 'a': 2}) == '{"a":2,"b":1}'


def test_config_key_changes_when_a_value_changes() -> None:
  '''Any config edit yields a new key so the config re-runs.'''
  base = {'max_retries': 20, 'scheduled_time': '2024-01-01T00:00:00Z'}
  edited = {'max_retries': 21, 'scheduled_time': '2024-01-01T00:00:00Z'}

  assert rtl.config_key(base) != rtl.config_key(edited)
  assert re.fullmatch(r'[0-9a-f]{64}', rtl.config_key(base))


def test_canonical_json_serializes_yaml_scalars_via_str() -> None:
  '''YAML date/datetime/bytes values serialize deterministically.'''
  first = {
    'd': date(2024, 1, 2),
    'dt': datetime(2024, 1, 2, 3, 4, 5),
    'blob': b'raw',
  }
  second = {
    'blob': b'raw',
    'dt': datetime(2024, 1, 2, 3, 4, 5),
    'd': date(2024, 1, 2),
  }

  serialized = rtl.canonical_json(first)

  assert serialized == rtl.canonical_json(second)
  assert '"2024-01-02"' in serialized
  assert '"2024-01-02 03:04:05"' in serialized
  assert "b'raw'" in serialized
  assert rtl.config_key(first) == rtl.config_key(second)
  assert rtl.config_key({'d': date(2024, 1, 2)}) == rtl.config_key({'d': '2024-01-02'})


# ---------- SQLite resume ledger -------------------------------------------------


def test_mark_done_creates_the_database_and_commits(tmp_path: Path) -> None:
  '''The row must be visible from a second, fresh connection.'''
  db_path = tmp_path / 'state.db'
  ledger = rtl.RunLedger(db_path)
  assert not db_path.exists()

  ledger.mark_done('run-1', 'a' * 64, 0, 'level0.sql')

  assert db_path.exists()
  with closing(sqlite3.connect(db_path)) as conn:
    rows = conn.execute(
      'SELECT run_id, config_key, level, sql_path, completed_at FROM completed_jobs'
    ).fetchall()
  assert len(rows) == 1
  assert rows[0][0] == 'run-1'
  assert rows[0][1] == 'a' * 64
  assert rows[0][2] == 0
  assert rows[0][3] == 'level0.sql'
  assert rows[0][4]


def test_mark_done_creates_the_documented_schema(tmp_path: Path) -> None:
  '''The ledger table must match the documented columns, types and key.'''
  db_path = tmp_path / 'state.db'
  rtl.RunLedger(db_path).mark_done('run-1', 'a' * 64, 0, 'level0.sql')

  with closing(sqlite3.connect(db_path)) as conn:
    columns = conn.execute('PRAGMA table_info(completed_jobs)').fetchall()

  assert [column[1] for column in columns] == [
    'run_id', 'config_key', 'level', 'sql_path', 'completed_at',
  ]
  assert [column[2] for column in columns] == ['TEXT', 'TEXT', 'INTEGER', 'TEXT', 'TEXT']
  assert all(column[3] == 1 for column in columns), 'every column is NOT NULL'
  primary_key = [column[1] for column in sorted(columns, key=lambda column: column[5]) if column[5]]
  assert primary_key == ['run_id', 'config_key', 'level', 'sql_path']


def test_mark_done_is_idempotent(tmp_path: Path) -> None:
  '''Re-marking the same job must not duplicate or fail.'''
  db_path = tmp_path / 'state.db'
  ledger = rtl.RunLedger(db_path)
  ledger.mark_done('run-1', 'a' * 64, 0, 'level0.sql')
  ledger.mark_done('run-1', 'a' * 64, 0, 'level0.sql')

  assert ledger.completed('run-1') == {('a' * 64, 0, 'level0.sql')}
  with closing(sqlite3.connect(db_path)) as conn:
    count = conn.execute('SELECT COUNT(*) FROM completed_jobs').fetchone()[0]
  assert count == 1


def test_completed_round_trips_and_unknown_batch_is_empty(tmp_path: Path) -> None:
  '''Rows come back as a set of (config_key, level, sql_path) tuples.'''
  ledger = rtl.RunLedger(tmp_path / 'state.db')
  ledger.mark_done('run-1', 'a' * 64, 0, 'level0.sql')
  ledger.mark_done('run-1', 'a' * 64, 2, 'level2.sql')

  assert ledger.completed('run-1') == {
    ('a' * 64, 0, 'level0.sql'),
    ('a' * 64, 2, 'level2.sql'),
  }
  assert ledger.completed('run-unknown') == set()


def test_completed_missing_file_returns_empty_and_creates_nothing(tmp_path: Path) -> None:
  '''A missing ledger is empty; reading must not create it.'''
  db_path = tmp_path / 'absent.db'

  assert rtl.RunLedger(db_path).completed('run-1') == set()
  assert not db_path.exists()


def test_completed_empty_file_stays_empty_and_creates_no_table(tmp_path: Path) -> None:
  '''An existing 0-byte file is not a ledger and must stay untouched.'''
  db_path = tmp_path / 'state.db'
  db_path.write_bytes(b'')

  assert rtl.RunLedger(db_path).completed('run-1') == set()
  assert db_path.stat().st_size == 0
  with closing(sqlite3.connect(db_path)) as conn:
    tables = conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
  assert tables == []


def test_completed_non_sqlite_file_raises_ledger_error(tmp_path: Path) -> None:
  '''A corrupt ledger must fail loudly, not look empty.'''
  db_path = tmp_path / 'state.db'
  db_path.write_text('this is not a sqlite database')

  with pytest.raises(rtl.LedgerError):
    rtl.RunLedger(db_path).completed('run-1')


def test_completed_table_missing_a_column_raises_ledger_error(tmp_path: Path) -> None:
  '''An incompatible schema must fail loudly, not look empty.'''
  db_path = tmp_path / 'state.db'
  with closing(sqlite3.connect(db_path)) as conn:
    conn.execute('CREATE TABLE completed_jobs (run_id TEXT, config_key TEXT)')
    conn.commit()

  with pytest.raises(rtl.LedgerError):
    rtl.RunLedger(db_path).completed('run-1')


def test_completed_wraps_an_exists_error_as_ledger_error(
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  '''A failing existence check must raise LedgerError, not look empty.'''
  def _boom(unused_self: Path) -> bool:
    raise OSError('permission denied')

  monkeypatch.setattr(Path, 'exists', _boom)

  with pytest.raises(rtl.LedgerError):
    rtl.RunLedger(tmp_path / 'state.db').completed('run-1')


def test_hostile_strings_round_trip_without_injection(tmp_path: Path) -> None:
  '''Quotes, semicolons and comments are data, never SQL.'''
  db_path = tmp_path / 'state.db'
  ledger = rtl.RunLedger(db_path)
  hostile_batch = "x' OR '1'='1"
  hostile_sql = "'; DROP TABLE completed_jobs; --"
  key = 'a' * 64

  ledger.mark_done(hostile_batch, key, 0, hostile_sql)
  ledger.mark_done('run-normal', key, 0, 'normal.sql')

  assert ledger.completed(hostile_batch) == {(key, 0, hostile_sql)}
  assert ledger.completed("' OR '1'='1") == set()
  assert ledger.completed('run-normal') == {(key, 0, 'normal.sql')}
  with closing(sqlite3.connect(db_path)) as conn:
    count = conn.execute('SELECT COUNT(*) FROM completed_jobs').fetchone()[0]
  assert count == 2


def test_mark_done_wraps_sqlite_errors(tmp_path: Path) -> None:
  '''A ledger path that is a directory must raise LedgerError, not sqlite3.Error.'''
  ledger = rtl.RunLedger(tmp_path)

  with pytest.raises(rtl.LedgerError):
    ledger.mark_done('run-1', 'a' * 64, 0, 'level0.sql')


# ---------- Resume through the orchestrator -------------------------------------


def test_resume_skips_completed_pairs_and_runs_pending(
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  '''Only the pair absent from the ledger is submitted again.'''
  sql_done = _write_sql(tmp_path, 'done.sql')
  sql_pending = _write_sql(tmp_path, 'pending.sql')
  config = _resume_config()
  key = rtl.config_key(config)
  ledger = rtl.RunLedger(tmp_path / 'state.db')
  _seed(ledger, 'run-batch', key, 0, sql_done)
  _install_fake_client(monkeypatch)

  orchestrator = _make_orchestrator(
    'run-batch',
    [config],
    {0: [str(sql_done), str(sql_pending)]},
    ledger,
  )
  assert asyncio.run(orchestrator.run()) is True

  assert len(orchestrator.client.queries) == 1
  assert 'pending' in orchestrator.client.queries[0]['job_id']
  states = {path: row['state'] for (_, path), row in orchestrator.progress._data.items()}
  assert states[str(sql_done)] == 'SKIPPED'
  assert states[str(sql_pending)] == 'SUCCESS'
  assert ledger.completed('run-batch') == {
    (key, 0, str(sql_done)),
    (key, 0, str(sql_pending)),
  }


def test_fully_complete_level_is_skipped(
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  '''A level whose every pair is complete submits nothing and still succeeds.'''
  sql_a = _write_sql(tmp_path, 'a.sql')
  sql_b = _write_sql(tmp_path, 'b.sql')
  config = _resume_config()
  key = rtl.config_key(config)
  ledger = rtl.RunLedger(tmp_path / 'state.db')
  _seed(ledger, 'run-batch', key, 0, sql_a)
  _seed(ledger, 'run-batch', key, 1, sql_b)
  _install_fake_client(monkeypatch)

  orchestrator = _make_orchestrator(
    'run-batch',
    [config],
    {0: [str(sql_a)], 1: [str(sql_b)]},
    ledger,
  )
  assert asyncio.run(orchestrator.run()) is True

  assert orchestrator.client.queries == []
  assert {row['state'] for row in orchestrator.progress._data.values()} == {'SKIPPED'}


def test_second_run_with_same_batch_id_submits_nothing(
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  '''A completed batch is a no-op when re-run with the same ID.'''
  sql_a = _write_sql(tmp_path, 'a.sql')
  sql_b = _write_sql(tmp_path, 'b.sql')
  pre_run = _resume_config()
  ledger = rtl.RunLedger(tmp_path / 'state.db')
  _install_fake_client(monkeypatch)
  level_map = {0: [str(sql_a), str(sql_b)]}

  first = _make_orchestrator('run-batch', [copy.deepcopy(pre_run)], level_map, ledger)
  assert asyncio.run(first.run()) is True
  assert len(first.client.queries) == 2

  second = _make_orchestrator('run-batch', [copy.deepcopy(pre_run)], level_map, ledger)
  assert asyncio.run(second.run()) is True
  assert second.client.queries == []


def test_new_batch_id_runs_every_job_again(
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  '''A new batch ID ignores the previous batch's completions.'''
  sql_a = _write_sql(tmp_path, 'a.sql')
  sql_b = _write_sql(tmp_path, 'b.sql')
  pre_run = _resume_config()
  ledger = rtl.RunLedger(tmp_path / 'state.db')
  _install_fake_client(monkeypatch)
  level_map = {0: [str(sql_a), str(sql_b)]}

  first = _make_orchestrator('run-one', [copy.deepcopy(pre_run)], level_map, ledger)
  assert asyncio.run(first.run()) is True

  second = _make_orchestrator('run-two', [copy.deepcopy(pre_run)], level_map, ledger)
  assert asyncio.run(second.run()) is True
  assert len(second.client.queries) == 2


def test_same_sql_at_two_levels_gets_distinct_ledger_rows(
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  '''The level is part of the resume key, so level 2 still runs.'''
  sql_path = _write_sql(tmp_path, 'shared.sql')
  config = _resume_config()
  key = rtl.config_key(config)
  ledger = rtl.RunLedger(tmp_path / 'state.db')
  _seed(ledger, 'run-batch', key, 0, sql_path)
  _install_fake_client(monkeypatch)

  orchestrator = _make_orchestrator(
    'run-batch',
    [config],
    {0: [str(sql_path)], 2: [str(sql_path)]},
    ledger,
  )
  assert asyncio.run(orchestrator.run()) is True

  assert len(orchestrator.client.queries) == 1
  assert ledger.completed('run-batch') == {
    (key, 0, str(sql_path)),
    (key, 2, str(sql_path)),
  }


def test_multi_level_scheduled_time_config_runs_and_stays_resumable(
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  '''A past scheduled_time is parsed once, not re-parsed as a datetime.'''
  sql_level_0 = _write_sql(tmp_path, 'level0.sql')
  sql_level_1 = _write_sql(tmp_path, 'level1.sql')
  pre_run = _resume_config('cfg_time')
  pre_run['scheduled_time'] = '2000-01-01T00:00:00Z'
  expected_key = rtl.config_key(pre_run)
  ledger = rtl.RunLedger(tmp_path / 'state.db')
  _install_fake_client(monkeypatch)
  level_map = {0: [str(sql_level_0)], 1: [str(sql_level_1)]}

  first = _make_orchestrator('run-batch', [copy.deepcopy(pre_run)], level_map, ledger)
  started = time.monotonic()
  assert asyncio.run(first.run()) is True
  assert time.monotonic() - started < 2.0
  assert first.config_keys == [expected_key]
  assert len(first.client.queries) == 2

  second = _make_orchestrator('run-batch', [copy.deepcopy(pre_run)], level_map, ledger)
  assert asyncio.run(second.run()) is True
  assert second.config_keys == [expected_key]
  assert second.client.queries == []
  assert second.progress._data[('cfg_time', str(sql_level_1))]['state'] == 'SKIPPED'


def test_fresh_run_log_reports_total_jobs_and_key_prefixes(
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  '''A fresh batch logs the job count and the config_key[:12] prefixes.'''
  sql_path = _write_sql(tmp_path)
  config = _resume_config()
  recording = RecordingLogger()
  _install_fake_client(monkeypatch)
  monkeypatch.setattr(rtl, 'logger', recording)

  orchestrator = _make_orchestrator(
    'run-batch',
    [config],
    {0: [str(sql_path)]},
    rtl.RunLedger(tmp_path / 'state.db'),
    dry_run=True,
  )
  assert asyncio.run(orchestrator.run()) is True

  fields = recording.event_fields('Starting fresh run')
  assert fields['batch_id'] == 'run-batch'
  assert fields['total_jobs'] == 1
  assert fields['config_keys'] == [rtl.config_key(config)[:12]]
  assert 'completed' not in fields
  assert 'Resuming run' not in [event for _, event, _ in recording.calls]


def test_resume_log_reports_batch_completed_and_key_prefixes(
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  '''A resumed batch logs its batch ID, completion count and key prefixes.'''
  sql_done = _write_sql(tmp_path, 'done.sql')
  sql_pending = _write_sql(tmp_path, 'pending.sql')
  config = _resume_config()
  key = rtl.config_key(config)
  ledger = rtl.RunLedger(tmp_path / 'state.db')
  _seed(ledger, 'run-batch', key, 0, sql_done)
  recording = RecordingLogger()
  _install_fake_client(monkeypatch)
  monkeypatch.setattr(rtl, 'logger', recording)

  orchestrator = _make_orchestrator(
    'run-batch',
    [config],
    {0: [str(sql_done), str(sql_pending)]},
    ledger,
  )
  assert asyncio.run(orchestrator.run()) is True

  fields = recording.event_fields('Resuming run')
  assert fields['batch_id'] == 'run-batch'
  assert fields['completed'] == 1
  assert fields['total_jobs'] == 2
  assert fields['config_keys'] == [key[:12]]
  assert 'Starting fresh run' not in [event for _, event, _ in recording.calls]


def test_changed_config_under_same_batch_id_runs_again(
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  '''A config edit gives a new config_key, so that config is not skipped.'''
  sql_path = _write_sql(tmp_path)
  original = _resume_config()
  changed = _resume_config()
  changed['max_retries'] = 5
  ledger = rtl.RunLedger(tmp_path / 'state.db')
  _install_fake_client(monkeypatch)
  level_map = {0: [str(sql_path)]}

  first = _make_orchestrator('run-batch', [copy.deepcopy(original)], level_map, ledger)
  assert asyncio.run(first.run()) is True

  assert rtl.config_key(original) != rtl.config_key(changed)
  second = _make_orchestrator('run-batch', [copy.deepcopy(changed)], level_map, ledger)
  assert asyncio.run(second.run()) is True
  assert len(second.client.queries) == 1


def test_failed_job_is_not_recorded_and_runs_again(
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  '''A failed job leaves no ledger row, so the next batch run retries it.'''
  sql_path = _write_sql(tmp_path)
  config = _resume_config()
  ledger = rtl.RunLedger(tmp_path / 'state.db')
  monkeypatch.setattr(rtl.bigquery, 'Client', FailingBigQueryClient)
  level_map = {0: [str(sql_path)]}

  first = _make_orchestrator('run-batch', [copy.deepcopy(config)], level_map, ledger)
  assert asyncio.run(first.run()) is False
  assert len(first.client.queries) == 1
  assert ledger.completed('run-batch') == set()

  second = _make_orchestrator('run-batch', [copy.deepcopy(config)], level_map, ledger)
  assert asyncio.run(second.run()) is False
  assert len(second.client.queries) == 1


def test_failing_level_stops_later_levels(
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  '''Level gating is preserved: level 1 never runs after a level-0 failure.'''
  bad_sql = _write_sql(tmp_path, 'bad.sql')
  later_sql = _write_sql(tmp_path, 'later.sql')
  config = _resume_config()
  ledger = rtl.RunLedger(tmp_path / 'state.db')
  monkeypatch.setattr(FailingBigQueryClient, 'failing_stem', 'bad')
  monkeypatch.setattr(rtl.bigquery, 'Client', FailingBigQueryClient)

  orchestrator = _make_orchestrator(
    'run-batch',
    [copy.deepcopy(config)],
    {0: [str(bad_sql)], 1: [str(later_sql)]},
    ledger,
  )
  assert asyncio.run(orchestrator.run()) is False

  submitted = [query['job_id'] or '' for query in orchestrator.client.queries]
  assert len(submitted) == 1
  assert not any('later' in job_id for job_id in submitted)
  assert ledger.completed('run-batch') == set()


# ---------- Progress rows -------------------------------------------------------


def test_dry_run_reports_dry_success_row(tmp_path: Path) -> None:
  '''The DRY_SUCCESS transition must be awaited, not silently dropped.'''
  sql_path = _write_sql(tmp_path)
  progress = rtl.ProgressTracker()
  runner = _make_runner(dry_run=True)

  asyncio.run(runner._run_with_retry(sql_path, 'run_1', 0, asyncio.Semaphore(1), progress))

  states = [row['state'] for row in progress._data.values()]
  assert states == ['DRY_SUCCESS']


def test_exhausted_retries_reports_failed_row(tmp_path: Path) -> None:
  '''The FAILED transition must be awaited, not silently dropped.'''
  sql_path = _write_sql(tmp_path)
  progress = rtl.ProgressTracker()
  # max_retries=0 gives exactly one attempt; a None client raises on submit.
  runner = _make_runner(dry_run=False, max_retries=0, max_backoff_seconds=0)

  with pytest.raises(Exception):
    asyncio.run(runner._run_with_retry(sql_path, 'run_1', 0, asyncio.Semaphore(1), progress))

  states = [row['state'] for row in progress._data.values()]
  assert states == ['FAILED']


# ---------- BigQuery job cancellation ------------------------------------------


def test_cancel_all_cancels_submitted_jobs() -> None:
  '''Cancelling the asyncio task alone leaves the BigQuery job billing.

  ``cancel_all`` must reach the jobs the runner submitted and cancel them too.
  '''
  runner = _make_runner(dry_run=False)
  job = FakeJob()

  async def scenario() -> None:
    sleeper = asyncio.create_task(asyncio.sleep(100))
    runner._to_cancel.append(sleeper)
    runner._live_jobs[sleeper] = job  # the shape _run_with_retry leaves behind
    await runner.cancel_all()
    return sleeper

  sleeper = asyncio.run(scenario())

  assert job.cancel_count == 1, 'the BigQuery job must be cancelled on shutdown'
  assert sleeper.cancelled(), 'the asyncio task must be cancelled too'


def test_cancel_all_skips_jobs_that_already_finished(tmp_path: Path) -> None:
  '''A job that finished is not tracked, so shutdown never cancels it.'''
  sql_path = _write_sql(tmp_path)
  progress = rtl.ProgressTracker()
  job = FakeJob()
  runner = _make_runner(dry_run=False)

  async def scenario() -> None:
    task = asyncio.create_task(
      rtl.BQRunner._run_with_retry(runner, sql_path, 'run_1', 0, asyncio.Semaphore(1), progress)
    )
    # Simulate a completed job: registered once, then forgotten on success.
    runner._live_jobs[task] = job
    runner._forget_job(task)
    await runner.cancel_all()

  asyncio.run(scenario())

  assert job.cancel_count == 0, 'a finished job must not be cancelled'
  assert not runner._live_jobs, 'the finished job must have been forgotten'


# ---------- ConfigResolver labels -----------------------------------------------


def test_resolver_labels_errors_as_config_not_run_config() -> None:
  '''Error messages must not assume the caller passed a run config.'''
  resolver = rtl.ConfigResolver()

  with pytest.raises(rtl.UnresolvedPlaceholderError) as exc:
    resolver.resolve({'run_id': '${placeholder_01}'})

  assert 'run_config' not in str(exc.value)


def test_resolve_rejects_non_dict_with_generic_message() -> None:
  '''The type error must describe the argument, not a specific config section.'''
  with pytest.raises(ValueError, match='config must be a dict'):
    rtl.ConfigResolver().resolve(['not', 'a', 'dict'])


def test_resolve_substitutes_from_the_config_itself() -> None:
  '''A placeholder resolves against a sibling key in the same dict.'''
  resolved = rtl.ConfigResolver().resolve({'a': '${b}', 'b': 'x', 'c': '${b}_${b}'})
  assert resolved == {'a': 'x', 'b': 'x', 'c': 'x_x'}


# ---------- Dry-run guarantees --------------------------------------------------


def test_dry_run_makes_no_mark_done_call(tmp_path: Path) -> None:
  '''A dry run reports DRY_SUCCESS without touching the ledger.'''
  sql_path = _write_sql(tmp_path)
  ledger = RecordingLedger()
  runner = _make_runner(dry_run=True, ledger=ledger)
  progress = rtl.ProgressTracker()

  asyncio.run(runner._run_with_retry(sql_path, 'cfg_a', 0, asyncio.Semaphore(1), progress))

  assert not ledger.mark_done_calls
  assert [row['state'] for row in progress._data.values()] == ['DRY_SUCCESS']


def test_dry_run_never_creates_the_ledger_file(tmp_path: Path) -> None:
  '''An absent ledger stays absent on a dry run.'''
  sql_path = _write_sql(tmp_path)
  db_path = tmp_path / 'state.db'
  runner = _make_runner(dry_run=True, ledger=rtl.RunLedger(db_path))
  progress = rtl.ProgressTracker()

  asyncio.run(runner._run_with_retry(sql_path, 'cfg_a', 0, asyncio.Semaphore(1), progress))

  assert not db_path.exists()


def test_orchestrator_dry_run_skips_completed_and_reports_dry_success(
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  '''Dry run reads the ledger, submits nothing and writes nothing.'''
  sql_done = _write_sql(tmp_path, 'done.sql')
  sql_pending = _write_sql(tmp_path, 'pending.sql')
  config = _resume_config()
  key = rtl.config_key(config)
  ledger = rtl.RunLedger(tmp_path / 'state.db')
  _seed(ledger, 'run-batch', key, 0, sql_done)
  _install_fake_client(monkeypatch)

  orchestrator = _make_orchestrator(
    'run-batch',
    [config],
    {0: [str(sql_done), str(sql_pending)]},
    ledger,
    dry_run=True,
  )
  assert asyncio.run(orchestrator.run()) is True

  assert orchestrator.client.queries == []
  states = {path: row['state'] for (_, path), row in orchestrator.progress._data.items()}
  assert states[str(sql_done)] == 'SKIPPED'
  assert states[str(sql_pending)] == 'DRY_SUCCESS'
  assert ledger.completed('run-batch') == {(key, 0, str(sql_done))}


def test_orchestrator_dry_run_with_absent_ledger_creates_nothing(
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  '''A dry run over an absent ledger never creates the file or writes to it.'''
  sql_path = _write_sql(tmp_path)
  db_path = tmp_path / 'state.db'
  _install_fake_client(monkeypatch)

  orchestrator = _make_orchestrator(
    'run-batch',
    [_resume_config()],
    {0: [str(sql_path)]},
    rtl.RunLedger(db_path),
    dry_run=True,
  )
  assert asyncio.run(orchestrator.run()) is True

  assert not db_path.exists()
  assert orchestrator.client.queries == []
  assert [row['state'] for row in orchestrator.progress._data.values()] == ['DRY_SUCCESS']


# ---------- Ledger failure handling ---------------------------------------------


def test_ledger_failure_is_not_retried_and_propagates(tmp_path: Path) -> None:
  '''mark_done failure shows FAILED, forgets the job and submits once.'''
  sql_path = _write_sql(tmp_path)
  client = FakeBigQueryClient()
  ledger = FailingLedger()
  runner = _make_runner(
    dry_run=False,
    client=client,
    ledger=ledger,
    max_retries=1,
    max_backoff_seconds=600,
  )
  progress = rtl.ProgressTracker()
  started = time.monotonic()

  with pytest.raises(rtl.LedgerError):
    asyncio.run(runner._run_with_retry(sql_path, 'cfg_a', 0, asyncio.Semaphore(1), progress))

  assert time.monotonic() - started < 1.0
  assert ledger.mark_done_calls == 1
  assert len(client.queries) == 1
  assert not runner._live_jobs
  assert [row['state'] for row in progress._data.values()] == ['FAILED']


def test_success_forgets_job_then_marks_done_then_reports_success(tmp_path: Path) -> None:
  '''The ledger write lands after the job is forgotten and before SUCCESS.'''
  sql_path = _write_sql(tmp_path)
  events: list[str] = []
  ledger = RecordingLedger(events)
  runner = _make_runner(
    dry_run=False,
    client=FakeBigQueryClient(),
    batch_id='run-batch',
    config_key='a' * 64,
    ledger=ledger,
  )
  forget = runner._forget_job

  def record_forget(task: t.Optional[asyncio.Task[t.Any]]) -> None:
    events.append('forget')
    forget(task)

  runner._forget_job = record_forget
  progress = rtl.ProgressTracker()
  update = progress.update

  async def record_update(
    config_label: str,
    sql_path_str: str,
    job_id: str,
    state: str,
    job: t.Any = None,
  ) -> None:
    events.append(state)
    await update(config_label, sql_path_str, job_id, state, job=job)

  progress.update = record_update
  asyncio.run(runner._run_with_retry(sql_path, 'cfg_a', 0, asyncio.Semaphore(1), progress))

  assert events == ['PENDING', 'RUNNING', 'forget', 'mark_done', 'SUCCESS']
  assert ledger.mark_done_calls == [('run-batch', 'a' * 64, 0, str(sql_path))]
  assert not runner._live_jobs


def test_ledger_error_fails_the_run(
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  '''A mark_done LedgerError reaches run() as a failed level, so main exits 1.'''
  sql_path = _write_sql(tmp_path)
  _install_fake_client(monkeypatch)

  orchestrator = _make_orchestrator(
    'run-batch',
    [_resume_config()],
    {0: [str(sql_path)]},
    FailingLedger(),
  )
  assert asyncio.run(orchestrator.run()) is False
  assert [row['state'] for row in orchestrator.progress._data.values()] == ['FAILED']


# ---------- Banner and CLI ------------------------------------------------------


def test_print_run_banner_prints_run_id_and_database_path(tmp_path: Path) -> None:
  '''The banner shows the batch ID and the ledger path before config load.'''
  console = _RecordingConsole()
  db_path = tmp_path / 'config.state.db'

  rtl.print_run_banner(console, 'run-abc', db_path, dry_run=False)

  assert len(console.printed) == 1
  args, _ = console.printed[0]
  panel = args[0]
  assert panel.title == 'RUN ID'
  assert panel.renderable.plain == f'run-abc\n{db_path}'


def test_print_run_banner_marks_a_dry_run(tmp_path: Path) -> None:
  '''A dry run is announced in the banner body.'''
  console = _RecordingConsole()
  db_path = tmp_path / 'config.state.db'

  rtl.print_run_banner(console, 'run-abc', db_path, dry_run=True)

  args, _ = console.printed[0]
  assert args[0].renderable.plain == f'run-abc\n{db_path}\nDRY RUN'


def test_parse_cli_defaults_run_id_to_none(monkeypatch: pytest.MonkeyPatch) -> None:
  '''Without --run_id a fresh batch ID is generated later.'''
  monkeypatch.setattr(sys, 'argv', ['run_etl_in_levels.py', '--all_configs', 'config.yml'])

  assert rtl.parse_cli().run_id is None


def test_parse_cli_passes_run_id_through(monkeypatch: pytest.MonkeyPatch) -> None:
  '''--run_id is optional and reaches the batch ID resolver unchanged.'''
  monkeypatch.setattr(
    sys,
    'argv',
    ['run_etl_in_levels.py', '--all_configs', 'config.yml', '--run_id', 'run-abc'],
  )

  assert rtl.parse_cli().run_id == 'run-abc'


def test_main_prints_the_banner_before_loading_the_config(
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  '''main() announces the batch before it touches the config file.'''
  console = _RecordingConsole()

  def _fake_load_config(unused_path: Path) -> t.Dict[str, t.Any]:
    assert len(console.printed) == 1, 'the banner must print before the config is loaded'
    raise StopMain()

  monkeypatch.setattr(rtl, 'Console', lambda: console)
  monkeypatch.setattr(rtl, 'load_config', _fake_load_config)
  monkeypatch.setattr(
    sys,
    'argv',
    ['run_etl_in_levels.py', '--all_configs', str(tmp_path / 'config.yml')],
  )

  with pytest.raises(StopMain):
    asyncio.run(rtl.main())

  args, _ = console.printed[0]
  assert args[0].renderable.plain.split('\n')[1] == str(tmp_path / 'config.state.db')


def test_main_exits_one_on_an_invalid_run_id(monkeypatch: pytest.MonkeyPatch) -> None:
  '''An invalid --run_id is refused before any config is loaded.'''
  monkeypatch.setattr(
    sys,
    'argv',
    ['run_etl_in_levels.py', '--all_configs', 'config.yml', '--run_id', 'bad id'],
  )

  with pytest.raises(SystemExit) as exc:
    asyncio.run(rtl.main())

  assert exc.value.code == 1


# ---------- Annotation hygiene --------------------------------------------------


def test_wait_until_in_the_past_returns_immediately() -> None:
  '''A scheduled time already elapsed must run now, not wait a full day.'''
  past = datetime.now(timezone.utc) - timedelta(hours=1)
  started = time.monotonic()
  asyncio.run(rtl.wait_until(past))
  assert time.monotonic() - started < 1.0


def test_wait_until_target_delegates_to_the_module_helper() -> None:
  '''The runner method must delegate to the one scheduling implementation.'''
  runner = _make_runner(dry_run=True)
  past = datetime.now(timezone.utc) - timedelta(hours=1)
  started = time.monotonic()
  asyncio.run(runner._wait_until_target(past))
  assert time.monotonic() - started < 1.0


def test_typing_names_used_in_annotations_are_imported() -> None:
  '''Every name an annotation references must actually be in scope.

  With ``from __future__ import annotations`` the hints are strings, so a
  missing import only surfaces when something resolves them -- which is exactly
  what a type checker does.
  '''
  hints = t.get_type_hints(rtl.BQRunner.__init__)
  assert hints['universal_time'] is not None

  hints = t.get_type_hints(rtl.ConfigResolver._resolve_structure)
  assert hints['visited'] is not None

  hints = t.get_type_hints(rtl.ConfigResolver._validate_no_placeholders)
  assert hints['data'] is not None
