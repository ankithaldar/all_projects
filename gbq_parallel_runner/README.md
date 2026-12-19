# BigQuery Parallel Runner

Runs a set of BigQuery SQL scripts as a staged, parallel ETL. The scripts are
grouped into dependency **levels**, and a level runs only after the previous one
has finished successfully. Within a level, every SQL file runs against every
**run configuration**, each as its own BigQuery job, while a live table on stdout
shows state, bytes processed, slot milliseconds and runtime.

Every invocation has a **batch ID**: generated automatically or supplied with
`--run_id` to resume an earlier run. It is printed in a banner before the config
is loaded. A small SQLite ledger beside the config records finished jobs, so
re-running the same batch ID skips what already completed.

The point of the shape is that you describe *what* has to happen in one config
file and *which* slices you want it for as a list of overrides, and the runner
handles the ordering, the concurrency, the retries and the scheduling.

## What is in this folder

| File | Role |
|---|---|
| `run_etl_in_levels.py` | The entire engine. Single file, no local package to install. |
| `config.yml` | The config contract: base config, run configs, level → SQL map. A template with empty values that you fill in. |
| `run_etl.ipynb` | Driver notebook: installs deps, contains a commented-out auth command you must uncomment, then invokes the script. |
| `requirements.txt` | `google-cloud-bigquery`, `PyYAML`, `structlog`, `rich`. |
| `test_gbq_parallel_runner.py` | Regression tests; third-party deps are stubbed. |
| `sqls/` | The SQL to run: `drops.sql` and `etl.sql`, wired into `sql_level_maps`. |
| `<config-stem>.state.db` | Generated resume ledger, created on the first completed job. Gitignored, not committed. |

`run_etl_in_levels.py` is the whole implementation — there is no module layout to
learn. Read it top to bottom and you have seen the tool: types, logging,
`Config`/`deep_merge`/`ConfigResolver`, batch ID and ledger helpers, placeholder
validation, `BQRunner`, `ProgressTracker`, `Orchestrator`, CLI.

Three identifiers are easy to confuse:

- **Batch ID** — the value of `--run_id`, or its generated default. It groups one
  invocation's ledger rows. It appears in the banner and the resume log, and is
  **not** part of BigQuery job IDs.
- **Run-ID** — the per-run-config `run_id` value (in the shipped config composed
  from `${...}` placeholders). It labels progress-table rows and appears in
  BigQuery job IDs.
- **`config_key`** — the SHA-256 identity hash of one resolved run config. It is
  the resume key, truncated to 12 hex characters in the resume log.

## The config file

`config.yml` has exactly three top-level keys, and all three are required. The
shipped file is a template with empty strings and placeholder text; the shape
is:

```yaml
base_config:      # things that never change
  billing_project: my-billing-project
  project_id:      my-source-project
  dataset_id:      my_dataset
  max_concurrency: 6
  max_retries: 3
  max_backoff_seconds: 30

sql_level_maps:   # dependency order: integer level -> SQL files
  0:
    - sqls/drops.sql
  1:
    - sqls/etl.sql
  2:
    - sqls/drops.sql

run_configs:      # one entry per parallel ETL run
  - scheduled_time: "2026-01-01T02:00:00Z"
    run_id: run_alpha
    key_01: alpha
    key_02: 2026-01-01
  - scheduled_time: "2026-01-01T02:00:00Z"
    run_id: run_beta
    key_01: beta
    key_02: 2026-01-01
```

### `base_config`

Everything shared by all runs: the billing project queries are charged to, the
source `project_id` and target `dataset_id`, and the retry and concurrency
defaults. It may itself contain `${...}` placeholders, which are resolved
against the merged config. The shipped file leaves `billing_project`,
`project_id` and `dataset_id` as empty strings, so sample SQL only produces
valid table references after you fill them in.

### `run_configs`

A **list**, and that is what makes the runner parallel. Each entry is a dict of
overrides layered on top of `base_config` via a deep merge. Dicts merge
recursively; lists are **concatenated**, not replaced; a `null` override is
ignored. With two run configs and two SQL files in a level, four jobs are
submitted for that level; how many run at once is capped (see *Concurrency*).

Every run config may carry its own `scheduled_time`. That is the hook for the
common pattern of "rebuild every region from yesterday's data, each a few hours
apart" — you list the times, and the runner waits for each one independently.

`scheduled_time` is an ISO 8601 string, `YYYY-MM-DDTHH:MM:SSZ`. A time with no
timezone offset is assumed UTC. If the time has already passed, the runner logs
a warning and runs immediately rather than waiting or skipping. The value is
parsed only when it is a string; a YAML-parsed date/datetime passes through
unchanged.

### `sql_level_maps`

An integer level → list of SQL paths, resolved relative to the current working
directory. Levels are executed in ascending numeric order and the whole run
stops at the first level that fails: level *N+1* never starts if any job in level
*N* failed, because the level below it usually built the tables the next one
consumes. The example above is `drops.sql` → `etl.sql` → `drops.sql`: clear the
target, build it, drop the staging tables.

**Level keys must be integers.** `completed()` reads the stored `level` back as
an `int`, while the skip check compares it to the raw level-map key; a string
key such as `"0"` therefore never matches a stored row and the job runs again.
Unquoted YAML keys (`0:`) are integers.

### Placeholders

There are two placeholder styles, and they are not interchangeable.

- **`${var}` in the YAML.** Resolved by `ConfigResolver` against the merged
  config itself, treated as a flat namespace. Every placeholder must resolve to
  a string. The resolver iterates until the value stops changing (max 10 passes
  per value) and raises on anything unresolved, before any job is submitted.
  The classic use is composing an id from parts, e.g.
  `run_id: '${placeholder_01}_${placeholder_n}'`. The shipped config's `run_id`
  template references placeholder names its `run_configs` do not define, so it
  is a template to edit, not a ready-to-run value.

- **`{var}` in the SQL.** Plain `str.format`, resolved from the same merged
  config. So `sqls/etl.sql` containing

  ```sql
  SELECT * FROM `{project_id}.{dataset_id}.source`
  WHERE dt = '{key_02}' AND region = '{key_01}'
  ```

  gets `project_id`, `dataset_id`, `key_01` and `key_02` substituted per run.

  **Every key a SQL file references must exist in the config**, or validation
  exits 1 before anything is submitted. And **literal braces do not work** —
  the scanner is a plain regex for "brace, word, brace", so `{{foo}}` matches
  `foo` exactly like `{foo}` does, and `str.format` then escapes it into the
  literal text `{foo}` rather than substituting anything. There is no working
  escape: a file needing a literal `{` or `}` cannot use this runner as written.
  Keep brace-shaped text, including brace-shaped examples in SQL comments, out
  of the file.

Before anything is submitted, every SQL file referenced by the level map is read
and its placeholders are checked against each run config. A missing key logs
every offending file and placeholder and exits `1`. This validation is what
makes `--dry_run` cheap: config errors cost no BigQuery slots.

## Running it from bash

```bash
pip install -r requirements.txt
gcloud auth login --update-adc --no-launch-browser

python run_etl_in_levels.py --all_configs config.yml
```

The flags:

| Flag | Meaning |
|---|---|
| `--all_configs PATH` | **Required.** Path to the YAML config. |
| `--dry_run` | Validate config and placeholders, submit nothing, write no ledger row. |
| `--max-concurrency N` | Intended per-level cap; in practice ignored whenever run configs exist (see Known rough edges). |
| `--time_set "ISO8601"` | Wait until this time to start the whole run. |
| `--run_id VALUE` | Batch ID to resume; a fresh ID is generated when omitted. |

`--dry_run` is the one to use first on any new config. It runs the identical
resolution and validation path, then sleeps 100 ms per job instead of submitting
it, marks each one `DRY_SUCCESS` in the progress table, and shows `SKIPPED` for
any pair already in the ledger. It never calls the BigQuery query API and never
writes to the ledger.

`--time_set` is the global counterpart of a run config's `scheduled_time` and is
useful for "start the whole thing at 02:00": it sleeps in five-second chunks so
it stays responsive to Ctrl-C, then hands over to normal execution.

The process exits `0` if every level succeeded, and `1` on any failed job,
validation error, invalid `--run_id`, ledger error, or shutdown.

## Batch IDs and the resume ledger

### Batch ID

If `--run_id` is omitted, the runner generates
`run-YYYYMMDDTHHMMSSZ-xxxxxx` (UTC timestamp + six random hex digits). A
supplied value is **trimmed**, then must match `[A-Za-z0-9._:-]{1,64}`; anything
else (empty, embedded whitespace or newline, control characters, other
characters, more than 64 characters) is a `ConfigurationError` and exits `1`.
The banner is printed before the config is loaded and shows the batch ID, the
ledger path, and `DRY RUN` when `--dry_run` is set.

```bash
# Fresh batch: an ID is generated and shown in the banner.
python run_etl_in_levels.py --all_configs config.yml

# Resume / continue a named batch (same ID -> completed jobs are skipped).
python run_etl_in_levels.py --all_configs config.yml --run_id nightly-2026-01-01

# A leading dash must be attached with '=' (argparse would read it as a flag).
python run_etl_in_levels.py --all_configs config.yml --run_id=-batch-1
```

### Ledger file

The ledger path is `<config-stem>.state.db` beside `--all_configs`: with
`config.yml` that is `config.state.db`. It is created by the first successful
job's `mark_done` call — not at startup, and not by a dry run. `*.db` and
`*.db-*` are gitignored, so the ledger stays out of commits.

- Rename the config file and you get a new ledger path; the old rows are not
  consulted. Delete the ledger file to reset a batch completely.
- The config's directory must be writable on a real (non-dry) run, because
  `mark_done` opens/creates the SQLite file there.
- Use one invocation per ledger at a time. Concurrent processes sharing one DB
  are out of scope; a lock or busy timeout surfaces as a loud `LedgerError`,
  never as a silently skipped write.
- A dry run creates nothing when the file is absent: the missing-file path
  returns an empty set without connecting, so no DB file, DDL or DML appears.
  This assumes no other process deletes the DB path between that check and the
  open. Opening an **existing** DB may perform normal SQLite hot-journal
  recovery writes; no DDL/DML of the `completed_jobs` table is issued.

Schema — one table, five columns, composite primary key:

| Column | Type |
|---|---|
| `run_id` | `TEXT NOT NULL` (batch ID) |
| `config_key` | `TEXT NOT NULL` (config identity hash) |
| `level` | `INTEGER NOT NULL` |
| `sql_path` | `TEXT NOT NULL` |
| `completed_at` | `TEXT NOT NULL` (UTC ISO-8601, second precision) |

`PRIMARY KEY (run_id, config_key, level, sql_path)`; inserts use
`INSERT OR IGNORE`, so recording the same job twice is harmless.

### Config identity

`config_key` is the SHA-256 of the *resolved* run config's canonical JSON:
`json.dumps(..., sort_keys=True, separators=(',', ':'), ensure_ascii=True,
default=str)`. Key order and whitespace do not matter; value changes do.

The contract: mapping keys must be strings and values must be JSON
scalars/lists/dicts. YAML `date`, `datetime` and `bytes` scalars are supported
via `default=str`. `!!set` values and non-string keys are unsupported and not
handled cleanly. `default=str` also means an unquoted YAML date and its quoted
string form (e.g. `2026-01-01` and `"2026-01-01"`) serialize identically and
share an identity.

Any edit that changes the canonical JSON — for example `max_retries` or a
`scheduled_time` string — gives that config a new key, so it runs again even
under the same batch ID. The keys are computed once in `Orchestrator.__init__`,
before any level converts a string `scheduled_time` to a datetime. Note that
`_run_level` mutates its input config dicts in place when it does that
conversion; each CLI invocation resolves fresh config dicts, so this is
pre-existing behaviour rather than a resume feature.

`sql_level_maps` is **not** part of the identity: adding a level/SQL file runs
the new work (no ledger row exists), while removing one leaves its old rows in
the ledger. Two byte-identical run configs share a key and therefore the same
ledger rows. The resume/fresh log line shows the batch ID, the number of
`completed` rows for that batch (which can exceed this batch's job count after
a level-map edit), the total job count, and the sorted distinct `config_key[:12]`
prefixes, so an identity change is visible.

### Resume rules

- A job is skipped only when its `(config_key, level, str(sql_path))` triple is
  already recorded for this batch ID. Skipped jobs show `SKIPPED` in the
  progress table. A level with nothing left to run succeeds without submitting
  anything.
- Failed or never-run pairs run again; the level gate is unchanged.
- Level-map entries are converted with `str(Path(entry))`, so the stored path is
  the normalized relative string from the config, not an absolute path. Run
  from the same working directory (normally the config's directory) so both
  `--all_configs` and those SQL paths resolve the same as before.
- Success is recorded after `job.result()` returns and before the row turns
  `SUCCESS`. A crash in that window re-runs the job on resume — **at-least-once**
  delivery, not exactly-once.
- The ledger stores paths, not SQL content: there is no SQL-hash drift check.
  If you change a SQL file, use a **new `--run_id`** or the old path will be
  skipped.
- To list recorded batch IDs (there is no `--list-runs` flag):

  ```bash
  sqlite3 config.state.db "SELECT DISTINCT run_id FROM completed_jobs ORDER BY run_id;"
  ```

- Non-goals: no CLI to list or prune runs (delete the DB file instead), no
  BigQuery job reconciliation, no multi-writer/concurrent-process support, and
  no batch `--run_id` in BigQuery job IDs.

### Ledger failures and retries

`_run_with_retry` loops until success or `max_retries`
(`int(cfg.get('max_retries', 20))`; the shipped config sets 3), with backoff
`min(2 ** attempt, max_backoff_seconds)` — 1 s, 2 s, 4 s … capped at 30 s in the
shipped config. Each attempt gets a fresh job ID,
`bq_parallel_run__{run_id}__{sql_stem}__{level}__{epoch_ms}`, where `run_id` is
the per-run-config label, not the batch ID. On exhaustion the exception is
re-raised, the row is `FAILED`, the level fails, later levels do not start, and
the process exits `1`.

A ledger error is **not** a transient job failure: on `LedgerError` the job is
forgotten, the row is marked `FAILED`, and the exception propagates with one
attempt, no backoff, no retry and no re-submit. If the failure is in the initial
ledger read, `main` catches it and exits `1`; otherwise the failed task makes
`run()` return `False` and `main` exits `1`. All other exceptions keep the
original wide retry behaviour.

## Running it from the notebook

`run_etl.ipynb` is a thin wrapper over the same script, meant for a Colab or
local Jupyter session where you are iterating on the config and would rather not
leave the browser. It has seven cells; only one does real work:

1. **Markdown** — "# Pip Install Requirements".
2. **`%%time` install cell** — `pip install --upgrade pip`, then
   `pip install -r requirements.txt`, then `pip cache purge`.
3. **`%load_ext autoreload` / `%autoreload 2`** — so edits to the script are
   picked up without restarting the kernel. This is the reason to use the
   notebook at all: you can change the retry logic and re-run without a reload.
4. **Auth** — a commented-out `gcloud auth login --update-adc --no-launch-browser`.
   Uncomment and run it once per session. On Colab you would use
   `auth.authenticate_user()` instead; anywhere with
   `GOOGLE_APPLICATION_CREDENTIALS` set in the environment, do nothing.
5. **Markdown** — "Define config files": notes that `config.yml` holds the
   non-changing parameters such as project_id, dataset_id and the SQL levels.
6. **`%%bash` run cell** — the actual invocation:

   ```bash
   python run_etl_in_levels.py \
     --all_configs config.yml \
     --max-concurrency 100
   ```

7. **Markdown** — the same commands as a copy-pasteable bash block, with
   `--max-concurrency 25`.

Both runnable/markdown examples reference `config.yml`, which is the file
committed here. The `%%bash` cell runs with the notebook's directory as the
working directory, so `--all_configs config.yml` and the `sqls/` paths in
`sql_level_maps` are resolved relative to the notebook, not to wherever you
launched Jupyter. The `rich` live table renders fine inside a standard Jupyter
cell but not as a `%%bash` output cell the way it does in a terminal; if you see
no progress table, check the structlog lines for
'Resuming run'/'Starting fresh run', 'Starting level N', 'Job failed' (WARNING)
and 'Level task failed' (ERROR); per-job state transitions appear only in the
live table.

## Concurrency

Two limits stack:

- **Per level**, `max_concurrency` jobs. In code this resolves as
  `len(run_cfgs) or args.max_concurrency or int(base_cfg.get('max_concurrency', 3))`
  — the number of run configs first, then the `--max-concurrency` flag, then
  `base_config.max_concurrency`, then 3.
- **Globally**, a single semaphore of 10 shared across all levels and all run
  configs, hardcoded in `Orchestrator.__init__`.

Each job reads its SQL, interpolates placeholders, optionally waits for its
`scheduled_time` **before** acquiring a semaphore, so a run scheduled for 09:00
does not occupy a concurrency slot for the three hours before it fires. Then it
submits through the blocking BigQuery client pushed onto a worker thread with
`asyncio.to_thread` — that is the entire concurrency mechanism, since the SDK
has no async API. One `asyncio` event loop drives all the waiting and all the
retries.

## The progress table

`ProgressTracker` holds one row per `(run_id, sql_path)` pair behind an
`asyncio.Lock` and renders it once a second through `rich.Live`:

| Level | Run-ID | SQL File | Job ID | State | Bytes | Slot ms | Runtime s |
|---|---|---|---|---|---|---|---|

`Run-ID` is the per-run-config label, not the batch ID. `Bytes` is
`total_bytes_processed`, `Slot ms` is `slot_millis`. Every terminal state
renders, including `SKIPPED` from resume, `DRY_SUCCESS` from `--dry_run`, and
`FAILED` after retries are exhausted (job ID `-` for `SKIPPED`). Rows are sorted
by SQL file then run id, so the same script across all your slices sits
together, which makes it easy to eyeball whether one region is lagging the rest.

## Shutting down

`SIGINT` and `SIGTERM` install handlers that set a shutdown flag, then cancel
every outstanding asyncio task *and* every BigQuery job those tasks submitted —
the runner tracks its live jobs for exactly this reason, because a cancelled
asyncio task still leaves the job running and billing on the BigQuery side.
Results are gathered and the process exits `1`. If you hit Ctrl-C mid-run you get
a clean stop and a non-zero exit code rather than a stack trace.

## Known rough edges

These are live in the code, not hypothetical:

- **`--max-concurrency` is mostly ignored.** `max_concurrency` is resolved as
  `len(run_cfgs) or args.max_concurrency or base_config.max_concurrency`, so
  whenever there is at least one run config the CLI flag and the config value
  are both discarded and you get one job per run config instead. `--max-concurrency
  100` in the notebook cell therefore does not do what it looks like.
- **The global concurrency cap is hardcoded** — currently 10 — inside
  `Orchestrator.__init__`, and is separate from the per-level cap. So no matter
  what you pass to `--max-concurrency`, more than 10 jobs never run at once.
- **Progress rows have no level.** The key is `(run_id, sql_path)`, so the same
  SQL at two levels shares one row: with the shipped map, `drops.sql` at level 2
  overwrites the level-0 row. The `Level` column is also never populated and
  always renders blank.
- **Ctrl-C cancels the BigQuery jobs, but only the ones still tracked.** The
  runner registers a job when it submits it and forgets it once it succeeds, so
  shutdown cancels live jobs; a job whose retries were exhausted has already
  been forgotten and is cancelled by no one. That case ends the run anyway, so
  it rarely bites.
- **Literal braces cannot be escaped.** `collect_placeholders` matches the inner
  `{foo}` of `{{foo}}` too, so an escape both demands a config key you never
  meant to supply and still comes out as literal `{foo}` after `str.format`. The
  sample SQL in `sqls/` therefore avoids literal braces entirely, comments
  included.
- **`sql_level_maps` runs `drops.sql` at level 2 as well as level 0**, which drops
  the table `etl.sql` just built. Point level 2 at a different file if you want
  the result kept.
- **`project_id` and `dataset_id` ship as empty strings**, and the `run_id`
  template's `${...}` names are not defined by the sample `run_configs`. The
  shipped config is a template you must edit before a real run.
- **The retry loop catches `Exception` broadly.** Transient BigQuery, network
  and quota errors all arrive as different types and retrying on any of them is
  the point, so the catch is deliberately wide and carries a `pylint: disable`
  rather than a narrower type list. The cost is that a genuine bug — a bad key
  name, say — is retried `max_retries` times before surfacing. A `LedgerError`
  is the one exception that deliberately bypasses the retry loop.

## Linting and tests

```bash
pylint --rcfile=../.pylintrc run_etl_in_levels.py   # 10.00/10
python -m pytest test_gbq_parallel_runner.py        # 63 passed
```

`test_gbq_parallel_runner.py` covers retry exhaustion, the no-retry `LedgerError`
path, job cancellation, scheduling, `ConfigResolver` placeholder resolution, and
the batch/ledger paths: batch ID generation and validation, canonical JSON and
config identity, ledger schema and read/write error taxonomy, resume skipping
and level gating, dry run (no query, no ledger write), banner printing, CLI
passthrough and exit codes. The third-party dependencies are stubbed in the test
module, so it runs without google-cloud-bigquery, PyYAML, structlog or rich
installed.

## Dependencies

```
google-cloud-bigquery   # the blocking client, run on worker threads
PyYAML                  # config loading
structlog               # structured logging
rich                    # live progress table and the run-ID banner
```

Python 3.10+, which is what the module's docstring asks for. The type hints
themselves are all lazy (`from __future__ import annotations`), so nothing is
evaluated at import time.
