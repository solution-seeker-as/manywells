"""
Copyright (C) 2024 Solution Seeker AS
Licensed under the PolyForm Noncommercial License 1.0.0 (see LICENSE).
Commercial use requires a license from Solution Seeker AS.

Created 10 November 2026
Bjarne Grimstad, bjarne.grimstad@solutionseeker.no

The run of the v2 generator over many wells (specs/sampling.md, SMP-109 and SMP-110): a dataset of n wells has a
quota of wells in each stratum, the tail and the core's three well types (quotas), and each stratum's wells, the draw
indices k = 0, 1, 2, ... whose labels put them in it (draws._stratum), are generated in draw order
(generate.generate_sol2_well or generate_nsol2_well) until its quota of accepted wells is known, one task per well in
a pool of processes. A well of a stratum whose quota is known is not generated. The same function runs a pilot of a
hundred wells and a dataset of 10,000.

Each stratum's wells are run in chunks of CHUNK: its chunk C holds its wells C * CHUNK to (C + 1) * CHUNK - 1. A
well's result is kept in RUN/wells/kK.pkl as soon as it is solved, so that a stopped run loses only the wells in
progress; once every well of a chunk is solved, the chunk's results go to one file, RUN/chunks/chunk-S-C.pkl for
stratum S, written to a temporary name and renamed, and the wells' files are removed. A chunk file holds two pickles:
its header (the run's settings, the stratum, the chunk, its draw indices, each well's outcome and the CPU time), then
the list of its wells' results in draw order. RUN/settings.json holds the run's settings: the dataset, its release
label and seed, the configuration, the grid, the backend, the limits, the floor and the best rate's lift-gas rates,
scan points and water cut, the slots per well, the strata, the chunk size, the folder of tables, the lock file's hash,
the environment (the versions of Python, numpy and scipy, which decide a gas well's last digits) and the code's record
(datasets.v2.code_record). A restart checks them, and stops on any difference, so that every chunk of a run is made by
the same code with the same settings in the same environment; a well's own file holds their hash, so that a file kept
from another run's settings is refused too. The assembly takes the dataset's records from them (assemble.write_dataset).

A crash of a well's generation, an exception or a panic of the Rust core that the generation does not catch, is
logged as the well's outcome, `crash`, with its traceback, and the run carries on. Each result records its wall time
`seconds` and its CPU time `cpu_seconds`.

A pool's processes may each be capped (memory_cap, bytes of address space), below the cap of the process that runs
the pool. With OMP_NUM_THREADS=1 a well takes about 0.5 GB of address space at its peak and a table well 1.6 GB (on
one process, and the same in the pool; 2026-11-10); without it numpy's OpenBLAS starts a thread per core, which adds
about 1.9 GB more. A well that runs out of memory at its process's cap (a MemoryError) depends on the process, not
on its draws, so it is no outcome: it is not kept, and once the other wells of its batch are done it is solved again
in a fresh process of its own, up to MEMORY_RETRIES times; if it runs out of memory there too, the run stops with
OutOfMemory, which names the well, and a rerun resumes from it.

A table well takes its table from the folder that table_wells.py and table_build.py made for the dataset and seed;
the run runs no chunk beyond the draw indices that the folder covers (its wells.json's `wells_range`), since a table
well there would have no table, and returns incomplete, with the draw indices it needs, so that the tables are
extended first. A folder covers every stratum's wells in its range, so the table wells of a stratum whose quota is
known before the range's end are built and not used. It starts only where the build is complete, every table well of
wells.json with its manifest, and it stops with TableMismatch where the folder's record of a well or the well's GOR
axis is not what the run's draws give (generate._table), as after a rule changed since the build: such a folder is
built again, not used. Without a folder of tables every table well is `table_failed`.

From the repository root, with the sandbox off (the pool needs Unix sockets), each process capped:

    (ulimit -v 3000000; OMP_NUM_THREADS=1 .venv/bin/python -c "from manywells.sampling.v2.run import run; \\
        run('sol', 100, 'OUT/run', seed=2026, processes=6, tables='OUT/tables')")

scripts/data_generation/v2/generate_dataset.py runs the whole pipeline: the tables, the run and the assembly.
"""

import collections
import hashlib
import heapq
import json
import math
import multiprocessing
import pickle
import re
import resource
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from manywells.configurations import V2
from manywells.datasets.v2 import _DATASETS, _RELEASE, _environment_record, _lock_hash, code_record
from manywells.sampling.v2 import generate
from manywells.sampling.v2.draws import _P_WELL_TYPE, _STRATA, _WELL_TYPES, _stratum
from manywells.sampling.v2.life import _WLR_MAX
from manywells.sampling.v2.mapping import _N_CELLS
from manywells.sampling.v2.tables import TableMismatch

CHUNK = 100  # A stratum's wells per chunk  # spec: SMP-110
_TAIL_QUOTA = 0.15  # The tail wells' share of a dataset's wells  # spec: SMP-53
_GENERATE = {'sol': generate.generate_sol2_well, 'nsol': generate.generate_nsol2_well}
_FIRST_RATE = 1.0  # The share of wells accepted that a run assumes for a stratum without chunks: no overshoot
_LEAST_RATE = 0.05  # The least share it plans with
_TABLES_MARGIN = 1.1  # The draw indices a run asks tables for: a tenth more wells than its rates give
_TASKS_PER_PROCESS = 100  # The wells per process of a pool, which is then renewed, so that no leak grows over a run
_MEMORY_RETRIES = 2  # The fresh processes in which a well that ran out of memory is solved again


class SettingsMismatch(ValueError):
    """A run's folder holds the chunks of another run: other settings or another code."""


class OutOfMemory(RuntimeError):
    """A well ran out of memory at its process's cap, in the run's pool and in every fresh process it was given."""


# --- One well ---------------------------------------------------------------------------------------------------------
def _run_well(kind: str, seed: int, k: int, tables=None) -> dict:  # spec: SMP-110
    """
    Well k's result (generate's module docstring), with `seconds` its wall time and `cpu_seconds` its CPU time. A
    crash of the generation, an exception or a panic of the Rust core, is the well's outcome, `crash`, with the
    traceback as its error. A MemoryError is not: it is raised, and the run solves the well again.

    :param kind: 'sol' or 'nsol'
    :param seed: The dataset's seed
    :param k: The well's draw index
    :param tables: The folder of the dataset's tables, or None
    """
    t0, cpu0 = time.perf_counter(), time.process_time()
    try:
        res = _GENERATE[kind](seed, k, tables)
    except (MemoryError, TableMismatch):
        raise  # The process's, or the folder of tables': not the well's
    except BaseException as e:  # noqa: BLE001 - a crash is logged as the well's outcome, and the run carries on
        if not (isinstance(e, Exception) or generate._is_panic(e)):
            raise  # An interrupt or an exit stops the run
        info = generate._info(k, outcome='crash', error=_publishable(traceback.format_exc())[-2000:])
        if kind == 'nsol':
            info.update(generate._nsol_info())
        res = dict(well=None, stations=None, table=None, nsol=None, info=info, samples=[], log=[])
    res['seconds'], res['cpu_seconds'] = time.perf_counter() - t0, time.process_time() - cpu0
    return res


_FRAME = re.compile(r'File "([^"]+)"')  # A traceback's frame, which names its file
_LIBRARY = re.compile(r'/(lib/python3\.\d+/.*)$')  # A file of the interpreter's own library


def _source_path(path: str) -> str:
    """A file's path from the project's root (src/manywells/..., scripts/...) or from its library's folder
    (site-packages/..., lib/python3.x/...), or its name where it lies in none of them."""
    rooted = '/' + path  # So that a path already written from its root keeps it
    for anchor in ('/src/manywells/', '/site-packages/', '/scripts/'):
        if (i := rooted.rfind(anchor)) >= 0:
            return rooted[i + 1 :]
    library = _LIBRARY.search(rooted)
    return library.group(1) if library else Path(path).name


def _publishable(text):  # spec: SMP-110
    """text, a traceback say, with no local path, so that it can be published: each frame names its file by
    _source_path, and the home directory's path anywhere else is written as ~."""
    if text is None:
        return None
    return _FRAME.sub(lambda m: f'File "{_source_path(m.group(1))}"', text).replace(str(Path.home()), '~')


def _dump(obj, path, *more):
    """obj (and the objects more) pickled to path, through a temporary name, so that a stopped write leaves no file."""
    tmp = Path(str(path) + '.tmp')
    with open(tmp, 'wb') as f:
        for o in (obj, *more):
            pickle.dump(o, f, protocol=pickle.HIGHEST_PROTOCOL)
    tmp.rename(path)


def _load(path):
    with open(path, 'rb') as f:
        return pickle.load(f)


def _well_path(run_dir, k) -> Path:
    return Path(run_dir) / 'wells' / f'k{k:06d}.pkl'


def _settings_hash(settings) -> str:
    """The SHA-256 of a run's settings, which each well's own file holds."""
    return hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()


def _task(task) -> tuple:
    """A pool's task: well k's result, solved, or read from its file where a stopped run with the same settings left
    it. Returns (k, its outcome, its wall time (s), whether it was read); the outcome is None, and nothing is kept,
    where the well ran out of memory."""
    kind, seed, k, run_dir, tables, settings_hash = task
    path = _well_path(run_dir, k)
    if path.exists():
        res = _load(path)
        if res.get('settings_sha256') != settings_hash:
            raise SettingsMismatch(f"{path} was made with other settings than the run's: remove it, or run with them")
        return k, res['info']['outcome'], res['seconds'], True
    t0 = time.perf_counter()
    try:
        res = _run_well(kind, seed, k, tables)
    except MemoryError:
        return k, None, time.perf_counter() - t0, False
    _dump(dict(res, settings_sha256=settings_hash), path)
    return k, res['info']['outcome'], res['seconds'], False


def _fresh(task, memory_cap) -> tuple:
    """_task in a fresh process of its own, capped at memory_cap bytes, which ends with it."""
    ctx = multiprocessing.get_context('forkserver')
    with ProcessPoolExecutor(1, mp_context=ctx, initializer=_cap, initargs=(memory_cap,), max_tasks_per_child=1) as p:
        return p.submit(_task, task).result()


def _retry(task, memory_cap, log) -> tuple:
    """A well that ran out of memory, solved again in fresh processes (_fresh), up to MEMORY_RETRIES times. Returns
    _task's result; raises OutOfMemory if the well runs out of memory every time."""
    k = task[2]
    for i in range(_MEMORY_RETRIES):
        log(f'well {k}: out of memory; solved again in a fresh process ({i + 1} of {_MEMORY_RETRIES})')
        out = _fresh(task, memory_cap)
        if out[1] is not None:
            return out
    cap = 'no cap' if memory_cap is None else f'a cap of {memory_cap / 1e9:.2f} GB'
    raise OutOfMemory(
        f'well {k} ran out of memory, with {cap}, in the pool and in {_MEMORY_RETRIES} fresh processes: it is not '
        f'kept. Raise the cap, or free memory, and run again: the run resumes from it.'
    )


# --- Settings and chunks ----------------------------------------------------------------------------------------------
def _run_settings(kind: str, seed: int, tables=None, chunk_size: int = CHUNK) -> dict:  # spec: SMP-110
    """The settings that a run's chunks share (the module's docstring), as they read back from JSON."""
    if kind not in _GENERATE:
        raise ValueError(f"kind must be 'sol' or 'nsol', got {kind!r}")
    settings = dict(
        dataset=_DATASETS[kind],
        release=_RELEASE,
        kind=kind,
        seed=seed,
        configuration=V2,
        n_cells=_N_CELLS,
        backend='rust',
        n_slots=generate._N_SLOTS,
        limits=dict(
            slot=generate._SLOT_LIMIT,
            redraws=generate._REDRAW_LIMIT,
            solver_failures=generate._SOLVER_FAILURE_LIMIT,
            dead_dates=generate._DEAD_DATE_LIMIT if kind == 'nsol' else None,
        ),
        floor=generate._FLOOR,
        floor_margin=generate._FLOOR_MARGIN,
        start_hurdle=generate._START_HURDLE,
        lift_fractions=list(generate._BEST_RATE_LIFT),
        scan_points=generate._N_SCAN if kind == 'nsol' else None,
        wlr_max=_WLR_MAX,
        strata=list(_STRATA),
        chunk_size=chunk_size,
        tables=None if tables is None else str(Path(tables).resolve()),
        lock_sha256=_lock_hash(),
        environment=_environment_record(),
        code=code_record(),
    )
    return json.loads(json.dumps(settings))


def _check_settings(run_dir, settings):
    """Writes RUN/settings.json, or checks that the run's folder holds a run with these settings."""
    path = Path(run_dir) / 'settings.json'
    if not path.exists():
        path.write_text(json.dumps(settings, indent=1))
        return
    old = json.loads(path.read_text())
    if old != settings:
        diff = sorted(key for key in set(old) | set(settings) if old.get(key) != settings.get(key))
        raise SettingsMismatch(f'{run_dir} holds a run with other settings: {", ".join(diff)} differ')


def _quotas(n_wells: int) -> dict:  # spec: SMP-53, SMP-54, SMP-110
    """A dataset's wells by stratum, {stratum: wells}: the tail's TAIL_QUOTA of the n_wells, and the rest by the core's
    well types' shares (SMP-54); each is rounded down, and the wells left go to the largest remainders."""
    core = {t: (1 - _TAIL_QUOTA) * p / sum(_P_WELL_TYPE) for t, p in zip(_WELL_TYPES, _P_WELL_TYPE)}
    exact = {s: round(n_wells * p, 9) for s, p in dict(tail=_TAIL_QUOTA, **core).items()}  # 4675.0000001 is 4675
    out = {s: math.floor(x) for s, x in exact.items()}
    for s in sorted(exact, key=lambda s: out[s] - exact[s])[: n_wells - sum(out.values())]:
        out[s] += 1
    return out


class _Strata:
    """Each stratum's draw indices in draw order (draws._stratum), drawn as far as they are asked for."""

    def __init__(self, seed):
        self.seed, self.n, self.ks = seed, 0, {s: [] for s in _STRATA}

    def chunk(self, s, c, size) -> list:
        """The draw indices of stratum s's chunk c: its wells c * size to (c + 1) * size - 1."""
        while len(self.ks[s]) < (c + 1) * size:
            self.ks[_stratum(self.seed, self.n)].append(self.n)
            self.n += 1
        return self.ks[s][c * size : (c + 1) * size]


def _chunk_path(run_dir, s, c) -> Path:
    return Path(run_dir) / 'chunks' / f'chunk-{s}-{c:06d}.pkl'


def _pack(run_dir, settings, s, c, ks):
    """Stratum s's chunk c, the wells ks, into its file, and their own files removed. Returns the chunk's header."""
    results = [_load(_well_path(run_dir, k)) for k in ks]
    for res in results:  # Each was checked against the settings when it was solved or kept
        res.pop('settings_sha256', None)
    header = dict(settings=settings, stratum=s, chunk=c, wells=list(ks))
    header.update(outcomes=[r['info']['outcome'] for r in results], cpu_seconds=sum(r['cpu_seconds'] for r in results))
    _dump(header, _chunk_path(run_dir, s, c), results)
    for k in ks:
        _well_path(run_dir, k).unlink()
    return header


def _chunk_headers(run_dir) -> dict:
    """The headers of a run's chunks, {(stratum, chunk): header}, each checked against the run's settings."""
    run_dir = Path(run_dir)
    settings = json.loads((run_dir / 'settings.json').read_text())
    out = {}
    for path in sorted((run_dir / 'chunks').glob('chunk-*.pkl')):
        header = _load(path)
        if header['settings'] != settings:
            raise SettingsMismatch(f'{path} was made with other settings than {run_dir}/settings.json')
        out[header['stratum'], header['chunk']] = header
    return out


def _read_results(run_dir, n_wells):
    """The results of a dataset's drawn wells in draw order: each stratum's wells up to the last of its quota's
    accepted wells, or up to its first chunk not yet made (SMP-110)."""
    headers = _chunk_headers(run_dir)

    def stratum(s, quota):
        accepted, c = 0, 0
        while accepted < quota and (s, c) in headers:
            with open(_chunk_path(run_dir, s, c), 'rb') as f:
                pickle.load(f)
                results = pickle.load(f)
            for res in results:
                if accepted == quota:
                    return
                yield res
                accepted += res['info']['outcome'] == 'accepted'
            c += 1

    by_stratum = [stratum(s, quota) for s, quota in _quotas(n_wells).items()]
    yield from heapq.merge(*by_stratum, key=lambda res: res['info']['draw_index'])


def _tables_limit(tables, kind, seed):  # spec: SMP-116
    """The draw indices that the folder of tables covers, 0 to the returned number; None without tables. The folder
    must be the dataset's and seed's, and its build complete: every table well of its wells.json with its manifest."""
    if tables is None:
        return None
    spec = json.loads((Path(tables) / 'wells.json').read_text())
    if (spec['kind'], spec['seed']) != (kind, seed):
        raise ValueError(f'{tables} holds the tables of {spec["kind"]}, seed {spec["seed"]}, not {kind}, seed {seed}')
    missing = [w['well'] for w in spec['wells'] if not (Path(tables) / f'k{w["well"]:06d}.json').exists()]
    if missing:
        raise ValueError(
            f'the build of {tables} is not complete: {len(missing)} table wells have no manifest (draw indices '
            f'{", ".join(map(str, missing[:5]))}{", ..." if len(missing) > 5 else ""}); run table_build.py'
        )
    return spec['wells_range'][1]


# --- The run ----------------------------------------------------------------------------------------------------------
def _cap(memory_cap):
    """A pool process's address space capped at memory_cap bytes, or at its hard limit if that is lower."""
    if memory_cap is not None:
        _, hard = resource.getrlimit(resource.RLIMIT_AS)
        cap = memory_cap if hard == resource.RLIM_INFINITY else min(memory_cap, hard)
        resource.setrlimit(resource.RLIMIT_AS, (cap, hard))


def _imap(fn, tasks, processes, memory_cap=None):
    """fn's results over the tasks, as they finish: in a pool of processes, each capped at memory_cap bytes, or in
    this process for one. Each group of _TASKS_PER_PROCESS tasks per process takes a new pool. ProcessPoolExecutor's
    own max_tasks_per_child does not do: it replaces a process that ends only where no finished task left a process
    idle, which with every task submitted at once is never, and a run of 10 processes hung after 1000 wells. The
    groups leave the processes idle for 0.5 to 2% of a run, while a group's last wells finish (R11's full generation).
    A worker that dies (a process killed at its memory cap, say) stops the run with BrokenProcessPool, and a rerun
    resumes it."""
    if processes <= 1:
        yield from map(fn, tasks)
        return
    ctx = multiprocessing.get_context('forkserver')
    size = processes * _TASKS_PER_PROCESS
    for i in range(0, len(tasks), size):
        pool = ProcessPoolExecutor(processes, mp_context=ctx, initializer=_cap, initargs=(memory_cap,))
        try:
            for future in as_completed([pool.submit(fn, t) for t in tasks[i : i + size]]):
                yield future.result()
        except BaseException:
            pool.shutdown(wait=False, cancel_futures=True)
            raise
        pool.shutdown()


def _summary(headers, quotas) -> dict:
    """The run's state from its chunks' headers. By stratum: its quota, the chunks made from 0 on without a gap, the
    wells they drew and accepted up to the last of its quota's accepted wells, the first chunk not made after those,
    and whether its quota is known. Summed: the wells drawn and accepted and their outcomes, and whether every quota
    is known."""
    strata, outcomes = {}, collections.Counter()
    for s, quota in quotas.items():
        accepted = drawn = c = 0
        while (s, c) in headers and accepted < quota:
            for outcome in headers[s, c]['outcomes']:
                if accepted < quota:
                    drawn += 1
                    outcomes[outcome] += 1
                    accepted += outcome == 'accepted'
            c += 1
        strata[s] = dict(quota=quota, accepted=accepted, drawn=drawn, next_chunk=c, complete=accepted >= quota)
    accepted, drawn = (sum(st[key] for st in strata.values()) for key in ('accepted', 'drawn'))
    complete = all(st['complete'] for st in strata.values())
    return dict(complete=complete, accepted=accepted, drawn=drawn, outcomes=dict(outcomes), strata=strata)


def _plan(headers, state, strata, chunk_size, margin=1.0) -> dict:
    """The chunks that the run makes next, {(stratum, chunk): its draw indices}: for each stratum whose quota is not
    known, the chunks not yet made from its first on, as many as hold margin times the wells that the rest of its
    quota takes at its share of wells accepted so far."""
    plan = {}
    for s, st in state['strata'].items():
        if st['complete']:
            continue
        done = [outcome for (s_, _), h in headers.items() if s_ == s for outcome in h['outcomes']]
        rate = max(done.count('accepted') / len(done) if done else _FIRST_RATE, _LEAST_RATE)
        n_more = math.ceil(margin * (st['quota'] - st['accepted']) / rate / chunk_size)
        c = st['next_chunk']
        while n_more > 0:
            if (s, c) not in headers:
                plan[s, c] = strata.chunk(s, c, chunk_size)
                n_more -= 1
            c += 1
    return plan


def run(
    kind: str,
    n_wells: int,
    out,
    seed: int,
    processes: int = 6,
    tables=None,
    chunk_size: int = CHUNK,
    memory_cap=None,
    log=print,
) -> dict:  # spec: SMP-109, SMP-110
    """
    Generate each stratum's wells of a dataset in draw order, in chunks, until its quota of accepted wells is known,
    each well's result kept on disk (the module's docstring). A stopped run resumes where it stopped; a run with
    another n_wells resumes the same chunks.

    :param kind: 'sol' or 'nsol'
    :param n_wells: The accepted wells the dataset needs
    :param out: The run's folder
    :param seed: The dataset's seed
    :param processes: The pool's processes; 1 runs the wells in this process
    :param tables: The folder of the dataset's tables (table_wells.py, table_build.py), or None
    :param chunk_size: A stratum's wells per chunk
    :param memory_cap: Each pool process's cap of address space (bytes), or None
    :param log: Called with each line of progress
    :return: A dict of `complete` (whether every quota is known), `accepted` and `drawn` (the wells up to the last of
        each quota's accepted wells, or all of the chunks made), `outcomes` (the drawn wells' outcomes, counted),
        `strata` (each stratum's state, _summary), `limit` (the draw indices that the tables cover, or None),
        `draws_needed` (None for a complete run, else the draw indices, 0 to this number, that the chunks it needs
        next take with a tenth more wells than its rates give, which tables are built for) and `seconds` (the call's
        wall time)
    :raises OutOfMemory: where a well runs out of memory in the pool and in each of its fresh processes, once the
        batch's other wells are kept
    :raises TableMismatch: where the folder of tables was not built from the run's draws (generate._table)
    :raises ValueError: where the folder of tables is another dataset's, or its build is not complete
    """
    run_dir = Path(out)
    (run_dir / 'wells').mkdir(parents=True, exist_ok=True)
    (run_dir / 'chunks').mkdir(exist_ok=True)
    settings = _run_settings(kind, seed, tables, chunk_size)
    limit = _tables_limit(tables, kind, seed)
    if tables is None:
        log('no tables: every volatile oil and gas condensate is table_failed')
    _check_settings(run_dir, settings)
    headers, quotas, strata = _chunk_headers(run_dir), _quotas(n_wells), _Strata(seed)
    t0 = time.perf_counter()
    while True:
        state = _summary(headers, quotas)
        if state['complete']:
            break
        batch = _plan(headers, state, strata, chunk_size)
        batch = {key: ks for key, ks in batch.items() if limit is None or ks[-1] < limit}
        if not batch:
            short = [s for s, st in state['strata'].items() if not st['complete']]
            log(f'the tables cover draw indices below {limit}: {", ".join(short)} need more')
            break
        for s in quotas:
            if cs := [c for s_, c in batch if s_ == s]:
                log(f'{s}: chunks {min(cs)} to {max(cs)}, {len(cs) * chunk_size} wells')
        chunk_of = {k: key for key, ks in batch.items() for k in ks}
        pending = {key: set(ks) for key, ks in batch.items()}
        task = (kind, seed, str(run_dir), settings['tables'], _settings_hash(settings))
        tasks = {k: (*task[:2], k, *task[2:]) for k in sorted(chunk_of)}  # In draw order, whatever the stratum

        def done(k, outcome, sec, read):
            key = chunk_of[k]
            pending[key].discard(k)
            log(f'well {k}: {outcome} in {sec:.1f} s' + (' (kept)' if read else ''))
            if not pending[key]:
                headers[key] = _pack(run_dir, settings, *key, batch[key])
                log(f'{key[0]} chunk {key[1]} done: {dict(collections.Counter(headers[key]["outcomes"]))}')

        out_of_memory = []
        for k, outcome, sec, read in _imap(_task, list(tasks.values()), processes, memory_cap):
            if outcome is None:  # Solved again once the batch's other wells are done, so that they are kept
                out_of_memory.append(k)
            else:
                done(k, outcome, sec, read)
        for k in sorted(out_of_memory):
            done(*_retry(tasks[k], memory_cap, log))
    state = _summary(headers, quotas)
    plan = _plan(headers, state, strata, chunk_size, _TABLES_MARGIN)
    draws_needed = max((ks[-1] + 1 for ks in plan.values()), default=None)
    state.update(limit=limit, draws_needed=draws_needed, seconds=time.perf_counter() - t0)
    log(f'{state["accepted"]} wells accepted of {state["drawn"]} drawn; complete: {state["complete"]}')
    return state


def _run_wells(kind: str, seed: int, ks, out, processes: int = 6, tables=None, memory_cap=None, log=print) -> None:
    """
    The given draw indices' wells only, each result kept in OUT/wells/kK.pkl as run keeps them, without chunks: a
    check of a few wells, or of the port against the prototype. _load_wells reads them.
    """
    (Path(out) / 'wells').mkdir(parents=True, exist_ok=True)
    tables = None if tables is None else str(Path(tables).resolve())
    settings_hash = _settings_hash(_run_settings(kind, seed, tables))
    tasks = {k: (kind, seed, k, str(out), tables, settings_hash) for k in ks}
    out_of_memory = []
    for k, outcome, sec, read in _imap(_task, list(tasks.values()), processes, memory_cap):
        if outcome is None:
            out_of_memory.append(k)
        else:
            log(f'well {k}: {outcome} in {sec:.1f} s' + (' (kept)' if read else ''))
    for k in sorted(out_of_memory):
        k, outcome, sec, _ = _retry(tasks[k], memory_cap, log)
        log(f'well {k}: {outcome} in {sec:.1f} s')


def _load_wells(out, ks) -> list:
    """The results that _run_wells kept for the draw indices ks, in their order."""
    return [_load(_well_path(out, k)) for k in ks]
