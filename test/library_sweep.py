"""Parallel sweep of every example model in a registered library suite.

By default each model is run through the flatten pipeline (tree.flatten_class).
Pass -t/--translator casadi to instead translate each model with the CasADi
backend. Model names come from the suite's discovery manifest::

    python test/library_sweep.py msl -j 8 -f Blocks -t casadi
"""

from __future__ import annotations

import multiprocessing
import os
import sys
import time
import traceback
from multiprocessing.connection import wait
from typing import Any

try:
    import resource  # Unix only.
except ImportError:
    resource = None  # type: ignore[assignment]

from library_suite import (
    LibrarySuite,
    MEMORY_FAILURE,
    failure_summary,
    load_suite,
    manifest_models,
    suite_names,
    write_failures,
)

from pymoca import parser
from pymoca import tree

# ---------------------------------------------------------------------------
# Worker state (set once by _worker_init, reused for all tasks)
# _worker_tree is None in forked mode: each task parses its own tree.
# ---------------------------------------------------------------------------

_worker_tree = None
_modelicapath: list[str] = []
_translator = None
_options = None
# CasADi API module, imported lazily by _worker_init only when translating.
_casadi_api = None


def _worker_init(
    path: list[str],
    reuse_tree: bool = False,
    translator: str | None = None,
    options: dict | None = None,
) -> None:
    global _worker_tree, _modelicapath, _translator, _options
    global _casadi_api
    _modelicapath = path
    _translator = translator
    _options = options or {}
    if translator == "casadi":
        # Importing CasADi (and the generator) is slow; only do it when needed.
        from pymoca.backends.casadi import api as _api

        _casadi_api = _api
    if reuse_tree:
        _worker_tree = parser.modelicapath_to_tree(path)


def _peak_rss_mb() -> float:
    """Process peak resident set size in MB.

    ru_maxrss is a process-lifetime high-water mark, so this is per-model only
    when the process is short-lived: --forked recycles each worker after one
    model. With the default tree reuse a worker is long-lived and the peak spans
    many models.
    """
    if resource is not None:
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        # Linux reports ru_maxrss in kB; macOS/BSD reports bytes.
        return peak / 1024.0 if sys.platform == "linux" else peak / 1024.0 / 1024.0
    # Windows: resource is unavailable. psutil's memory_info().peak_wset is the
    # Windows-specific peak working set, unlike its cross-platform .rss field
    # (current, not peak).
    import psutil

    return psutil.Process().memory_info().peak_wset / 1024.0 / 1024.0


def _process_one(model_name: str) -> tuple:
    """Process one model; return (status, message, elapsed_s, peak_rss_mb, summary).

    peak_rss_mb is the whole process's peak RSS. With --forked each worker
    handles one model, so the peak reflects the
    tree parse plus that model; heavy models read above the ~constant tree baseline.
    """
    verb = "translating" if _translator == "casadi" else "flattening"
    worker_tree = _worker_tree
    if worker_tree is None:
        worker_tree = parser.modelicapath_to_tree(_modelicapath)
    t0 = time.perf_counter()
    try:
        if _translator == "casadi":
            # generate_model() operates on an already-parsed tree so that
            # --reuse-tree is honored (transfer_model reparses a folder on
            # every call and cannot reuse a tree).
            assert _casadi_api is not None
            _casadi_api.generate_model(worker_tree, model_name, _options)
        else:
            tree.flatten_class(worker_tree, model_name)
        elapsed = time.perf_counter() - t0
        peak_rss = _peak_rss_mb()
        # Report the fully qualified model path (model_name) rather than the
        # flattened instance's short name (e.g. "PID_Controller").
        return ("success", f"Success {verb} {model_name}", elapsed, peak_rss, None)
    except parser.ModelicaSyntaxError as exc:
        elapsed = time.perf_counter() - t0
        peak_rss = _peak_rss_mb()
        import io

        buf = io.StringIO()
        parser.print_syntax_error(exc, buf)
        return (
            "error",
            f"Error parsing (syntax error) {model_name}:\n{buf.getvalue()}",
            elapsed,
            peak_rss,
            failure_summary(exc),
        )
    except NotImplementedError as exc:
        elapsed = time.perf_counter() - t0
        peak_rss = _peak_rss_mb()
        return (
            "error",
            f"Error parsing (parser error) {model_name}: {exc}",
            elapsed,
            peak_rss,
            failure_summary(exc),
        )
    except tree.ModelicaError as exc:
        elapsed = time.perf_counter() - t0
        peak_rss = _peak_rss_mb()
        return (
            "error",
            f"Error {verb} {model_name}: {exc}",
            elapsed,
            peak_rss,
            failure_summary(exc),
        )
    except Exception as exc:
        elapsed = time.perf_counter() - t0
        peak_rss = _peak_rss_mb()
        tb = traceback.format_exc()
        return (
            "error",
            f"Error {verb} {model_name}:\n{tb}",
            elapsed,
            peak_rss,
            failure_summary(exc),
        )


def _default_jobs() -> int:
    # Parallel by default; peak memory scales with the worker count (one parsed
    # tree per worker). Leave a quarter of the CPUs free
    # for other work, matching the xdist policy in conftest. Pass -j 1 to run every
    # model in order in one worker when reproducing ordering-dependent bugs.
    return max(1, (os.cpu_count() or 1) * 3 // 4)


def _footprint_mb(pid: int) -> float:
    """Memory of process `pid` in MB, counting compressed and swapped pages on macOS.

    RSS alone drops as macOS compresses pages under memory pressure, hiding growth.
    """
    if sys.platform == "darwin":
        import ctypes

        # struct rusage_info_v0: 16-byte uuid, then uint64 fields; ri_phys_footprint is the 8th.
        info = (ctypes.c_uint64 * 12)()
        if ctypes.CDLL("libc.dylib").proc_pid_rusage(pid, 0, ctypes.byref(info)) == 0:
            return info[9] / 2**20
    import psutil

    try:
        return psutil.Process(pid).memory_info().rss / 2**20
    except psutil.NoSuchProcess:
        return 0.0


def _total_memory_mb() -> int:
    import psutil

    return psutil.virtual_memory().total // 2**20


def _worker_loop(conn, initargs: list) -> None:
    _worker_init(*initargs)
    conn.send(None)  # Ready.
    while (model_name := conn.recv()) is not None:
        conn.send(_process_one(model_name) + (model_name,))


def _supervised_results(model_names: list, jobs: int, initargs: list, recycle: bool, max_mb: int):
    """Yield (status, message, elapsed_s, peak_rss_mb, summary, model_name) for each model.

    Each worker process runs one model at a time. The parent kills a worker whose
    memory passes `max_mb` (0 = no limit) and reports status "memory" for its model,
    since a runaway model can take down the machine before it fails on its own.
    """
    verb = "translating" if initargs[2] == "casadi" else "flattening"
    starting: dict[Any, multiprocessing.Process] = {}
    idle: list[tuple[Any, multiprocessing.Process]] = []
    busy: dict[Any, tuple] = {}  # conn -> (process, model_name, start time)

    def start() -> None:
        conn, child_conn = multiprocessing.Pipe()
        process = multiprocessing.Process(
            target=_worker_loop, args=(child_conn, initargs), daemon=True
        )
        process.start()
        child_conn.close()
        starting[conn] = process

    def stop(conn, process, kill: bool = False) -> None:
        if kill or not process.is_alive():
            process.kill()
        else:
            conn.send(None)
        process.join()
        conn.close()

    pending = list(reversed(model_names))
    for _ in range(min(jobs, len(model_names))):
        start()
    try:
        while pending or busy:
            while idle and pending:
                conn, process = idle.pop()
                conn.send(pending[-1])
                busy[conn] = (process, pending.pop(), time.perf_counter())
            for conn, (process, model_name, t0) in list(busy.items()):
                footprint = _footprint_mb(process.pid) if max_mb else 0.0
                if footprint > max_mb > 0:
                    del busy[conn]
                    stop(conn, process, kill=True)
                    elapsed = time.perf_counter() - t0
                    message = f"Error {verb} {model_name}: MemoryError: exceeded {max_mb} MB"
                    yield ("memory", message, elapsed, footprint, MEMORY_FAILURE, model_name)
                    start()
            ready: list[Any] = wait([*starting, *busy], timeout=0.5)
            for conn in ready:
                if conn in starting:
                    process = starting.pop(conn)
                    try:
                        conn.recv()
                    except EOFError:
                        raise RuntimeError(f"sweep worker failed to start ({process.exitcode})")
                    idle.append((conn, process))
                    continue
                process, model_name, t0 = busy.pop(conn)
                try:
                    yield conn.recv()
                except EOFError:
                    elapsed = time.perf_counter() - t0
                    message = f"Error {verb} {model_name}: worker exited ({process.exitcode})"
                    yield ("error", message, elapsed, 0.0, "worker exited", model_name)
                if recycle or not process.is_alive():
                    stop(conn, process)
                    start()
                else:
                    idle.append((conn, process))
    finally:
        for conn, process in [*idle, *starting.items()]:
            stop(conn, process, kill=True)
        for conn, (process, _, _) in busy.items():
            stop(conn, process, kill=True)


def sweep(
    suite: LibrarySuite,
    jobs: int = 1,
    filters: list | None = None,
    omits: list | None = None,
    reuse_tree: bool = True,
    translator: str | None = None,
    options: dict | None = None,
    max_mb: int = 0,
    record: bool = False,
) -> int:
    """Run every selected model of a suite and return the number of failures.

    A model that exceeds `max_mb` in a worker is retried in fresh workers with
    more memory each: two workers sharing half the machine's memory, then one
    worker with all of that half.

    With `record`, write the suite's failures baseline from each model's final
    outcome, so only a model that exceeds memory at the last retry stage is
    recorded as a memory failure.
    """
    assert suite.discovery is not None
    initargs = [suite.discovery.modelicapath(), reuse_tree, translator, options]
    model_names = manifest_models(suite.discovery)
    if filters:
        model_names = [n for n in model_names if any(f in n for f in filters)]
    if omits:
        model_names = [n for n in model_names if not any(o in n for o in omits)]
    half_mb = _total_memory_mb() // 2
    retry_stages = [
        (n, half_mb // n) for n in (2, 1) if max_mb and n <= jobs and half_mb // n > max_mb
    ]

    num_success = 0
    num_error = 0
    retry: list[str] = []
    failures: dict[str, str] = {}
    done = 0
    wall_t0 = time.perf_counter()

    def report(results, retry_mb: int):
        nonlocal num_success, num_error, done
        for status, message, elapsed, peak_rss, summary, model_name in results:
            if status == "memory" and retry_mb:
                retry.append(model_name)
                print(f"Retrying with {retry_mb} MB: {message}", flush=True)
                continue
            if status != "success":
                failures[model_name] = summary
            done += 1
            print(f"{message}  [{elapsed:.2f}s {peak_rss:.0f}MB]", flush=True)
            print(f"[{done}/{len(model_names)}]", end="\r", file=sys.stderr, flush=True)
            if status == "success":
                num_success += 1
            else:
                num_error += 1

    # Recycling a worker after each model returns its memory to the OS, like pytest
    # --forked. Tree reuse (the default) keeps the parsed tree warm across models,
    # trading memory for speed.
    limits = [mb for _, mb in retry_stages] + [0]
    report(_supervised_results(model_names, jobs, initargs, not reuse_tree, max_mb), limits[0])
    for (stage_jobs, stage_mb), retry_mb in zip(retry_stages, limits[1:]):
        models = retry[:]
        retry.clear()
        report(_supervised_results(models, stage_jobs, initargs, True, stage_mb), retry_mb)

    if record:
        print(f"Recorded {len(failures)} failures in {write_failures(suite, failures)}")
    wall_elapsed = time.perf_counter() - wall_t0
    total = num_success + num_error
    pct = num_success / total * 100 if total else 0.0
    verb = "translating" if translator == "casadi" else "flattening"
    print("==================================================================================")
    print(f"Success {verb} {num_success} of {total} ({pct:.2f}%)  wall time: {wall_elapsed:.1f}s")
    return num_error


def main(argv=None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("suite", choices=suite_names(sweepable=True), help="library suite to sweep")
    ap.add_argument(
        "-j",
        "--jobs",
        type=int,
        default=_default_jobs(),
        metavar="N",
        help=f"worker processes (default: {_default_jobs()}; 1 = serial)",
    )
    ap.add_argument(
        "-f",
        "--filter",
        dest="filters",
        action="append",
        metavar="PATTERN",
        help="only run models whose name contains PATTERN (repeatable, OR logic)",
    )
    ap.add_argument(
        "-o",
        "--omit",
        dest="omits",
        action="append",
        metavar="PATTERN",
        help="skip models whose name contains PATTERN (repeatable, OR logic; applied after --filter)",
    )
    ap.add_argument(
        "--forked",
        action="store_true",
        default=False,
        help="recycle each worker after one model so all memory returns to the OS like pytest --forked",
    )
    ap.add_argument(
        "--max-mb",
        type=int,
        metavar="MB",
        help="kill a worker once it uses more than MB and retry its model with fewer "
        "workers and more memory each, up to one worker with half the machine's memory "
        "(default: half the memory split across workers; "
        "0 = no limit)",
    )
    ap.add_argument(
        "--record-failures",
        action="store_true",
        help="write the failures baseline test_library_example checks against "
        "(flattens every model, so incompatible with -f, -o and -t)",
    )
    ap.add_argument(
        "-t",
        "--translator",
        dest="translator",
        choices=("casadi",),
        default=None,
        help="translate each model with this backend instead of only flattening",
    )
    ap.add_argument(
        "-D",
        "--define",
        dest="define",
        action="append",
        metavar="NAME=VALUE",
        help="translator option in the form NAME=VALUE (repeatable; only with -t)",
    )
    args = ap.parse_args(argv)

    # Reuse the CLI's option parser so -D semantics match `pymoca -D ...`.
    from pymoca.compiler import build_define_options

    cli_options, opt_errors = build_define_options(args)
    if opt_errors:
        return 2
    if args.define and not args.translator:
        ap.error("-D/--define requires -t/--translator")
    if args.record_failures and (args.filters or args.omits or args.translator):
        ap.error("--record-failures cannot be combined with -f, -o or -t")

    num_error = sweep(
        load_suite(args.suite),
        jobs=args.jobs,
        filters=args.filters,
        omits=args.omits,
        reuse_tree=not args.forked,
        translator=args.translator,
        options=cli_options,
        max_mb=_total_memory_mb() // 2 // args.jobs if args.max_mb is None else args.max_mb,
        record=args.record_failures,
    )
    return 1 if num_error else 0


if __name__ == "__main__":
    sys.exit(main())
