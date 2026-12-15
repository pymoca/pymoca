#!/usr/bin/env python
"""
Tests for the parser's SQLite caching layer.
"""

import contextlib
import contextvars
import enum
import logging
import sqlite3
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

import pymoca
from pymoca import parser
from pymoca.parser import DEFAULT_MODEL_CACHE_DB

import pytest


class WorkDirState(enum.Enum):
    CLEAN = "clean"
    DIRTY = "dirty"


@contextlib.contextmanager
def modify_version(version_type: WorkDirState):
    pymoca_version = pymoca.__version__
    if pymoca_version.endswith(".dirty"):
        clean_version = pymoca_version[:-6]
    else:
        clean_version = pymoca_version

    dirty_version = clean_version + ".dirty"

    if version_type == WorkDirState.CLEAN:
        pymoca.__version__ = clean_version
    elif version_type == WorkDirState.DIRTY:
        pymoca.__version__ = dirty_version
    else:
        raise ValueError("Unknown version type")

    try:
        yield
    finally:
        pymoca.__version__ = pymoca_version


def test_parse_cache_hit(caplog):
    """Test caching of models"""

    txt = """
        model A
          parameter Real x, y;
        equation
          der(y) = x;
        end A;
    """

    with modify_version(WorkDirState.CLEAN), tempfile.TemporaryDirectory() as tmpdirname:
        full_db_path = Path(tmpdirname) / DEFAULT_MODEL_CACHE_DB

        # The cache database should not exist yet
        assert not full_db_path.exists()

        _ = parser.parse(txt, model_cache_folder=Path(tmpdirname))

        # And now the database _should exist_, and we check its contents
        # where we expect to find a single cached entry
        assert full_db_path.exists()

        conn = sqlite3.connect(full_db_path)
        cursor = conn.cursor()

        cursor.execute("SELECT value FROM metadata WHERE key='created_at'")
        first_created_at = int(cursor.fetchone()[0])

        cursor.execute("SELECT last_hit FROM models")
        first_hit_time = cursor.fetchone()[0]

        cursor.execute("SELECT COUNT(*) FROM models")
        assert cursor.fetchone()[0] == 1

        # Check that we get log messages saying the cache entry was found
        # We also force an update to the cache hit time
        with caplog.at_level(logging.DEBUG, logger="pymoca"):
            _ = parser.parse(txt, model_cache_folder=Path(tmpdirname), always_update_last_hit=True)
            assert any(") found in cache" in record.message for record in caplog.records)

        cursor.execute("SELECT value FROM metadata WHERE key='created_at'")
        second_created_at = int(cursor.fetchone()[0])

        cursor.execute("SELECT last_hit FROM models")
        second_hit_time = cursor.fetchone()[0]

        # Check that the created_at time was _not_ updated, i.e. the
        # database was not recreated for some reason.
        assert first_created_at == second_created_at

        # Check that, if we parse it _again_, the `last_hit` updates
        assert second_hit_time > first_hit_time

        # Check that there's still only one model in the cache
        cursor.execute("SELECT COUNT(*) FROM models")
        assert cursor.fetchone()[0] == 1

        cursor.close()
        conn.close()


def test_parse_cache_purge():
    """Test that models that have not been hit in N days are purged"""

    model_a = """
        model A
          parameter Real x, y;
        equation
          der(y) = x;
        end A;
    """

    model_b = """
        model B
          parameter Real x, y;
        equation
          der(y) = x;
        end B;
    """

    with modify_version(WorkDirState.CLEAN), tempfile.TemporaryDirectory() as tmpdirname:
        full_db_path = Path(tmpdirname) / DEFAULT_MODEL_CACHE_DB

        # Parse the models to add them to the cache
        for txt in [model_a, model_b]:
            _ = parser.parse(txt, model_cache_folder=Path(tmpdirname))

        conn = sqlite3.connect(full_db_path)
        cursor = conn.cursor()

        # Check that the models are in the cache
        cursor.execute("SELECT COUNT(*) FROM models")
        assert cursor.fetchone()[0] == 2

        cursor.execute("SELECT value FROM metadata WHERE key='last_prune'")
        first_prune_time = int(cursor.fetchone()[0])

        cursor.execute("SELECT value FROM metadata WHERE key='created_at'")
        first_created_at = int(cursor.fetchone()[0])

        # Forget the database to force a cache purge check, but with an
        # expiration time such that the models should not be purged
        parser._initialized_dbs.discard(full_db_path)

        _ = parser.parse(
            model_b,
            model_cache_folder=Path(tmpdirname),
            cache_expiration_days=1,
        )

        cursor.execute("SELECT COUNT(*) FROM models")
        assert cursor.fetchone()[0] == 2

        # Forget the database again, but now we force a purge by setting
        # expiration to zero
        parser._initialized_dbs.discard(full_db_path)

        _ = parser.parse(
            model_b,
            model_cache_folder=Path(tmpdirname),
            cache_expiration_days=0,
        )

        cursor.execute("SELECT value FROM metadata WHERE key='last_prune'")
        second_prune_time = int(cursor.fetchone()[0])

        cursor.execute("SELECT value FROM metadata WHERE key='created_at'")
        second_created_at = int(cursor.fetchone()[0])

        # Check that the other model has been purged from the cache.
        cursor.execute("SELECT COUNT(*) FROM models")
        assert cursor.fetchone()[0] == 1

        # Check that the last prune time was updated
        assert second_prune_time > first_prune_time

        # And that the creation time was not
        assert first_created_at == second_created_at

        cursor.close()
        conn.close()


def test_dirty_no_caching():
    """Test cache and cache creation bypass if working directory is dirty"""

    txt = """
        model A
          parameter Real x, y;
        equation
          der(y) = x;
        end A;
    """

    with modify_version(WorkDirState.DIRTY), tempfile.TemporaryDirectory() as tmpdirname:
        full_db_path = Path(tmpdirname) / DEFAULT_MODEL_CACHE_DB

        # The cache database should not exist yet
        assert not full_db_path.exists()

        _ = parser.parse(txt, model_cache_folder=Path(tmpdirname))

        # And now the database should not exist
        assert not full_db_path.exists()


def test_unpickling_error(caplog):
    """Test that we can handle unpickling errors, and then recreate the cache entry"""

    txt = """
        model A
          parameter Real x, y;
        equation
          der(y) = x;
        end A;
    """

    with modify_version(WorkDirState.CLEAN), tempfile.TemporaryDirectory() as tmpdirname:
        full_db_path = Path(tmpdirname) / DEFAULT_MODEL_CACHE_DB

        # The cache database should not exist yet
        assert not full_db_path.exists()

        _ = parser.parse(txt, model_cache_folder=Path(tmpdirname))

        assert full_db_path.exists()

        # Modify the single entry in the cache to make it unpickleable
        conn = sqlite3.connect(full_db_path)
        cursor = conn.cursor()

        cursor.execute("SELECT txt_hash FROM models")
        txt_hash = cursor.fetchone()[0]
        cursor.execute("UPDATE models SET data = ? WHERE txt_hash = ?", (b"not a pickle", txt_hash))
        conn.commit()

        cursor.close()
        conn.close()

        # Check that we get log messages saying the cache entry is corrupt
        with caplog.at_level(logging.WARNING, logger="pymoca"):
            _ = parser.parse(txt, model_cache_folder=Path(tmpdirname))

            assert any("failed to unpickle" in record.message for record in caplog.records)
            n_warnings = len([r for r in caplog.records if r.levelno >= logging.WARNING])

            # Check that we get no additional warnings when unpickling again
            _ = parser.parse(txt, model_cache_folder=Path(tmpdirname))
            assert len([r for r in caplog.records if r.levelno >= logging.WARNING]) == n_warnings


def test_incorrect_table_layout(caplog):
    """Test that a corrupt cache file is ignored"""

    txt = """
        model A
          parameter Real x, y;
        equation
          der(y) = x;
        end A;
    """

    with modify_version(WorkDirState.CLEAN), tempfile.TemporaryDirectory() as tmpdirname:
        full_db_path = Path(tmpdirname) / DEFAULT_MODEL_CACHE_DB

        # The cache database should not exist yet
        assert not full_db_path.exists()

        # Create a database with incorrectly structured tables
        conn = sqlite3.connect(full_db_path)
        cursor = conn.cursor()

        dummy_table_str = """
            CREATE TABLE {} (
                wrong_key TEXT,
                wrong_value TEXT,
                PRIMARY KEY (wrong_key)
            )
        """

        cursor.execute(dummy_table_str.format("models"))
        cursor.execute(dummy_table_str.format("metadata"))

        conn.close()

        # And now the database should exist
        assert full_db_path.exists()

        # Check that we get log messages saying the layout is incorrect
        with caplog.at_level(logging.WARNING, logger="pymoca"):
            _ = parser.parse(txt, model_cache_folder=Path(tmpdirname))

            warning_messages = [r.message for r in caplog.records if r.levelno >= logging.WARNING]
            assert any("Model text cache table layout didn't match" in m for m in warning_messages)
            assert any("Metadata table layout didn't match" in m for m in warning_messages)


def test_corrupt_cache_file(caplog):
    """Test that a corrupt cache file is ignored"""

    txt = """
        model A
          parameter Real x, y;
        equation
          der(y) = x;
        end A;
    """

    with modify_version(WorkDirState.CLEAN), tempfile.TemporaryDirectory() as tmpdirname:
        full_db_path = Path(tmpdirname) / DEFAULT_MODEL_CACHE_DB

        # The cache database should not exist yet
        assert not full_db_path.exists()

        # Create a corrupt cache file
        with open(full_db_path, "w") as f:
            f.write("This is not a valid SQLite database file")

        with caplog.at_level(logging.WARNING, logger="pymoca"):
            _ = parser.parse(txt, model_cache_folder=Path(tmpdirname))

            assert any(
                "Model cache database is corrupt" in record.message for record in caplog.records
            )


def test_locked_cache_db(caplog, monkeypatch):
    """Test that lock contention during cache setup falls back to uncached parsing"""

    txt = """
        model A
          parameter Real x, y;
        equation
          der(y) = x;
        end A;
    """

    with modify_version(WorkDirState.CLEAN), tempfile.TemporaryDirectory() as tmpdirname:
        full_db_path = Path(tmpdirname) / DEFAULT_MODEL_CACHE_DB

        def raise_locked(conn, cache_expiration_days):
            raise sqlite3.OperationalError("database is locked")

        monkeypatch.setattr(parser, "_initialize_cache_db", raise_locked)

        with caplog.at_level(logging.DEBUG, logger="pymoca"):
            tree = parser.parse(txt, model_cache_folder=Path(tmpdirname))

        assert tree.classes["A"] is not None
        # A locked database must not be mistaken for a corrupt one and deleted
        assert not any("corrupt" in r.message for r in caplog.records)
        assert any("locked" in r.message for r in caplog.records)
        assert full_db_path.exists()

        # Initialization is retried and succeeds once the lock clears
        monkeypatch.undo()
        _ = parser.parse(txt, model_cache_folder=Path(tmpdirname))
        conn = sqlite3.connect(full_db_path)
        assert conn.execute("SELECT COUNT(*) FROM models").fetchone()[0] == 1
        conn.close()


def test_corrupt_cache_file_undeletable(caplog, monkeypatch):
    """Test that a corrupt cache file that cannot be removed falls back to
    uncached parsing (on Windows, files opened by other processes cannot be
    deleted)"""

    txt = """
        model A
          parameter Real x, y;
        equation
          der(y) = x;
        end A;
    """

    with modify_version(WorkDirState.CLEAN), tempfile.TemporaryDirectory() as tmpdirname:
        full_db_path = Path(tmpdirname) / DEFAULT_MODEL_CACHE_DB
        corrupt_content = "This is not a valid SQLite database file"
        with open(full_db_path, "w") as f:
            f.write(corrupt_content)

        def raise_permission_error(path):
            raise PermissionError(f"The process cannot access the file: {path}")

        monkeypatch.setattr(parser.os, "remove", raise_permission_error)

        with caplog.at_level(logging.DEBUG, logger="pymoca"):
            tree = parser.parse(txt, model_cache_folder=Path(tmpdirname))

        assert tree.classes["A"] is not None
        assert any("Model cache database is corrupt" in r.message for r in caplog.records)
        assert any("parsing without cache" in r.message for r in caplog.records)
        assert full_db_path.read_text() == corrupt_content


@pytest.fixture
def cache_db(tmp_path):
    with modify_version(WorkDirState.CLEAN):
        yield tmp_path / DEFAULT_MODEL_CACHE_DB


def _cached_count(path):
    with contextlib.closing(sqlite3.connect(path)) as conn:
        return conn.execute("SELECT COUNT(*) FROM models").fetchone()[0]


def test_text_cache_scope(cache_db):
    other = cache_db.parent / "other"
    with parser.text_cache(model_cache_folder=str(cache_db.parent)):
        parser.parse("model A end A;")
        parser.parse_text("model B end B;", model_cache_folder=other)
        with parser.text_cache(bypass_cache=True):
            parser.parse("model C end C;")
            parser.parse("model D end D;", bypass_cache=False)
        parser.parse("model E end E;")

    assert _cached_count(cache_db) == 3
    assert _cached_count(other / DEFAULT_MODEL_CACHE_DB) == 1


@pytest.fixture
def connections(monkeypatch):
    opened = []
    connect = sqlite3.connect

    def track(*args, **kwargs):
        conn = connect(*args, **kwargs)
        opened.append(conn)
        return conn

    monkeypatch.setattr(sqlite3, "connect", track)
    return opened


def test_text_cache_lifetime(cache_db, connections, monkeypatch):
    monkeypatch.chdir(cache_db.parent)
    with pytest.raises(parser.ModelicaSyntaxError):
        with parser.text_cache(model_cache_folder="."):
            parser.parse("model A end A;")
            with parser.text_cache(model_cache_folder=cache_db.parent):
                parser.parse("model B end B;")
            parser.parse("model C end C;")
            parser.parse("model D")

    assert len(connections) == 1
    with pytest.raises(sqlite3.ProgrammingError):
        connections[0].execute("SELECT 1")

    parser.parse("model E end E;", model_cache_folder=cache_db.parent)
    with pytest.raises(sqlite3.ProgrammingError):
        connections[1].execute("SELECT 1")
    assert _cached_count(cache_db) == 4


def test_compiler_parse_all_shares_connection(cache_db, connections, monkeypatch):
    import pymoca.compiler

    monkeypatch.setattr(parser, "_get_default_cache_path", lambda: cache_db.parent)
    for name in "ABC":
        (cache_db.parent / f"{name}.mo").write_text(f"model {name} end {name};")

    parse_file = pymoca.compiler.parse_file

    def unsupported_c(path):
        if path.name == "C.mo":
            raise NotImplementedError("unsupported")
        return parse_file(path)

    monkeypatch.setattr(pymoca.compiler, "parse_file", unsupported_c)
    files, errors = pymoca.compiler.parse_all([cache_db.parent])

    assert len(files) == 3 and not errors
    assert len(connections) == 1
    assert _cached_count(cache_db) == 2


def test_text_cache_batches_writes(cache_db, connections):
    txt = "model A end A;"
    parser.parse(txt, model_cache_folder=cache_db.parent)
    statements = []
    with parser.text_cache(model_cache_folder=cache_db.parent):
        parser.parse(txt, always_update_last_hit=True)
        connections[-1].set_trace_callback(statements.append)
        with patch.object(parser, "_parse_text", wraps=parser._parse_text) as parse:
            first = parser.parse("model B end B;")
            first.classes["B"].name = "changed"
            assert parser.parse("model B end B;").classes["B"].name == "B"
            parse.assert_called_once()
        parser.parse("model C end C;")
        assert _cached_count(cache_db) == 1

    assert _cached_count(cache_db) == 3
    assert sum(sql.startswith("BEGIN") for sql in statements) == 1
    assert sum(sql.startswith("COMMIT") for sql in statements) == 1
    assert any(sql.startswith("UPDATE models") for sql in statements)


def test_text_cache_flushes_large_batches(cache_db, monkeypatch):
    monkeypatch.setattr(parser, "_MAX_PENDING_BYTES", 0)
    with parser.text_cache(model_cache_folder=cache_db.parent):
        parser.parse("model A end A;")
        assert _cached_count(cache_db) == 1
        parser.parse("model B end B;")
    assert _cached_count(cache_db) == 2


def test_text_cache_warm_hits_are_read_only(cache_db, connections):
    txt = "model A end A;"
    parser.parse(txt, model_cache_folder=cache_db.parent)
    statements = []
    with parser.text_cache(model_cache_folder=cache_db.parent):
        parser.parse(txt)
        connections[-1].set_trace_callback(statements.append)
        parser.parse(txt)
    assert statements and all(sql.startswith("SELECT") for sql in statements)


def test_text_cache_locked_on_exit(cache_db, connections, caplog):
    with contextlib.closing(sqlite3.connect(cache_db)) as blocker:
        with parser.text_cache(model_cache_folder=cache_db.parent):
            tree = parser.parse("model M end M;")
            connections[-1].execute("PRAGMA busy_timeout = 1")
            blocker.execute("BEGIN IMMEDIATE")

    assert "M" in tree.classes
    assert "locked" in caplog.text
    assert _cached_count(cache_db) == 0


def test_standalone_write_error_propagates(cache_db):
    parser.parse("model A end A;", model_cache_folder=cache_db.parent)
    with contextlib.closing(sqlite3.connect(cache_db)) as blocker:
        blocker.execute("BEGIN IMMEDIATE")
        conn = sqlite3.connect(cache_db, isolation_level=None, timeout=0)
        with patch.object(sqlite3, "connect", return_value=conn):
            with pytest.raises(sqlite3.OperationalError, match="locked"):
                parser.parse("model B end B;", model_cache_folder=cache_db.parent)


def test_text_cache_failed_setup_retries_next_block(cache_db, connections):
    error = sqlite3.OperationalError("database is locked")
    with patch.object(parser, "_initialize_cache_db", side_effect=error):
        with parser.text_cache(model_cache_folder=cache_db.parent):
            assert "A" in parser.parse("model A end A;").classes
            assert "B" in parser.parse("model B end B;").classes
        assert len(connections) == 1

    with parser.text_cache(model_cache_folder=cache_db.parent):
        parser.parse("model C end C;")
    assert _cached_count(cache_db) == 1


def test_text_cache_write_error(cache_db, connections, caplog):
    with parser.text_cache(model_cache_folder=cache_db.parent):
        parser.parse("model A end A;")
        connections[-1].execute("PRAGMA query_only = ON")
        parser.parse("model B end B;", cache_db="other.db")

    assert "readonly" in caplog.text
    assert "locked" not in caplog.text
    assert _cached_count(cache_db) == 0
    assert _cached_count(cache_db.with_name("other.db")) == 1


def test_text_cache_copied_context(cache_db):
    with parser.text_cache(model_cache_folder=cache_db.parent):
        parser.parse("model A end A;")
        ctx = contextvars.copy_context()
        with ThreadPoolExecutor(1) as pool:
            pool.submit(ctx.run, parser.parse, "model B end B;").result()
        assert _cached_count(cache_db) == 1

    ctx.run(parser.parse, "model C end C;")
    assert _cached_count(cache_db) == 3


@pytest.mark.parametrize("from_tree", [False, True])
def test_casadi_text_cache_options(cache_db, connections, from_tree):
    from pymoca.backends.casadi.api import generate_model, transfer_model

    models = cache_db.parent / "models"
    libs = cache_db.parent / "libs"
    models.mkdir()
    (libs / "Lib").mkdir(parents=True)
    (models / "A.mo").write_text("model A Real x; equation der(x) = -Lib.k * x; end A;")
    (libs / "Lib" / "package.mo").write_text("package Lib constant Real k = 2; end Lib;")

    def compile_model(**options):
        if from_tree:
            tree = parser.modelicapath_to_tree([str(libs)])
            tree.extend(parser.parse((models / "A.mo").read_text(), bypass_cache=True))
            return generate_model(tree, "A", options)
        return transfer_model(str(models), "A", dict(options, modelicapath=str(libs)))

    compile_model(text_cache=False)
    with parser.text_cache(bypass_cache=True):
        compile_model()
    assert not connections

    compile_model(text_cache_folder=cache_db.parent)
    assert len(connections) == 1
    assert _cached_count(cache_db) == (1 if from_tree else 2)


if __name__ == "__main__":
    import pytest as _pytest

    _pytest.main([__file__])
