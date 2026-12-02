"""Tests for the library suite framework's comparison helpers."""

import json
import math

from library_suite import (
    LibraryDiscovery,
    assert_fingerprint_matches,
    assert_objective_close,
    compare_csv,
    discover_models,
    failure_summary,
    suite_names,
)

from pymoca import tree

import pytest


def _write_csv(path, rows):
    path.write_text("time,Q\n" + "".join(f"{t},{q}\n" for t, q in rows))


def test_compare_csv_applies_tolerance_per_sample(tmp_path):
    """A sample agrees within either tolerance: a tiny offset from zero passes on
    abs_tol and a tiny error on a large value passes on rel_tol."""
    reference = tmp_path / "reference.csv"
    actual = tmp_path / "actual.csv"
    _write_csv(reference, [(0, 0.0), (1, 1000000.0)])
    _write_csv(actual, [(0, 5e-7), (1, 1000000.5)])
    assert compare_csv(actual, reference, abs_tol=1e-6, rel_tol=1e-6) is None
    _write_csv(actual, [(0, 5e-7), (1, 1000002.0)])
    mismatch = compare_csv(actual, reference, abs_tol=1e-6, rel_tol=1e-6)
    assert mismatch.startswith("1 of 4 samples outside tolerance")


def test_compare_csv_rejects_non_finite_mismatch(tmp_path):
    reference = tmp_path / "reference.csv"
    actual = tmp_path / "actual.csv"
    _write_csv(reference, [(0, 1.0), (1, math.inf)])
    _write_csv(actual, [(0, math.inf), (1, math.inf)])
    assert compare_csv(actual, reference, abs_tol=1e-6, rel_tol=1e-6) == "non-finite mismatch in Q"


def test_compare_csv_rejects_timestamp_mismatch(tmp_path):
    reference = tmp_path / "reference.csv"
    actual = tmp_path / "actual.csv"
    _write_csv(reference, [("2020-01-01 00:00:00", 1.0), ("2020-01-01 01:00:00", 2.0)])
    _write_csv(actual, [("2020-01-01 00:00:00", 1.0), ("2020-01-01 02:00:00", 2.0)])
    assert (
        compare_csv(actual, reference, abs_tol=1e-6, rel_tol=1e-6) == "non-numeric mismatch in time"
    )


def test_fingerprint_comparison_keeps_multiplicity(tmp_path):
    expected = tmp_path / "expected.json"
    expected.write_text(json.dumps({"outputs": ["x"], "equations_count": 1}))
    with pytest.raises(AssertionError, match=r"outputs: -\[\] \+\['x'\]"):
        assert_fingerprint_matches({"outputs": ["x", "x"], "equations_count": 1}, expected)


def test_objective_fallback_rejects_non_numeric_cell(tmp_path):
    reference = tmp_path / "reference.csv"
    actual = tmp_path / "actual.csv"
    _write_csv(reference, [(0, 1.0), (1, 2.0)])
    actual.write_text("time,Q\n0,1.0\n1,n/a\n")
    with pytest.raises(AssertionError, match="non-numeric cell"):
        assert_objective_close(actual, reference, "Q", rel_tol=1e-4, cause=AssertionError())


def test_sweep_cli_offers_only_sweepable_suites():
    assert "compliance" not in suite_names(sweepable=True)
    assert "rtc_tools" not in suite_names(sweepable=True)


def test_discovery_rule_selects_example_packages(tmp_path):
    (tmp_path / "Lib.mo").write_text(
        "package Lib\n"
        "  package Examples model A end A; end Examples;\n"
        "  package Validation model B end B; end Validation;\n"
        "  package Tests model C end C; end Tests;\n"
        "end Lib;\n"
    )
    (tmp_path / "Other.mo").write_text(
        "package Other package Validation model D end D; end Validation; end Other;\n"
    )
    rule = {"example_packages": ["Examples", "Validation"], "packages": ["Lib"]}
    discovery = LibraryDiscovery("Lib", tmp_path, tmp_path / "manifest.json", rule=rule)
    assert discover_models(discovery) == ["Lib.Examples.A", "Lib.Validation.B"]


def test_failure_summary_is_one_line():
    assert failure_summary(tree.ModelicaError("first\nsecond")) == "first"
    assert failure_summary(KeyError("x")) == "KeyError: 'x'"
    assert failure_summary(AssertionError()) == "AssertionError"
