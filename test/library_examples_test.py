"""Pytest parametrized tests over the example models of Modelica libraries.

Each model is flattened through tree.flatten_class. For a standalone sweep,
including CasADi translation, see library_sweep.py.
"""

from __future__ import annotations

import gc
import os
from pathlib import Path

from library_suite import (
    LibraryDiscovery,
    LibrarySuite,
    MEMORY_FAILURE,
    failure_summary,
    library_sha,
    manifest_models,
    manifest_staleness,
    read_failures,
)

from pymoca import ast, parser, tree

import pytest  # type: ignore[import-untyped]

MY_DIR = os.path.dirname(os.path.realpath(__file__))
LIBRARIES_DIR = Path(MY_DIR) / "libraries"
EXPECTED_DIR = Path(MY_DIR) / "expected"

# Known-missing feature to error signature map to xfail
KNOWN_MISSING_FEATURES = {
    "ExternalObject": "Extends name ExternalObject not found",
}

# Fast CI smoke subset (msl_smoke marker): one known-green model per Modelica
# sub-package, chosen from per-model timings, plus two canonical Blocks examples.
MSL_SMOKE_MODELS = frozenset(
    {
        "Modelica.Blocks.Examples.BusUsage",
        "Modelica.Blocks.Examples.PID_Controller",
        "Modelica.Clocked.Examples.Systems.Utilities.ComponentsMixingUnit."
        "MixingUnitWithContinuousControl",
        "Modelica.ComplexBlocks.Examples.TestConversionBlock",
        "Modelica.Electrical.Digital.Examples.DFFREGSRH",
        "Modelica.Fluid.Examples.ControlledTankSystem.Utilities.NormalOperation",
        "Modelica.Magnetic.FluxTubes.Examples.Utilities.TranslatoryArmatureAndStopper",
        "Modelica.Math.Random.Examples.GenerateRandomNumbers",
        "Modelica.Mechanics.Translational.Examples.Utilities.SpringDamperNoRelativeStates",
        "Modelica.Media.Examples.SolveOneNonlinearEquation.InverseIncompressible_sh_T",
        "Modelica.StateGraph.Examples.Utilities.Source",
        "Modelica.Thermal.HeatTransfer.Examples.Utilities.Conduction",
        "Modelica.Utilities.Examples.WriteRealMatrixToFile",
    }
)
SMOKE_MODELS = {"msl": MSL_SMOKE_MODELS}

# ---------------------------------------------------------------------------
# Discovery
# ---------------------------------------------------------------------------


def _suite(name: str, checkout: str, *dependencies: str, **rule) -> LibrarySuite:
    """Suite of the example models in a test/libraries checkout, named for its pytest mark."""
    discovery = LibraryDiscovery(
        library=checkout,
        root=LIBRARIES_DIR / checkout,
        manifest_path=EXPECTED_DIR / name / "manifest.json",
        dependencies=[LIBRARIES_DIR / dependency for dependency in dependencies],
        rule=rule,
    )
    # No cases: these suites regenerate a discovery manifest, not golden fingerprints.
    return LibrarySuite(expected_dir=EXPECTED_DIR / name, cases=[], discovery=discovery)


# Model names come from a checked-in manifest rather than a walk of the parsed
# library, so importing this module costs a JSON read. Regenerate it whenever a
# submodule pointer moves (test_manifest_current fails until you do):
#   python test/library_suite.py --regenerate <suite>
SUITES = {
    "msl": _suite("msl", "MSL-4.0.x"),
    "ibpsa": _suite(
        "ibpsa",
        "IBPSA",
        "MSL-4.1.x",
        example_packages=["Examples", "Validation"],
        packages=["IBPSA"],
    ),
    "openipsl": _suite(
        "openipsl",
        "OpenIPSL",
        "MSL-4.0.x",
        example_packages=["Examples", "Tests"],
        packages=["OpenIPSL"],
    ),
    "thermofluidstream": _suite(
        "thermofluidstream",
        "ThermofluidStream",
        "MSL-4.1.x",
        example_packages=["Examples", "Tests"],
        packages=["ThermofluidStream"],
    ),
    "thermopower": _suite(
        "thermopower",
        "ThermoPower",
        "MSL-3.2.3",
        example_packages=["Examples", "Test"],
        packages=["ThermoPower"],
    ),
}


def _discovery(name: str) -> LibraryDiscovery:
    discovery = SUITES[name].discovery
    assert discovery is not None
    return discovery


def _available(name: str) -> bool:
    """Whether the suite's library and dependency submodules are initialized."""
    return all(
        Path(path).is_dir() and any(Path(path).iterdir())
        for path in _discovery(name).modelicapath()
    )


# Library trees of lazy-parse stubs, shared by every test in the process (--forked
# children inherit them copy-on-write). Built on first use, not at import, so a
# run that collects but never flattens (the default fast suite) does not pay it.
_trees: dict[str, ast.Tree] = {}


def _get_tree(name: str) -> ast.Tree:
    if name not in _trees:
        _trees[name] = parser.modelicapath_to_tree(_discovery(name).modelicapath())
    return _trees[name]


# ---------------------------------------------------------------------------
# Pytest tests
# ---------------------------------------------------------------------------

# Tests run in-process by default; --forked (Unix) boxes each model in a subprocess
# but is opt-in, since fork() from a multi-threaded xdist worker is deadlock-prone.


# Yield the shared tree: flattening never mutates the parsed AST (guarded by the
# pickle checks in conftest_parse), so tests can reuse one tree.
@pytest.fixture(scope="function")
def library_tree(suite_name: str):
    yield _get_tree(suite_name)
    # Flattening builds large cyclic InstanceClass graphs that reference counting
    # alone can't reclaim. Force a collection between models so in-process runs
    # don't accumulate cyclic garbage.
    gc.collect()


def _suite_param(name: str, *values, **kwargs):
    marks = [getattr(pytest.mark, name)]
    if not _available(name):
        marks.append(pytest.mark.skip(reason=f"{_discovery(name).library} submodule missing"))
    return pytest.param(name, *values, marks=marks + kwargs.pop("marks", []), **kwargs)


def _example_params() -> list:
    """All manifest models of every suite, smoke models carrying the msl_smoke mark."""
    params = []
    for name in SUITES:
        models = manifest_models(_discovery(name))
        smoke = SMOKE_MODELS.get(name, frozenset())
        missing = smoke - set(models)
        assert not models or not missing, f"{name} smoke models not in manifest: {sorted(missing)}"
        for model in models:
            marks = [pytest.mark.msl_smoke] if model in smoke else []
            params.append(_suite_param(name, model, id=model, marks=marks))
    return params


@pytest.mark.parametrize("suite_name", [_suite_param(name, id=name) for name in SUITES])
def test_manifest_current(suite_name: str):
    """Fail with the regeneration command when a manifest no longer matches its library."""
    discovery = _discovery(suite_name)
    if library_sha(discovery.root) is None:
        pytest.skip(f"{discovery.library} is not a git checkout")
    assert discovery.manifest_path.is_file(), (
        f"{discovery.manifest_path} is missing; "
        f"rerun: python test/library_suite.py --regenerate {suite_name}"
    )
    staleness = manifest_staleness(discovery, suite_name)
    assert staleness is None, staleness


# Known failures per suite, recorded by: python test/library_sweep.py <suite> --record-failures
FAILURES = {name: read_failures(suite) for name, suite in SUITES.items()}


@pytest.mark.library
@pytest.mark.parametrize("suite_name, model_name", _example_params())
def test_library_example(suite_name: str, model_name: str, library_tree):
    """Flatten a model, xfailing only a recorded failure that still fails the same way."""
    expected = FAILURES[suite_name].get(model_name)
    if expected == MEMORY_FAILURE:
        pytest.skip(f"exceeds sweep worker memory, run: python test/library_sweep.py {suite_name}")
    try:
        flat_instance = tree.flatten_class(library_tree, model_name)
    except Exception as exc:
        if expected is not None and failure_summary(exc) == expected:
            pytest.xfail(expected)
        for feature, signature in KNOWN_MISSING_FEATURES.items():
            if signature in str(exc):
                pytest.xfail(f"{feature} not supported yet")
        raise
    assert flat_instance is not None
    assert (
        expected is None
    ), f"{model_name} now passes, rerun: python test/library_sweep.py {suite_name} --record-failures"
