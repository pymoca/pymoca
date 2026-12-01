"""Tests for the library sweep CLI's worker supervision."""

from library_suite import LibraryDiscovery, LibrarySuite, write_manifest

from library_sweep import sweep


def test_sweep_retries_model_with_more_memory(tmp_path, capsys):
    library = tmp_path / "library"
    library.mkdir()
    (library / "Lib.mo").write_text(
        "package Lib\n"
        "  package Examples\n"
        "    model Good Real x = 1; end Good;\n"
        "    model Bad Missing m; end Bad;\n"
        "  end Examples;\n"
        "end Lib;\n"
    )
    discovery = LibraryDiscovery("Lib", library, tmp_path / "manifest.json")
    write_manifest(discovery)
    suite = LibrarySuite(expected_dir=tmp_path, cases=[], discovery=discovery)

    # Every worker exceeds 1 MB, so both models are killed and then retried.
    assert sweep(suite, jobs=2, max_mb=1) == 1
    out = capsys.readouterr().out
    assert out.count("Retrying with") == 2
    assert "Success flattening Lib.Examples.Good" in out
    assert "Error flattening Lib.Examples.Bad" in out
