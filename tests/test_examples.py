"""Every example script in examples/ must run to completion offline."""

import runpy
from pathlib import Path

import pytest

EXAMPLES = sorted((Path(__file__).resolve().parent.parent / "examples").glob("*.py"))


@pytest.mark.parametrize("script", EXAMPLES, ids=lambda p: p.name)
def test_example_runs(script, monkeypatch, capsys):
    monkeypatch.setenv("LC_MODEL", "rules")
    runpy.run_path(str(script), run_name="__main__")
    assert capsys.readouterr().out.strip()
