"""Documentation is generated from the code, so it can be tested like code.

The point of these tests is that no piece of prose in this repository is
allowed to describe a library that does not exist. ``docs/API.md`` is
regenerated and compared; the README's promises about the public surface are
checked against the actual public surface.
"""
from __future__ import annotations

import pathlib
import re
import subprocess
import sys

import pytest

import cardiosynth as cs

ROOT = pathlib.Path(__file__).resolve().parent.parent
README = ROOT / "README.md"
API_DOC = ROOT / "docs" / "API.md"
GENERATOR = ROOT / "tools" / "gen_api_docs.py"


def test_api_reference_is_not_stale():
    """docs/API.md must match what the generator produces from the code."""
    result = subprocess.run([sys.executable, str(GENERATOR), "--check"],
                            capture_output=True, text=True, cwd=ROOT)
    assert result.returncode == 0, (
        f"{result.stdout}{result.stderr}\n"
        "Run: python3 tools/gen_api_docs.py")


def test_api_reference_documents_every_export():
    text = API_DOC.read_text()
    missing = [n for n in cs.__all__ if f"`{n}" not in text]
    assert not missing, f"undocumented public names: {missing}"


def test_readme_scenario_list_matches_the_code():
    """The README prints the scenario catalogue; it must be the real one."""
    text = README.read_text()
    missing = [n for n in cs.SCENARIOS if n not in text]
    assert not missing, f"scenarios absent from README: {missing}"


def test_readme_python_blocks_are_syntactically_valid():
    blocks = re.findall(r"```python\n(.*?)```", README.read_text(), re.S)
    assert len(blocks) > 5
    for i, block in enumerate(blocks):
        try:
            compile(block, f"README block {i}", "exec")
        except SyntaxError as exc:            # pragma: no cover - failure path
            pytest.fail(f"README python block {i} does not parse: {exc}")


def test_documented_topics_all_render():
    text = README.read_text()
    from cardiosynth.help import TOPICS
    missing = [t for t in TOPICS if f'cs.help("{t}")' not in text]
    assert not missing, f"topics not shown in the README: {missing}"


def test_every_module_named_in_the_readme_exists():
    text = README.read_text()
    named = set(re.findall(r"### 5\.\d+ `(\w+)`", text))
    import cardiosynth
    for name in named:
        assert hasattr(cardiosynth, name) or (
            ROOT / "cardiosynth" / f"{name}.py").exists(), name
