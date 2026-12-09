"""Every SPICE netlist of the chapters' src folders simulates, is shown in the book, and is tested.

A chapter's ``src/<name>.cir`` is the netlist a page offers to edit and simulate in the browser (a ```spice block
that includes it with ``--8<--``). Each one must simulate without an ngspice error in the browser's engine, be
included by some page, and be named by a ``test_*.py`` of its folder, which compares its results with the
chapter's Python code. This mirrors ``tests/test_octave_sources.py`` for the ``.m`` files.
"""

from pathlib import Path

import pytest

from spice import run_netlist

ROOT = Path(__file__).resolve().parents[1]
NETLISTS = sorted(ROOT.glob('docs/part-*/*/src/*.cir'))
PAGES = sorted(ROOT.glob('docs/**/*.md'))


def _id(path: Path) -> str:
    return path.relative_to(ROOT / 'docs').as_posix()


@pytest.mark.parametrize('netlist', NETLISTS, ids=_id)
def test_netlist_simulates(netlist):
    result = run_netlist(netlist)
    assert result.vectors


@pytest.mark.parametrize('netlist', NETLISTS, ids=_id)
def test_netlist_is_included_by_a_page(netlist):
    include = f'--8<-- "{netlist.relative_to(ROOT).as_posix()}"'
    assert any(include in page.read_text(encoding='utf-8') for page in PAGES), f'no page includes {include}'


@pytest.mark.parametrize('netlist', NETLISTS, ids=_id)
def test_netlist_is_tested(netlist):
    tests = netlist.parent.glob('test_*.py')
    assert any(netlist.name in test.read_text(encoding='utf-8') for test in tests), (
        f'no test_*.py in {netlist.parent.name} names {netlist.name}'
    )


def test_netlists_use_lf_line_endings():
    assert [_id(n) for n in NETLISTS if b'\r' in n.read_bytes()] == []
