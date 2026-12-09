"""The browser's SPICE engine (ngspice compiled to WebAssembly) and the Python runner the chapter tests use.

``tools/ngspice-wasm/test/node-smoke.mjs`` checks the engine itself under Node, through the same ``spice-core.js``
the page's worker loads: an .op divider, an RC .tran against its closed form, an .ac low-pass, a .dc sweep, syntax
errors, and a fresh session after ``quit``. The other tests check ``tools/spice.py`` on small circuits whose answers
are known by hand.
"""

import math
from pathlib import Path

import pytest

from spice import SpiceError, key, run_spice

ROOT = Path(__file__).resolve().parents[1]
ENGINE = ROOT / 'docs' / 'assets' / 'js' / 'ngspice'


def test_engine_files_are_present():
    for name in ('ngspice.js', 'ngspice.wasm', 'spice-core.js', 'spice-worker.js', 'spice-client.js'):
        assert (ENGINE / name).is_file(), name
    assert (ENGINE / 'LICENSE-ngspice.txt').read_text(encoding='utf-8').count('Modified BSD') >= 1
    assert (ENGINE.parent / 'spice-embed.js').is_file()


def test_node_smoke_test_passes():
    from nodejs_wheel import node

    process = node(
        [str(ROOT / 'tools' / 'ngspice-wasm' / 'test' / 'node-smoke.mjs')],
        return_completed_process=True,
        capture_output=True,
        text=True,
        encoding='utf-8',
        cwd=ROOT,
    )
    assert process.returncode == 0, process.stdout + process.stderr


def test_key_normalises_node_voltages():
    assert key('V(2)') == '2'
    assert key('v(out)') == 'out'
    assert key('V1#branch') == 'v1#branch'


def test_op_divider():
    result = run_spice('divider\nV1 1 0 DC 10\nR1 1 2 1k\nR2 2 0 1k\n.op\n.end\n')
    assert result.analysis == 'op'
    assert result.value('2') == pytest.approx(5.0, abs=1e-12)
    assert result.value('v(1)') == pytest.approx(10.0, abs=1e-12)
    # ngspice's sign: the current flows out of the source's positive terminal, so it is negative.
    assert result.value('v1#branch') == pytest.approx(-5e-3, abs=1e-15)


def test_ac_single_frequency_gives_a_phasor():
    # At omega = 1 rad/s a 1 H coil is j1 ohm: V(out) = 1 * j1 / (1 + j1) = 0.5 + j0.5.
    f = 1 / (2 * math.pi)
    result = run_spice(f'rl\nV1 in 0 AC 1\nR1 in out 1\nL1 out 0 1\n.ac lin 1 {f!r} {f!r}\n.end\n')
    assert result.analysis == 'ac'
    assert result.value('out') == pytest.approx(0.5 + 0.5j, abs=1e-8)


def test_tran_and_meas():
    result = run_spice(
        'rc\nV1 in 0 PWL(0 0 1n 1)\nR1 in out 1k\nC1 out 0 1u\n.tran 10u 5m\n.meas tran vfin find v(out) at=5m\n.end\n'
    )
    assert result.analysis == 'tran'
    # .meas results carry the six significant digits ngspice prints; read the vectors for more.
    assert result.measures['vfin'] == pytest.approx(1 - math.exp(-5), abs=2e-3)
    assert result['time'][-1] == pytest.approx(5e-3)


def test_vectors_are_read_only():
    result = run_spice('divider\nV1 1 0 DC 10\nR1 1 2 1k\nR2 2 0 1k\n.op\n.end\n')
    with pytest.raises(ValueError):
        result['2'][0] = 0.0


def test_errors_raise_with_the_log():
    with pytest.raises(SpiceError, match='not a valid resistor'):
        run_spice('broken\nV1 1 0 DC 10\nR1 1 2\n.op\n.end\n')
