"""Run a SPICE netlist in the course's browser engine (ngspice compiled to WebAssembly) from Python.

The chapters' ``src/*.cir`` files are the netlists the reader edits and simulates in the page. Their tests run the
same engine the browser runs: ``tools/ngspice-wasm/run_netlist.mjs`` loads ``docs/assets/js/ngspice/ngspice.wasm``
and ``spice-core.js`` under Node, which the ``nodejs-wheel-binaries`` package of the dev group provides. No native
ngspice and no Docker are needed.

Usage in a chapter test (``tools/`` is on pytest's ``pythonpath``)::

    from spice import run_netlist

    result = run_netlist(HERE / 'switch_closing.cir')
    result.value('2')            # the voltage of node 2 in an .op analysis
    result['v1#branch']          # a vector, as a NumPy array (complex in an .ac analysis)
    result.measures['ipeak']     # the value of a `.meas` line

Names are lower case; a node voltage is the node's name (``v(2)`` and ``2`` are the same key), a source current is
``<source>#branch`` (ngspice's sign: positive when it flows into the source's positive terminal).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUNNER = ROOT / 'tools' / 'ngspice-wasm' / 'run_netlist.mjs'

# `.meas tran ipeak max i(vfault)`: the second word after .meas is the result's name.
MEAS_NAME = re.compile(r'^\s*\.meas(?:ure)?\s+\w+\s+(\w+)', re.IGNORECASE | re.MULTILINE)
NUMBER = r'[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?'


class SpiceError(RuntimeError):
    """ngspice could not load or simulate the netlist; the message carries its errors and log."""


def key(name: str) -> str:
    """The lookup key of a vector name: lower case, ``v(node)`` written as ``node``."""
    name = name.strip().lower()
    match = re.fullmatch(r'v\((.+)\)', name)
    return match.group(1) if match else name


@dataclass(frozen=True)
class SpiceResult:
    """One simulation: the analysis (``op``, ``dc``, ``ac``, ``tran``), its vectors and its ``.meas`` results."""

    analysis: str
    vectors: dict[str, np.ndarray]
    measures: dict[str, float] = field(default_factory=dict)
    warnings: tuple[str, ...] = ()
    logs: tuple[str, ...] = ()

    def __getitem__(self, name: str) -> np.ndarray:
        """The vector of that name (``result['2']``, ``result['v(2)']`` and ``result['V(2)']`` are the same)."""
        return self.vectors[key(name)]

    def __contains__(self, name: str) -> bool:
        """Whether the simulation produced a vector of that name."""
        return key(name) in self.vectors

    def value(self, name: str) -> float | complex:
        """The single value of a vector, as an .op analysis or a one-frequency .ac analysis gives it."""
        vector = self[name]
        if vector.size != 1:
            raise ValueError(f'{name} has {vector.size} points, not one')
        return vector[0].item()


def _vector(raw: dict) -> np.ndarray:
    if raw.get('complex') is not None:
        pairs = np.asarray(raw['complex'], dtype=float)
        vector = pairs[0::2] + 1j * pairs[1::2]
    else:
        vector = np.asarray(raw['real'], dtype=float)
    vector.flags.writeable = False  # results are cached and shared between tests
    return vector


def _measures(netlist: str, logs: list[str]) -> dict[str, float]:
    names = {name.lower() for name in MEAS_NAME.findall(netlist)}
    found = {}
    for line in logs:
        match = re.match(rf'^\s*(\w+)\s*=\s*({NUMBER})', line)
        if match and match.group(1).lower() in names:
            found[match.group(1).lower()] = float(match.group(2))
    missing = names - found.keys()
    if missing:
        raise SpiceError(f'no result for .meas {", ".join(sorted(missing))}:\n' + '\n'.join(logs))
    return found


def run_spice(netlist: str) -> SpiceResult:
    """Simulate a netlist given as text; raise :class:`SpiceError` when ngspice reports an error."""
    from nodejs_wheel import node

    process = node(
        [str(RUNNER), '-'],
        return_completed_process=True,
        input=netlist,
        capture_output=True,
        text=True,
        encoding='utf-8',
        cwd=ROOT,
    )
    if process.returncode != 0:
        raise SpiceError(f'the runner failed ({process.returncode}):\n{process.stderr}')
    result = json.loads(process.stdout)
    if not result['ok']:
        raise SpiceError('\n'.join(result['errors']) + '\n--- ngspice log ---\n' + '\n'.join(result['logs']))
    return SpiceResult(
        analysis=result['analysis'],
        vectors={key(raw['name']): _vector(raw) for raw in result['vectors']},
        measures=_measures(netlist, result['logs']),
        warnings=tuple(result['warnings']),
        logs=tuple(result['logs']),
    )


@cache
def _run_file(path: Path, mtime_ns: int) -> SpiceResult:
    return run_spice(path.read_text(encoding='utf-8'))


def run_netlist(path: str | Path) -> SpiceResult:
    """Simulate a ``.cir`` file; a file is simulated once per test session unless it changes."""
    path = Path(path).resolve()
    return _run_file(path, path.stat().st_mtime_ns)
