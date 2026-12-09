// Smoke test of ngspice in WebAssembly, run with Node (>= 18).
//
// Imports the same ngspice.js and the same logic (spice-core.js) that the
// browser worker uses, simulates known circuits and compares them with values
// worked out by hand. Exits with code 1 if anything fails.
//
// Usage, from the repository root:
//   node tools/ngspice-wasm/test/node-smoke.mjs

import { fileURLToPath, pathToFileURL } from 'node:url';
import path from 'node:path';

const here = path.dirname(fileURLToPath(import.meta.url));
const engineDir = path.resolve(here, '../../../docs/assets/js/ngspice');
const toUrl = (f) => pathToFileURL(path.join(engineDir, f)).href;

const { default: createNgspice } = await import(toUrl('ngspice.js'));
const { NgspiceSession } = await import(toUrl('spice-core.js'));

let failures = 0;
function check(label, cond, detail = '') {
  console.log(`${cond ? 'OK  ' : 'FAIL'} ${label}${detail ? `  ${detail}` : ''}`);
  if (!cond) failures += 1;
}

function vec(result, name) {
  return result.vectors.find((v) => v.name.toLowerCase() === name.toLowerCase());
}

const t0 = performance.now();
const session = await NgspiceSession.create(createNgspice);
console.log(`Engine loaded in ${(performance.now() - t0).toFixed(0)} ms`);

// 1. Voltage divider: 10 V across two equal resistors => V(2) = 5 V.
const op = session.run(`voltage divider
V1 1 0 DC 10
R1 1 2 1k
R2 2 0 1k
.op
.end`);
check('.op ok', op.ok, JSON.stringify(op.errors));
check('.op analysis detected', op.analysis === 'op', op.plot);
const v2 = vec(op, 'v(2)') || vec(op, '2');
check('.op V(2) = 5 V (±1e-9)', v2 && Math.abs(v2.real[0] - 5) < 1e-9, v2 ? `V(2) = ${v2.real[0]}` : 'no vector');
const i1 = vec(op, 'v1#branch');
check('.op I(V1) = -5 mA (±1e-12)', i1 && Math.abs(i1.real[0] + 5e-3) < 1e-12, i1 ? `I(V1) = ${i1.real[0]}` : 'no vector');
console.log(`   ${op.vectors.length} vectors, ${op.elapsedMs} ms`);

// 2. RC step: R = 1 kΩ, C = 1 µF, tau = 1 ms; V(out)(t) = 1 - exp(-t/tau).
const tran = session.run(`RC step
V1 in 0 PWL(0 0 1n 1)
R1 in out 1k
C1 out 0 1u
.tran 10u 5m
.end`);
check('.tran ok', tran.ok, JSON.stringify(tran.errors));
check('.tran analysis detected', tran.analysis === 'tran', tran.plot);
const time = vec(tran, 'time');
const vout = vec(tran, 'v(out)') || vec(tran, 'out');
check('.tran vectors time and v(out)', !!(time && vout && time.length === vout.length && time.length > 10));
if (time && vout) {
  let maxErr = 0;
  for (let k = 0; k < time.length; k += 1) {
    const t = time.real[k];
    if (t < 1e-5) continue;
    const expected = 1 - Math.exp(-(t - 1e-9) / 1e-3);
    maxErr = Math.max(maxErr, Math.abs(vout.real[k] - expected));
  }
  check('.tran |V(out) - (1 - e^(-t/τ))| < 5e-3', maxErr < 5e-3, `max error = ${maxErr.toExponential(3)}, ${time.length} points`);
  const last = vout.real[vout.length - 1];
  check('.tran V(out)(5 ms) ≈ 1 - e^-5 = 0.99326', Math.abs(last - (1 - Math.exp(-5))) < 2e-3, `V(out) = ${last}`);
}
check('.tran units', time && time.unit === 's' && vout && vout.unit === 'V');
console.log(`   ${tran.vectors.length} vectors, ${tran.elapsedMs} ms`);

// 3. .ac of an RC low-pass: at f = 1/(2πRC) the gain is 1/√2 and the phase -45°.
const ac = session.run(`RC low-pass
V1 in 0 AC 1
R1 in out 1k
C1 out 0 1u
.ac dec 10 10 100k
.end`);
check('.ac ok', ac.ok, JSON.stringify(ac.errors));
check('.ac analysis detected', ac.analysis === 'ac', ac.plot);
const freq = vec(ac, 'frequency');
const vac = vec(ac, 'v(out)') || vec(ac, 'out');
check('.ac v(out) complex', !!(vac && vac.complex && vac.complex.length === 2 * vac.length));
if (freq && vac) {
  const fc = 1 / (2 * Math.PI * 1e3 * 1e-6);
  let k = 0;
  for (let j = 0; j < freq.length; j += 1) {
    // frequency is complex too in ngspice (zero imaginary part).
    const fj = freq.complex ? freq.complex[2 * j] : freq.real[j];
    const fk = freq.complex ? freq.complex[2 * k] : freq.real[k];
    if (Math.abs(Math.log(fj / fc)) < Math.abs(Math.log(fk / fc))) k = j;
  }
  const f = freq.complex ? freq.complex[2 * k] : freq.real[k];
  const re = vac.complex[2 * k];
  const im = vac.complex[2 * k + 1];
  const w = 2 * Math.PI * f * 1e-3;
  const expRe = 1 / (1 + w * w);
  const expIm = -w / (1 + w * w);
  check('.ac H(jω) = 1/(1 + jωRC) (±1e-9)', Math.abs(re - expRe) < 1e-9 && Math.abs(im - expIm) < 1e-9, `f = ${f.toFixed(2)} Hz, H = ${re.toFixed(6)} ${im < 0 ? '-' : '+'} j${Math.abs(im).toFixed(6)}`);
}

// 4. .dc sweep: V(2) = Vin/2 at every point.
const dc = session.run(`dc sweep
V1 1 0 DC 0
R1 1 2 1k
R2 2 0 1k
.dc V1 0 10 1
.end`);
check('.dc ok', dc.ok, JSON.stringify(dc.errors));
check('.dc analysis detected', dc.analysis === 'dc', dc.plot);
const sweep = vec(dc, 'v-sweep') || vec(dc, 'v1');
const vdc = vec(dc, 'v(2)') || vec(dc, '2');
check('.dc 11 points with V(2) = Vin/2', !!(sweep && vdc && vdc.length === 11 && vdc.real.every((v, j) => Math.abs(v - sweep.real[j] / 2) < 1e-9)));

// 5. Syntax errors: they must be reported in errors, without breaking the engine.
const bad = session.run(`broken netlist
V1 1 0 DC 10
R1 1 2
.op
.end`);
check('invalid line reported as an error', !bad.ok && bad.errors.length > 0, JSON.stringify(bad.errors.slice(0, 2)));
const bad2 = session.run(`missing subcircuit
V1 1 0 DC 10
R1 1 2 1k
X1 2 0 nosub
.op
.end`);
check('unknown subcircuit reported', !bad2.ok && bad2.errors.some((e) => /unknown subckt/i.test(e)), JSON.stringify(bad2.errors.slice(0, 2)));

// 6. The engine still works after the errors.
const again = session.run(`once more
V1 1 0 DC 3
R1 1 0 1k
.op
.end`);
const i3 = vec(again, 'v1#branch');
check('the engine recovers after an error', again.ok && i3 && Math.abs(i3.real[0] + 3e-3) < 1e-12, i3 ? `I(V1) = ${i3.real[0]}` : JSON.stringify(again.errors));

// 7. "quit" in a .control section unloads ngspice: the session is marked
//    and a new session (what the worker does) works again.
const quit = session.run(`quit
V1 1 0 1
R1 1 0 1
.control
quit
.endc
.end`);
check('quit marks the session as unloaded', !quit.ok && session.dead, JSON.stringify(quit.errors));
const fresh = await NgspiceSession.create(createNgspice);
const after = fresh.run(`new session
V1 1 0 DC 2
R1 1 0 1k
.op
.end`);
const i4 = vec(after, 'v1#branch');
check('a new session works after quit', after.ok && i4 && Math.abs(i4.real[0] + 2e-3) < 1e-12, i4 ? `I(V1) = ${i4.real[0]}` : JSON.stringify(after.errors));

console.log(failures ? `\n${failures} checks failed` : '\nAll checks passed');
process.exit(failures ? 1 : 0);
