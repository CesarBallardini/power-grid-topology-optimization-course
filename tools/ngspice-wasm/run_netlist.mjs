// Run one netlist in the browser's ngspice engine, under Node, and print the result as JSON.
//
// The engine and the session logic are the files the site serves (docs/assets/js/ngspice/ngspice.js and
// spice-core.js), so a test of a chapter's .cir runs exactly what the reader's browser runs.
//
// Usage, from the repository root:
//   node tools/ngspice-wasm/run_netlist.mjs <file.cir>    (or "-" to read the netlist from stdin)
//
// Output: the object NgspiceSession.run() returns (ok, plot, analysis, logs, errors, warnings, elapsedMs), with
// each vector's typed arrays turned into plain arrays: `real` for a real vector, `complex` as interleaved
// [re0, im0, re1, im1, ...] for a complex one. tools/spice.py reads it.

import { readFileSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

const here = path.dirname(fileURLToPath(import.meta.url));
const engineDir = path.resolve(here, '../../docs/assets/js/ngspice');
const toUrl = (f) => pathToFileURL(path.join(engineDir, f)).href;

const source = process.argv[2];
if (!source) {
  console.error('usage: node tools/ngspice-wasm/run_netlist.mjs <file.cir | ->');
  process.exit(2);
}
const netlist = readFileSync(source === '-' ? 0 : source, 'utf8');

const { default: createNgspice } = await import(toUrl('ngspice.js'));
const { NgspiceSession } = await import(toUrl('spice-core.js'));

const session = await NgspiceSession.create(createNgspice);
const result = session.run(netlist);
result.vectors = result.vectors.map((v) => ({
  ...v,
  real: v.real ? Array.from(v.real) : undefined,
  complex: v.complex ? Array.from(v.complex) : undefined,
}));
process.stdout.write(JSON.stringify(result));
