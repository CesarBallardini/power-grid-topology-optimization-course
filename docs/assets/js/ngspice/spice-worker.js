// Web Worker (ES module) that runs ngspice compiled to WebAssembly.
//
// Created with: new Worker(new URL('./spice-worker.js', import.meta.url), { type: 'module' })
//
// Protocol:
//   on start, the worker loads the engine and posts {type: 'ready'} or
//   {type: 'init-error', error};
//   the main thread sends {id, netlist};
//   the worker answers {id, result}, where result is the object that
//   NgspiceSession.run() returns (see spice-core.js).
//
// ngspice runs synchronously with the "run" command (this build has no
// pthreads, so bg_run does not exist). While it simulates, the worker does
// not handle other messages; the client enforces the time limit.

import createNgspice from './ngspice.js';
import { NgspiceSession } from './spice-core.js';

let sessionPromise = null;

function getSession() {
  if (!sessionPromise) {
    sessionPromise = NgspiceSession.create(createNgspice, {
      // ngspice.wasm lives next to this file, whatever the site's path.
      locateFile: (path) => new URL(path, import.meta.url).href,
    });
    // If loading fails, the next request may try again.
    sessionPromise.catch(() => {
      sessionPromise = null;
    });
  }
  return sessionPromise;
}

function failure(message, logs = []) {
  return {
    ok: false,
    plot: '',
    analysis: null,
    vectors: [],
    logs,
    errors: [message],
    warnings: [],
    status: '',
    elapsedMs: 0,
  };
}

self.addEventListener('message', async (event) => {
  const { id, netlist } = event.data || {};
  if (id === undefined) return;
  let session;
  try {
    session = await getSession();
  } catch (e) {
    self.postMessage({ id, result: failure(`Could not load ngspice: ${e && e.message ? e.message : e}`) });
    return;
  }
  try {
    const result = session.run(String(netlist ?? ''));
    if (session.dead) {
      // ngspice asked to be unloaded: the next simulation uses a new engine.
      sessionPromise = null;
    }
    self.postMessage({ id, result });
  } catch (e) {
    // A WebAssembly trap (abort, out-of-bounds access) leaves the module in an
    // invalid state: it is discarded and created again on the next request.
    sessionPromise = null;
    const logs = session.lines ? session.lines.map((l) => l.line) : [];
    self.postMessage({ id, result: failure(`The ngspice engine failed: ${e && e.message ? e.message : e}`, logs) });
  }
});

getSession().then(
  () => self.postMessage({ type: 'ready' }),
  (e) => self.postMessage({ type: 'init-error', error: String(e && e.message ? e.message : e) }),
);
