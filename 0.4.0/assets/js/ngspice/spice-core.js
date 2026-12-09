// Pure logic of a session of ngspice compiled to WebAssembly.
//
// This module depends on neither the DOM nor Web Workers: both
// spice-worker.js (in the browser) and tools/ngspice-wasm/test/node-smoke.mjs
// (in Node) use it, so the test exercises exactly the same code.
//
// Usage:
//   import createNgspice from './ngspice.js';
//   import { NgspiceSession } from './spice-core.js';
//   const session = await NgspiceSession.create(createNgspice);
//   const result = session.run('divider\nV1 1 0 10\nR1 1 2 1k\nR2 2 0 1k\n.op\n.end');
//
// Notes on memory: the module's HEAP* views are replaced when the
// WebAssembly memory grows. So they are never kept in variables: they are
// read again from the module (mod.HEAPU32, mod.HEAPF64, ...) after each call
// to an ngspice function.

// Offsets of struct vector_info in wasm32 (sharedspice.h of ngspice-47):
//   char *v_name @0; int v_type @4; short v_flags @8;
//   double *v_realdata @12; ngcomplex_t *v_compdata @16; int v_length @20
const VI_NAME = 0;
const VI_TYPE = 4;
const VI_FLAGS = 8;
const VI_REALDATA = 12;
const VI_COMPDATA = 16;
const VI_LENGTH = 20;

// Flags from dvec.h.
const VF_REAL = 1;
const VF_COMPLEX = 2;

// enum simulation_types from sim.h, with the unit where there is one.
const VECTOR_TYPES = [
  ['notype', ''],
  ['time', 's'],
  ['frequency', 'Hz'],
  ['voltage', 'V'],
  ['current', 'A'],
  ['voltage-density', 'V/√Hz'],
  ['current-density', 'A/√Hz'],
  ['sqr-voltage-density', 'V²/Hz'],
  ['sqr-current-density', 'A²/Hz'],
  ['sqr-voltage', 'V²'],
  ['sqr-current', 'A²'],
  ['pole', ''],
  ['zero', ''],
  ['s-param', ''],
  ['temperature', '°C'],
  ['resistance', 'Ω'],
  ['impedance', 'Ω'],
  ['admittance', 'S'],
  ['power', 'W'],
  ['phase', '°'],
  ['decibel', 'dB'],
  ['capacitance', 'F'],
  ['charge', 'C'],
];

// Analyses recognised from the plot name ("op1", "tran2", ...).
const ANALYSES = ['op', 'dc', 'ac', 'tran', 'noise', 'tf', 'disto', 'pz', 'sens', 'sp', 'pss'];

// stderr lines taken as errors (not mere warnings).
const ERROR_PATTERNS = [
  /^\s*error\b/i,
  /\berror\b/i,
  /\bfatal\b/i,
  /timestep too small/i,
  /singular matrix/i,
  /simulation\(s\) aborted/i,
  /\bno such vector\b/i,
  /unknown (subckt|model|device|parameter)/i,
  /could not find/i,
  /no circuit loaded/i,
  /iteration limit reached/i,
  /gmin stepping failed/i,
  /source stepping failed/i,
];

// stderr lines that ngspice emits when there is no real error.
const BENIGN_PATTERNS = [
  /^\s*warning\b/i,
  /^\s*note\b/i,
  /using spinit file/i,
];

// ngspice warnings that are errors for whoever writes the netlist: the line
// is dropped, so the circuit simulated is not the one written.
const IGNORED_LINE_PATTERNS = [
  /is not a valid .* line, ignored/i,
  /could not be set up properly, ignored/i,
  /unknown parameter/i,
];

function classifyStderr(line) {
  if (IGNORED_LINE_PATTERNS.some((re) => re.test(line))) return 'error';
  if (BENIGN_PATTERNS.some((re) => re.test(line))) {
    return /^\s*warning\b/i.test(line) ? 'warning' : 'info';
  }
  return ERROR_PATTERNS.some((re) => re.test(line)) ? 'error' : 'info';
}

/** Infers the analysis type from the ngspice plot name. */
export function analysisFromPlot(plotName) {
  const base = String(plotName || '').toLowerCase().replace(/\d+$/, '');
  return ANALYSES.includes(base) ? base : base || 'unknown';
}

/** Prepares the netlist text: normalises line endings and ensures ".end". */
export function netlistLines(netlist) {
  const lines = String(netlist).replace(/\r\n?/g, '\n').split('\n');
  while (lines.length && lines[lines.length - 1].trim() === '') lines.pop();
  if (lines.length === 0) {
    throw new Error('The netlist is empty');
  }
  const hasEnd = lines.some((l) => /^\s*\.end\s*$/i.test(l));
  if (!hasEnd) lines.push('.end');
  return lines;
}

/** Tells whether the netlist has its own .control section (which already runs commands). */
export function hasControlSection(lines) {
  return lines.some((l) => /^\s*\.control\b/i.test(l));
}

export class NgspiceSession {
  /**
   * Creates the WebAssembly module, registers the callbacks and initialises ngspice.
   * @param {Function} createNgspice factory exported by ngspice.js
   * @param {object} [moduleArgs] arguments for the factory (for example locateFile)
   */
  static async create(createNgspice, moduleArgs = {}) {
    const mod = await createNgspice({
      print: () => {},
      printErr: () => {},
      ...moduleArgs,
    });
    const session = new NgspiceSession(mod);
    session.init();
    return session;
  }

  constructor(mod) {
    this.mod = mod;
    this.lines = [];
    this.lastStatus = '';
    this.exitInfo = null;
    // When ngspice asks to be unloaded (fatal error or "quit"), its internal
    // state can no longer be trusted: the session's user must create another.
    this.dead = false;
    this.callbacks = [];
  }

  init() {
    const mod = this.mod;
    const add = (fn, sig) => {
      const ptr = mod.addFunction(fn, sig);
      this.callbacks.push(ptr);
      return ptr;
    };

    // int SendChar(char *text, int id, void *user)
    const sendChar = add((strPtr) => {
      this.pushOutput(mod.UTF8ToString(strPtr));
      return 0;
    }, 'iiii');

    // int SendStat(char *status, int id, void *user)
    const sendStat = add((strPtr) => {
      this.lastStatus = mod.UTF8ToString(strPtr);
      return 0;
    }, 'iiii');

    // int ControlledExit(int status, bool unload, bool quit, int id, void *user)
    const controlledExit = add((status, unload, quit) => {
      this.exitInfo = { status, unload: !!unload, quit: !!quit };
      this.dead = true;
      return 0;
    }, 'iiiiii');

    // int SendData(pvecvaluesall, int count, int id, void *user)
    // The results are read at the end with ngGet_Vec_Info; nothing is copied here.
    const sendData = add(() => 0, 'iiiii');

    // int SendInitData(pvecinfoall, int id, void *user)
    const sendInitData = add(() => 0, 'iiii');

    // int BGThreadRunning(bool running, int id, void *user)
    // Without pthreads bg_run is never used, but ngspice requires the callback.
    const bgRunning = add(() => 0, 'iiii');

    const rc = mod._ngSpice_Init(sendChar, sendStat, controlledExit, sendData, sendInitData, bgRunning, 0);
    if (rc !== 0) {
      throw new Error(`ngSpice_Init returned ${rc}`);
    }
  }

  pushOutput(text) {
    // ngspice prefixes each line it sends with "stdout " or "stderr ".
    let stream = 'stdout';
    let line = text;
    const m = /^(stdout|stderr) ?/.exec(text);
    if (m) {
      stream = m[1];
      line = text.slice(m[0].length);
    }
    this.lines.push({ stream, line });
  }

  /** Runs an ngspice command. Returns true if ngspice reported no error. */
  command(cmd) {
    const mod = this.mod;
    const size = mod.lengthBytesUTF8(cmd) + 1;
    const ptr = mod._malloc(size);
    try {
      mod.stringToUTF8(cmd, ptr, size);
      return mod._ngSpice_Command(ptr) === 0;
    } finally {
      mod._free(ptr);
    }
  }

  /** Loads the netlist with ngSpice_Circ (a NULL-terminated char**). */
  loadCircuit(lines) {
    const mod = this.mod;
    const ptrs = [];
    const arr = mod._malloc(4 * (lines.length + 1));
    try {
      for (const line of lines) {
        const size = mod.lengthBytesUTF8(line) + 1;
        const p = mod._malloc(size);
        mod.stringToUTF8(line, p, size);
        ptrs.push(p);
      }
      // HEAPU32 is read after every _malloc: any of them may have grown the memory.
      const heap = mod.HEAPU32;
      ptrs.forEach((p, i) => {
        heap[(arr >> 2) + i] = p;
      });
      heap[(arr >> 2) + ptrs.length] = 0;
      return mod._ngSpice_Circ(arr) === 0;
    } finally {
      for (const p of ptrs) mod._free(p);
      mod._free(arr);
    }
  }

  /** Reads every vector of the current plot. */
  readVectors() {
    const mod = this.mod;
    const plotPtr = mod._ngSpice_CurPlot();
    const plot = plotPtr ? mod.UTF8ToString(plotPtr) : '';
    const vectors = [];
    if (!plotPtr || plot === 'const') {
      return { plot, vectors };
    }

    // char** owned by ngspice: not freed.
    const listPtr = mod._ngSpice_AllVecs(plotPtr);
    const names = [];
    if (listPtr) {
      for (let i = 0; ; i += 1) {
        const p = mod.HEAPU32[(listPtr >> 2) + i];
        if (!p) break;
        names.push(mod.UTF8ToString(p));
      }
    }

    for (const name of names) {
      const size = mod.lengthBytesUTF8(name) + 1;
      const namePtr = mod._malloc(size);
      let info = 0;
      try {
        mod.stringToUTF8(name, namePtr, size);
        info = mod._ngGet_Vec_Info(namePtr);
      } finally {
        mod._free(namePtr);
      }
      if (!info) continue;

      const heap32 = mod.HEAP32;
      const heapU32 = mod.HEAPU32;
      const vType = heap32[(info + VI_TYPE) >> 2];
      const vFlags = mod.HEAP16[(info + VI_FLAGS) >> 1];
      const realPtr = heapU32[(info + VI_REALDATA) >> 2];
      const compPtr = heapU32[(info + VI_COMPDATA) >> 2];
      const length = heap32[(info + VI_LENGTH) >> 2];
      const vName = mod.UTF8ToString(heapU32[(info + VI_NAME) >> 2]) || name;
      const [type, unit] = VECTOR_TYPES[vType] || ['notype', ''];

      const vec = { name: vName, type, unit, length };
      const f64 = mod.HEAPF64;
      if ((vFlags & VF_COMPLEX) && compPtr) {
        // ngcomplex_t = { double re; double im; } => interleaved re/im pairs.
        const start = compPtr >> 3;
        vec.complex = Array.from(f64.subarray(start, start + 2 * length));
      } else if ((vFlags & VF_REAL) && realPtr) {
        const start = realPtr >> 3;
        vec.real = Array.from(f64.subarray(start, start + length));
      } else {
        vec.real = [];
      }
      vectors.push(vec);
    }
    return { plot, vectors };
  }

  /**
   * Simulates a complete netlist and returns a serialisable result.
   * @param {string} netlist SPICE text; the first line is the title
   */
  run(netlist) {
    const t0 = (typeof performance !== 'undefined' ? performance : Date).now();
    const errors = [];
    let plot = '';
    let vectors = [];
    let lines;

    if (this.dead) {
      return this.result({ ok: false, errors: ['The ngspice engine was unloaded; a new session must be created'], t0 });
    }
    try {
      lines = netlistLines(netlist);
    } catch (e) {
      return this.result({ ok: false, errors: [e.message], t0 });
    }

    // Clear the previous state. If nothing was loaded, ngspice complains;
    // those messages are discarded with the rest of the cleanup.
    this.command('destroy all');
    this.command('remcirc');
    this.lines = [];
    this.lastStatus = '';
    this.exitInfo = null;

    const loaded = this.loadCircuit(lines);
    if (!loaded) {
      errors.push('ngspice could not load the circuit');
    }

    // A netlist with a .control section already ran its commands when loaded.
    if (loaded && !this.dead && !hasControlSection(lines)) {
      if (!this.command('run')) {
        errors.push('ngspice stopped the simulation');
      }
    }

    if (!this.dead) {
      ({ plot, vectors } = this.readVectors());
    }

    const logs = this.lines.map((l) => (l.stream === 'stderr' ? `[stderr] ${l.line}` : l.line));
    const warnings = [];
    for (const { stream, line } of this.lines) {
      if (stream !== 'stderr') continue;
      const kind = classifyStderr(line);
      if (kind === 'error') errors.push(line.trim());
      else if (kind === 'warning') warnings.push(line.trim());
    }
    if (this.dead) {
      if (this.exitInfo && this.exitInfo.quit) {
        errors.push('The netlist ran “quit”: ngspice stopped and the engine will restart');
      } else {
        const st = this.exitInfo ? this.exitInfo.status : '?';
        errors.push(`ngspice ended with a fatal error (status ${st}); the engine will restart`);
      }
    }
    if (!this.dead && errors.length === 0 && vectors.length === 0) {
      errors.push('The simulation produced no vectors (is an analysis line such as .op, .dc, .ac or .tran missing?)');
    }

    return this.result({
      ok: errors.length === 0,
      plot,
      vectors,
      logs,
      errors: [...new Set(errors)],
      warnings,
      t0,
    });
  }

  result({ ok, plot = '', vectors = [], logs = [], errors = [], warnings = [], t0 }) {
    const now = (typeof performance !== 'undefined' ? performance : Date).now();
    return {
      ok,
      plot,
      analysis: plot ? analysisFromPlot(plot) : null,
      vectors,
      logs,
      errors,
      warnings,
      status: this.lastStatus,
      elapsedMs: Math.round((now - t0) * 10) / 10,
    };
  }
}
