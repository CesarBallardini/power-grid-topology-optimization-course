// Main-thread client for spice-worker.js.
//
// - Creates the worker lazily (on the first simulation) and shares it among
//   every widget on the page.
// - Serves requests one at a time: ngspice is not reentrant.
// - Safety limit: if a simulation does not answer within 5 s, it ends the
//   worker with terminate(), creates a new one and resolves the request with
//   an error. The engine's first load (download and compilation of the .wasm)
//   does not count towards that limit: it has its own, longer deadline.

const SIMULATION_TIMEOUT_MS = 5000;
const LOAD_TIMEOUT_MS = 60000;
const TIMEOUT_MESSAGE = 'The simulation took longer than 5 s; the engine was restarted';

function errorResult(message, elapsedMs = 0) {
  return {
    ok: false,
    plot: '',
    analysis: null,
    vectors: [],
    logs: [],
    errors: [message],
    warnings: [],
    status: '',
    elapsedMs,
  };
}

export class SpiceClient {
  /**
   * @param {object} [options]
   * @param {string|URL} [options.workerUrl] URL of spice-worker.js
   * @param {number} [options.timeoutMs] limit per simulation (5000 by default)
   * @param {number} [options.loadTimeoutMs] limit for loading the engine
   */
  constructor(options = {}) {
    this.workerUrl = options.workerUrl || new URL('./spice-worker.js', import.meta.url);
    this.timeoutMs = options.timeoutMs ?? SIMULATION_TIMEOUT_MS;
    this.loadTimeoutMs = options.loadTimeoutMs ?? LOAD_TIMEOUT_MS;
    this.worker = null;
    this.ready = null;
    this.nextId = 1;
    this.queue = Promise.resolve();
  }

  /** Creates the worker and waits for its {type: 'ready'} message. */
  startWorker() {
    const worker = new Worker(this.workerUrl, { type: 'module' });
    this.worker = worker;
    this.ready = new Promise((resolve, reject) => {
      const timer = setTimeout(() => {
        cleanup();
        reject(new Error('The ngspice engine took too long to load'));
      }, this.loadTimeoutMs);
      const onMessage = (ev) => {
        const data = ev.data || {};
        if (data.type === 'ready') {
          cleanup();
          resolve();
        } else if (data.type === 'init-error') {
          cleanup();
          reject(new Error(`Could not load ngspice: ${data.error}`));
        }
      };
      const onError = (ev) => {
        cleanup();
        reject(new Error(`Could not start the ngspice worker: ${ev.message || 'unknown error'}`));
      };
      const cleanup = () => {
        clearTimeout(timer);
        worker.removeEventListener('message', onMessage);
        worker.removeEventListener('error', onError);
      };
      worker.addEventListener('message', onMessage);
      worker.addEventListener('error', onError);
    });
    // If loading fails, the next simulation tries again.
    this.ready.catch(() => this.discardWorker());
    return this.ready;
  }

  discardWorker() {
    if (this.worker) this.worker.terminate();
    this.worker = null;
    this.ready = null;
  }

  ensureWorker() {
    return this.ready || this.startWorker();
  }

  /**
   * Simulates a netlist. Never rejects: failures come back as {ok: false, errors}.
   * @param {string} netlist
   * @param {(phase: string) => void} [onPhase] receives 'loading' and 'simulating'
   */
  simulate(netlist, onPhase) {
    const run = () => this.runOne(netlist, onPhase);
    const p = this.queue.then(run, run);
    this.queue = p.catch(() => {});
    return p;
  }

  async runOne(netlist, onPhase) {
    if (!this.ready && onPhase) onPhase('loading');
    try {
      await this.ensureWorker();
    } catch (e) {
      return errorResult(e.message);
    }
    if (onPhase) onPhase('simulating');

    const worker = this.worker;
    const id = this.nextId++;
    const t0 = performance.now();
    return new Promise((resolve) => {
      const timer = setTimeout(() => {
        worker.removeEventListener('message', onMessage);
        // The worker is still busy in synchronous code: it can only be killed.
        this.discardWorker();
        this.startWorker().catch(() => {});
        resolve(errorResult(TIMEOUT_MESSAGE, Math.round(performance.now() - t0)));
      }, this.timeoutMs);
      const onMessage = (ev) => {
        const data = ev.data || {};
        if (data.id !== id) return;
        clearTimeout(timer);
        worker.removeEventListener('message', onMessage);
        resolve(data.result);
      };
      worker.addEventListener('message', onMessage);
      worker.postMessage({ id, netlist });
    });
  }
}

let sharedClient = null;

/** Single client shared by every widget on the page. */
export function getSharedClient(options) {
  if (!sharedClient) sharedClient = new SpiceClient(options);
  return sharedClient;
}
