// Interactive SPICE widget for Material for MkDocs.
//
// Finds the code blocks in the "spice" language (```spice in Markdown, which
// pymdownx.highlight/superfences renders as <div class="language-spice
// highlight"><pre><code>...) and replaces each one with an editor that has a
// "Simulate" button, a results table, an SVG plot and a console.
//
// - Loaded as an ES module (extra_javascript with type: module).
// - Works with navigation.instant (Material's document$) and with normal page
//   loads; initialising the same block twice has no effect.
// - The engine (worker + ngspice.wasm) loads only on the first "Simulate" and
//   is shared by every widget on the page.
// - Every URL is resolved against this file (import.meta.url), so it works
//   under a subpath (/course/<version>/) and with mike's versions.

const SOURCE_SELECTOR = [
  'div.language-spice.highlight',
  'div.highlight.language-spice',
  'pre.language-spice',
  'code.language-spice',
].join(', ');

const SI_PREFIXES = { '-15': 'f', '-12': 'p', '-9': 'n', '-6': 'µ', '-3': 'm', 0: '', 3: 'k', 6: 'M', 9: 'G', 12: 'T' };
const SVG_NS = 'http://www.w3.org/2000/svg';
const MAX_DEFAULT_TRACES = 6;
const PALETTE_SIZE = 8;

let clientPromise = null;
let widgetCounter = 0;

function getClient() {
  if (!clientPromise) {
    clientPromise = import(new URL('./ngspice/spice-client.js', import.meta.url).href).then((m) => m.getSharedClient());
    clientPromise.catch(() => {
      clientPromise = null;
    });
  }
  return clientPromise;
}

// ---------------------------------------------------------------- formatting

/** Engineering notation with SI prefixes: 0.0047 -> "4.7 m". */
export function formatEng(value, unit = '', digits = 4) {
  if (typeof value !== 'number' || Number.isNaN(value)) return '—';
  if (!Number.isFinite(value)) return `${value > 0 ? '+' : '−'}∞ ${unit}`.trim();
  if (value === 0) return `0 ${unit}`.trim();
  if (Math.abs(value) < 1e-15) {
    // Below femto (numerical residue such as 7e-17): scientific notation.
    return `${value.toExponential(Math.max(0, digits - 2)).replace(/-/g, '−')} ${unit}`.trim();
  }
  let exp = Math.floor(Math.log10(Math.abs(value)) / 3) * 3;
  exp = Math.max(-15, Math.min(12, exp));
  let mant = Number((value / 10 ** exp).toPrecision(digits));
  if (Math.abs(mant) >= 1000 && exp < 12) {
    exp += 3;
    mant = Number((value / 10 ** exp).toPrecision(digits));
  }
  const text = String(mant).replace('-', '−');
  return `${text} ${SI_PREFIXES[exp]}${unit}`.trim();
}

/** Phasor in polar and rectangular form: (3, 4) -> "5 V ∠ 53.13° (3 + j4 V)". */
export function formatPhasor(re, im, unit = '', digits = 4) {
  const deg = (Math.atan2(im, re) * 180) / Math.PI;
  const sign = im < 0 ? '−' : '+';
  const rect = `${formatEng(re, '', digits)} ${sign} j${formatEng(Math.abs(im), '', digits)}`;
  return `${formatEng(Math.hypot(re, im), unit, digits)} ∠ ${deg.toFixed(2).replace('-', '−')}° (${rect} ${unit})`.replace(/ \)$/, ')');
}

/** Readable name of an ngspice vector: "v1#branch" -> "I(V1)", "2" -> "V(2)". */
function displayName(vec) {
  const n = vec.name;
  const branch = /^(.*)#branch$/i.exec(n);
  if (branch) return `I(${branch[1].toUpperCase()})`;
  if (/^[vi]\(.*\)$/i.test(n)) return n.charAt(0).toUpperCase() + n.slice(1);
  // Scale vectors of a .dc sweep ("v-sweep", "i-sweep", "temp-sweep"...).
  if (/sweep$/i.test(n)) return n;
  if (vec.type === 'voltage') return `V(${n})`;
  if (vec.type === 'current') return `I(${n})`;
  return n;
}

function realParts(vec) {
  if (vec.real) return vec.real;
  const out = new Array(vec.length);
  for (let k = 0; k < vec.length; k += 1) out[k] = vec.complex[2 * k];
  return out;
}

function magnitudeDb(vec) {
  const out = new Array(vec.length);
  for (let k = 0; k < vec.length; k += 1) {
    const re = vec.complex ? vec.complex[2 * k] : vec.real[k];
    const im = vec.complex ? vec.complex[2 * k + 1] : 0;
    out[k] = 20 * Math.log10(Math.hypot(re, im));
  }
  return out;
}

function phaseDeg(vec) {
  const out = new Array(vec.length);
  let offset = 0;
  let prev = null;
  for (let k = 0; k < vec.length; k += 1) {
    const re = vec.complex ? vec.complex[2 * k] : vec.real[k];
    const im = vec.complex ? vec.complex[2 * k + 1] : 0;
    let p = (Math.atan2(im, re) * 180) / Math.PI;
    // Phase unwrapping: avoids 360° jumps between neighbouring points.
    if (prev !== null) {
      const d = p + offset - prev;
      if (d > 180) offset -= 360;
      else if (d < -180) offset += 360;
    }
    p += offset;
    out[k] = p;
    prev = p;
  }
  return out;
}

/** Scale vector (x axis) for the analysis. */
function findScale(result) {
  const vs = result.vectors;
  const by = (re) => vs.find((v) => re.test(v.name));
  if (result.analysis === 'tran') return by(/^time$/i) || vs[0];
  if (result.analysis === 'ac') return by(/^frequency$/i) || vs[0];
  if (result.analysis === 'dc') return by(/-sweep$/i) || by(/^sweep$/i) || vs[0];
  return by(/^(time|frequency)$/i) || by(/-sweep$/i) || vs[0];
}

// ---------------------------------------------------------------- DOM helpers

function el(tag, attrs = {}, children = []) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v === null || v === undefined || v === false) continue;
    if (k === 'class') node.className = v;
    else if (k === 'text') node.textContent = v;
    else node.setAttribute(k, v === true ? '' : v);
  }
  for (const c of [].concat(children)) {
    if (c !== null && c !== undefined) node.append(c);
  }
  return node;
}

function svg(tag, attrs = {}) {
  const node = document.createElementNS(SVG_NS, tag);
  for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, String(v));
  return node;
}

// ---------------------------------------------------------------- scales and ticks

function linearTicks(min, max, count = 6) {
  if (!Number.isFinite(min) || !Number.isFinite(max)) return { min: 0, max: 1, ticks: [0, 1] };
  if (min === max) {
    const d = Math.abs(min) || 1;
    min -= d / 2;
    max += d / 2;
  }
  const raw = (max - min) / count;
  const mag = 10 ** Math.floor(Math.log10(raw));
  const norm = raw / mag;
  const step = (norm < 1.5 ? 1 : norm < 3 ? 2 : norm < 7 ? 5 : 10) * mag;
  const lo = Math.floor(min / step) * step;
  const hi = Math.ceil(max / step) * step;
  const ticks = [];
  for (let t = lo; t <= hi + step / 2; t += step) ticks.push(Math.abs(t) < step * 1e-9 ? 0 : t);
  return { min: lo, max: hi, ticks };
}

function logTicks(min, max) {
  const lo = Math.floor(Math.log10(min));
  let hi = Math.ceil(Math.log10(max));
  if (hi === lo) hi = lo + 1;
  const ticks = [];
  for (let e = lo; e <= hi; e += 1) ticks.push(10 ** e);
  return { min: 10 ** lo, max: 10 ** hi, ticks };
}

// ---------------------------------------------------------------- SVG plot

function renderChart(container, series, opts) {
  // series: [{label, unit, x: number[], y: number[], color}]
  // opts: {xLabel, xUnit, yLabel, logX}
  container.replaceChildren();
  const W = 720;
  const H = 360;
  const M = { l: 70, r: 16, t: 14, b: 46 };
  const pw = W - M.l - M.r;
  const ph = H - M.t - M.b;

  const xs = series[0].x;
  let xmin = Infinity;
  let xmax = -Infinity;
  for (const v of xs) {
    if (!Number.isFinite(v) || (opts.logX && v <= 0)) continue;
    if (v < xmin) xmin = v;
    if (v > xmax) xmax = v;
  }
  let ymin = Infinity;
  let ymax = -Infinity;
  for (const s of series) {
    for (const v of s.y) {
      if (!Number.isFinite(v)) continue;
      if (v < ymin) ymin = v;
      if (v > ymax) ymax = v;
    }
  }
  const xs_ = opts.logX ? logTicks(xmin, xmax) : linearTicks(xmin, xmax, 8);
  const ys_ = linearTicks(ymin, ymax, 6);
  const xMap = opts.logX
    ? (v) => M.l + ((Math.log10(v) - Math.log10(xs_.min)) / (Math.log10(xs_.max) - Math.log10(xs_.min))) * pw
    : (v) => M.l + ((v - xs_.min) / (xs_.max - xs_.min)) * pw;
  const yMap = (v) => M.t + ph - ((v - ys_.min) / (ys_.max - ys_.min)) * ph;

  const root = svg('svg', {
    viewBox: `0 0 ${W} ${H}`,
    class: 'spice-chart',
    role: 'img',
    'aria-label': `Plot: ${series.map((s) => s.label).join(', ')} against ${opts.xLabel}`,
  });

  const grid = svg('g', { class: 'spice-chart__grid' });
  const axes = svg('g', { class: 'spice-chart__axes' });
  for (const t of xs_.ticks) {
    const x = xMap(t);
    grid.append(svg('line', { x1: x, x2: x, y1: M.t, y2: M.t + ph }));
    const label = svg('text', { x, y: M.t + ph + 16, 'text-anchor': 'middle' });
    label.textContent = formatEng(t, '', 3);
    axes.append(label);
  }
  if (opts.logX) {
    // Minor ticks 2..9 of each decade.
    for (let d = xs_.min; d < xs_.max; d *= 10) {
      for (let k = 2; k < 10; k += 1) {
        const x = xMap(d * k);
        grid.append(svg('line', { x1: x, x2: x, y1: M.t, y2: M.t + ph, class: 'spice-chart__minor' }));
      }
    }
  }
  for (const t of ys_.ticks) {
    const y = yMap(t);
    grid.append(svg('line', { x1: M.l, x2: M.l + pw, y1: y, y2: y }));
    const label = svg('text', { x: M.l - 6, y: y + 4, 'text-anchor': 'end' });
    label.textContent = formatEng(t, '', 3);
    axes.append(label);
  }
  axes.append(svg('rect', { x: M.l, y: M.t, width: pw, height: ph, class: 'spice-chart__frame' }));
  const xTitle = svg('text', { x: M.l + pw / 2, y: H - 8, 'text-anchor': 'middle', class: 'spice-chart__title' });
  xTitle.textContent = `${opts.xLabel}${opts.xUnit ? ` [${opts.xUnit}]` : ''}`;
  const yTitle = svg('text', {
    x: 14,
    y: M.t + ph / 2,
    'text-anchor': 'middle',
    transform: `rotate(-90 14 ${M.t + ph / 2})`,
    class: 'spice-chart__title',
  });
  yTitle.textContent = opts.yLabel;
  axes.append(xTitle, yTitle);
  root.append(grid, axes);

  const clipId = `spice-clip-${(widgetCounter += 1)}`;
  const defs = svg('defs');
  const clip = svg('clipPath', { id: clipId });
  clip.append(svg('rect', { x: M.l, y: M.t, width: pw, height: ph }));
  defs.append(clip);
  root.append(defs);

  const traces = svg('g', { 'clip-path': `url(#${clipId})` });
  for (const s of series) {
    let d = '';
    let pen = false;
    for (let k = 0; k < s.x.length; k += 1) {
      const xv = s.x[k];
      const yv = s.y[k];
      if (!Number.isFinite(xv) || !Number.isFinite(yv) || (opts.logX && xv <= 0)) {
        pen = false;
        continue;
      }
      d += `${pen ? 'L' : 'M'}${xMap(xv).toFixed(2)},${yMap(yv).toFixed(2)}`;
      pen = true;
    }
    traces.append(svg('path', { d, class: `spice-chart__trace spice-color-${s.color}` }));
  }
  root.append(traces);

  // Readout on hover: vertical line, markers and values.
  const cursor = svg('g', { class: 'spice-chart__cursor', visibility: 'hidden' });
  const vline = svg('line', { y1: M.t, y2: M.t + ph });
  cursor.append(vline);
  const dots = series.map((s) => {
    const c = svg('circle', { r: 3.5, class: `spice-color-${s.color}` });
    cursor.append(c);
    return c;
  });
  root.append(cursor);
  const hit = svg('rect', { x: M.l, y: M.t, width: pw, height: ph, class: 'spice-chart__hit' });
  root.append(hit);

  const legend = el('div', { class: 'spice-legend' });
  for (const s of series) {
    legend.append(
      el('span', { class: 'spice-legend__item' }, [
        el('span', { class: `spice-legend__swatch spice-color-${s.color}`, 'aria-hidden': 'true' }),
        `${s.label}${s.unit ? ` [${s.unit}]` : ''}`,
      ]),
    );
  }
  const readout = el('div', { class: 'spice-readout', 'aria-live': 'polite', text: 'Hover over the plot to read values.' });

  const nearest = (xv) => {
    let best = 0;
    let bestD = Infinity;
    for (let k = 0; k < xs.length; k += 1) {
      const d = opts.logX ? Math.abs(Math.log10(xs[k]) - Math.log10(xv)) : Math.abs(xs[k] - xv);
      if (d < bestD) {
        bestD = d;
        best = k;
      }
    }
    return best;
  };
  const onMove = (ev) => {
    const rect = hit.getBoundingClientRect();
    if (!rect.width) return;
    const fx = (ev.clientX - rect.left) / rect.width;
    const xv = opts.logX
      ? 10 ** (Math.log10(xs_.min) + fx * (Math.log10(xs_.max) - Math.log10(xs_.min)))
      : xs_.min + fx * (xs_.max - xs_.min);
    const k = nearest(xv);
    const px = xMap(xs[k]);
    vline.setAttribute('x1', px);
    vline.setAttribute('x2', px);
    const parts = [`${opts.xLabel} = ${formatEng(xs[k], opts.xUnit)}`];
    series.forEach((s, i) => {
      const yv = s.y[k];
      if (Number.isFinite(yv)) {
        dots[i].setAttribute('cx', px);
        dots[i].setAttribute('cy', yMap(yv));
        dots[i].setAttribute('visibility', 'visible');
      } else {
        dots[i].setAttribute('visibility', 'hidden');
      }
      parts.push(`${s.label} = ${formatEng(yv, s.unit)}`);
    });
    cursor.setAttribute('visibility', 'visible');
    readout.textContent = parts.join('   ·   ');
  };
  hit.addEventListener('pointermove', onMove);
  hit.addEventListener('pointerdown', onMove);
  hit.addEventListener('pointerleave', () => cursor.setAttribute('visibility', 'hidden'));

  container.append(el('div', { class: 'spice-chart-wrap' }, [root]), legend, readout);
}

// ---------------------------------------------------------------- widget

class SpiceWidget {
  constructor(source, original) {
    this.original = original;
    this.result = null;
    this.acMode = 'db';
    this.selected = null;
    this.uid = `spice-${(widgetCounter += 1)}`;
    this.build();
    source.replaceWith(this.root);
  }

  build() {
    const uid = this.uid;
    this.editor = el('textarea', {
      class: 'spice-editor',
      spellcheck: 'false',
      autocapitalize: 'off',
      autocomplete: 'off',
      wrap: 'off',
      'aria-label': 'Netlist SPICE (editable)',
      rows: String(Math.min(24, Math.max(4, this.original.split('\n').length + 1))),
    });
    this.editor.value = this.original;
    this.editor.addEventListener('keydown', (ev) => this.onKey(ev));

    this.runBtn = el('button', { type: 'button', class: 'md-button md-button--primary spice-run', text: 'Simulate' });
    this.resetBtn = el('button', { type: 'button', class: 'md-button spice-reset', text: 'Restore original' });
    this.status = el('span', { class: 'spice-status', 'data-state': 'idle', role: 'status', text: 'Ready' });
    this.runBtn.addEventListener('click', () => this.simulate());
    this.resetBtn.addEventListener('click', () => {
      this.editor.value = this.original;
      this.editor.focus();
    });

    const tabs = [
      ['results', 'Results'],
      ['chart', 'Plot'],
      ['console', 'Console'],
    ];
    this.tabButtons = {};
    this.panels = {};
    const tablist = el('div', { class: 'spice-tabs', role: 'tablist', 'aria-label': 'Simulation output' });
    const panelsWrap = el('div', { class: 'spice-panels' });
    for (const [key, label] of tabs) {
      const btn = el('button', {
        type: 'button',
        role: 'tab',
        class: 'spice-tab',
        id: `${uid}-tab-${key}`,
        'aria-controls': `${uid}-panel-${key}`,
        'aria-selected': 'false',
        tabindex: '-1',
        text: label,
      });
      btn.addEventListener('click', () => this.showTab(key));
      btn.addEventListener('keydown', (ev) => {
        const keys = tabs.map((t) => t[0]);
        const i = keys.indexOf(key);
        if (ev.key === 'ArrowRight' || ev.key === 'ArrowLeft') {
          ev.preventDefault();
          const next = keys[(i + (ev.key === 'ArrowRight' ? 1 : keys.length - 1)) % keys.length];
          this.showTab(next);
          this.tabButtons[next].focus();
        }
      });
      const panel = el('div', {
        role: 'tabpanel',
        class: 'spice-panel',
        id: `${uid}-panel-${key}`,
        'aria-labelledby': `${uid}-tab-${key}`,
        hidden: true,
      });
      this.tabButtons[key] = btn;
      this.panels[key] = panel;
      tablist.append(btn);
      panelsWrap.append(panel);
    }
    this.panels.results.append(el('p', { class: 'spice-hint', text: 'Edit the netlist if you like, then press “Simulate” (or Ctrl+Enter).' }));
    this.panels.chart.append(el('p', { class: 'spice-hint', text: 'No results to plot yet.' }));
    this.consoleOut = el('pre', { class: 'spice-console', text: '' });
    this.panels.console.append(this.consoleOut);

    this.root = el('div', { class: 'spice-embed', 'data-spice-widget': '' }, [
      el('div', { class: 'spice-embed__head' }, [
        el('span', { class: 'spice-embed__badge', text: 'SPICE' }),
        el('span', { class: 'spice-embed__title', text: 'Editable netlist · ngspice in the browser' }),
      ]),
      this.editor,
      el('div', { class: 'spice-embed__toolbar' }, [this.runBtn, this.resetBtn, this.status]),
      tablist,
      panelsWrap,
    ]);
    this.showTab('results');
  }

  onKey(ev) {
    const ta = this.editor;
    if ((ev.ctrlKey || ev.metaKey) && ev.key === 'Enter') {
      ev.preventDefault();
      this.simulate();
      return;
    }
    if (ev.key === 'Escape') {
      // After Esc, Tab moves the focus again (it is not trapped in the editor).
      ta.dataset.tabEscape = '1';
      return;
    }
    if (ev.key === 'Tab' && !ev.ctrlKey && !ev.altKey && !ev.metaKey && ta.dataset.tabEscape !== '1') {
      ev.preventDefault();
      const { selectionStart: s, selectionEnd: e, value } = ta;
      if (ev.shiftKey) {
        // Removes up to two spaces at the start of the current line.
        const lineStart = value.lastIndexOf('\n', s - 1) + 1;
        const n = value.startsWith('  ', lineStart) ? 2 : value.startsWith(' ', lineStart) ? 1 : 0;
        if (n) {
          ta.setRangeText('', lineStart, lineStart + n, 'preserve');
          ta.setSelectionRange(Math.max(lineStart, s - n), Math.max(lineStart, e - n));
        }
      } else {
        ta.setRangeText('  ', s, e, 'end');
      }
      return;
    }
    if (ev.key !== 'Shift') delete ta.dataset.tabEscape;
  }

  showTab(key) {
    for (const [k, btn] of Object.entries(this.tabButtons)) {
      const on = k === key;
      btn.setAttribute('aria-selected', on ? 'true' : 'false');
      btn.tabIndex = on ? 0 : -1;
      this.panels[k].hidden = !on;
    }
  }

  setStatus(state, text) {
    this.status.dataset.state = state;
    this.status.textContent = text;
  }

  async simulate() {
    if (this.runBtn.disabled) return;
    this.runBtn.disabled = true;
    this.setStatus('running', 'Simulating…');
    const t0 = performance.now();
    let result;
    try {
      const client = await getClient();
      result = await client.simulate(this.editor.value, (phase) => {
        this.setStatus('running', phase === 'loading' ? 'Loading the engine…' : 'Simulating…');
      });
    } catch (e) {
      result = {
        ok: false,
        vectors: [],
        logs: [],
        errors: [`Could not load the simulator: ${e && e.message ? e.message : e}`],
        warnings: [],
        elapsedMs: Math.round(performance.now() - t0),
      };
    }
    this.runBtn.disabled = false;
    this.result = result;
    const ms = formatEng((result.elapsedMs || 0) / 1000, 's', 3);
    if (result.ok) this.setStatus('ok', `Done · ${ms}`);
    else this.setStatus('error', `Error · ${ms}`);
    this.selected = null;
    this.renderResults();
    this.renderChart();
    this.renderConsole();
    if (!result.ok && !result.vectors.length) this.showTab('console');
    else if (this.panels.console.hidden === false) this.showTab('results');
  }

  renderResults() {
    const r = this.result;
    const panel = this.panels.results;
    panel.replaceChildren();
    if (r.errors && r.errors.length) {
      const box = el('div', { class: 'spice-errors', role: 'alert' }, [el('strong', { text: 'Errors' })]);
      const ul = el('ul');
      for (const e of r.errors) ul.append(el('li', { text: e }));
      box.append(ul);
      panel.append(box);
    }
    if (!r.vectors || !r.vectors.length) {
      if (!r.errors || !r.errors.length) panel.append(el('p', { class: 'spice-hint', text: 'No results.' }));
      return;
    }
    panel.append(el('p', { class: 'spice-meta', text: `Analysis: ${r.analysis || '—'} · plot ${r.plot} · ${r.vectors.length} vectors` }));

    if (r.analysis === 'op' || r.vectors.every((v) => v.length === 1)) {
      const order = { voltage: 0, current: 1 };
      const rows = [...r.vectors].sort((a, b) => (order[a.type] ?? 2) - (order[b.type] ?? 2) || a.name.localeCompare(b.name, 'en', { numeric: true }));
      const tbody = el('tbody');
      for (const v of rows) {
        const kind = v.type === 'voltage' ? 'Node voltage' : v.type === 'current' ? 'Branch current' : v.type;
        tbody.append(el('tr', {}, [el('td', { text: displayName(v) }), el('td', { text: kind }), el('td', { class: 'spice-num', text: v.real ? formatEng(v.real[0], v.unit) : formatPhasor(v.complex[0], v.complex[1], v.unit) })]));
      }
      panel.append(
        el('div', { class: 'spice-table-wrap' }, [
          el('table', { class: 'spice-table' }, [
            el('thead', {}, [el('tr', {}, [el('th', { text: 'Quantity' }), el('th', { text: 'Type' }), el('th', { text: 'Value' })])]),
            tbody,
          ]),
        ]),
      );
      return;
    }

    // Sweep analysis: a summary per vector.
    const scale = findScale(r);
    const tbody = el('tbody');
    const isAc = r.analysis === 'ac';
    for (const v of r.vectors) {
      const isScale = v === scale;
      let ys;
      let unit = v.unit;
      if (isAc && !isScale) {
        ys = magnitudeDb(v);
        unit = 'dB';
      } else {
        ys = realParts(v);
      }
      let lo = Infinity;
      let hi = -Infinity;
      for (const y of ys) {
        if (Number.isFinite(y)) {
          lo = Math.min(lo, y);
          hi = Math.max(hi, y);
        }
      }
      const fmt = (x) => (unit === 'dB' ? `${x.toFixed(2)} dB` : formatEng(x, unit));
      tbody.append(
        el('tr', {}, [
          el('td', { text: displayName(v) + (isScale ? ' (axis)' : '') }),
          el('td', { class: 'spice-num', text: String(v.length) }),
          el('td', { class: 'spice-num', text: Number.isFinite(lo) ? fmt(lo) : '—' }),
          el('td', { class: 'spice-num', text: Number.isFinite(hi) ? fmt(hi) : '—' }),
          el('td', { class: 'spice-num', text: ys.length ? fmt(ys[ys.length - 1]) : '—' }),
        ]),
      );
    }
    panel.append(
      el('div', { class: 'spice-table-wrap' }, [
        el('table', { class: 'spice-table' }, [
          el('thead', {}, [
            el('tr', {}, [
              el('th', { text: isAc ? 'Vector (|·| in dB)' : 'Vector' }),
              el('th', { text: 'Points' }),
              el('th', { text: 'Minimum' }),
              el('th', { text: 'Maximum' }),
              el('th', { text: 'Last' }),
            ]),
          ]),
          tbody,
        ]),
      ]),
    );
  }

  renderChart() {
    const r = this.result;
    const panel = this.panels.chart;
    panel.replaceChildren();
    if (!r.vectors || !r.vectors.length) {
      panel.append(el('p', { class: 'spice-hint', text: 'No results to plot.' }));
      return;
    }
    if (r.analysis === 'op' || r.vectors.every((v) => v.length < 2)) {
      panel.append(el('p', { class: 'spice-hint', text: 'The operating point (.op) is a single value per quantity: see the “Results” tab.' }));
      return;
    }
    const scale = findScale(r);
    const candidates = r.vectors.filter((v) => v !== scale && v.length === scale.length);
    if (!candidates.length) {
      panel.append(el('p', { class: 'spice-hint', text: 'No vectors to plot.' }));
      return;
    }
    if (!this.selected) {
      const volts = candidates.filter((v) => v.type === 'voltage');
      const initial = (volts.length ? volts : candidates).slice(0, MAX_DEFAULT_TRACES);
      this.selected = new Set(initial.map((v) => v.name));
    }
    const isAc = r.analysis === 'ac';

    const controls = el('div', { class: 'spice-chart-controls' });
    if (isAc) {
      const group = el('div', { class: 'spice-segmented', role: 'radiogroup', 'aria-label': 'Quantity to plot' });
      for (const [mode, label] of [
        ['db', 'Magnitude (dB)'],
        ['phase', 'Phase (°)'],
      ]) {
        const b = el('button', { type: 'button', role: 'radio', 'aria-checked': String(this.acMode === mode), class: 'spice-segmented__btn', text: label });
        b.addEventListener('click', () => {
          this.acMode = mode;
          this.renderChart();
        });
        group.append(b);
      }
      controls.append(group);
    }
    const picks = el('div', { class: 'spice-picks' });
    candidates.forEach((v) => {
      const id = `${this.uid}-pick-${v.name.replace(/[^\w-]/g, '_')}`;
      const cb = el('input', { type: 'checkbox', id, checked: this.selected.has(v.name) });
      cb.addEventListener('change', () => {
        if (cb.checked) this.selected.add(v.name);
        else this.selected.delete(v.name);
        this.renderChart();
      });
      picks.append(el('label', { class: 'spice-pick', for: id }, [cb, ` ${displayName(v)}`]));
    });
    controls.append(picks);
    panel.append(controls);

    const chosen = candidates.filter((v) => this.selected.has(v.name));
    const chartBox = el('div', { class: 'spice-chart-box' });
    panel.append(chartBox);
    if (!chosen.length) {
      chartBox.append(el('p', { class: 'spice-hint', text: 'Choose at least one trace.' }));
      return;
    }
    const x = realParts(scale);
    const series = chosen.map((v) => {
      const color = candidates.indexOf(v) % PALETTE_SIZE;
      if (isAc) {
        return this.acMode === 'db'
          ? { label: `|${displayName(v)}|`, unit: 'dB', x, y: magnitudeDb(v), color }
          : { label: `∠${displayName(v)}`, unit: '°', x, y: phaseDeg(v), color };
      }
      return { label: displayName(v), unit: v.unit, x, y: realParts(v), color };
    });
    const units = [...new Set(series.map((s) => s.unit).filter(Boolean))];
    const xName = { tran: 'Time', ac: 'Frequency' }[r.analysis] || displayName(scale);
    renderChart(chartBox, series, {
      xLabel: xName,
      xUnit: scale.unit,
      yLabel: isAc ? (this.acMode === 'db' ? 'Magnitude [dB]' : 'Phase [°]') : units.length === 1 ? `[${units[0]}]` : units.map((u) => `[${u}]`).join(' / '),
      logX: isAc && x.every((v) => v > 0),
    });
  }

  renderConsole() {
    const r = this.result;
    const lines = [];
    if (r.errors && r.errors.length) {
      lines.push('── Errors ──', ...r.errors, '');
    }
    if (r.warnings && r.warnings.length) {
      lines.push('── Warnings ──', ...r.warnings, '');
    }
    lines.push('── ngspice output ──', ...(r.logs && r.logs.length ? r.logs : ['(no output)']));
    this.consoleOut.textContent = lines.join('\n');
  }
}

// ---------------------------------------------------------------- initialisation

function sourceText(node) {
  const code = node.matches('code') ? node : node.querySelector('code') || node;
  return code.textContent.replace(/\n$/, '');
}

function containerOf(node) {
  // Replaces the whole pymdownx block (div.highlight) when there is one.
  return node.closest('div.highlight') || node.closest('pre') || node;
}

export function initSpiceEmbeds(root = document) {
  const seen = new Set();
  for (const node of root.querySelectorAll(SOURCE_SELECTOR)) {
    const box = containerOf(node);
    if (seen.has(box) || box.closest('[data-spice-widget]') || box.dataset.spiceEmbed === 'done') continue;
    seen.add(box);
    box.dataset.spiceEmbed = 'done';
    // eslint-disable-next-line no-new
    new SpiceWidget(box, sourceText(box));
  }
}

function boot() {
  initSpiceEmbeds(document);
  const doc$ = window.document$;
  if (doc$ && typeof doc$.subscribe === 'function' && !window.__spiceEmbedSubscribed) {
    window.__spiceEmbedSubscribed = true;
    doc$.subscribe(() => initSpiceEmbeds(document));
  }
}

if (document.readyState === 'loading') {
  document.addEventListener('DOMContentLoaded', boot, { once: true });
} else {
  boot();
}
