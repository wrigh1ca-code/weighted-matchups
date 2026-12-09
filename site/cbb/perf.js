// Hidden basketball model-check page (cbb/perf.html). Data: data/perf.json, written daily by cbb/performance.py.
(async function () {
  const $ = (id) => document.getElementById(id);
  let D;
  try {
    D = await (await fetch('data/perf.json', { cache: 'no-cache' })).json();
  } catch (e) {
    $('lede').textContent = "Couldn't load the performance data.";
    return;
  }
  const NS = 'http://www.w3.org/2000/svg';
  const C = { model: '#c2410c', equal: '#f2b48f', market: '#2952a3' };
  const WEEKC = ['#c2410c', '#2952a3', '#0f766e', '#7c3aed', '#ca8a04', '#be185d', '#475569'];
  const fmtD = (s) => new Date(/^\d{4}-\d{2}-\d{2}$/.test(s) ? s + 'T12:00:00' : s).toLocaleDateString([], { month: 'short', day: 'numeric' });  // plain dates are US game days
  const f1 = (v) => v == null ? '—' : Number(v).toFixed(1);
  const pct = (v) => v == null ? '—' : (100 * v).toFixed(1) + '%';
  const sgn = (v) => v == null ? '—' : (v > 0 ? '+' : '') + Number(v).toFixed(1);
  const wlabel = (w) => w.label + (w.partial ? ' (part)' : '');
  const el = (tag, attrs = {}, text) => {
    const n = document.createElementNS(NS, tag);
    for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, v);
    if (text != null) n.textContent = text;
    return n;
  };
  const html = (tag, cls, text) => { const n = document.createElement(tag); if (cls) n.className = cls; if (text != null) n.textContent = text; return n; };

  const M = D.meta, O = D.overall, W = D.weeks;
  const weekColor = Object.fromEntries(W.map((w, i) => [w.label, WEEKC[i % WEEKC.length]]));

  // Header
  $('range').textContent = `Model check · ${fmtD(M.start)} – ${fmtD(M.end)}`;
  const diff = O.model_mae - O.market_mae;
  const vs = Math.abs(diff) < 0.25 ? 'about even with' : diff < 0 ? `${Math.abs(diff).toFixed(1)} points better than` : `${diff.toFixed(1)} points behind`;
  $('lede').textContent = `${M.recent ? 'Over the last 30 days' : `No games in the last few days, so this is the last 30 days of games (${fmtD(M.start)} – ${fmtD(M.end)})`}: ` +
    `${O.games} D-I games. Projected margins missed the final by ${f1(O.model_mae)} points per game, ${vs} the market's ${f1(O.market_mae)}, ` +
    `and the model picked ${pct(O.model_win)} of winners (market favorites: ${pct(O.market_win)}).`;
  $('gen').textContent = `Updated ${new Date(M.generated).toLocaleString()}.`;

  // Past 7 days
  const L = D.last7, ln = L.ats_w + L.ats_l, bn = L.big_w + L.big_l;
  const w7 = $('week7');
  w7.append(html('h2', '', `Past 7 days vs the spread · ${fmtD(M.last7_start)} – ${fmtD(M.end)}`));
  const k7 = html('div', 'pf-kpis'); k7.style.marginTop = '12px';
  [['Against the spread', `${L.ats_w}–${L.ats_l}${L.ats_p ? '–' + L.ats_p : ''}`, ln ? `${pct(L.ats_w / ln)} · break-even 52.4%` : 'No lined games yet'],
   ['Strong opinions (3+ pts off the line)', `${L.big_w}–${L.big_l}`, bn ? `${pct(L.big_w / bn)} of ${bn} games` : 'None'],
   ['Average miss (pts)', f1(L.model_mae), `Market ${f1(L.market_mae)} · ${L.games} games`],
   ['Winners picked', pct(L.model_win), `Market favorites ${pct(L.market_win)}`]].forEach(([l, v, n]) => {
    const c = html('div', ''); c.append(html('div', 'pf-k-label', l), html('div', 'pf-k-val', v), html('div', 'pf-k-note', n)); k7.append(c);
  });
  w7.append(k7);

  // KPI cards
  const atsN = O.ats_w + O.ats_l;
  const kpis = [
    ['Average miss (pts)', f1(O.model_mae), `Market ${f1(O.market_mae)} · equal-weight ${f1(O.equal_mae)}`],
    ['Winners picked', pct(O.model_win), `Market favorites ${pct(O.market_win)}`],
    ['Against the spread', `${O.ats_w}–${O.ats_l}${O.ats_p ? '–' + O.ats_p : ''}`, atsN ? `${pct(O.ats_w / atsN)} · strong opinions ${O.big_w}–${O.big_l}` : ''],
    ['Brier score', O.brier == null ? '—' : O.brier.toFixed(3), '0.25 = coin flip · lower is better'],
  ];
  $('kpis').replaceChildren(...kpis.map(([l, v, n]) => {
    const c = html('div', 'card');
    c.append(html('div', 'pf-k-label', l), html('div', 'pf-k-val', v), html('div', 'pf-k-note', n));
    return c;
  }));

  // Tooltip inside a chart box
  function tip(box) {
    const t = html('div', 'pf-tip'); t.hidden = true;
    return {
      node: t,
      show(ev, lines) {
        t.replaceChildren(...lines.map(([s, cls]) => html('div', cls, s)));
        t.hidden = false;
        const b = box.getBoundingClientRect(), x = ev.clientX - b.left, y = ev.clientY - b.top;
        t.style.left = Math.max(0, Math.min(b.width - t.offsetWidth, x + 12)) + 'px';
        t.style.top = Math.max(0, y - t.offsetHeight - 10) + 'px';
      },
      hide() { t.hidden = true; },
    };
  }
  const lin = (d0, d1, r0, r1) => (v) => r0 + (v - d0) / (d1 - d0) * (r1 - r0);
  const niceMax = (v, step) => Math.ceil(v / step) * step;

  // Grouped bars per week
  function bars(box, series, { max, step, ref, tick, val, label }) {
    const Wd = box.clientWidth, H = 260, m = { t: 20, r: 6, b: 30, l: 34 };
    const svg = el('svg', { width: Wd, height: H, role: 'img', 'aria-label': label });
    const y = lin(0, max, H - m.b, m.t);
    for (let v = 0; v <= max + 1e-9; v += step) {
      svg.append(el('line', { class: 'grid', x1: m.l, x2: Wd - m.r, y1: y(v), y2: y(v) }));
      svg.append(el('text', { class: 'ax', x: m.l - 6, y: y(v) + 4, 'text-anchor': 'end' }, tick(v)));
    }
    if (ref != null) svg.append(el('line', { class: 'ref', x1: m.l, x2: Wd - m.r, y1: y(ref), y2: y(ref) }));
    const gw = (Wd - m.l - m.r) / W.length, pad = gw * 0.18, bw = (gw - 2 * pad) / series.length;
    const t = tip(box);
    W.forEach((w, i) => {
      const gx = m.l + i * gw;
      const short = gw < 110 ? w.label.replace('Week of ', '') + (w.partial ? '*' : '') : wlabel(w);
      svg.append(el('text', { class: 'ax', x: gx + gw / 2, y: H - 10, 'text-anchor': 'middle' }, short));
      series.forEach((s, j) => {
        const v = s.get(w);
        if (v == null) return;
        const x = gx + pad + j * bw, top = y(v);
        const r = el('rect', { x: x + 1, width: Math.max(1, bw - 2), y: top, height: y(0) - top, rx: 2, fill: s.color });
        r.addEventListener('pointermove', (ev) => t.show(ev, [[wlabel(w), 'm'], [`${s.name}: ${val(v)}`], [s.extra ? s.extra(w) : `${w.games} games`, 'm']]));
        r.addEventListener('pointerleave', t.hide);
        svg.append(r);
        if (bw >= 24) svg.append(el('text', { class: 'lbl', x: x + bw / 2, y: top - 4, 'text-anchor': 'middle' }, s.short(v)));
      });
    });
    box.replaceChildren(svg, t.node);
  }

  function drawBars() {
    const mx = Math.max(...W.flatMap((w) => [w.model_mae, w.equal_mae, w.market_mae].filter((v) => v != null)));
    bars($('maechart'), [
      { name: 'Site model', color: C.model, get: (w) => w.model_mae, short: (v) => v.toFixed(1) },
      { name: 'Equal-weight model', color: C.equal, get: (w) => w.equal_mae, short: (v) => v.toFixed(1) },
      { name: 'Market spread', color: C.market, get: (w) => w.market_mae, short: (v) => v.toFixed(1) },
    ], { max: niceMax(mx * 1.05, 5), step: 5, tick: (v) => v, val: (v) => v.toFixed(1) + ' pts',
         label: 'Average miss in points by week: site model, equal-weight model and market spread' });
    bars($('pickchart'), [
      { name: 'Model winners', color: C.model, get: (w) => w.model_win == null ? null : 100 * w.model_win, short: (v) => Math.round(v) + '%' },
      { name: 'Market winners', color: C.market, get: (w) => w.market_win == null ? null : 100 * w.market_win, short: (v) => Math.round(v) + '%' },
      { name: 'Model vs spread', color: C.equal, get: (w) => w.ats_w + w.ats_l ? 100 * w.ats_w / (w.ats_w + w.ats_l) : null,
        short: (v) => Math.round(v) + '%', extra: (w) => `Record ${w.ats_w}–${w.ats_l}${w.ats_p ? '–' + w.ats_p : ''}` },
    ], { max: 100, step: 25, ref: 52.4, tick: (v) => v + '%', val: (v) => v.toFixed(1) + '%',
         label: 'Winners picked by the model and market, and the model against the spread, by week' });
  }

  function drawScatter() {
    const box = $('scatter'), Wd = box.clientWidth, H = Math.max(300, Math.min(420, Wd * 0.8)), m = { t: 8, r: 8, b: 36, l: 40 };
    const lim = niceMax(Math.max(...D.games.flatMap((g) => [Math.abs(g.model), Math.abs(g.actual)])), 10);
    const x = lin(-lim, lim, m.l, Wd - m.r), y = lin(-lim, lim, H - m.b, m.t);
    const svg = el('svg', { width: Wd, height: H, role: 'img', 'aria-label': 'Projected against actual home margin for every game, colored by week' });
    const step = lim > 50 ? 20 : 10;
    for (let v = -lim; v <= lim; v += step) {
      svg.append(el('line', { class: 'grid', x1: m.l, x2: Wd - m.r, y1: y(v), y2: y(v) }));
      svg.append(el('text', { class: 'ax', x: m.l - 6, y: y(v) + 4, 'text-anchor': 'end' }, v));
      svg.append(el('text', { class: 'ax', x: x(v), y: H - m.b + 14, 'text-anchor': 'middle' }, v));
    }
    svg.append(el('line', { class: 'ref', x1: x(-lim), y1: y(-lim), x2: x(lim), y2: y(lim) }));
    svg.append(el('text', { class: 'ax', x: (m.l + Wd - m.r) / 2, y: H - 2, 'text-anchor': 'middle' }, 'Projected home margin'));
    svg.append(el('text', { class: 'ax', transform: `translate(10,${(m.t + H - m.b) / 2}) rotate(-90)`, 'text-anchor': 'middle' }, 'Actual home margin'));
    const t = tip(box);
    D.games.forEach((g) => {
      const c = el('circle', { cx: x(g.model), cy: y(g.actual), r: 4, fill: weekColor[g.week], 'fill-opacity': 0.72, stroke: '#fff', 'stroke-width': 0.8 });
      c.addEventListener('pointermove', (ev) => t.show(ev, [[`${g.away} ${g.neutral ? 'vs' : 'at'} ${g.home}`], [`${g.week} · Final ${g.away_pts}–${g.home_pts}`, 'm'],
        [`Projected ${sgn(g.model)} · Market ${sgn(g.market)} · Actual ${sgn(g.actual)}`]]));
      c.addEventListener('pointerleave', t.hide);
      svg.append(c);
    });
    box.replaceChildren(svg, t.node);
    $('scatterlegend').replaceChildren(...W.map((w) => {
      const s = html('span'); const sw = html('i', 'pf-sw dot'); sw.style.background = weekColor[w.label];
      s.append(sw, document.createTextNode(wlabel(w))); return s;
    }));
  }

  function drawCalib() {
    const box = $('calib'), Wd = box.clientWidth, H = Math.max(300, Math.min(420, Wd * 0.8)), m = { t: 12, r: 14, b: 36, l: 44 };
    const rows = D.calibration;
    const x = lin(50, 100, m.l, Wd - m.r), y = lin(40, 100, H - m.b, m.t);
    const nmax = Math.max(...rows.map((r) => r.games));
    const svg = el('svg', { width: Wd, height: H, role: 'img', 'aria-label': "Model's win probability for its favorite against how often favorites won" });
    for (let v = 40; v <= 100; v += 10) {
      svg.append(el('line', { class: 'grid', x1: m.l, x2: Wd - m.r, y1: y(v), y2: y(v) }));
      svg.append(el('text', { class: 'ax', x: m.l - 6, y: y(v) + 4, 'text-anchor': 'end' }, v + '%'));
    }
    for (let v = 50; v <= 100; v += 10) svg.append(el('text', { class: 'ax', x: x(v), y: H - m.b + 14, 'text-anchor': 'middle' }, v + '%'));
    svg.append(el('line', { class: 'ref', x1: x(50), y1: y(50), x2: x(100), y2: y(100) }));
    svg.append(el('text', { class: 'ax', x: (m.l + Wd - m.r) / 2, y: H - 2, 'text-anchor': 'middle' }, "Model's win probability for its favorite"));
    svg.append(el('text', { class: 'ax', transform: `translate(10,${(m.t + H - m.b) / 2}) rotate(-90)`, 'text-anchor': 'middle' }, 'Favorites that won'));
    svg.append(el('polyline', { points: rows.map((r) => `${x(100 * r.predicted)},${y(100 * r.actual)}`).join(' '), fill: 'none', stroke: C.model, 'stroke-width': 1.5 }));
    const t = tip(box);
    rows.forEach((r) => {
      const rad = Math.max(4, 16 * Math.sqrt(r.games / nmax)), cx = x(100 * r.predicted), cy = y(100 * r.actual);
      const c = el('circle', { cx, cy, r: rad, fill: C.model, 'fill-opacity': 0.3, stroke: C.model, 'stroke-width': 1.5 });
      c.addEventListener('pointermove', (ev) => t.show(ev, [[`Model said ${r.bin}`], [`${r.games} games · predicted ${pct(r.predicted)}`, 'm'], [`Favorites won ${pct(r.actual)}`]]));
      c.addEventListener('pointerleave', t.hide);
      svg.append(c, el('text', { class: 'lbl', x: cx, y: cy + rad + 13, 'text-anchor': 'middle' }, `n=${r.games}`));
    });
    box.replaceChildren(svg, t.node);
  }

  // Tables
  function table(tbl, head, rows) {
    const thead = document.createElement('thead'), tr = document.createElement('tr');
    head.forEach((h) => tr.appendChild(html('th', '', h)));
    thead.appendChild(tr);
    const tb = document.createElement('tbody');
    rows.forEach((r) => {
      const row = document.createElement('tr');
      if (r.group) { row.className = 'wk'; const td = html('td', '', r.group); td.colSpan = head.length; row.appendChild(td); }
      else r.forEach(([v, cls]) => row.appendChild(html('td', cls || '', v)));
      tb.appendChild(row);
    });
    tbl.replaceChildren(thead, tb);
  }
  const missCls = (e) => Math.abs(e) <= 5 ? 'g' : Math.abs(e) >= 15 ? 'b' : '';
  const name = (g) => `${g.away} ${g.neutral ? 'vs' : 'at'} ${g.home}`;
  const misses = D.games.slice().sort((a, b) => Math.abs(b.actual - b.model) - Math.abs(a.actual - a.model)).slice(0, 10);
  table($('misses'), ['Game', 'Week', 'Final', 'Projected', 'Market', 'Actual', 'Miss'],
    misses.map((g) => [[name(g)], [g.week], [`${g.away_pts}–${g.home_pts}`], [sgn(g.model)], [sgn(g.market)], [sgn(g.actual)], [sgn(g.actual - g.model), missCls(g.actual - g.model)]]));
  const all = [];
  W.forEach((w) => {
    all.push({ group: `${wlabel(w)} · ${w.games} games · avg miss ${f1(w.model_mae)} (market ${f1(w.market_mae)}) · vs spread ${w.ats_w}–${w.ats_l}` });
    D.games.filter((g) => g.week === w.label).forEach((g) => all.push([[name(g)], [`${g.away_pts}–${g.home_pts}`], [sgn(g.model)], [sgn(g.market)], [sgn(g.actual)],
      [sgn(g.actual - g.model), missCls(g.actual - g.model)], [g.ats ?? '—', g.ats === 'W' ? 'g' : g.ats === 'L' ? 'b' : ''], [Math.round(100 * Math.max(g.home_wp, 1 - g.home_wp)) + '%']]));
  });
  table($('allgames'), ['Game', 'Final', 'Projected', 'Market', 'Actual', 'Miss', 'vs spread', 'Fav. win prob'], all);

  function drawAll() { drawBars(); drawScatter(); drawCalib(); }
  drawAll();
  let rt;
  window.addEventListener('resize', () => { clearTimeout(rt); rt = setTimeout(drawAll, 150); });
})();
