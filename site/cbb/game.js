/* Basketball matchup page: reweights every unit live. Mirrors cbb/model.py.
   ?id=<gameId> loads a scheduled game; ?home=&away=[&neutral=1] builds a hypothetical one (custom.js). */
(async function () {
  const COLORS = TeamColors.load();
  const qs = new URLSearchParams(location.search);
  const id = qs.get('id');
  const CUSTOM = !id && qs.get('home') && qs.get('away');
  let G, S;
  try {
    [G, S] = await Promise.all([
      CUSTOM ? HM.buildCustom(qs.get('home'), qs.get('away'), qs.get('neutral') === '1')
        : fetch(`data/games/${encodeURIComponent(id)}.json`, { cache: 'no-cache' }).then(r => { if (!r.ok) throw 0; return r.json(); }),
      fetch('data/slate.json', { cache: 'no-cache' }).then(r => r.json()),
    ]);
  } catch (e) {
    document.getElementById('app').innerHTML = `<div class="topbar"><a class="brand" href="./">Weighted <span>Matchups</span> <span class="sport">Hoops</span></a></div>
      <div class="note">Couldn't load this matchup${CUSTOM ? ' (check the team names)' : ' (it may have dropped off today’s slate)'}. <a href="build.html">Build a matchup</a> or go back to <a href="./">today's games</a>.</div>`;
    return;
  }
  if (CUSTOM) HM.remember(G.game);
  const META = S.meta;
  const METRICS = META.metrics, LABELS = META.labels, COUNT = META.count_col, HIB = META.higher_is_better;
  const game = G.game, HOME = game.home, AWAY = game.away;
  TeamColors.apply(HOME, AWAY, await COLORS);
  const BL = G.blend || null;
  const TUNED = G.params, PM = G.points_model, BEST = Object.keys(G.best_a || {}).length ? G.best_a : { a_opp: 0, a_rec: 0, a_set: 0, a_ros: 0 };
  const $ = s => document.getElementById(s);
  const esc = s => String(s).replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  const r0 = x => Math.round(x);

  const state = {
    a: { a_opp: TUNED.a_opp, a_rec: TUNED.a_rec, a_set: TUNED.a_set, a_ros: TUNED.a_ros },
    view: 'overlay', unit: `${HOME}|defense`, method: false,
    status: {},   // team -> [bool expected to play, per key player]
  };
  const KEYS = t => G.units[`${t}|offense`].keys || [];
  for (const t of [HOME, AWAY]) state.status[t] = KEYS(t).map(k => k.expected !== false);

  // ---------- math (mirror of cbb/model.py)
  const clamp = (x, lo, hi) => Math.min(hi, Math.max(lo, x));
  function mismatch(g, team) {
    const keys = KEYS(team);
    let s = 0;
    keys.forEach((k, i) => { const p = (g.played || [])[i]; if (p == null) return; s += Math.abs(p - (state.status[team][i] ? 1 : 0)) * k.share; });
    return s;
  }
  function factors(g, team) {
    const sim = clamp(Math.exp(-(g.dist ** 2) / (2 * TUNED.sim_bw ** 2)), 1e-4, 1);
    const rec = clamp(Math.pow(0.5, g.days_ago / TUNED.half_life), 1e-4, 1);
    const set = clamp(g.site_base, 1e-4, 1);
    const mm = mismatch(g, team);
    const ros = clamp(Math.exp(-TUNED.ros_k * mm), 1e-4, 1);
    return { sim, rec, set, ros, mm };
  }
  const STYLE = META.style;
  const ALL = [...METRICS, ...STYLE];
  function unitProfile(key, a) {
    const [team] = key.split('|');
    const U = G.units[key], games = U.games;
    const f = games.map(g => factors(g, team));
    const w = f.map(x => Math.pow(x.sim, a.a_opp) * Math.pow(x.rec, a.a_rec) * Math.pow(x.set, a.a_set) * Math.pow(x.ros, a.a_ros));
    const weighted = {}, season = {}, final = {};
    for (const m of ALL) {
      let sw = 0, swx = 0, sn = 0, snx = 0;
      games.forEach((g, i) => {
        const x = g.m[m], n = g.n[COUNT[m]];
        if (!(n > 0) || x == null) return;
        sw += w[i] * n; swx += w[i] * n * x; sn += n; snx += n * x;
      });
      weighted[m] = sw > 0 ? swx / sw : null;
      season[m] = sn > 0 ? snx / sn : null;
    }
    const sumw = w.reduce((s, v) => s + v, 0), sumw2 = w.reduce((s, v) => s + v * v, 0);
    const n_eff = sumw2 > 0 ? sumw * sumw / sumw2 : 0;
    const lam = n_eff / (n_eff + TUNED.k);
    for (const m of ALL) {
      const b = U.baseline[m], x = weighted[m];
      final[m] = (x != null && b != null) ? lam * x + (1 - lam) * b : (x != null ? x : b);
    }
    if (!games.length) { for (const m of ALL) { weighted[m] = U.baseline[m]; season[m] = U.baseline[m]; } }
    let an = 0, ad = 0;
    games.forEach((g, i) => { const x = (g.ppp_l ?? g.m.ppp) - TUNED.adj * (g.opp_level - g.lg); an += w[i] * g.n.poss * x; ad += w[i] * g.n.poss; });
    const adjW = ad > 0 ? an / ad : null, bE = U.baseline.ppp_base;
    const ppp_proj = adjW == null ? bE : lam * adjW + (1 - lam) * bE;
    const tot = w.reduce((s, v, i) => s + v * games[i].n.poss, 0);
    const share = w.map((v, i) => tot > 0 ? v * games[i].n.poss / tot : 0);
    return { weighted, season, final, n_eff, lam, w, share, f, ppp_proj, pace: final.pace };
  }
  function pct(v, side, m) {
    const arr = G.refs[`${side}|${m}`];
    if (v == null || !arr || !arr.length) return null;
    let lo = 0, hi = arr.length;
    while (lo < hi) { const mid = (lo + hi) >> 1; if (arr[mid] < v) lo = mid + 1; else hi = mid; }
    const frac = lo / arr.length;
    return 100 * (HIB[`${side}|${m}`] ? frac : 1 - frac);
  }
  const erf = x => { const s = Math.sign(x); x = Math.abs(x); const t = 1 / (1 + 0.3275911 * x);
    const y = 1 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-x * x);
    return s * y; };
  function projection(a) {
    const P = {};
    for (const k of Object.keys(G.units)) P[k] = unitProfile(k, a);
    const loc = game.neutral ? 0 : 1, alt = loc && game.alt_home ? 1 : 0;
    let poss = P[`${HOME}|offense`].pace + P[`${AWAY}|offense`].pace - G.lg_pace;
    if (!(poss > 0)) poss = G.lg_pace;
    const pts = (team, opp, l) => {
      const e = P[`${team}|offense`].ppp_proj + P[`${opp}|defense`].ppp_proj - G.lg;
      return PM.a + PM.b * poss * e / 100 + PM.hfa * l + (PM.alt || 0) * (l > 0 ? alt : -alt);
    };
    let h = pts(HOME, AWAY, loc), aw = pts(AWAY, HOME, -loc);
    const n = Math.min(...Object.values(P).map(p => p.n_eff));
    const box = { home: h, away: aw };
    let sd;
    if (BL && G.results) {
      const margin = BL.a * (h - aw) + BL.b * (G.results[HOME] - G.results[AWAY]) + BL.h * loc + (BL.h_alt || 0) * alt, total = h + aw;
      h = (total + margin) / 2; aw = (total - margin) / 2;
      sd = BL.sd0 * Math.sqrt(1 + BL.sd_k / Math.max(n, 0.5));
    } else sd = PM.sd0 * Math.sqrt(1 + PM.sd_k / Math.max(n, 0.5));
    const wp = 0.5 * (1 + erf((h - aw) / sd / Math.SQRT2));
    return { P, home: h, away: aw, wp, sd, n, box, poss };
  }

  // ---------- static header
  const tip0 = new Date(game.start);
  $('eyebrow').textContent = game.custom
    ? `Hypothetical matchup · profiles as of ${tip0.toLocaleDateString([], { month: 'short', day: 'numeric' })}`
    : `${tip0.toLocaleString([], { weekday: 'short', month: 'short', day: 'numeric', hour: 'numeric', minute: '2-digit' })}${game.tournament ? ' · ' + game.tournament : ''}`;
  $('title').innerHTML = `<span class="away">${esc(AWAY)}</span> ${game.neutral ? 'vs' : 'at'} <span class="home">${esc(HOME)}</span>`;
  document.title = `${AWAY} ${game.neutral ? 'vs' : 'at'} ${HOME} · Weighted Matchups Hoops`;
  const chips = [];
  if (!game.custom) chips.push(game.neutral ? 'Neutral site' : `${HOME} at home`);
  if (game.venue) chips.push(game.venue + (game.city ? `, ${game.city}` : ''));
  $('chips').innerHTML = chips.map(c => `<span class="chip">${esc(c)}</span>`).join('') +
    (G.common_opponents.length ? `<span class="chip info">Common opponents: ${esc(G.common_opponents.join(', '))}</span>` : '');
  const mk = (h, a, n) => HM.url({ home: h, away: a, neutral: n });
  const venues = [[`${AWAY} at ${HOME}`, mk(HOME, AWAY, false)], [`${HOME} at ${AWAY}`, mk(AWAY, HOME, false)], ['Neutral site', mk(HOME, AWAY, true)]];
  const curV = game.neutral ? 2 : 0;
  $('venueLinks').innerHTML = `<span class="small">${game.custom ? 'Venue:' : 'What if it were played'}</span> ` +
    venues.map(([l, u], i) => i !== curV ? `<a class="chip link" href="${u}">${esc(l)}</a>`
      : game.custom ? `<span class="chip on" aria-current="true">${esc(l)}</span>` : '').join('') +
    ` <a class="small" href="build.html?home=${encodeURIComponent(HOME)}&away=${encodeURIComponent(AWAY)}${game.neutral ? '&neutral=1' : ''}">${game.custom ? 'Change teams' : 'Build your own matchup'}</a>`;
  const sp = game.spread_home;
  $('pMarket').textContent = game.custom ? 'Not scheduled' : sp == null ? 'n/a' : (Math.abs(sp) < 0.25 ? 'Pick ’em' : (sp < 0 ? `${HOME} ${sp}` : `${AWAY} −${sp}`)) + (game.total ? ` · total ${game.total}` : '');

  function formChips(team, el, lbl) {
    $(lbl).textContent = `${team}: last ${G.form[team].length} games`;
    $(el).innerHTML = G.form[team].map(f => `<span class="${f.result}">${f.date} ${f.result} ${f.pts}–${f.opp_pts} ${f.site === 'away' ? '@' : 'vs'} ${esc(f.opp)}</span>`).join('');
  }
  formChips(AWAY, 'formAway', 'formAwayLbl'); formChips(HOME, 'formHome', 'formHomeLbl');

  // ---------- methodology
  const RESM = {
    margin: 'final margins (capped at 25)',
    lead: 'average lead: the score margin averaged over all 40 minutes, so a team that led wire to wire gets more credit than one that pulled away late',
    control: 'game control: its chance of winning, minute by minute, from the score and time left only, averaged over the game',
    flow: 'the average of average lead and game control',
    all: 'the average of final margin, average lead (score margin averaged over all 40 minutes) and game control (chance of winning averaged over the game)',
  };
  function methodHTML() {
    const bt = META.backtest;
    let table = '<p>Backtest results will appear after the first tuning run.</p>';
    if (bt) {
      const r = (x, d = 2) => x == null ? '–' : x.toFixed(d);
      const row = (label, s) => s ? `<tr><td>${label}</td><td>${s.games}</td><td>${r(s.mae, 1)}</td><td>${s.winner_acc == null ? '–' : r(s.winner_acc * 100, 0) + '%'}</td><td>${s.brier == null ? '–' : r(s.brier, 3)}</td></tr>` : '';
      table = `<table><thead><tr><th>Held-out ${bt.test_seasons.map(s => `${s - 1}-${String(s).slice(2)}`).join(', ')} games</th><th>Games</th><th>Avg miss (pts)</th><th>Winner right</th><th>Brier</th></tr></thead><tbody>
        ${bt.blend ? row('<b>Site projection: default sliders + results blend</b>', bt.blend.test) : ''}
        ${row('Backtest-best weights, box score only', bt.weighted.test)}
        ${row('Equal-weight model', bt.equal_weight.test)}
        ${bt.market && bt.market.test.games ? row('Market spread (games with a line)', { ...bt.market.test, winner_acc: null, brier: null }) : ''}
        ${bt.market && bt.market.ours_same_games ? row('Backtest-best (same games)', bt.market.ours_same_games) : ''}
      </tbody></table>
      <div style="font-size:12px;color:#cbd5e1">Tuned on ${bt.train_seasons.map(s => `${s - 1}-${String(s).slice(2)}`).join(', ')} only; the held-out season was never used for tuning. Backtest-best strengths: similar opponents ${BEST.a_opp}, recency ${BEST.a_rec}, setting ${BEST.a_set}, roster ${BEST.a_ros}. Avg miss = mean absolute error of the predicted margin. Brier = mean squared error of win probability (0.25 = coin flip).</div>`;
    }
    return `<h3>How the projection works</h3>
      <div class="grid">
        <div><b>1. Weight every past game</b>Each of a unit's games this season gets a weight from four factors multiplied together: how similar the opponent unit was to this game's (schedule-adjusted efficiency, effective FG%, turnovers, offensive rebounding, free-throw rate, 3-point rate and pace), how recent it was (half-life ${r0(TUNED.half_life)} days), whether the setting matches (home / away / neutral), and whether the same key players were available.</div>
        <div><b>2. Roster</b>Each team's top five players by minutes are tracked. When a past game's lineup differs from this game's (someone out then but expected now, or the reverse), that game counts less, scaled by those players' share of team minutes. Mark a player Out to see games without him count more.</div>
        <div><b>3. Unit-on-unit</b>A defense is judged mostly on games against offenses like the one it faces here, and an offense on games against similar defenses.</div>
        <div><b>4. Confidence blend</b>Effective games = (Σw)² ÷ Σw². The profile = λ × weighted + (1 − λ) × last season (pulled ${r0((1 - TUNED.base_reg) * 100)}% toward average, since rosters turn over), with λ = n ÷ (n + ${TUNED.k}).</div>
        <div><b>5. Points</b>Each game's points per 100 possessions are first stripped of part of its shooting luck: the shooting team's 3-point and free-throw percentages in that game are moved halfway toward its season rates, since defenses have little control over whether open shots fall. They are then adjusted for the opponent (every offense, defense and conference solved together, so an opponent's rating already reflects its own schedule). Expected efficiency = offense + opposing defense − D-I average. Possessions = both teams' pace − average pace. Points = ${PM.a.toFixed(1)} + ${PM.b.toFixed(2)} × possessions × efficiency ÷ 100 ± ${PM.hfa.toFixed(1)} home court${PM.alt ? ` (± ${PM.alt.toFixed(1)} more for home teams at altitude)` : ''}, fit on past seasons.</div>
        ${BL ? `<div><b>6. Blend with real results</b>Each team also has a results rating built on ${RESM[(META.backtest || {}).results_metric] || RESM.margin}, adjusted for schedule and home court. Final margin = ${BL.a.toFixed(2)} × box-score margin + ${BL.b.toFixed(2)} × results-rating gap${BL.h ? ` + ${BL.h.toFixed(1)} home` : ''}${BL.h_alt ? ` + ${BL.h_alt.toFixed(1)} more at altitude` : ''}. Total points come from the box-score model.</div>
        <div><b>7. Win probability</b>The margin is treated as normal around the projection with SD ${BL.sd0.toFixed(1)} × √(1 + ${BL.sd_k.toFixed(2)} ÷ effective games), fit on past results.</div>`
        : `<div><b>6. Win probability</b>The margin is treated as normal around the projection with SD ${PM.sd0.toFixed(1)} × √(1 + ${PM.sd_k.toFixed(2)} ÷ effective games), fit on past results.</div>`}
      </div>
      ${table}
      <div style="font-size:12px;color:#cbd5e1">Data: CollegeBasketballData.com team and player box scores, schedules and consensus lines. Sliders change the factor strengths live.</div>`;
  }
  $('method').innerHTML = methodHTML();
  $('methodBtn').addEventListener('click', () => {
    state.method = !state.method;
    $('method').hidden = !state.method;
    $('methodBtn').setAttribute('aria-expanded', String(state.method));
    $('methodBtn').textContent = state.method ? 'Hide methodology' : 'How this projection works';
  });

  // ---------- controls
  const SL = [
    ['a_opp', 'Similar opponents', 'Favor games vs opponent units that look like this one.'],
    ['a_rec', 'Recency', 'Recent games count more.'],
    ['a_set', 'Setting', 'Home / away / neutral match.'],
    ['a_ros', 'Roster', 'Games with the same key players available.'],
  ];
  const lvl = v => v === 0 ? 'Off' : v < 1 ? 'Light' : v === 1 ? 'Normal' : v < 2 ? 'Strong' : 'Very strong';
  $('sliders').innerHTML = SL.map(([k, l, h]) => `
    <div class="slider"><div class="top"><label for="s_${k}">${l}</label><span class="pill" id="v_${k}"></span></div>
    <input id="s_${k}" type="range" min="0" max="3" step="0.25"><div class="small">${h}</div></div>`).join('');
  SL.forEach(([k]) => $(`s_${k}`).addEventListener('input', e => { state.a[k] = parseFloat(e.target.value); render(); }));
  $('reset').addEventListener('click', () => { Object.assign(state.a, { a_opp: TUNED.a_opp, a_rec: TUNED.a_rec, a_set: TUNED.a_set, a_ros: TUNED.a_ros }); render(); });
  $('best').addEventListener('click', () => { Object.assign(state.a, BEST); render(); });
  $('equal').addEventListener('click', () => { Object.assign(state.a, { a_opp: 0, a_rec: 0, a_set: 0, a_ros: 0 }); render(); });

  $('players').innerHTML = [AWAY, HOME].map(t => {
    const keys = KEYS(t);
    if (!keys.length) return `<div class="kp"><div style="font-weight:700">${esc(t)}</div><div class="small">No player box scores yet.</div></div>`;
    return `<div class="kp"><div style="font-weight:700;color:${t === HOME ? 'var(--home)' : 'var(--away)'}">${esc(t)}</div>
      ${keys.map((k, i) => `<div class="kprow"><div class="row2"><span><b>${esc(k.name)}</b></span>
        <select data-team="${esc(t)}" data-i="${i}" aria-label="${esc(t)} ${esc(k.name)} status"><option value="1">Expected to play</option><option value="0">Out</option></select></div>
        <div class="kpstats">${k.mpg.toFixed(1)} min · ${k.ppg.toFixed(1)} pts per game · played ${k.gp} of ${k.games} · ${r0(k.share * 100)}% of team minutes${k.expected ? '' : ' · <b>missed the last game</b>'}</div></div>`).join('')}
      <div class="kpeffect" data-eff="${esc(t)}"></div></div>`;
  }).join('');
  document.querySelectorAll('#players select').forEach(s => {
    const t = s.dataset.team, i = +s.dataset.i;
    s.value = state.status[t][i] ? '1' : '0';
    s.addEventListener('change', () => { state.status[t][i] = s.value === '1'; render(); });
  });

  document.querySelectorAll('#viewseg button').forEach(b => b.addEventListener('click', () => { state.view = b.dataset.v; render(); }));
  const UNITS = [`${AWAY}|offense`, `${AWAY}|defense`, `${HOME}|offense`, `${HOME}|defense`];
  $('unitseg').innerHTML = UNITS.map(u => { const [t, s] = u.split('|'); return `<button data-u="${esc(u)}">${esc(t)} ${s === 'offense' ? 'O' : 'D'}</button>`; }).join('');
  document.querySelectorAll('#unitseg button').forEach(b => b.addEventListener('click', () => { state.unit = b.dataset.u; render(); }));
  $('viewInfoBtn').addEventListener('click', () => {
    const open = $('viewInfo').hidden;
    $('viewInfo').hidden = !open;
    $('viewInfoBtn').setAttribute('aria-expanded', String(open));
  });

  // ---------- radar: overall on top, shooting on the right, possessions on the left
  const ORDER = ['ppp', 'efg', 'two_pct', 'three_pct', 'ft_pct', 'blk', 'ftr', 'orb', 'stl', 'tov'].filter(m => METRICS.includes(m));
  const GROUPS = [['OVERALL', -0.5, 0.5, '#e4e7eb', '#374151'], ['SHOOTING', 0.5, 5.5, '#d9eedb', '#1f5130'], ['POSSESSIONS', 5.5, 9.5, '#e9dcf6', '#4c2a72']];
  const N = ORDER.length, CX = 300, CY = 285, R = 175;
  const ptA = (r, i) => { const a = (-90 + 360 / N * i) * Math.PI / 180; return [CX + r * Math.cos(a), CY + r * Math.sin(a)]; };
  const pt = (v, i) => ptA(R * v / 100, i);
  const poly = vals => vals.map((v, i) => pt(v == null ? 0 : v, i).map(x => x.toFixed(1)).join(',')).join(' ');
  const sector = (a1, a2, r) => { const [x1, y1] = ptA(r, a1), [x2, y2] = ptA(r, a2);
    return `M${CX},${CY} L${x1.toFixed(1)},${y1.toFixed(1)} A${r},${r} 0 ${(a2 - a1) * 360 / N > 180 ? 1 : 0} 1 ${x2.toFixed(1)},${y2.toFixed(1)} Z`; };
  function radarSVG(title, offKey, defKey, P) {
    const [ot] = offKey.split('|'), [dt] = defKey.split('|');
    const cOff = ot === HOME ? 'var(--home)' : 'var(--away)', fOff = ot === HOME ? 'var(--home-fill)' : 'var(--away-fill)';
    const cDef = dt === HOME ? 'var(--home)' : 'var(--away)', fDef = dt === HOME ? 'var(--home-fill)' : 'var(--away-fill)';
    const vals = (key, side, which) => ORDER.map(m => pct(P[key][which][m], side, m));
    let s = `<svg viewBox="0 0 600 580" role="img" aria-label="${esc(title)} percentile radar, grouped into overall, shooting and possession metrics">`;
    GROUPS.forEach(([, a1, a2, fill]) => s += `<path d="${sector(a1, a2, R + 14)}" style="fill:${fill};stroke:none"/>`);
    [100, 75, 50, 25].forEach(r => s += `<polygon points="${poly(Array(N).fill(r))}" style="fill:none;stroke:${r % 50 === 0 ? '#c9ced5' : '#dde1e6'};stroke-width:1"/>`);
    for (let i = 0; i < N; i++) { const [x, y] = pt(100, i); s += `<line x1="${CX}" y1="${CY}" x2="${x.toFixed(1)}" y2="${y.toFixed(1)}" style="stroke:#dde1e6;stroke-width:1"/>`; }
    GROUPS.forEach(([, a1]) => { const [x, y] = ptA(R + 14, a1); s += `<line x1="${CX}" y1="${CY}" x2="${x.toFixed(1)}" y2="${y.toFixed(1)}" style="stroke:#9aa3ad;stroke-width:1.5;stroke-dasharray:2 3"/>`; });
    [50, 100].forEach(r => { const [x, y] = pt(r, 0); s += `<text x="${(x + 4).toFixed(1)}" y="${(y + 12).toFixed(1)}" style="font:10px Inter,sans-serif;fill:#4b5563">${r}</text>`; });
    if (state.view !== 'weighted') {
      s += `<polygon points="${poly(vals(defKey, 'defense', 'season'))}" style="fill:none;stroke:${cDef};stroke-width:2.5;stroke-dasharray:6 5"/>`;
      s += `<polygon points="${poly(vals(offKey, 'offense', 'season'))}" style="fill:none;stroke:${cOff};stroke-width:2.5;stroke-dasharray:6 5"/>`;
    }
    if (state.view !== 'season') {
      s += `<polygon points="${poly(vals(defKey, 'defense', 'final'))}" style="fill:${fDef};stroke:${cDef};stroke-width:2.5"/>`;
      s += `<polygon points="${poly(vals(offKey, 'offense', 'final'))}" style="fill:${fOff};stroke:${cOff};stroke-width:2.5"/>`;
    }
    ORDER.forEach((m, i) => {
      const [x, y] = ptA(R + 30, i); const anchor = Math.abs(x - CX) < 8 ? 'middle' : (x > CX ? 'start' : 'end');
      s += `<text x="${x.toFixed(1)}" y="${(y + 4).toFixed(1)}" text-anchor="${anchor}" style="font:600 12px Inter,sans-serif;fill:#374151">${esc(LABELS[m])}</text>`;
    });
    GROUPS.forEach(([name, a1, a2, , ink]) => {
      // overall above the chart; shooting (right side) and possessions (left side) along the bottom corners
      let [x, y] = name === 'OVERALL' ? [CX, CY - R - 62] : name === 'SHOOTING' ? [CX + 205, 566] : [CX - 205, 566];
      const anchor = 'middle';
      s += `<text x="${x.toFixed(1)}" y="${y.toFixed(1)}" text-anchor="${anchor}" style="font:800 19px Inter,sans-serif;letter-spacing:.1em;fill:${ink}">${name}</text>`;
    });
    ORDER.forEach((m, i) => {
      s += `<path class="hit" d="${sector(i - 0.5, i + 0.5, R + 48)}" data-m="${m}" data-off="${esc(offKey)}" data-def="${esc(defKey)}" tabindex="0" role="button" aria-label="${esc(LABELS[m])}: show percentiles"/>`;
    });
    return s + '</svg>';
  }

  // ---------- radar tooltips
  const ord = n => { const v = Math.round(n), t = v % 100; return v + (t >= 11 && t <= 13 ? 'th' : ({ 1: 'st', 2: 'nd', 3: 'rd' }[v % 10] || 'th')); };
  const fmtRaw = (m, v) => v == null ? '–' : (m === 'ppp' || m === 'pace') ? v.toFixed(1) : `${(v * 100).toFixed(1)}%`;
  function tipHTML(m, offKey, defKey) {
    const P = state.lastP;
    const line = key => {
      const [t, side] = key.split('|'), p = P[key];
      const w = pct(p.final[m], side, m), u = pct(p.season[m], side, m);
      const c = t === HOME ? 'var(--home)' : 'var(--away)';
      const parts = [];
      if (state.view !== 'season') parts.push(`<span><b>${w == null ? '–' : ord(w)}</b> weighted <span class="raw">(${fmtRaw(m, p.final[m])})</span></span>`);
      if (state.view !== 'weighted') parts.push(`<span><b>${u == null ? '–' : ord(u)}</b> unweighted <span class="raw">(${fmtRaw(m, p.season[m])})</span></span>`);
      return `<div class="tline"><div class="tteam" style="color:${c}">${esc(t)} ${side}</div>${parts.join('')}</div>`;
    };
    const dir = HIB[`offense|${m}`] ? '' : ' (for offenses, lower raw is better)';
    return `<div class="ttitle">${esc(LABELS[m])}</div>${line(offKey)}${line(defKey)}
      <div class="tnote">Percentile among D-I units this season; higher = better for that unit${dir}.</div>`;
  }
  const tip = document.createElement('div');
  tip.className = 'rtip'; tip.setAttribute('role', 'tooltip'); tip.hidden = true;
  document.body.appendChild(tip);
  function showTip(el, x, y) {
    tip.innerHTML = tipHTML(el.dataset.m, el.dataset.off, el.dataset.def);
    tip.hidden = false;
    const r = tip.getBoundingClientRect(), pad = 14;
    let left = x + pad, top = y + pad;
    if (left + r.width > window.innerWidth - 8) left = x - r.width - pad;
    if (top + r.height > window.innerHeight - 8) top = y - r.height - pad;
    tip.style.left = `${Math.max(8, left) + window.scrollX}px`;
    tip.style.top = `${Math.max(8, top) + window.scrollY}px`;
    document.querySelectorAll('#radars .hit.on').forEach(h => h.classList.remove('on'));
    document.querySelectorAll(`#radars .hit[data-m="${el.dataset.m}"]`).forEach(h => h.classList.add('on'));
  }
  function hideTip() { tip.hidden = true; document.querySelectorAll('#radars .hit.on').forEach(h => h.classList.remove('on')); }
  const radarsEl = $('radars');
  radarsEl.addEventListener('mousemove', e => { const h = e.target.closest('.hit'); if (h) showTip(h, e.clientX, e.clientY); else hideTip(); });
  radarsEl.addEventListener('mouseleave', hideTip);
  radarsEl.addEventListener('click', e => { const h = e.target.closest('.hit'); if (h) { e.stopPropagation(); showTip(h, e.clientX, e.clientY); } });
  radarsEl.addEventListener('focusin', e => { const h = e.target.closest('.hit'); if (h) { const b = h.getBoundingClientRect(); showTip(h, b.left + b.width / 2, b.top + b.height / 2); } });
  radarsEl.addEventListener('focusout', hideTip);
  document.addEventListener('click', e => { if (!e.target.closest('.hit')) hideTip(); });
  document.addEventListener('keydown', e => { if (e.key === 'Escape') hideTip(); });

  // ---------- per-unit games table
  function unitTable(key, P) {
    const [t, side] = key.split('|');
    const U = G.units[key], keys = KEYS(t);
    const color = t === HOME ? 'var(--home)' : 'var(--away)';
    const maxS = Math.max(...P.share, 1e-9);
    const rows = U.games.map((g, i) => ({ g, i })).sort((a, b) => a.g.days_ago - b.g.days_ago);
    const body = rows.map(({ g, i }) => {
      const f = P.f[i], tags = [];
      if (g.common) tags.push(['Common opponent', 'good']);
      if (f.sim >= 0.7) tags.push([side === 'defense' ? 'Similar offense' : 'Similar defense', 'good']);
      else if (f.sim < 0.3) tags.push([side === 'defense' ? 'Different offense' : 'Different defense', 'warn']);
      if (f.rec >= 0.75) tags.push(['Recent', 'good']); else if (f.rec < 0.35) tags.push(['Older', 'warn']);
      if (g.site_base >= 1) tags.push([`Same site (${g.site})`, 'good']); else tags.push([`${g.site[0].toUpperCase()}${g.site.slice(1)}`, '']);
      if (f.mm > 0.01) tags.push(['Different lineup', 'warn']);
      if (g.nd1) tags.push(['Non-D-I opponent', 'warn']);
      const out = keys.filter((k, j) => (g.played || [])[j] === 0).map(k => k.name.split(' ').slice(-1)[0]);
      const res = g.pts > g.opp_pts ? 'W' : 'L';
      return `<tr><td>${g.date}</td><td style="font-weight:600">${esc(g.opponent)}</td>
        <td class="${res === 'W' ? 'res-w' : 'res-l'}">${res} ${g.pts}–${g.opp_pts}</td><td>${esc(g.site)}</td><td>${out.length ? esc(out.join(', ')) : (g.played && g.played.length && g.played[0] == null ? '?' : '–')}</td>
        <td><div class="wbar"><div class="track"><div class="fill" style="width:${(P.share[i] / maxS * 100).toFixed(1)}%;background:${color}"></div></div><span class="pct">${r0(P.share[i] * 100)}%</span></div></td>
        <td>${tags.map(([x, c]) => `<span class="tag ${c}">${esc(x)}</span>`).join('')}</td></tr>`;
    }).join('');
    const facing = side === 'offense' ? `vs ${t === HOME ? AWAY : HOME} defense` : `vs ${t === HOME ? AWAY : HOME} offense`;
    return `<div class="card unitcard" style="display:flex;flex-direction:column;gap:10px;border-top:4px solid ${color}">
      <div class="row" style="justify-content:space-between;align-items:baseline;gap:8px">
        <h3>Games driving ${esc(t)}'s ${side === 'offense' ? 'offensive' : 'defensive'} profile <span class="small" style="font-weight:500">(${esc(facing)})</span></h3>
        <span class="small">${P.n_eff.toFixed(1)} effective games · ${r0(P.lam * 100)}% weighted</span></div>
      <div class="scroll"><table class="games"><thead><tr><th>Date</th><th>Opponent</th><th>Result</th><th>Site</th><th>Key players out</th><th>Weight share</th><th>Why</th></tr></thead><tbody>${body}</tbody></table></div></div>`;
  }

  // ---------- render
  function render() {
    SL.forEach(([k]) => { $(`s_${k}`).value = state.a[k]; $(`v_${k}`).textContent = lvl(state.a[k]) + (state.a[k] === BEST[k] ? ' · backtest-best' : ''); });
    document.querySelectorAll('#viewseg button').forEach(b => b.setAttribute('aria-pressed', String(b.dataset.v === state.view)));
    document.querySelectorAll('#unitseg button').forEach(b => b.setAttribute('aria-pressed', String(b.dataset.u === state.unit)));

    const pr = projection(state.a);
    state.lastP = pr.P;
    const eq = projection({ a_opp: 0, a_rec: 0, a_set: 0, a_ros: 0 });
    document.querySelectorAll('[data-eff]').forEach(el => {
      const t = el.dataset.eff, outN = state.status[t].filter(x => !x).length;
      const P = pr.P[`${t}|offense`];
      const used = P.f.filter((f, i) => f.mm < 0.01).length;
      el.textContent = outN ? `${outN} key player${outN > 1 ? 's' : ''} marked out: ${used} of ${P.f.length} past games had this lineup.` : '';
    });
    const block = (p, kind) => {
      const mg = p.home - p.away, rm = r0(mg);
      const lo = mg - 1.2816 * p.sd, hi = mg + 1.2816 * p.sd;
      const side = v => { const x = r0(v); return x === 0 ? 'even' : (x > 0 ? `${HOME} +${x}` : `${AWAY} +${-x}`); };
      const wa = r0((1 - p.wp) * 100);
      const title = kind === 'w' ? '<b>Weighted</b> projection' : '<b>Unweighted</b> projection (equal weight)';
      const note = kind === 'w' ? 'Uses your Weighting sliders and lineup' : 'Every game counts the same';
      return `<div class="pblock ${kind === 'u' ? 'dashed' : ''}">
        <div class="lbl">${title}</div>
        <div class="score">
          <div style="display:flex;flex-direction:column"><span class="t away">${esc(AWAY)}</span><span class="n">${r0(p.away)}</span></div>
          <span class="n" style="font-size:28px;color:#64748b">–</span>
          <div style="display:flex;flex-direction:column"><span class="t home">${esc(HOME)}</span><span class="n">${r0(p.home)}</span></div>
        </div>
        <div style="font-size:14px;color:#e2e8f0">${rm === 0 ? 'Pick ’em' : (rm > 0 ? `${esc(HOME)} by ${rm}` : `${esc(AWAY)} by ${-rm}`)} · 80% range: ${esc(side(lo))} to ${esc(side(hi))}</div>
        <div style="display:flex;justify-content:space-between;font-size:13px;font-weight:600"><span style="color:#9db8ee">${esc(AWAY)} ${wa}%</span><span style="color:#fdba8c">${esc(HOME)} ${100 - wa}%</span></div>
        <div class="wpbar" role="img" aria-label="${kind === 'w' ? 'Weighted' : 'Unweighted'} win probability: ${esc(AWAY)} ${wa} percent, ${esc(HOME)} ${100 - wa} percent"><div class="a" style="width:${wa}%"></div><div class="h"></div></div>
        <div style="font-size:12px;color:#cbd5e1">Win probability · ${note}</div>
        ${BL && G.results && kind === 'w' ? (() => {
          const say = v => { const x = r0(v); return x === 0 ? 'even' : (x > 0 ? `${esc(HOME)} by ${x}` : `${esc(AWAY)} by ${-x}`); };
          const rg = G.results[HOME] - G.results[AWAY], bm = p.box.home - p.box.away;
          return `<div class="blendnote">Blends the <b>box-score</b> model (${say(bm)}) with <b>results</b>, schedule-adjusted (${say(rg)} on a neutral floor): ${BL.a.toFixed(2)} × box score + ${BL.b.toFixed(2)} × results${BL.h && !game.neutral ? ` + ${BL.h.toFixed(1)} home` : ''}${BL.h_alt && !game.neutral && game.alt_home ? ` + ${BL.h_alt.toFixed(1)} altitude` : ''}.</div>`;
        })() : ''}</div>`;
    };
    $('projBlocks').innerHTML = (state.view !== 'season' ? block(pr, 'w') : '') + (state.view !== 'weighted' ? block(eq, 'u') : '');
    $('pPoss').textContent = `${r0(pr.poss)} each`;
    const sty = t => { const p = pr.P[`${t}|offense`].final; return `${(p.three_rate * 100).toFixed(0)}% of shots from three · ${(p.ast * 100).toFixed(0)}% of baskets assisted`; };
    $('pStyle').innerHTML = `<b>${esc(AWAY)}</b>: ${sty(AWAY)}<br><b>${esc(HOME)}</b>: ${sty(HOME)}`;

    const sw = (team, solid) => {
      const c = team === HOME ? 'var(--home)' : 'var(--away)', f = team === HOME ? 'var(--home-fill)' : 'var(--away-fill)';
      return `<svg width="34" height="18" aria-hidden="true"><polygon points="3,15 10,3 24,3 31,15" style="fill:${solid ? f : 'none'};stroke:${c};stroke-width:${solid ? 2.5 : 2};${solid ? '' : 'stroke-dasharray:5 4'}"/></svg>`;
    };
    $('legend').innerHTML = `<div class="rlegend" role="list">
      <div class="k ${state.view === 'season' ? 'off' : ''}">Weighted<small>Solid, filled · for this matchup</small></div>
      <div class="items ${state.view === 'season' ? 'off' : ''}"><span>${sw(AWAY, true)}${esc(AWAY)}</span><span>${sw(HOME, true)}${esc(HOME)}</span></div>
      <div class="k ${state.view === 'weighted' ? 'off' : ''}">Unweighted<small>Dashed outline · plain season average</small></div>
      <div class="items ${state.view === 'weighted' ? 'off' : ''}"><span>${sw(AWAY, false)}${esc(AWAY)}</span><span>${sw(HOME, false)}${esc(HOME)}</span></div></div>`;
    $('radars').innerHTML = `
      <div class="radar"><h2 style="font-size:18px">${esc(AWAY)} Offense vs ${esc(HOME)} Defense</h2>${radarSVG(`${AWAY} offense vs ${HOME} defense`, `${AWAY}|offense`, `${HOME}|defense`, pr.P)}</div>
      <div class="radar"><h2 style="font-size:18px">${esc(AWAY)} Defense vs ${esc(HOME)} Offense</h2>${radarSVG(`${AWAY} defense vs ${HOME} offense`, `${HOME}|offense`, `${AWAY}|defense`, pr.P)}</div>`;

    $('confRows').innerHTML = UNITS.map(u => { const p = pr.P[u]; const [t, s] = u.split('|');
      return `<div><div style="display:flex;justify-content:space-between;font-size:13px"><span><b>${esc(t)}</b> ${s}</span><span>${p.n_eff.toFixed(1)} eff. games · ${r0(p.lam * 100)}% weighted</span></div>
      <div class="bar"><div style="width:${r0(p.lam * 100)}%;background:${t === HOME ? 'var(--home)' : 'var(--away)'}"></div></div></div>`; }).join('');

    const [ut, us] = state.unit.split('|');
    const P = pr.P[state.unit];
    const TORDER = [`${AWAY}|offense`, `${HOME}|defense`, `${HOME}|offense`, `${AWAY}|defense`];
    $('unitTables').innerHTML = TORDER.map(key => unitTable(key, pr.P[key])).join('');
    $('shiftTitle').textContent = `What the weighting changes: ${ut} ${us}`;
    $('shifts').innerHTML = METRICS.map(m => {
      const s = pct(P.season[m], us, m), f = pct(P.final[m], us, m);
      if (s == null || f == null) return '';
      const d = r0(f) - r0(s);
      return `<div class="shift"><span class="m">${esc(LABELS[m])}</span><div class="v"><span class="small">Season ${r0(s)}</span><span class="small">→</span><span class="f">${r0(f)}</span>
        <span class="delta ${d < 0 ? 'down' : 'up'}">${d > 0 ? '+' : d < 0 ? '−' : '±'}${Math.abs(d)}</span></div></div>`;
    }).join('');
  }
  render();
})();
