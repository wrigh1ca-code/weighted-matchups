/* Build-your-own basketball matchups: assembles the same data shape as data/games/<id>.json for any
   two D-I teams, from data/league.json and data/teams/<slug>.json.

   Only two weighting ingredients depend on the matchup, and both are recomputed here exactly as
   cbb/model.unit_ingredients does:
     dist       weighted RMS distance between the opponent unit faced in each past game and this game's
                opponent unit over the scaled similarity features (3.0 when either is missing)
     site_base  SITE_MATCH[(this game's site, past game's site)], default 0.6 */
(function () {
  const cache = {};
  const getJSON = url => cache[url] || (cache[url] = fetch(url, { cache: 'no-cache' }).then(r => {
    if (!r.ok) throw new Error(`${url}: ${r.status}`);
    return r.json();
  }));
  const loadLeague = () => getJSON('data/league.json');
  async function loadTeam(L, name) {
    const t = L.teams.find(x => x.team === name);
    if (!t) throw new Error(`Unknown team: ${name}`);
    return getJSON(`data/teams/${t.slug}.json`);
  }
  function dist(L, a, b) {
    if (!a || !b) return 3.0;
    const w = L.sim_weights;
    let s = 0, sw = 0;
    for (let i = 0; i < w.length; i++) {
      if (a[i] == null || b[i] == null) return 3.0;
      s += w[i] * (a[i] - b[i]) ** 2; sw += w[i];
    }
    return Math.sqrt(s / sw);
  }

  async function buildCustom(home, away, neutral) {
    if (!home || !away || home === away) throw new Error('Pick two different teams.');
    const L = await loadLeague();
    const [TH, TA] = await Promise.all([loadTeam(L, home), loadTeam(L, away)]);
    const T = { [home]: TH, [away]: TA };
    const opp = { [home]: away, [away]: home };
    const site = t => neutral ? 'neutral' : (t === home ? 'home' : 'away');
    const opps = t => new Set(T[t].units.offense.games.map(g => g.opponent));
    const oh = opps(home), oa = opps(away);
    const common = [...oh].filter(x => oa.has(x) && x !== home && x !== away).sort();
    const commonSet = new Set(common);
    const units = {};
    for (const t of [home, away]) {
      for (const side of ['offense', 'defense']) {
        const other = side === 'offense' ? 'defense' : 'offense';
        const target = L.vec[`${opp[t]}|${other}`];
        const U = T[t].units[side];
        units[`${t}|${side}`] = {
          ...U,
          games: U.games.map(g => ({
            ...g,
            dist: dist(L, L.vec[`${g.opponent}|${other}`], target),
            site_base: L.site_match[`${site(t)}|${g.site}`] ?? 0.6,
            common: commonSet.has(g.opponent),
          })),
        };
      }
    }
    return {
      game: { id: null, custom: true, season: L.season, start: L.asof, home, away, neutral: !!neutral, venue: null,
        alt_home: (L.alt_teams || []).includes(home),
        home_conf: TH.conference, away_conf: TA.conference, spread_home: null, total: null },
      common_opponents: common,
      form: { [home]: TH.form, [away]: TA.form },
      units, refs: L.refs, lg: L.lg, lg_pace: L.lg_pace,
      params: L.params, points_model: L.points_model, best_a: L.best_a,
      results: { [home]: (L.results || {})[home] ?? 0, [away]: (L.results || {})[away] ?? 0 }, blend: L.blend || null,
    };
  }

  // Recently built matchups (this browser only; storage can be unavailable, so never let it throw)
  const KEY = 'wm.cbb.recent.v1';
  function recent() { try { return JSON.parse(localStorage.getItem(KEY) || '[]'); } catch (e) { return []; } }
  function remember(m) {
    try {
      const same = x => x.home === m.home && x.away === m.away && !!x.neutral === !!m.neutral;
      const list = recent().filter(x => !same(x));
      list.unshift({ home: m.home, away: m.away, neutral: !!m.neutral });
      localStorage.setItem(KEY, JSON.stringify(list.slice(0, 8)));
    } catch (e) { /* ignore */ }
  }
  const url = m => `game.html?away=${encodeURIComponent(m.away)}&home=${encodeURIComponent(m.home)}${m.neutral ? '&neutral=1' : ''}`;
  window.HM = { loadLeague, buildCustom, recent, remember, url };
})();
