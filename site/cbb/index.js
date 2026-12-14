(async function () {
  const data = await fetch('data/slate.json', { cache: 'no-cache' }).then(r => r.json());
  const meta = data.meta;
  document.getElementById('seasonlbl').textContent = `${meta.season - 1}-${String(meta.season).slice(2)} season`;
  document.getElementById('gen').textContent = 'Updated ' + new Date(meta.generated).toLocaleString();
  const list = document.getElementById('list'), q = document.getElementById('q');
  const params = new URLSearchParams(location.search);

  // Day tabs: yesterday (finals), today and the next few days (US days, as exported)
  const days = [...new Set(data.games.map(g => g.day))].sort();
  const offset = d => Math.round((new Date(d + 'T12:00:00Z') - new Date(meta.today + 'T12:00:00Z')) / 864e5);
  const dayLabel = d => {
    const dt = new Date(d + 'T12:00:00');
    const rel = { '-1': 'Yesterday', 0: 'Today', 1: 'Tomorrow' }[offset(d)] || '';
    return `${rel ? rel + ' · ' : ''}${dt.toLocaleDateString([], { weekday: 'short', month: 'short', day: 'numeric' })}`;
  };
  let day = days.includes(params.get('day')) ? params.get('day')
    : (days.find(d => offset(d) >= 0 && data.games.some(g => g.day === d && !g.final)) || days.find(d => offset(d) >= 0) || days[0]);

  const SHORT = { 'Atlantic 10': 'A-10', 'Mountain West': 'MWC', 'West Coast': 'WCC', 'Missouri Valley': 'MVC', 'Conference USA': 'C-USA', 'Mid-American': 'MAC', 'American Athletic': 'American' };
  const POWER = ['ACC', 'Big 12', 'Big East', 'Big Ten', 'SEC'];
  const short = c => SHORT[c] || c;
  const picked = new Set((params.get('conf') || '').split(',').map(x => x.trim()).filter(Boolean));
  const box = document.getElementById('confs');
  const btn = (label, title, on, click, cls = 'chip conf') => {
    const b = document.createElement('button');
    b.type = 'button'; b.className = cls + (on ? ' on' : ''); b.setAttribute('aria-pressed', on);
    b.innerHTML = label; if (title) b.title = title; b.addEventListener('click', click); return b;
  };
  const dayGames = () => data.games.filter(g => g.day === day);

  function drawDays() {
    const el = document.getElementById('days');
    el.textContent = '';
    days.forEach(d => el.append(btn(`${dayLabel(d)} <span class="n">${data.games.filter(g => g.day === d).length}</span>`, null, d === day, () => { day = d; update(); }, 'chip conf')));
  }
  function drawConfs() {
    const counts = {};
    for (const g of dayGames()) for (const c of new Set([g.home_conf, g.away_conf])) if (c) counts[c] = (counts[c] || 0) + 1;
    for (const c of [...picked]) if (!counts[c]) picked.delete(c);
    const confs = Object.keys(counts).sort((a, b) => (POWER.includes(b) - POWER.includes(a)) || a.localeCompare(b));
    box.textContent = '';
    const powerAvail = POWER.filter(c => counts[c]);
    const powerOn = powerAvail.length && picked.size === powerAvail.length && powerAvail.every(c => picked.has(c));
    box.append(btn('All', 'Show every game', picked.size === 0, () => { picked.clear(); update(); }));
    if (powerAvail.length) box.append(btn('Power 5', POWER.join(', '), powerOn, () => { picked.clear(); if (!powerOn) powerAvail.forEach(c => picked.add(c)); update(); }));
    for (const c of confs) box.append(btn(`${short(c)} <span class="n">${counts[c]}</span>`, c, picked.has(c), () => { picked.has(c) ? picked.delete(c) : picked.add(c); update(); }));
    document.getElementById('confnote').textContent = picked.size ? '· includes nonconference games' : '';
  }
  function update() {
    const u = new URL(location.href);
    if (picked.size) u.searchParams.set('conf', [...picked].join(',')); else u.searchParams.delete('conf');
    u.searchParams.set('day', day);
    history.replaceState(null, '', u);
    drawDays(); drawConfs(); render();
  }
  function fmtSpread(g) {
    if (g.spread_home == null) return 'Market: n/a';
    const s = g.spread_home;
    if (Math.abs(s) < 0.25) return 'Market: pick';
    return s < 0 ? `Market: ${g.home} ${s}` : `Market: ${g.away} −${s}`;
  }
  function render() {
    const term = q.value.trim().toLowerCase();
    list.textContent = '';
    const all = dayGames();
    const shown = all.filter(g => !picked.size || picked.has(g.home_conf) || picked.has(g.away_conf))
      .filter(g => !term || g.home.toLowerCase().includes(term) || g.away.toLowerCase().includes(term));
    document.getElementById('count').textContent = (picked.size || term) ? `${shown.length} of ${all.length} games` : `${all.length} games`;
    if (!shown.length) { list.innerHTML = '<div class="note">No games match. Try another conference, day or search.</div>'; return; }
    for (const g of shown) {
      const a = document.createElement('a');
      a.className = 'gcard'; a.href = `game.html?id=${g.id}`;
      a.innerHTML = `<div class="small"></div>
        <div class="teams"><span class="away"></span><span class="pts a"></span></div>
        <div class="teams"><span class="home"></span><span class="pts h"></span></div>
        <div class="small spread"></div><div class="final"></div>`;
      const when = new Date(g.start).toLocaleString([], { hour: 'numeric', minute: '2-digit' });
      const cf = g.home_conf === g.away_conf ? short(g.home_conf || '') : [g.away_conf, g.home_conf].filter(Boolean).map(short).join(' / ');
      a.querySelector('.small').textContent = `${when}${g.neutral ? ' · neutral' : ''}${cf ? ' · ' + cf : ''}`;
      a.querySelector('.teams .away').textContent = g.away;
      a.querySelector('.pts.a').textContent = Math.round(g.away_pts);
      a.querySelector('.teams .home').textContent = (g.neutral ? 'vs ' : '@ ') + g.home;
      a.querySelector('.pts.h').textContent = Math.round(g.home_pts);
      const wp = g.home_wp >= 0.5 ? `${g.home} ${Math.round(g.home_wp * 100)}%` : `${g.away} ${Math.round((1 - g.home_wp) * 100)}%`;
      a.querySelector('.spread').textContent = `Win prob: ${wp} · ${fmtSpread(g)}`;
      if (g.final) a.querySelector('.final').textContent = `Final: ${g.away} ${g.final[1]}, ${g.home} ${g.final[0]}`;
      list.appendChild(a);
    }
  }
  q.addEventListener('input', render);
  update();
})();
