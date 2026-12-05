"""Basketball smoke test: confirm the key works on CBBD and learn each endpoint's shape.

Prints only field names, counts and small derived summaries, never raw records
(workflow logs on a public repo are public).
"""
from __future__ import annotations

import json
import sys
from collections import Counter

from cbb.client import CFBDError, client


def keys_of(rows):
    if isinstance(rows, list) and rows:
        return sorted(rows[0].keys()) if isinstance(rows[0], dict) else type(rows[0]).__name__
    if isinstance(rows, dict):
        return sorted(rows.keys())
    return repr(rows)[:80]


def probe(c, label, path, **params):
    print(f"\n=== {label}: GET {path} {params}")
    try:
        data = c.get(path, refresh=True, **params)
    except CFBDError as e:
        print(f"  FAILED: {e}")
        return None
    n = len(data) if isinstance(data, list) else 1
    print(f"  records: {n}  bytes: {len(json.dumps(data)):,}")
    print(f"  fields:  {keys_of(data)}")
    return data


def nested(label, d):
    if isinstance(d, dict):
        print(f"  {label}: { {k: (sorted(v.keys()) if isinstance(v, dict) else type(v).__name__) for k, v in d.items()} }")


def main() -> int:
    c = client(use_cache=False)

    for season in (2026, 2027):
        g = probe(c, f"Games season {season}", "/games", season=season)
        if g:
            print(f"  labels: {Counter(x.get('seasonLabel') for x in g).most_common(3)}")
            print(f"  status: {Counter(x.get('status') for x in g).most_common()}")
            print(f"  seasonType: {Counter(x.get('seasonType') for x in g).most_common()}")
            d = sorted(str(x.get('startDate')) for x in g)
            print(f"  dates: {d[0]} .. {d[-1]}")
            print(f"  gameType: {Counter(x.get('gameType') for x in g).most_common(6)}")
            print(f"  neutral: {sum(bool(x.get('neutralSite')) for x in g)}  teams: {len({x.get('homeTeam') for x in g} | {x.get('awayTeam') for x in g})}")
            print(f"  conferences: {len({x.get('homeConference') for x in g})}  none-conf home: {sum(1 for x in g if not x.get('homeConference'))}")
            byu = [x for x in g if 'BYU' in (x.get('homeTeam'), x.get('awayTeam'))]
            print(f"  BYU games: {len(byu)}")

    bx = probe(c, "Team box scores, one week", "/games/teams",
               startDateRange="2026-11-23T00:00:00Z", endDateRange="2026-11-30T00:00:00Z")
    if bx:
        nested("teamStats", bx[0].get("teamStats"))
        print(f"  pace/possessions sample: pace={bx[0].get('pace')} poss={bx[0].get('teamStats', {}).get('possessions')} minutes={bx[0].get('gameMinutes')}")
    full = probe(c, "Team box scores, whole season 2027", "/games/teams", season=2027)
    if full:
        d = sorted(str(x.get('startDate')) for x in full)
        print(f"  dates: {d[0]} .. {d[-1]}")

    pl = probe(c, "Player box scores, one day", "/games/players",
               startDateRange="2026-12-01T00:00:00Z", endDateRange="2026-12-02T00:00:00Z")
    if pl:
        ps = pl[0].get("players") or []
        print(f"  players in first team-game: {len(ps)}; player fields: {keys_of(ps)}")
        print(f"  starters: {sum(1 for p in ps if p.get('starter'))}")

    ln = probe(c, "Lines season 2027", "/lines", season=2027)
    if ln:
        prov = Counter(l.get("provider") for x in ln for l in (x.get("lines") or []))
        print(f"  providers: {prov.most_common()}  games with any line: {sum(1 for x in ln if x.get('lines'))}")
        print(f"  line fields: {keys_of([l for x in ln for l in (x.get('lines') or [])][:1])}")

    pb = probe(c, "Plays by date", "/plays/date", date="2026-12-02")
    if pb:
        wp = sum(1 for p in pb if isinstance(p.get("homeWinProbability"), (int, float)))
        print(f"  plays with win prob: {wp}  games: {len({p.get('gameId') for p in pb})}")
        print(f"  play types: {Counter(p.get('playType') for p in pb).most_common(12)}")

    t = probe(c, "Teams", "/teams", season=2027)
    probe(c, "Adjusted ratings", "/ratings/adjusted", season=2027)
    probe(c, "Venues", "/venues")

    print(f"\nAPI calls used by this run: {c.calls}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
