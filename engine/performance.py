"""Model performance over the last 30 days, for the site's hidden performance page (site/perf.html).

For every completed FBS-vs-FBS game in the window, rebuild the projection the site would have shown before
kickoff (only data from before that game, the site's settings) and score it against the final and the
closing market spread. Projections are cached in data/derived/perf_<season>.csv so each game is computed once.

The window is the 30 days ending today, or ending at the last completed game when nothing was played recently
(offseason), so the page always shows the most recent month of football.

Usage: python -m engine.performance [days]
Writes site/data/perf.json.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from engine import export_site as ex
from engine.model import Matchup, fbs_teams, load, matchup_features, matchup_units, project

ROOT = Path(__file__).resolve().parents[1]
DERIVED = ROOT / "data" / "derived"
OUT = ROOT / "site" / "data" / "perf.json"
DAYS = 30
CACHE_COLS = ["gameId", "proj_home", "proj_away", "home_wp", "eq_home", "eq_away"]


def week_label(row, champ_weeks: set[int]) -> str:
    if row.seasonType == "postseason":
        return "Bowls & CFP"
    return "Championship week" if int(row.week) in champ_weeks else f"Week {int(row.week)}"


def championship_weeks(gs: pd.DataFrame) -> set[int]:
    """Regular-season weeks holding the conference title games: by CFBD's notes when present, else the
    first full weekend of December (title games are always the first Saturday in December)."""
    out = set()
    reg = gs[gs.seasonType == "regular"]
    for w, g in reg.groupby("week"):
        notes = g["notes"] if "notes" in g else pd.Series(dtype=object)
        by_note = notes.astype(str).str.contains(r"championship", flags=re.I, na=False).any()
        first = g.date.min()
        by_date = first.month == 12 and first.day <= 8 and len(g) >= 5
        if by_note or by_date:
            out.add(int(w))
    return out


def projections(gs: pd.DataFrame, season: int) -> pd.DataFrame:
    """Pregame projections for gs, from the cache where present."""
    path = DERIVED / f"perf_{season}.csv"
    cache = pd.read_csv(path) if path.exists() else pd.DataFrame(columns=CACHE_COLS)
    todo = gs[~gs.gameId.isin(cache.gameId)]
    if len(todo):
        p, pm, _ = ex.load_tuned()
        bl = ex.load_blend()
        new = []
        for r in todo.itertuples(index=False):
            wx = None if pd.isna(r.temp) and not bool(r.indoors) else {
                "indoors": bool(r.indoors), "temp": r.temp, "wind": r.wind, "precip": r.precip}
            m = Matchup(season, r.date, r.homeTeam, r.awayTeam, bool(r.neutralSite), wx)
            try:
                u = matchup_units(m)
                pr = project(m, matchup_features(m, u, p), pm, bl)
                eq = project(m, matchup_features(m, u, p.equal()), pm, bl)
            except Exception as e:  # too little data before kickoff, etc.
                print(f"  skip {r.awayTeam} at {r.homeTeam}: {e}")
                continue
            new.append({"gameId": int(r.gameId), "proj_home": round(pr["home_pts"], 2), "proj_away": round(pr["away_pts"], 2),
                        "home_wp": round(pr["home_wp"], 4), "eq_home": round(eq["home_pts"], 2), "eq_away": round(eq["away_pts"], 2)})
        if new:
            cache = pd.concat([cache, pd.DataFrame(new)], ignore_index=True).drop_duplicates("gameId", keep="last")
            cache.sort_values("gameId").to_csv(path, index=False)
        print(f"  projected {len(new)} new games")
    return gs.merge(cache, on="gameId", how="inner")


def summarize(label: str, d: pd.DataFrame) -> dict:
    decided = d[d.actual != 0]
    mk = decided[decided.market.notna() & (decided.market != 0)]
    ats = d[d.market.notna() & (d.model != d.market) & (d.actual != d.market)]
    w = int(((ats.model > ats.market) == (ats.actual > ats.market)).sum())
    pushes = int((d.market.notna() & (d.actual == d.market)).sum())
    mae = lambda col: round(float(np.mean(np.abs(d.actual - d[col]))), 2) if len(d) else None
    hm = d.market.notna()
    return {
        "label": label, "games": int(len(d)),
        "model_mae": mae("model"), "equal_mae": mae("equal"),
        "market_mae": round(float(np.mean(np.abs(d.actual[hm] - d.market[hm]))), 2) if hm.any() else None,
        "model_win": round(float(np.mean(np.sign(decided.model) == np.sign(decided.actual))), 4) if len(decided) else None,
        "market_win": round(float(np.mean(np.sign(mk.market) == np.sign(mk.actual))), 4) if len(mk) else None,
        "ats_w": w, "ats_l": int(len(ats) - w), "ats_p": pushes,
        "brier": round(float(np.mean((decided.home_wp - (decided.actual > 0)) ** 2)), 4) if len(decided) else None,
        "bias": round(float(np.mean(d.actual - d.model)), 2) if len(d) else None,
    }


def calibration(d: pd.DataFrame) -> list[dict]:
    p = np.maximum(d.home_wp, 1 - d.home_wp)
    won = np.where(d.home_wp >= 0.5, d.actual > 0, d.actual < 0)
    out = []
    for lo, hi in ((0.5, 0.6), (0.6, 0.7), (0.7, 0.8), (0.8, 0.9), (0.9, 1.0001)):
        sel = (p >= lo) & (p < hi)
        if sel.sum():
            out.append({"bin": f"{round(lo * 100)}–{min(100, round(hi * 100))}%", "games": int(sel.sum()),
                        "predicted": round(float(p[sel].mean()), 4), "actual": round(float(won[sel].mean()), 4)})
    return out


def main(argv) -> int:
    days = int(argv[0]) if argv else DAYS
    _, g = load()
    done = g[(g.completed == True) & g.homePoints.notna() & g.awayPoints.notna()]  # noqa: E712
    season = int(done.season.max())
    fbs = fbs_teams(season)
    s = done[(done.season == season) & done.homeTeam.isin(fbs) & done.awayTeam.isin(fbs)]
    now = pd.Timestamp.now("UTC")
    end = min(now, s.date.max())
    start = end - pd.Timedelta(days=days)
    gs = s[s.date > start].sort_values("date")
    champ = championship_weeks(g[(g.season == season) & g.homeTeam.isin(fbs) & g.awayTeam.isin(fbs)])
    d = projections(gs, season)
    d["actual"] = d.homePoints - d.awayPoints
    d["model"] = d.proj_home - d.proj_away
    d["equal"] = d.eq_home - d.eq_away
    d["market"] = -d.spread_home
    d["label"] = [week_label(r, champ) for r in d.itertuples(index=False)]
    order = list(dict.fromkeys(d.sort_values("date").label))

    out_weeks = [summarize(w, d[d.label == w]) for w in order]
    games = []
    for r in d.sort_values("date").itertuples(index=False):
        mkt = None if pd.isna(r.market) else round(float(r.market), 1)
        ats = None
        if mkt is not None:
            if r.actual == mkt:
                ats = "P"
            elif round(r.model, 1) != mkt:
                ats = "W" if (r.model > mkt) == (r.actual > mkt) else "L"
        games.append({"id": int(r.gameId), "week": r.label, "date": r.date.isoformat(),
                      "away": r.awayTeam, "home": r.homeTeam, "neutral": bool(r.neutralSite),
                      "away_pts": int(r.awayPoints), "home_pts": int(r.homePoints),
                      "actual": int(r.actual), "model": round(float(r.model), 1), "equal": round(float(r.equal), 1),
                      "market": mkt, "home_wp": round(float(r.home_wp), 3), "ats": ats})

    # A week cut by the window's start (or still in progress) is flagged as partial.
    for w in out_weeks:
        wk = d[d.label == w["label"]]
        allg = s[(s.week == wk.week.iloc[0]) & (s.seasonType == wk.seasonType.iloc[0])]
        w["partial"] = bool(len(allg) > len(wk))

    out = {"meta": {"season": season, "days": days, "start": start.isoformat(), "end": end.isoformat(),
                    "generated": now.isoformat(), "recent": bool(end >= now - pd.Timedelta(days=2))},
           "overall": summarize("All games", d),
           "weeks": out_weeks,
           "calibration": calibration(d),
           "games": games}
    OUT.write_text(json.dumps(out, separators=(",", ":"), allow_nan=False))
    print(f"performance: {len(games)} games, {start:%b %d} – {end:%b %d}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
