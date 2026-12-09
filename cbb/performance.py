"""Basketball model performance, for the hidden model-check page (site/cbb/perf.html).

For every completed D-I vs D-I game in the window, rebuild the projection the site would have shown that
morning (only games before that day, the site's settings and results blend) and score it against the final
and the consensus spread. Projections are cached in data/cbb/perf_<season>.csv so each game is computed once.

The window is the 30 days ending today (or ending at the last completed game in the offseason), grouped by
week (Monday to Sunday). The past 7 days get their own summary.

Usage: python -m cbb.performance [days]
Writes site/cbb/data/perf.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from cbb import export_site as ex
from cbb.model import Matchup, asof_key, d1_teams, load, matchup_features, matchup_units, project

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "cbb"
OUT = ROOT / "site" / "cbb" / "data" / "perf.json"
DAYS = 30
CACHE_COLS = ["gameId", "proj_home", "proj_away", "home_wp", "eq_home", "eq_away"]


def us_day(d: pd.Timestamp) -> pd.Timestamp:
    """The US calendar day a game belongs to (late tip-offs are after midnight UTC)."""
    x = d - pd.Timedelta(hours=10)
    return x.dt.normalize() if isinstance(x, pd.Series) else x.normalize()


def week_label(day: pd.Timestamp) -> str:
    monday = day - pd.Timedelta(days=day.weekday())
    return f"Week of {monday:%b} {monday.day}"


def projections(gs: pd.DataFrame, season: int) -> pd.DataFrame:
    path = DATA / f"perf_{season}.csv"
    cache = pd.read_csv(path) if path.exists() else pd.DataFrame(columns=CACHE_COLS)
    todo = gs[~gs.gameId.isin(cache.gameId)]
    if len(todo):
        p, pm, bl, _ = ex.load_tuned()
        new = []
        for i, r in enumerate(todo.itertuples(index=False)):
            m = Matchup(season, pd.Timestamp(asof_key(r.date)), r.homeTeam, r.awayTeam, bool(r.neutralSite))
            try:
                u = matchup_units(m, p)
                pr = project(m, matchup_features(m, u, p), pm, bl)
                eq = project(m, matchup_features(m, u, p.equal()), pm, bl)
            except Exception as e:  # too little data before tip-off, etc.
                print(f"  skip {r.awayTeam} at {r.homeTeam}: {e}")
                continue
            new.append({"gameId": int(r.gameId), "proj_home": round(pr["home_pts"], 2), "proj_away": round(pr["away_pts"], 2),
                        "home_wp": round(pr["home_wp"], 4), "eq_home": round(eq["home_pts"], 2), "eq_away": round(eq["away_pts"], 2)})
            if i and i % 250 == 0:
                print(f"  {i}/{len(todo)}", flush=True)
        if new:
            cache = pd.concat([cache, pd.DataFrame(new)], ignore_index=True).drop_duplicates("gameId", keep="last")
            cache.sort_values("gameId").to_csv(path, index=False)
        print(f"  projected {len(new)} new games")
    return gs.merge(cache, on="gameId", how="inner")


def summarize(label: str, d: pd.DataFrame) -> dict:
    decided = d[d.actual != 0]
    mk = decided[decided.market.notna() & (decided.market != 0)]
    ats = d[d.market.notna() & (d.model.round(1) != d.market) & (d.actual != d.market)]
    w = int(((ats.model > ats.market) == (ats.actual > ats.market)).sum())
    pushes = int((d.market.notna() & (d.actual == d.market)).sum())
    mae = lambda col: round(float(np.mean(np.abs(d.actual - d[col]))), 2) if len(d) else None
    hm = d.market.notna()
    # model vs the market when the two disagree by 3+ points (its stronger opinions)
    big = ats[(ats.model - ats.market).abs() >= 3]
    bw = int(((big.model > big.market) == (big.actual > big.market)).sum())
    return {
        "label": label, "games": int(len(d)),
        "model_mae": mae("model"), "equal_mae": mae("equal"),
        "market_mae": round(float(np.mean(np.abs(d.actual[hm] - d.market[hm]))), 2) if hm.any() else None,
        "model_mae_lined": round(float(np.mean(np.abs(d.actual[hm] - d.model[hm]))), 2) if hm.any() else None,
        "model_win": round(float(np.mean(np.sign(decided.model) == np.sign(decided.actual))), 4) if len(decided) else None,
        "market_win": round(float(np.mean(np.sign(mk.market) == np.sign(mk.actual))), 4) if len(mk) else None,
        "ats_w": w, "ats_l": int(len(ats) - w), "ats_p": pushes,
        "big_w": bw, "big_l": int(len(big) - bw),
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
    ex.load_tuned()     # tuned data settings first
    _, g = load()
    done = g[(g.completed == True) & g.homePoints.notna() & g.awayPoints.notna()]  # noqa: E712
    season = int(done.season.max())
    d1 = d1_teams(season)
    s = done[(done.season == season) & done.homeTeam.isin(d1) & done.awayTeam.isin(d1)].copy()
    s["day"] = us_day(s.date)
    now = pd.Timestamp.now("UTC")
    end_day = min(us_day(now), s.day.max())
    start_day = end_day - pd.Timedelta(days=days - 1)
    gs = s[s.day >= start_day].sort_values("date")
    d = projections(gs, season)
    d["actual"] = d.homePoints - d.awayPoints
    d["model"] = d.proj_home - d.proj_away
    d["equal"] = d.eq_home - d.eq_away
    d["market"] = -d.spread_home
    d["label"] = [week_label(x) for x in d.day]
    order = list(dict.fromkeys(d.sort_values("date").label))
    weeks = [summarize(w, d[d.label == w]) for w in order]
    for w in weeks:  # a week cut by the window, or still being played, is partial
        days_in = d[d.label == w["label"]].day
        monday = days_in.min() - pd.Timedelta(days=days_in.min().weekday())
        w["partial"] = bool(monday < start_day or monday + pd.Timedelta(days=6) > end_day)
    last7 = d[d.day > end_day - pd.Timedelta(days=7)]

    games = []
    for r in d.sort_values("date").itertuples(index=False):
        mkt = None if pd.isna(r.market) else round(float(r.market), 1)
        ats = None
        if mkt is not None:
            if r.actual == mkt:
                ats = "P"
            elif round(r.model, 1) != mkt:
                ats = "W" if (r.model > mkt) == (r.actual > mkt) else "L"
        games.append({"id": int(r.gameId), "week": r.label, "date": r.date.isoformat(), "day": r.day.strftime("%Y-%m-%d"),
                      "away": r.awayTeam, "home": r.homeTeam, "neutral": bool(r.neutralSite),
                      "away_pts": int(r.awayPoints), "home_pts": int(r.homePoints),
                      "actual": int(r.actual), "model": round(float(r.model), 1), "equal": round(float(r.equal), 1),
                      "market": mkt, "home_wp": round(float(r.home_wp), 3), "ats": ats,
                      "last7": bool(r.day > end_day - pd.Timedelta(days=7))})
    out = {"meta": {"season": season, "days": days, "start": f"{start_day:%Y-%m-%d}", "end": f"{end_day:%Y-%m-%d}",
                    "last7_start": f"{end_day - pd.Timedelta(days=6):%Y-%m-%d}",
                    "generated": now.isoformat(), "recent": bool(end_day >= us_day(now) - pd.Timedelta(days=2))},
           "overall": summarize("All games", d), "last7": summarize("Past 7 days", last7),
           "weeks": weeks, "calibration": calibration(d), "games": games}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, separators=(",", ":"), allow_nan=False))
    o, l7 = out["overall"], out["last7"]
    print(f"performance: {len(games)} games, {start_day:%b %d} – {end_day:%b %d}; "
          f"avg miss {o['model_mae']} (market {o['market_mae']}); ATS {o['ats_w']}-{o['ats_l']}-{o['ats_p']}; "
          f"past 7 days ATS {l7['ats_w']}-{l7['ats_l']}-{l7['ats_p']}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
