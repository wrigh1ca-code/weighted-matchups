"""Export JSON for the basketball site (site/cbb/).

Writes to site/cbb/data/:
  slate.json             D-I vs D-I games from yesterday through the next five days (US days) with projections
  games/<gameId>.json    everything the matchup page needs to reweight live
  league.json, teams/    for build-a-matchup (any two D-I teams)
  rankings.json          every D-I team vs every other on a neutral floor
  colors.json            team colors

  python -m cbb.export_site [YYYY-MM-DD]     # optional "today" (US day) for testing
"""
from __future__ import annotations

import json
import math
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from cbb import model as M
from cbb.model import (COUNT_COL, LABELS, METRICS, PROFILE_COLS, SIM_FEATURES, SITE_MATCH, STYLE, Blend, Matchup, Params,
                       PointsModel, asof_key, baseline_for, d1_teams, feature_scales, higher_is_better, key_players, load,
                       matchup_features, matchup_units, percentile_refs, profiles_asof, project, results_ratings,
                       unit_ingredients)

ROOT = Path(__file__).resolve().parents[1]
SITE_DATA = ROOT / "site" / "cbb" / "data"
RESULTS = ROOT / "data" / "cbb" / "backtest.json"
DAYS_AHEAD = 5   # days of upcoming games on the front page, today included
COUNTS = ["poss", "fga", "fg2a", "fg3a", "fta", "orb_ch", "minutes"]


def _clean(x):
    if isinstance(x, (np.floating, float)):
        return None if (math.isnan(float(x)) or math.isinf(float(x))) else round(float(x), 4)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.bool_,)):
        return bool(x)
    if isinstance(x, dict):
        return {str(k): _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, np.ndarray)):
        return [_clean(v) for v in x]
    if isinstance(x, pd.Timestamp):
        return x.isoformat()
    return x


def load_tuned() -> tuple[Params, PointsModel, Blend | None, dict | None]:
    """Site params: backtest-tuned settings with the sliders at the site defaults."""
    if RESULTS.exists():
        r = json.loads(RESULTS.read_text())
        a = r.get("site_default", {}).get("a", {})
        pm = PointsModel(**r.get("site_default", {}).get("points_model", r["points_model"]))
        bl = Blend(**r["blend"]["coef"]) if r.get("blend") else None
        M.RES_METRIC = r.get("results_metric", M.RES_METRIC)
        st = r.get("settings", {})   # tuned data settings: shooting luck and rating shrinkage
        M.LUCK = st.get("luck", M.LUCK)
        M.OPP_RIDGE, M.OPP_RIDGE_CONF = st.get("opp_ridge", M.OPP_RIDGE), st.get("opp_ridge_conf", M.OPP_RIDGE_CONF)
        M.RES_RIDGE, M.RES_RIDGE_CONF = st.get("res_ridge", M.RES_RIDGE), st.get("res_ridge_conf", M.RES_RIDGE_CONF)
        return Params(**{**r["params"], **a}), pm, bl, r
    return Params(), PointsModel(), None, None


def best_a(results: dict | None) -> dict:
    if not results:
        return {}
    return {k: results["params"][k] for k in ("a_opp", "a_rec", "a_set", "a_ros")}


def recent_form(team: str, season: int, date: pd.Timestamp, n: int = 6) -> list[dict]:
    _, g = load()
    s = g[(g.season == season) & (g.completed == True) & (g.date < date) &  # noqa: E712
          ((g.homeTeam == team) | (g.awayTeam == team))].sort_values("date", ascending=False).head(n)
    out = []
    for r in s.itertuples(index=False):
        home = r.homeTeam == team
        pts, opp = (r.homePoints, r.awayPoints) if home else (r.awayPoints, r.homePoints)
        out.append({"date": (r.date - pd.Timedelta(hours=10)).strftime("%m/%d"), "opp": r.awayTeam if home else r.homeTeam,
                    "site": "neutral" if r.neutralSite else ("home" if home else "away"),
                    "result": "W" if pts > opp else "L", "pts": int(pts), "opp_pts": int(opp)})
    return out


def unit_payload(rows: pd.DataFrame, keys: list[dict], baseline: pd.Series, d1: frozenset, common: set) -> dict:
    games = []
    for r in rows.itertuples(index=False):
        played = [None if (isinstance(x, float) and math.isnan(x)) else int(x) for x in r.played] if keys else []
        games.append({
            "gid": int(r.gameId), "date": (r.date - pd.Timedelta(hours=10)).strftime("%m/%d"), "opponent": r.opponent,
            "site": r.site, "pts": r.pts, "opp_pts": r.opp_pts, "dist": r.dist, "days_ago": r.days_ago,
            "site_base": r.site_base, "played": played, "opp_level": r.opp_level, "lg": r.lg, "ppp_l": r.ppp_l,
            "nd1": r.opponent not in d1, "common": r.opponent in common,
            "n": {c: getattr(r, c) for c in COUNTS}, "m": {c: getattr(r, c) for c in PROFILE_COLS},
        })
    return {"keys": keys, "baseline": baseline.to_dict(), "games": games}


def _refs_json(refs):
    return {f"{side}|{mt}": refs[(side, mt)].tolist() for side in ("offense", "defense") for mt in METRICS}


def export_game(row, p: Params, pm: PointsModel, bl: Blend | None, results: dict | None) -> dict:
    season = int(row.season)
    date = pd.Timestamp(asof_key(row.date))
    m = Matchup(season, date, row.homeTeam, row.awayTeam, bool(row.neutralSite))
    units = matchup_units(m, p)
    feats = matchup_features(m, units, p)
    proj = project(m, feats, pm, bl)
    eq = project(m, matchup_features(m, units, p.equal()), pm, bl)
    rr = results_ratings(season, date.isoformat())["rating"]
    prof = profiles_asof(season, date.isoformat())
    d1 = d1_teams(season)
    opps = {t: set(units[(t, "offense")]["rows"].opponent) if not units[(t, "offense")]["rows"].empty else set()
            for t in (m.home, m.away)}
    common = (opps[m.home] & opps[m.away]) - {m.home, m.away}
    return _clean({
        "game": {"id": int(row.gameId), "season": season, "start": row.date.isoformat(), "home": m.home, "away": m.away,
                 "neutral": m.neutral, "alt_home": m.home in M.ALT_TEAMS, "venue": row.venue if isinstance(row.venue, str) else None,
                 "city": row.city if isinstance(row.city, str) else None,
                 "home_conf": row.homeConference, "away_conf": row.awayConference,
                 "tournament": row.tournament if isinstance(row.tournament, str) else None,
                 "spread_home": row.spread_home, "total": row.total},
        "common_opponents": sorted(common),
        "form": {m.home: recent_form(m.home, season, date), m.away: recent_form(m.away, season, date)},
        "units": {f"{t}|{s}": unit_payload(units[(t, s)]["rows"], units[(t, s)]["keys"], units[(t, s)]["baseline"], d1, common)
                  for t in (m.home, m.away) for s in ("offense", "defense")},
        "refs": _refs_json(percentile_refs(season, date)),
        "lg": prof.attrs.get("lg", 100.0), "lg_pace": prof.attrs.get("lg_pace", 68.0),
        "params": asdict(p), "points_model": asdict(pm), "best_a": best_a(results),
        "results": {m.home: float(rr.get(m.home, 0.0)), m.away: float(rr.get(m.away, 0.0))},
        "blend": asdict(bl) if bl else None, "projection": proj, "projection_equal": eq,
    })


def _slug(team: str) -> str:
    return "".join(c if c.isalnum() else "-" for c in team.lower()).strip("-")


def export_teams(season: int, asof: pd.Timestamp, p: Params, pm: PointsModel, bl: Blend | None, results: dict | None) -> None:
    """Per-team files for build-a-matchup. Only the opponent similarity (dist) and the site match depend
    on the matchup; the browser recomputes those (site/cbb/custom.js) from league.json."""
    prof = profiles_asof(season, asof.isoformat())
    if prof.empty:
        print("  no games yet; skipping team export")
        return
    d1 = sorted(d1_teams(season))
    scales = feature_scales()
    vec = {}
    for r in prof.itertuples(index=False):
        v = [getattr(r, c) / scales[c] for c, _ in SIM_FEATURES]
        vec[f"{r.team}|{r.side}"] = None if any(pd.isna(x) for x in v) else v
    conf = M.team_conferences(season)
    out_dir = SITE_DATA / "teams"
    out_dir.mkdir(parents=True, exist_ok=True)
    index = []
    d1set = d1_teams(season)
    for team in d1:
        try:
            keys = key_players(team, season, asof)
            units = {}
            for side in ("offense", "defense"):
                rows = unit_ingredients(team, side, season, asof, team, "home", keys)
                up = unit_payload(rows, keys, baseline_for(team, side, season, prof, p), d1set, set()) if not rows.empty \
                    else {"keys": keys, "baseline": baseline_for(team, side, season, prof, p).to_dict(), "games": []}
                for gm in up["games"]:
                    gm.pop("dist", None); gm.pop("site_base", None); gm.pop("common", None)
                units[side] = up
        except Exception as e:  # one bad team shouldn't block the rest
            print(f"  skip team {team}: {e}")
            continue
        slug = _slug(team)
        (out_dir / f"{slug}.json").write_text(json.dumps(_clean({
            "team": team, "slug": slug, "conference": conf.get(team), "asof": asof.isoformat(),
            "form": recent_form(team, season, asof), "units": units}), separators=(",", ":")))
        index.append({"team": team, "slug": slug, "conference": conf.get(team), "games": len(units["offense"]["games"])})
    keep = {f"{x['slug']}.json" for x in index}
    for f in out_dir.glob("*.json"):
        if f.name not in keep:
            f.unlink()
    league = {
        "season": season, "asof": asof.isoformat(), "teams": index, "vec": vec, "alt_teams": sorted(M.ALT_TEAMS),
        "sim_weights": [w for _, w in SIM_FEATURES], "site_match": {f"{a}|{b}": v for (a, b), v in SITE_MATCH.items()},
        "refs": _refs_json(percentile_refs(season, asof)), "lg": prof.attrs.get("lg"), "lg_pace": prof.attrs.get("lg_pace"),
        "params": asdict(p), "points_model": asdict(pm), "best_a": best_a(results),
        "results": {t: float(v) for t, v in results_ratings(season, asof.isoformat())["rating"].items() if t in d1set},
        "blend": asdict(bl) if bl else None,
    }
    (SITE_DATA / "league.json").write_text(json.dumps(_clean(league), separators=(",", ":")))
    print(f"exported {len(index)} teams for custom matchups")


def export_colors(season: int) -> None:
    f = ROOT / "data" / "cbb" / f"teams_{season}.csv"
    if not f.exists():
        return
    df = pd.read_csv(f).fillna("")
    norm = lambda c: ("#" + str(c).lstrip("#").lower()) if len(str(c).lstrip("#")) == 6 else None
    out = {r.team: [norm(r.color), norm(r.alt_color)] for r in df.itertuples(index=False)}
    (SITE_DATA / "colors.json").write_text(json.dumps(out, separators=(",", ":"), sort_keys=True))


def export_rankings(season: int, asof: pd.Timestamp, p: Params, pm: PointsModel, bl: Blend | None) -> None:
    from cbb.net_rankings import net_rankings
    from cbb.rankings import power_ratings
    df = power_ratings(season, asof, p, pm, bl)
    if df is None or df.empty:
        return
    _, g = load()
    s = g[(g.season == season) & (g.completed == True)]  # noqa: E712
    conf = M.team_conferences(season)

    def record(t):
        h, a = s[s.homeTeam == t], s[s.awayTeam == t]
        w = int((h.homePoints > h.awayPoints).sum() + (a.awayPoints > a.homePoints).sum())
        return [w, len(h) + len(a) - w]
    net = net_rankings(season, list(df.team)) or {"through": None, "ranks": {}}
    teams = [{"rank": int(r.rank), "net": net["ranks"].get(r.team), "team": r.team, "conference": conf.get(r.team), "record": record(r.team),
              "rating": r.rating, "box_rating": r.box_rating, "results_rating": r.results_rating,
              "off": r.off, "dfn": r.dfn, "pace": r.pace, "win_pct": r.win_pct} for r in df.itertuples(index=False)]
    out = {"season": season, "asof": asof.isoformat(), "net_through": net["through"], "teams": teams, "blend": asdict(bl) if bl else None,
           "results_metric": M.RES_METRIC if bl else None}
    (SITE_DATA / "rankings.json").write_text(json.dumps(_clean(out), separators=(",", ":")))
    print(f"ranked {len(teams)} teams; #1 {teams[0]['team']} ({teams[0]['rating']:+.1f})")


def main(argv):
    p, pm, bl, results = load_tuned()   # first: it sets the tuned data settings used by every rating below
    _, g = load()
    now = pd.Timestamp(argv[0] + "T15:00:00Z") if argv else pd.Timestamp.now("UTC")
    # "Today" is the calendar date in US Eastern time, so a run just after midnight (Mountain) already
    # treats the new day as today and includes last night's games in every profile. As in asof_key,
    # each US day's games run from 10:00 UTC to 10:00 UTC the next day.
    today = pd.Timestamp(now.tz_convert("America/New_York").strftime("%Y-%m-%d") + "T10:00:00Z")
    season = int(g[g.date <= now + pd.Timedelta(days=1)].season.max())
    d1 = d1_teams(season)
    day_of = lambda d: pd.Timestamp(asof_key(d))
    # Yesterday (final scores), today and the next four days
    window = g[(g.season == season) & g.homeTeam.isin(d1) & g.awayTeam.isin(d1) &
               (g.date >= today - pd.Timedelta(days=1)) & (g.date < today + pd.Timedelta(days=DAYS_AHEAD)) &
               ~g.status.isin(["cancelled", "postponed"])]
    window = window.sort_values("date")
    (SITE_DATA / "games").mkdir(parents=True, exist_ok=True)
    index = []
    for row in window.itertuples(index=False):
        try:
            data = export_game(row, p, pm, bl, results)
        except Exception as e:  # keep going
            print(f"  skip {row.awayTeam} at {row.homeTeam}: {e}")
            continue
        (SITE_DATA / "games" / f"{row.gameId}.json").write_text(json.dumps(data, separators=(",", ":")))
        pr = data["projection"]
        index.append({"id": int(row.gameId), "start": data["game"]["start"], "day": day_of(row.date).strftime("%Y-%m-%d"),
                      "home": row.homeTeam, "away": row.awayTeam, "neutral": bool(row.neutralSite),
                      "home_pts": pr["home_pts"], "away_pts": pr["away_pts"], "home_wp": pr["home_wp"],
                      "spread_home": data["game"]["spread_home"], "home_conf": row.homeConference,
                      "away_conf": row.awayConference, "status": row.status,
                      "final": [row.homePoints, row.awayPoints] if row.completed else None})
    meta = {"season": season, "today": today.strftime("%Y-%m-%d"), "generated": pd.Timestamp.now("UTC").isoformat(),
            "labels": LABELS, "metrics": METRICS, "style": STYLE, "count_col": COUNT_COL,
            "higher_is_better": {f"{s}|{m}": higher_is_better(s, m) for s in ("offense", "defense") for m in METRICS},
            "backtest": results}
    (SITE_DATA / "slate.json").write_text(json.dumps(_clean({"meta": meta, "games": index}), separators=(",", ":")))
    keep = {f"{x['id']}.json" for x in index}
    for f in (SITE_DATA / "games").glob("*.json"):
        if f.name not in keep:
            f.unlink()
    print(f"exported {len(index)} games: yesterday, {today:%Y-%m-%d} and the next {DAYS_AHEAD - 1} days")
    export_teams(season, today, p, pm, bl, results)
    export_colors(season)
    export_rankings(season, today, p, pm, bl)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
