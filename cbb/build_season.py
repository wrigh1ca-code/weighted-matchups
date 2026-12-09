"""Build basketball derived data for one or more seasons (CBBD season = ending year: 2027 = 2026-27).

Usage: python -m cbb.build_season [2027 2026 ...] [--full]   (current season updates incrementally)
Writes (derived numbers only, safe to publish) to data/cbb/:
  games_<S>.csv        schedule incl. upcoming games and consensus line
  unit_games_<S>.csv   one row per game x team x side (offense = own stats, defense = stats allowed)
  player_games_<S>.csv one row per game x team x player who logged minutes
  teams_<S>.csv        Division I teams with conference and colors

API calls: the API returns at most 3,000 records per call (1,000 for player box scores), so every list is pulled in date
windows that split in half whenever a window comes back full. A full season is ~40-60 calls.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from cbb.client import CFBDError, client

OUT = Path("data/cbb")
CAP = 3000
CAPS = {"/games/players": 1000}   # some endpoints stop at fewer records


def season_bounds(season: int) -> tuple[pd.Timestamp, pd.Timestamp]:
    return pd.Timestamp(f"{season - 1}-10-25", tz="UTC"), pd.Timestamp(f"{season}-04-20", tz="UTC")


def fetch_windows(c, path: str, start: pd.Timestamp, end: pd.Timestamp, days: int, **params) -> list[dict]:
    """All records between start and end, in windows of `days`, halving any window that hits the cap."""
    out, seen = [], set()
    todo = []
    t = start
    while t < end:
        todo.append((t, min(t + pd.Timedelta(days=days), end)))
        t += pd.Timedelta(days=days)
    while todo:
        a, b = todo.pop(0)
        rows = c.get(path, startDateRange=a.strftime("%Y-%m-%dT%H:%M:%SZ"),
                     endDateRange=b.strftime("%Y-%m-%dT%H:%M:%SZ"), **params)
        if len(rows) >= CAPS.get(path, CAP) and (b - a) > pd.Timedelta(hours=6):
            mid = a + (b - a) / 2
            todo[:0] = [(a, mid), (mid, b)]
            continue
        for r in rows:
            key = (r.get("gameId", r.get("id")), r.get("teamId", r.get("team")))
            if key not in seen:
                seen.add(key)
                out.append(r)
    return out


def _g(d, *path, default=np.nan):
    for k in path:
        if not isinstance(d, dict) or d.get(k) is None:
            return default
        d = d[k]
    return d


def season_games(c, season: int, end: pd.Timestamp) -> pd.DataFrame:
    start, _ = season_bounds(season)
    rows = fetch_windows(c, "/games", start, end, 45)
    g = pd.DataFrame(rows)
    if g.empty:
        return g
    g = g[g.season == season]
    keep = ["id", "season", "seasonType", "startDate", "neutralSite", "conferenceGame", "gameType", "tournament",
            "status", "homeTeam", "homeTeamId", "homeConference", "homeSeed", "homePoints",
            "awayTeam", "awayTeamId", "awayConference", "awaySeed", "awayPoints", "venue", "city", "state"]
    g = g[[k for k in keep if k in g.columns]].rename(columns={"id": "gameId"})
    g["completed"] = g.status == "final"
    return g.sort_values("startDate").reset_index(drop=True)


def season_lines(c, season: int, end: pd.Timestamp) -> pd.DataFrame:
    """Consensus (mean across books) home spread; negative = home favored."""
    start, _ = season_bounds(season)
    return season_lines_from(fetch_windows(c, "/lines", start, end, 30))


def season_lines_from(rows: list[dict]) -> pd.DataFrame:
    out = []
    for g in rows:
        sp = [l.get("spread") for l in g.get("lines") or [] if isinstance(l.get("spread"), (int, float))]
        tot = [l.get("overUnder") for l in g.get("lines") or [] if isinstance(l.get("overUnder"), (int, float))]
        out.append({"gameId": g.get("gameId"), "spread_home": float(np.mean(sp)) if sp else np.nan,
                    "total": float(np.mean(tot)) if tot else np.nan})
    return pd.DataFrame(out, columns=["gameId", "spread_home", "total"]).drop_duplicates("gameId")


def _box(s: dict) -> dict:
    return {
        "pts": _g(s, "points", "total"), "poss": _g(s, "possessions"),
        "fgm": _g(s, "fieldGoals", "made"), "fga": _g(s, "fieldGoals", "attempted"),
        "fg2m": _g(s, "twoPointFieldGoals", "made"), "fg2a": _g(s, "twoPointFieldGoals", "attempted"),
        "fg3m": _g(s, "threePointFieldGoals", "made"), "fg3a": _g(s, "threePointFieldGoals", "attempted"),
        "ftm": _g(s, "freeThrows", "made"), "fta": _g(s, "freeThrows", "attempted"),
        "orb": _g(s, "rebounds", "offensive"), "drb": _g(s, "rebounds", "defensive"),
        "tov": _g(s, "turnovers", "total"), "ast": _g(s, "assists"), "stl": _g(s, "steals"), "blk": _g(s, "blocks"),
    }


def unit_rows(box: list[dict]) -> pd.DataFrame:
    """Offense = the team's own box score; defense = its opponent's (stats allowed).
    Rates are per possession / per attempt; the count columns let the model weight by volume."""
    rows = []
    for r in box:
        mine, theirs = _box(r.get("teamStats") or {}), _box(r.get("opponentStats") or {})
        if any(pd.isna(x) for x in (mine["pts"], theirs["pts"], mine["fga"], theirs["fga"])):
            continue
        minutes = r.get("gameMinutes") or 40
        # One possession count for both teams (they differ by at most a few): the average
        poss = np.nanmean([mine["poss"], theirs["poss"]])
        if not poss or np.isnan(poss) or poss < 40:
            continue
        site = "neutral" if r.get("neutralSite") else ("home" if r.get("isHome") else "away")
        base = {"gameId": r.get("gameId"), "season": r.get("season"), "seasonType": r.get("seasonType"),
                "startDate": r.get("startDate"), "team": r.get("team"), "opponent": r.get("opponent"),
                "conference": r.get("conference"), "opp_conference": r.get("opponentConference"),
                "site": site, "conf_game": bool(r.get("conferenceGame")), "tournament": r.get("tournament"),
                "minutes": minutes, "pace": poss * 40.0 / minutes, "pts": mine["pts"], "opp_pts": theirs["pts"]}
        for side, a, b in (("offense", mine, theirs), ("defense", theirs, mine)):
            orb_ch = a["orb"] + b["drb"]
            rows.append({**base, "side": side, "poss": poss, "fga": a["fga"], "fg2a": a["fg2a"], "fg3a": a["fg3a"],
                         "fta": a["fta"], "orb_ch": orb_ch,
                         "ppp": 100.0 * a["pts"] / poss,
                         "efg": (a["fgm"] + 0.5 * a["fg3m"]) / a["fga"] if a["fga"] else np.nan,
                         "two_pct": a["fg2m"] / a["fg2a"] if a["fg2a"] else np.nan,
                         "three_pct": a["fg3m"] / a["fg3a"] if a["fg3a"] else np.nan,
                         "ft_pct": a["ftm"] / a["fta"] if a["fta"] else np.nan,
                         "tov": a["tov"] / poss,
                         "stl": b["stl"] / poss,                                   # share of possessions ending in a steal
                         "orb": a["orb"] / orb_ch if orb_ch else np.nan,
                         "ftr": a["fta"] / a["fga"] if a["fga"] else np.nan,
                         "three_rate": a["fg3a"] / a["fga"] if a["fga"] else np.nan,
                         "blk": b["blk"] / a["fg2a"] if a["fg2a"] else np.nan,     # share of 2s blocked (approx.)
                         "ast": a["ast"] / a["fgm"] if a["fgm"] else np.nan})
    return pd.DataFrame(rows)


def player_rows(pl: list[dict]) -> pd.DataFrame:
    rows = []
    for r in pl:
        for p in r.get("players") or []:
            mins = p.get("minutes") or 0
            if mins <= 0:
                continue
            rows.append({"gameId": r.get("gameId"), "team": r.get("team"), "pid": p.get("athleteId"),
                         "name": p.get("name"), "min": round(float(mins), 1), "start": bool(p.get("starter")),
                         "pts": p.get("points")})
    return pd.DataFrame(rows, columns=["gameId", "team", "pid", "name", "min", "start", "pts"])


def season_teams(c, season: int) -> pd.DataFrame:
    rows = c.get("/teams", season=season)
    out = [{"teamId": t.get("id"), "team": t.get("school"), "conference": t.get("conference"),
            "color": t.get("primaryColor"), "alt_color": t.get("secondaryColor"),
            "abbr": t.get("abbreviation"), "mascot": t.get("mascot")} for t in rows]
    return pd.DataFrame(out)


def _read(name: str, season: int) -> pd.DataFrame | None:
    f = OUT / f"{name}_{season}.csv"
    return pd.read_csv(f) if f.exists() else None


def build(c, season: int, full: bool = False) -> dict[str, pd.DataFrame]:
    """Full pull, or (default when this season's files exist) an incremental update: the whole
    schedule (a few calls), plus box scores, player boxes and lines only for recent days, merged into
    what's saved. Keeps the daily job to roughly 10 calls."""
    start, end = season_bounds(season)
    now = pd.Timestamp.now("UTC")
    stats_end = min(end, now + pd.Timedelta(hours=1))
    old = {k: _read(k, season) for k in ("games", "unit_games", "player_games")}
    inc = not full and all(v is not None and len(v) for v in old.values())
    since = start
    if inc:
        last = pd.to_datetime(old["unit_games"].startDate, utc=True).max()
        since = max(start, min(last, now) - pd.Timedelta(days=4))
        print(f"  {season}: incremental update from {since:%Y-%m-%d}")
    games = season_games(c, season, end)
    if not inc:
        lines = season_lines(c, season, min(end, now + pd.Timedelta(days=8)))
    else:   # refresh lines near today only; keep the saved ones for everything else
        fresh = season_lines_from(fetch_windows(c, "/lines", max(start, now - pd.Timedelta(days=4)),
                                                min(end, now + pd.Timedelta(days=8)), 30))
        prev = old["games"][["gameId", "spread_home", "total"]]
        lines = pd.concat([prev[~prev.gameId.isin(fresh.gameId)], fresh], ignore_index=True)
    games = games.merge(lines, on="gameId", how="left")
    box = fetch_windows(c, "/games/teams", since, stats_end, 10)
    units = unit_rows([b for b in box if b.get("season") == season])
    pl = fetch_windows(c, "/games/players", since, stats_end, 5)
    players = player_rows([p for p in pl if p.get("season") == season])
    if inc:
        units = pd.concat([old["unit_games"][~old["unit_games"].gameId.isin(set(units.gameId) if len(units) else set())], units], ignore_index=True)
        got = set(zip(players.gameId, players.team))
        keep = [(g, t) not in got for g, t in zip(old["player_games"].gameId, old["player_games"].team)]
        players = pd.concat([old["player_games"][keep], players], ignore_index=True)
    teams = _read("teams", season) if inc and _read("teams", season) is not None else season_teams(c, season)
    if not units.empty:
        units = units.sort_values(["team", "side", "startDate"]).reset_index(drop=True)
    return {"games": games, "unit_games": units, "player_games": players, "teams": teams}


def main(argv: list[str]) -> int:
    now = pd.Timestamp.now("UTC")
    current = now.year + 1 if now.month >= 8 else now.year
    full = "--full" in argv
    years = [int(a) for a in argv if a != "--full"] or [current]
    c = client()
    OUT.mkdir(parents=True, exist_ok=True)
    for y in years:
        try:
            d = build(c, y, full or y != current)
        except CFBDError as e:
            print(f"{y}: FAILED {e}")
            return 1
        for name, df in d.items():
            df.round(4).to_csv(OUT / f"{name}_{y}.csv", index=False)
        g, u = d["games"], d["unit_games"]
        print(f"{y}: {len(g)} games ({int(g.completed.sum())} final), {len(u)} unit-game rows, "
              f"{len(d['player_games'])} player-games, {len(d['teams'])} D-I teams, "
              f"line coverage of finals {g.loc[g.completed, 'spread_home'].notna().mean():.0%}")
    print(f"API calls used: {c.calls}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
