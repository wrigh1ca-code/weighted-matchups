"""Weighted matchup engine, basketball edition (mirrors engine/model.py).

For a target game, each of the four units (home offense/defense, away offense/defense) gets a
profile built from that unit's past games this season. Every past game g gets

    w_g = sim_g^a_opp * rec_g^a_rec * set_g^a_set * ros_g^a_ros

where each base factor is in (0, 1]:
  sim  similarity of the opponent unit faced in g to the one faced in the target game
       (unit-on-unit: a defense is compared on the offenses it faced, and vice versa)
  rec  0.5 ** (days_ago / half_life)
  set  home / away / neutral match
  ros  roster match: exp(-ros_k * mismatch), mismatch = sum over the team's top players of their
       share of team minutes where their status in g (played or not) differs from this game's

Weighted metric = sum(w * n * x) / sum(w * n), n = the metric's count (possessions, attempts...).
Confidence: n_eff = (sum w)^2 / sum w^2, lam = n_eff / (n_eff + k).
Final = lam * weighted + (1 - lam) * baseline (last season, regressed toward average).

Projection: expected points per 100 possessions = offense level + opposing defense level - league,
each level opponent-adjusted (schedule solved for all teams and conferences at once). Possessions =
home pace + away pace - league pace. Points = a + b * possessions * pts/100 +/- home edge.
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parents[1] / "data" / "cbb"

METRICS = ["ppp", "efg", "two_pct", "three_pct", "ft_pct", "tov", "stl", "orb", "ftr", "blk"]
LABELS = {"ppp": "Pts/100 Poss", "efg": "Effective FG%", "two_pct": "2-Pt %", "three_pct": "3-Pt %",
          "ft_pct": "FT %", "tov": "Turnover %", "stl": "Steal %", "orb": "Off. Reb %", "ftr": "FT Rate",
          "blk": "Blocked %"}
COUNT_COL = {"ppp": "poss", "tov": "poss", "stl": "poss", "efg": "fga", "ftr": "fga", "two_pct": "fg2a",
             "blk": "fg2a", "three_pct": "fg3a", "ft_pct": "fta", "orb": "orb_ch",
             "three_rate": "fga", "ast": "fga", "pace": "minutes"}
# For an offense, higher is better except these; for a defense (stats allowed) it flips.
OFFENSE_LOWER_BETTER = {"tov", "stl", "blk"}
STYLE = ["three_rate", "ast", "pace"]
PROFILE_COLS = METRICS + STYLE

# Similarity features (column, weight); ppp_adj is the unit's schedule-adjusted efficiency (strength).
SIM_FEATURES = [("ppp_adj", 2.0), ("efg", 1.0), ("tov", 1.0), ("orb", 1.0), ("ftr", 0.75),
                ("three_rate", 1.0), ("pace", 0.75)]

SITE_MATCH = {  # (target site, past-game site) -> base factor
    ("home", "home"): 1.0, ("away", "away"): 1.0, ("neutral", "neutral"): 1.0,
    ("home", "away"): 0.5, ("away", "home"): 0.5,
    ("neutral", "away"): 0.8, ("away", "neutral"): 0.8,
    ("neutral", "home"): 0.6, ("home", "neutral"): 0.6,
}
KEY_PLAYERS = 5          # top players by minutes tracked for the roster factor
NON_D1 = "Non-D1"
# Home arenas at roughly 4,000 ft or higher: an extra home edge is fit for these (visitors aren't acclimated)
ALT_TEAMS = frozenset({"Air Force", "Wyoming", "Colorado", "Colorado State", "Northern Colorado", "Denver", "New Mexico",
                       "Northern Arizona", "Utah", "BYU", "Utah State", "Utah Valley", "Weber State", "Southern Utah",
                       "Montana State", "Idaho State", "Nevada"})
# Shooting luck: share of each game's 3P% and FT% deviation from the shooting team's season rate that is removed
# from points per 100 before ratings are built (defenses barely control opponents' percentages). Tuned in backtest.
LUCK = float(os.environ.get("CBB_LUCK", 0.0))
K3, KFT = 150.0, 60.0     # attempts of league-average shooting mixed into each team's season 3P% / FT%


@dataclass
class Params:
    a_opp: float = 1.0
    a_rec: float = 1.0
    a_set: float = 1.0
    a_ros: float = 1.0
    half_life: float = 28.0     # days
    sim_bw: float = 1.0         # similarity bandwidth
    k: float = 4.0              # confidence shrinkage constant (effective games)
    ros_k: float = 5.0          # roster base factor = exp(-ros_k * minutes-share mismatch)
    adj: float = 1.0            # opponent adjustment strength
    base_reg: float = 0.6       # how much of last season's edge over average carries into the baseline

    def equal(self) -> "Params":
        return Params(0, 0, 0, 0, self.half_life, self.sim_bw, self.k, self.ros_k, self.adj, self.base_reg)


# ---------------------------------------------------------------- data

def asof_key(date: pd.Timestamp) -> str:
    """Games on the same US day share one 'as of' moment: 10:00 UTC that morning (after the previous
    night's late games). Keeps every lookup for a day's slate on one cached profile."""
    d = pd.Timestamp(date)
    if d.tzinfo is None:
        d = d.tz_localize("UTC")
    return ((d - pd.Timedelta(hours=10)).floor("D") + pd.Timedelta(hours=10)).isoformat()


def _ts(date_iso: str) -> pd.Timestamp:
    d = pd.Timestamp(date_iso)
    return d.tz_localize("UTC") if d.tzinfo is None else d


@lru_cache(maxsize=1)
def load() -> tuple[pd.DataFrame, pd.DataFrame]:
    units = [pd.read_csv(f) for f in sorted(DATA.glob("unit_games_*.csv"))]
    games = [pd.read_csv(f) for f in sorted(DATA.glob("games_*.csv"))]
    u = pd.concat(units, ignore_index=True)
    g = pd.concat(games, ignore_index=True)
    u["date"] = pd.to_datetime(u["startDate"], utc=True)
    g["date"] = pd.to_datetime(g["startDate"], utc=True)
    u = u[u.poss >= 40].reset_index(drop=True)
    flow = DATA / "game_flow.csv"
    if flow.exists():
        g = g.merge(pd.read_csv(flow, usecols=["gameId", "avg_lead", "control"]).drop_duplicates("gameId"),
                    on="gameId", how="left")
    else:
        g["avg_lead"], g["control"] = np.nan, np.nan
    return u, g


@lru_cache(maxsize=1)
def load_players() -> pd.DataFrame:
    frames = [pd.read_csv(f) for f in sorted(DATA.glob("player_games_*.csv"))]
    if not frames:
        return pd.DataFrame(columns=["gameId", "team", "pid", "name", "min", "start", "pts"])
    p = pd.concat(frames, ignore_index=True)
    p["pid"] = p["pid"].fillna(-1).astype(int)
    return p


@lru_cache(maxsize=8)
def d1_teams(season: int) -> frozenset:
    f = DATA / f"teams_{season}.csv"
    if f.exists():
        return frozenset(pd.read_csv(f).team)
    _, g = load()
    s = g[g.season == season]
    return frozenset(s.homeTeam[s.homeConference.notna()]) | frozenset(s.awayTeam[s.awayConference.notna()])


@lru_cache(maxsize=8)
def team_conferences(season: int) -> dict:
    f = DATA / f"teams_{season}.csv"
    if f.exists():
        t = pd.read_csv(f)
        return dict(zip(t.team, t.conference))
    _, g = load()
    s = g[g.season == season]
    return {**dict(zip(s.awayTeam, s.awayConference)), **dict(zip(s.homeTeam, s.homeConference))}


def conf_of(team: str, season: int) -> str:
    c = team_conferences(season).get(team)
    return c if isinstance(c, str) and c and team in d1_teams(season) else NON_D1


@lru_cache(maxsize=16)
def season_units(season: int) -> pd.DataFrame:
    u, _ = load()
    return u[u.season == season].sort_values("date").reset_index(drop=True)


def group_wavg(df: pd.DataFrame, cols: list[str], keys=("team", "side")) -> pd.DataFrame:
    keys = list(keys)
    out = {}
    for c in cols:
        n = df[COUNT_COL.get(c, "poss")]
        ok = df[c].notna() & (n > 0)
        tmp = pd.DataFrame({"num": (df[c] * n).where(ok, 0.0), "den": n.where(ok, 0.0)})
        for k in keys:
            tmp[k] = df[k]
        agg = tmp.groupby(keys)[["num", "den"]].sum()
        out[c] = agg["num"] / agg["den"].where(agg["den"] > 0)
    return pd.DataFrame(out)


# ---------------------------------------------------------------- schedule-adjusted ratings

OPP_RIDGE = float(os.environ.get("CBB_OPP_RIDGE", 300.0))        # each team's offense/defense toward its conference (possessions)
OPP_RIDGE_CONF = float(os.environ.get("CBB_OPP_RIDGE_CONF", 100.0))  # each conference toward the league (possessions)


@lru_cache(maxsize=512)
def shooter_rates(season: int, date_iso: str) -> tuple[dict, dict]:
    """Each team's season-to-date 3P% and FT% before `date`, shrunk toward the league rate."""
    u = season_units(season)
    c = u[(u.date < _ts(date_iso)) & (u.side == "offense")]
    if c.empty:
        return {}, {}
    m3 = (c.three_pct * c.fg3a).fillna(0); mft = (c.ft_pct * c.fta).fillna(0)
    g = pd.DataFrame({"team": c.team, "m3": m3, "a3": c.fg3a, "mft": mft, "aft": c.fta}).groupby("team").sum()
    lg3 = g.m3.sum() / g.a3.sum(); lgft = g.mft.sum() / g.aft.sum()
    p3 = (g.m3 + K3 * lg3) / (g.a3 + K3); pft = (g.mft + KFT * lgft) / (g.aft + KFT)
    return p3.to_dict(), pft.to_dict()


def luck_ppp(rows: pd.DataFrame, season: int, date_iso: str, luck: float | None = None) -> np.ndarray:
    """Points per 100 with a share `luck` of each game's shooting luck removed: the shooting team's 3P% and FT%
    in that game are moved toward its season rate. The shooter is the team on offense rows, the opponent on
    defense rows."""
    luck = LUCK if luck is None else luck
    ppp = rows.ppp.to_numpy(float)
    if luck == 0 or rows.empty:
        return ppp
    p3, pft = shooter_rates(season, date_iso)
    shooter = np.where(rows.side.to_numpy() == "offense", rows.team.to_numpy(), rows.opponent.to_numpy())
    s3 = np.array([p3.get(t, np.nan) for t in shooter]); sft = np.array([pft.get(t, np.nan) for t in shooter])
    d3 = np.nan_to_num(3 * rows.fg3a.to_numpy(float) * (s3 - rows.three_pct.to_numpy(float)))
    dft = np.nan_to_num(rows.fta.to_numpy(float) * (sft - rows.ft_pct.to_numpy(float)))
    return ppp + luck * 100.0 * (d3 + dft) / rows.poss.to_numpy(float)


@lru_cache(maxsize=512)
def opp_ratings(season: int, date_iso: str, lam: float | None = None, lam_conf: float | None = None) -> dict:
    """Schedule-adjusted points per 100 possessions for every offense and defense, from all games
    before `date`: ppp = league + offense + defense + conference terms + home edge, weighted by
    possessions and shrunk (ridge) toward the conference, and conferences toward the league."""
    lam = OPP_RIDGE if lam is None else lam
    lam_conf = OPP_RIDGE_CONF if lam_conf is None else lam_conf
    u = season_units(season)
    d = _ts(date_iso)
    c = u[(u.date < d) & (u.side == "offense") & u.ppp.notna()]
    empty = {"offense": pd.Series(dtype=float), "defense": pd.Series(dtype=float), "lg": 100.0, "hfa": 0.0,
             "lg_pace": 68.0}
    if len(c) < 50:
        return empty
    d1 = d1_teams(season)
    teams = sorted(set(c.team) | set(c.opponent))
    ix = {t: i for i, t in enumerate(teams)}
    n = len(teams)
    confs = sorted({conf_of(t, season) for t in teams})
    cx = {cf: i for i, cf in enumerate(confs)}
    tc = np.array([cx[conf_of(t, season)] for t in teams])
    m = len(confs)
    w = c.poss.to_numpy(float)
    y = luck_ppp(c, season, date_iso)
    both = (c.team.isin(d1) & c.opponent.isin(d1)).to_numpy()
    lg = float(np.average(y[both], weights=w[both])) if both.any() else float(np.average(y, weights=w))
    k = 2 * n + 2 * m + 1
    X = np.zeros((len(c), k))
    r = np.arange(len(c))
    ti = np.array([ix[t] for t in c.team]); oi = np.array([ix[o] for o in c.opponent])
    X[r, ti] = 1.0
    X[r, n + oi] = 1.0
    X[r, 2 * n + tc[ti]] = 1.0
    X[r, 2 * n + m + tc[oi]] = 1.0
    X[:, k - 1] = np.where(c.site.to_numpy() == "home", 0.5, np.where(c.site.to_numpy() == "away", -0.5, 0.0))
    XtW = X.T * w
    reg = np.concatenate([np.full(2 * n, lam), np.full(2 * m, lam_conf), [1e-6]])
    beta = np.linalg.solve(XtW @ X + np.diag(reg), XtW @ (y - lg))
    off = beta[:n] + beta[2 * n:2 * n + m][tc]
    dfn = beta[n:2 * n] + beta[2 * n + m:2 * n + 2 * m][tc]
    pace = c[both]
    lg_pace = float(pace.pace.mean()) if len(pace) else 68.0
    return {"offense": pd.Series(lg + off, index=teams), "defense": pd.Series(lg + dfn, index=teams),
            "lg": lg, "hfa": float(beta[k - 1]), "lg_pace": lg_pace}


@lru_cache(maxsize=512)
def profiles_asof(season: int, date_iso: str) -> pd.DataFrame:
    """Season-to-date averages per (team, side) before `date`, plus schedule-adjusted efficiency."""
    u = season_units(season)
    d = _ts(date_iso)
    cur = u[u.date < d]
    if cur.empty:
        return pd.DataFrame()
    prof = group_wavg(cur, PROFILE_COLS)
    prof["games"] = cur.groupby(["team", "side"]).size()
    prof = prof.reset_index()
    r = opp_ratings(season, date_iso)
    prof["ppp_adj"] = [r[s].get(t, np.nan) if len(r[s]) else np.nan for t, s in zip(prof.team, prof.side)]
    prof["is_d1"] = prof.team.isin(d1_teams(season))
    prof.attrs["lg"] = r["lg"]
    prof.attrs["lg_pace"] = r["lg_pace"]
    return prof


# ---------------------------------------------------------------- results rating

RES_CAP = 25.0
RES_METRIC = "margin"     # "margin" | "control" | "lead" | "flow" | "all" (backtest picks)
RES_RIDGE = 2.0           # shrinkage of each team toward its conference (games)
RES_RIDGE_CONF = 1.0


def game_outcome(c: pd.DataFrame, metric: str, cap: float) -> np.ndarray:
    final = np.clip((c.homePoints - c.awayPoints).to_numpy(float), -cap, cap)
    if metric == "margin":
        return final
    lead = np.clip(c["avg_lead"].to_numpy(float), -cap, cap)
    ctl = c["control"].to_numpy(float) - 0.5
    ok = ~np.isnan(ctl)
    k = (np.std(final[ok]) / np.std(ctl[ok])) if ok.sum() > 50 and np.std(ctl[ok]) > 0 else 40.0
    ctl_pts = np.clip(ctl * k, -cap, cap)
    y = {"lead": lead, "control": ctl_pts, "flow": (lead + ctl_pts) / 2, "all": (final + lead + ctl_pts) / 3}[metric]
    return np.where(np.isnan(y), final, y)


@lru_cache(maxsize=512)
def results_ratings(season: int, date_iso: str, metric: str | None = None, cap: float = RES_CAP,
                    lam: float | None = None, lam_conf: float | None = None) -> dict:
    """{'rating': team -> points better than an average D-I team on a neutral floor, 'hfa'}."""
    metric = metric or RES_METRIC
    lam = RES_RIDGE if lam is None else lam
    lam_conf = RES_RIDGE_CONF if lam_conf is None else lam_conf
    _, g = load()
    d = _ts(date_iso)
    c = g[(g.season == season) & (g.date < d) & (g.completed == True) & g.homePoints.notna() & g.awayPoints.notna()]  # noqa: E712
    if len(c) < 50:
        return {"rating": pd.Series(dtype=float), "hfa": 0.0}
    d1 = d1_teams(season)
    teams = sorted(set(c.homeTeam) | set(c.awayTeam))
    ix = {t: i for i, t in enumerate(teams)}
    confs = sorted({conf_of(t, season) for t in teams})
    cx = {cf: i for i, cf in enumerate(confs)}
    tc = np.array([cx[conf_of(t, season)] for t in teams])
    n, m = len(teams), len(confs)
    hi = np.array([ix[t] for t in c.homeTeam]); ai = np.array([ix[t] for t in c.awayTeam])
    X = np.zeros((len(c), n + m + 1))
    r = np.arange(len(c))
    X[r, hi] += 1.0; X[r, ai] -= 1.0
    np.add.at(X, (r, n + tc[hi]), 1.0); np.add.at(X, (r, n + tc[ai]), -1.0)
    X[:, n + m] = np.where(c.neutralSite.fillna(False).astype(bool).to_numpy(), 0.0, 1.0)
    y = game_outcome(c, metric, cap)
    reg = np.concatenate([np.full(n, lam), np.full(m, lam_conf), [1e-6]])
    beta = np.linalg.solve(X.T @ X + np.diag(reg), X.T @ y)
    rating = pd.Series(beta[:n] + beta[n:n + m][tc], index=teams)
    rating -= rating[[t for t in teams if t in d1]].mean()
    return {"rating": rating, "hfa": float(beta[n + m])}


# ---------------------------------------------------------------- baselines

@lru_cache(maxsize=16)
def season_final(season: int) -> pd.DataFrame:
    u = season_units(season)
    if u.empty:
        return pd.DataFrame()
    return group_wavg(u, PROFILE_COLS)


@lru_cache(maxsize=16)
def season_end_ratings(season: int) -> dict:
    return opp_ratings(season, f"{season}-06-01T00:00:00+00:00")


def baseline_for(team: str, side: str, season: int, prof: pd.DataFrame, p: Params) -> pd.Series:
    """Last season's numbers, regressed toward this season's D-I average by base_reg. `ppp_base` (used
    for projections) is last season's schedule-adjusted level; `pace_base` likewise."""
    cur_avg = prof[prof.is_d1 & (prof.side == side)][PROFILE_COLS].mean() if not prof.empty else None
    prev = season_final(season - 1)
    if not prev.empty and (team, side) in prev.index:
        b = prev.loc[(team, side), PROFILE_COLS].astype(float).copy()
        if cur_avg is not None:
            b = cur_avg + p.base_reg * (b - cur_avg)
    elif cur_avg is not None:
        b = cur_avg.copy()
    else:
        b = pd.Series(np.nan, index=PROFILE_COLS)
    lg = prof.attrs.get("lg", 100.0) if not prof.empty else 100.0
    r = season_end_ratings(season - 1)
    if team in r[side].index:
        b["ppp_base"] = lg + p.base_reg * float(r[side][team] - r["lg"])
    else:
        # new to D-I or no data: a bit below average (most such teams are weak)
        b["ppp_base"] = lg + (3.0 if side == "defense" else -3.0)
    return b


@lru_cache(maxsize=1)
def feature_scales() -> dict[str, float]:
    u, _ = load()
    seasons = sorted(u.season.unique())
    s = seasons[-2] if len(seasons) > 1 else seasons[-1]
    p = profiles_asof(int(s), f"{int(s)}-06-01T00:00:00+00:00")
    p = p[p.is_d1]
    return {c: float(p[c].std()) or 1.0 for c, _ in SIM_FEATURES}


# ---------------------------------------------------------------- roster

def key_players(team: str, season: int, date: pd.Timestamp, n: int = KEY_PLAYERS) -> list[dict]:
    """The team's top players by minutes this season before `date`: share of team minutes, games,
    minutes per game, and whether each played in the team's most recent game (default expectation)."""
    u = season_units(season)
    games = u[(u.team == team) & (u.side == "offense") & (u.date < date)].sort_values("date")
    if games.empty:
        return []
    pl = load_players()
    pl = pl[(pl.team == team) & pl.gameId.isin(games.gameId)]
    if pl.empty:
        return []
    team_min = float(games.minutes.sum() * 5)
    agg = pl.groupby("pid").agg(name=("name", "last"), mins=("min", "sum"), gp=("gameId", "nunique"),
                                pts=("pts", "sum")).sort_values("mins", ascending=False).head(n)
    with_box = games[games.gameId.isin(set(pl.gameId))]     # most recent game that has a player box score
    last = with_box.gameId.iloc[-1]
    last_ids = set(pl.loc[pl.gameId == last, "pid"])
    out = []
    for pid, r in agg.iterrows():
        out.append({"pid": int(pid), "name": r["name"], "share": float(r.mins / team_min) if team_min else 0.0,
                    "mpg": float(r.mins / r.gp), "ppg": float(r.pts / r.gp) if r.gp else 0.0, "gp": int(r.gp),
                    "games": int(len(games)), "expected": bool(pid in last_ids)})
    return out


def played_matrix(team: str, game_ids, keys: list[dict]) -> np.ndarray:
    """(games x key players) 1 if the player logged minutes in that game, NaN if the game has no box."""
    if not keys:
        return np.zeros((len(game_ids), 0))
    pl = load_players()
    pl = pl[(pl.team == team) & pl.gameId.isin(list(game_ids))]
    have = set(zip(pl.gameId, pl.pid))
    boxed = set(pl.gameId)      # games with no player box score are unknown (NaN), not "everyone out"
    return np.array([[(1.0 if (g, k["pid"]) in have else 0.0) if g in boxed else np.nan for k in keys]
                     for g in game_ids]).reshape(len(game_ids), len(keys))


def roster_mismatch(played: np.ndarray, keys: list[dict], status: dict | None = None) -> np.ndarray:
    if played.shape[1] == 0:
        return np.zeros(played.shape[0])
    exp = np.array([float((status or {}).get(k["pid"], k["expected"])) for k in keys])
    share = np.array([k["share"] for k in keys])
    return np.nan_to_num(np.abs(played - exp)) @ share


# ---------------------------------------------------------------- per-unit ingredients

def _vec(pidx: pd.DataFrame, scales: dict, t: str, side: str):
    if (t, side) not in pidx.index:
        return None
    r = pidx.loc[(t, side)]
    v = np.array([r[c] / scales[c] for c, _ in SIM_FEATURES], dtype=float)
    return None if np.isnan(v).any() else v


def unit_ingredients(team: str, side: str, season: int, date: pd.Timestamp, opponent: str, site: str,
                     keys: list[dict] | None = None) -> pd.DataFrame:
    """Past games this season for (team, side) with the raw weighting ingredients."""
    u = season_units(season)
    rows = u[(u.team == team) & (u.side == side) & (u.date < date)].copy()
    if rows.empty:
        return rows
    key = asof_key(date)
    prof = profiles_asof(season, key)
    scales = feature_scales()
    other = "offense" if side == "defense" else "defense"
    pidx = prof.set_index(["team", "side"])
    wts = np.array([w for _, w in SIM_FEATURES])
    target = _vec(pidx, scales, opponent, other)
    dists = []
    for opp in rows.opponent:
        v = _vec(pidx, scales, opp, other)
        dists.append(3.0 if target is None or v is None else float(np.sqrt(np.sum(wts * (v - target) ** 2) / wts.sum())))
    rows["dist"] = dists
    rows["days_ago"] = (date - rows.date).dt.total_seconds() / 86400
    rows["site_base"] = [SITE_MATCH.get((site, s), 0.6) for s in rows.site]
    keys = keys if keys is not None else key_players(team, season, date)
    pm = played_matrix(team, rows.gameId, keys)
    rows["played"] = [row for row in pm] if len(rows) else []
    rows["mismatch"] = roster_mismatch(pm, keys)
    rows["opp_d1"] = rows.opponent.isin(d1_teams(season))
    r = opp_ratings(season, key)
    lg = r["lg"]
    rows["opp_level"] = rows.opponent.map(r[other]).fillna(lg - 8.0 if side == "offense" else lg + 8.0)
    rows.loc[~rows.opponent.isin(r[other].index) & ~rows.opp_d1, "opp_level"] = lg + (-12.0 if side == "offense" else 12.0)
    rows["lg"] = lg
    rows["ppp_l"] = luck_ppp(rows, season, key)
    return rows


def base_factors(rows: pd.DataFrame, p: Params) -> pd.DataFrame:
    f = pd.DataFrame(index=rows.index)
    f["sim"] = np.exp(-(rows["dist"] ** 2) / (2 * p.sim_bw ** 2)).clip(1e-4, 1)
    f["rec"] = np.power(0.5, rows["days_ago"] / p.half_life).clip(1e-4, 1)
    f["set"] = rows["site_base"].clip(1e-4, 1)
    f["ros"] = np.exp(-p.ros_k * rows["mismatch"]).clip(1e-4, 1)
    return f


def game_weights(rows: pd.DataFrame, p: Params) -> np.ndarray:
    f = base_factors(rows, p)
    return (f.sim ** p.a_opp * f.rec ** p.a_rec * f.set ** p.a_set * f.ros ** p.a_ros).to_numpy()


def unit_profile(rows: pd.DataFrame, p: Params, baseline: pd.Series) -> dict:
    if rows.empty:
        b = baseline.to_dict()
        return {"final": b, "weighted": b, "season": b, "n_eff": 0.0, "lam": 0.0, "weights": np.array([]),
                "ppp_proj": baseline["ppp_base"], "pace": baseline.get("pace", np.nan)}
    w = game_weights(rows, p)
    out_w, out_s = {}, {}
    for m in PROFILE_COLS:
        n = rows[COUNT_COL[m]].to_numpy(dtype=float)
        x = rows[m].to_numpy(dtype=float)
        ok = ~np.isnan(x) & (n > 0)
        out_w[m] = float(np.sum(w[ok] * n[ok] * x[ok]) / np.sum(w[ok] * n[ok])) if ok.any() and np.sum(w[ok] * n[ok]) > 0 else np.nan
        out_s[m] = float(np.sum(n[ok] * x[ok]) / np.sum(n[ok])) if ok.any() else np.nan
    n_eff = float(w.sum() ** 2 / np.sum(w ** 2)) if np.sum(w ** 2) > 0 else 0.0
    lam = n_eff / (n_eff + p.k)
    final = {m: (lam * out_w[m] + (1 - lam) * baseline[m]) if not (np.isnan(out_w[m]) or pd.isna(baseline[m]))
             else (out_w[m] if not np.isnan(out_w[m]) else baseline[m]) for m in PROFILE_COLS}
    x_adj = rows["ppp_l"].to_numpy(float) - p.adj * (rows["opp_level"].to_numpy(float) - rows["lg"].to_numpy(float))
    n_p = rows["poss"].to_numpy(float)
    adj_w = float(np.sum(w * n_p * x_adj) / np.sum(w * n_p))
    ppp_proj = lam * adj_w + (1 - lam) * baseline["ppp_base"]
    return {"final": final, "weighted": out_w, "season": out_s, "n_eff": n_eff, "lam": lam, "weights": w,
            "ppp_proj": ppp_proj, "pace": final["pace"]}


# ---------------------------------------------------------------- matchup

@dataclass
class Matchup:
    season: int
    date: pd.Timestamp
    home: str
    away: str
    neutral: bool = False
    status: dict = field(default_factory=dict)    # team -> {pid: bool expected to play}

    def site(self, team: str) -> str:
        if self.neutral:
            return "neutral"
        return "home" if team == self.home else "away"


def matchup_units(m: Matchup, p: Params) -> dict:
    out = {}
    prof = profiles_asof(m.season, asof_key(m.date))
    for team, opp in ((m.home, m.away), (m.away, m.home)):
        keys = key_players(team, m.season, m.date)
        for side in ("offense", "defense"):
            rows = unit_ingredients(team, side, m.season, m.date, opp, m.site(team), keys)
            if not rows.empty and m.status.get(team):
                pm = np.vstack(rows.played.to_numpy()) if len(keys) else np.zeros((len(rows), 0))
                rows["mismatch"] = roster_mismatch(pm, keys, m.status[team])
            out[(team, side)] = {"rows": rows, "baseline": baseline_for(team, side, m.season, prof, p), "keys": keys}
    return out


@dataclass
class PointsModel:
    a: float = 0.0        # intercept
    b: float = 1.0        # points per expected point (possessions x pts per possession)
    hfa: float = 1.6      # half of home-court edge, added to home and removed from away
    sd0: float = 10.5     # margin SD at full confidence
    sd_k: float = 1.0     # sd = sd0 * sqrt(1 + sd_k / n_eff)
    alt: float = 0.0      # half of the extra edge for a home team at altitude (ALT_TEAMS)

    def points(self, e: float, poss: float, loc: int, alt_loc: int = 0) -> float:
        return self.a + self.b * poss * e / 100.0 + self.hfa * loc + self.alt * alt_loc


@dataclass
class Blend:
    """Final margin = a * box-score margin + b * (results rating gap) + h * home (0/1) + h_alt * home at altitude."""
    a: float = 1.0
    b: float = 0.0
    h: float = 0.0
    sd0: float = 10.5
    sd_k: float = 1.0
    h_alt: float = 0.0

    def apply(self, ph, pa, loc, rdiff, n_eff, alt=0):
        margin = self.a * (ph - pa) + self.b * rdiff + self.h * loc + self.h_alt * alt
        total = ph + pa
        sd = self.sd0 * math.sqrt(1 + self.sd_k / max(n_eff, 0.5))
        wp = 0.5 * (1 + math.erf(margin / sd / math.sqrt(2)))
        return (total + margin) / 2, (total - margin) / 2, wp, sd


def matchup_features(m: Matchup, units: dict, p: Params) -> dict:
    prof = profiles_asof(m.season, asof_key(m.date))
    lg = prof.attrs.get("lg", 100.0) if not prof.empty else 100.0
    lg_pace = prof.attrs.get("lg_pace", 68.0) if not prof.empty else 68.0
    profs = {k: unit_profile(v["rows"], p, v["baseline"]) for k, v in units.items()}
    poss = profs[(m.home, "offense")]["pace"] + profs[(m.away, "offense")]["pace"] - lg_pace
    if np.isnan(poss):
        poss = lg_pace
    res = {"lg": lg, "lg_pace": lg_pace, "poss": poss, "profiles": profs}
    for team, opp in ((m.home, m.away), (m.away, m.home)):
        off, dfn = profs[(team, "offense")], profs[(opp, "defense")]
        res[team] = {"e": off["ppp_proj"] + dfn["ppp_proj"] - lg, "n_eff": min(off["n_eff"], dfn["n_eff"])}
    return res


def project(m: Matchup, feats: dict, pm: PointsModel, bl: Blend | None = None) -> dict:
    loc = 0 if m.neutral else 1
    alt = int(loc == 1 and m.home in ALT_TEAMS)
    ph = pm.points(feats[m.home]["e"], feats["poss"], loc, alt)
    pa = pm.points(feats[m.away]["e"], feats["poss"], -loc, -alt)
    n = min(feats[m.home]["n_eff"], feats[m.away]["n_eff"])
    out = {"pbp_home_pts": ph, "pbp_away_pts": pa, "poss": feats["poss"]}
    if bl is not None:
        rr = results_ratings(m.season, asof_key(m.date))["rating"]
        r_h, r_a = float(rr.get(m.home, 0.0)), float(rr.get(m.away, 0.0))
        ph, pa, wp, sd = bl.apply(ph, pa, loc, r_h - r_a, n, alt)
        out.update({"results_home": r_h, "results_away": r_a})
    else:
        sd = pm.sd0 * math.sqrt(1 + pm.sd_k / max(n, 0.5))
        wp = 0.5 * (1 + math.erf((ph - pa) / sd / math.sqrt(2)))
    out.update({"home_pts": ph, "away_pts": pa, "home_wp": wp, "margin_sd": sd, "n_eff": n})
    return out


# ---------------------------------------------------------------- percentiles

def percentile_refs(season: int, date: pd.Timestamp) -> dict:
    prof = profiles_asof(season, asof_key(date))
    if prof.empty or prof[prof.is_d1 & (prof.games >= 3)].groupby("side").size().min() < 200:
        prof = profiles_asof(season - 1, f"{season - 1}-06-01T00:00:00+00:00")
    else:
        prof = prof[prof.games >= 3]
    refs = {}
    for side in ("offense", "defense"):
        q = prof[prof.is_d1 & (prof.side == side)]
        for mt in METRICS:
            refs[(side, mt)] = np.sort(q[mt].dropna().to_numpy())
    return refs


def higher_is_better(side: str, metric: str) -> bool:
    good_high = metric not in OFFENSE_LOWER_BETTER
    return good_high if side == "offense" else not good_high
