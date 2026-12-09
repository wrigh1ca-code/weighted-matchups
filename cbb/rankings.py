"""Power rankings: every D-I team projected against every other D-I team on a neutral floor with the
site's model (similar-opponent weighting included), ranked by average projected margin.

For a unit's past games, the weights depend on the target opponent only through the similarity
factor, so all opponents are done at once: dist is a (games x opponents) matrix.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from cbb import model as M
from cbb.model import SIM_FEATURES, Blend, Params, PointsModel, baseline_for, d1_teams, feature_scales, key_players, \
    profiles_asof, results_ratings, unit_ingredients


def _unit_vs_all(rows: pd.DataFrame, base: pd.Series, p: Params, opp_vecs: np.ndarray, vec_of: dict, other: str):
    """Projected level (pts/100) and pace of one unit against every target opponent."""
    t = opp_vecs.shape[0]
    if rows.empty:
        return np.full(t, base["ppp_base"]), np.full(t, base["pace"]), np.zeros(t)
    wts = np.array([w for _, w in SIM_FEATURES])
    V = np.array([vec_of.get((o, other), np.full(len(wts), np.nan)) for o in rows.opponent])   # games x f
    d2 = ((V[:, None, :] - opp_vecs[None, :, :]) ** 2 * wts).sum(-1) / wts.sum()
    dist = np.where(np.isnan(d2), 3.0, np.sqrt(np.nan_to_num(d2)))
    f = M.base_factors(rows.assign(site_base=[M.SITE_MATCH.get(("neutral", s), 0.6) for s in rows.site]), p)
    other_w = (f.rec ** p.a_rec * f.set ** p.a_set * f.ros ** p.a_ros).to_numpy()[:, None]
    sim = np.clip(np.exp(-dist ** 2 / (2 * p.sim_bw ** 2)), 1e-4, 1)
    w = sim ** p.a_opp * other_w                                                                 # games x targets
    n = rows.poss.to_numpy(float)[:, None]
    x = (rows.ppp_l - p.adj * (rows.opp_level - rows.lg)).to_numpy(float)[:, None]
    adj_w = (w * n * x).sum(0) / (w * n).sum(0)
    n_eff = w.sum(0) ** 2 / (w ** 2).sum(0)
    lam = n_eff / (n_eff + p.k)
    lvl = lam * adj_w + (1 - lam) * base["ppp_base"]
    mins = rows.minutes.to_numpy(float)[:, None]
    pace_w = (w * mins * rows.pace.to_numpy(float)[:, None]).sum(0) / (w * mins).sum(0)
    pace = lam * pace_w + (1 - lam) * base["pace"]
    return lvl, pace, n_eff


def power_ratings(season: int, asof: pd.Timestamp, p: Params, pm: PointsModel, bl: Blend | None) -> pd.DataFrame | None:
    prof = profiles_asof(season, asof.isoformat())
    if prof.empty:
        return None
    lg, lg_pace = prof.attrs["lg"], prof.attrs["lg_pace"]
    teams = sorted(d1_teams(season) & set(prof.team))
    scales = feature_scales()
    vec_of = {}
    for r in prof.itertuples(index=False):
        vec_of[(r.team, r.side)] = np.array([getattr(r, c) / scales[c] for c, _ in SIM_FEATURES], float)
    nan = np.full(len(SIM_FEATURES), np.nan)
    tv = {side: np.array([vec_of.get((t, side), nan) for t in teams]) for side in ("offense", "defense")}
    off, dfn, pace = {}, {}, {}
    for t in teams:
        keys = key_players(t, season, asof)
        for side in ("offense", "defense"):
            other = "defense" if side == "offense" else "offense"
            rows = unit_ingredients(t, side, season, asof, t, "neutral", keys)
            base = baseline_for(t, side, season, prof, p)
            lvl, pc, _ = _unit_vs_all(rows, base, p, tv[other], vec_of, other)
            if side == "offense":
                off[t], pace[t] = lvl, pc
            else:
                dfn[t] = lvl
    n = len(teams)
    O = np.array([off[t] for t in teams])            # O[i, j]: team i's offense vs team j's defense
    D = np.array([dfn[t] for t in teams])            # D[i, j]: team i's defense vs team j's offense
    P = np.array([pace[t] for t in teams])           # P[i, j]: team i's pace vs team j
    E = O + D.T - lg                                 # team i's expected pts/100 vs team j
    poss = P + P.T - lg_pace
    margin = pm.b * poss * (E - E.T) / 100.0
    rr = results_ratings(season, asof.isoformat())["rating"]
    r = np.array([float(rr.get(t, 0.0)) for t in teams])
    box = margin.copy()
    if bl is not None:
        margin = bl.a * margin + bl.b * (r[:, None] - r[None, :])
        sd = bl.sd0
    else:
        sd = pm.sd0
    mask = ~np.eye(n, dtype=bool)
    erf = np.vectorize(math.erf)
    wp = 0.5 * (1 + erf(margin / sd / math.sqrt(2)))
    df = pd.DataFrame({
        "team": teams,
        "rating": (margin * mask).sum(1) / (n - 1),
        "box_rating": (box * mask).sum(1) / (n - 1),
        "results_rating": r - r.mean(),
        "off": [float(np.mean(off[t])) for t in teams], "dfn": [float(np.mean(dfn[t])) for t in teams],
        "pace": [float(np.mean(pace[t])) for t in teams],
        "win_pct": (wp * mask).sum(1) / (n - 1),
    }).sort_values("rating", ascending=False).reset_index(drop=True)
    df["rank"] = np.arange(1, len(df) + 1)
    return df
