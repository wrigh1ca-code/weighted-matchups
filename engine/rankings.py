"""Power rankings: every FBS team against every other on a neutral field in good weather.

Each pairing is projected with the same weighted model and site settings as the matchup pages
(engine/model.py, export_site.load_tuned). A team's rating is its average projected margin
against all other FBS teams: "points better than the average FBS team on a neutral field".

With a Blend, each projected margin is blended with the results-rating gap exactly as model.project
does (totals unchanged), and the play-by-play-only and results-only ratings are reported alongside.

add_record() then mixes in strength of record for the published ranking: 67% the rating above
("strength") and 33% the rating implied by wins and losses against the schedule.

A full round robin is ~9,400 games, too slow through model.project one at a time (~0.5 s each).
On a neutral field in fixed weather every weighting factor of a unit is the same whatever the
opponent except opponent similarity, so each unit's fixed part is built once and the similarity
to every possible opponent is done as one array operation. check() confirms the result matches
model.project exactly.
"""
from __future__ import annotations

import math
import sys

import numpy as np
import pandas as pd

from engine.model import (SIM_FEATURES, Blend, Matchup, Params, PointsModel, results_ratings, baseline_for, fbs_teams, feature_scales,
                          key_player_models, key_players, last_qb, lineup_adjust, load, matchup_features,
                          matchup_units, profiles_asof, project, unit_ingredients)

GOOD_WEATHER = {"indoors": False, "temp": 75, "wind": 6, "precip": 0}   # same as the builder's "Sunny and warm"


def _unit_arrays(rows: pd.DataFrame, p: Params, vecs: dict, other: str) -> dict | None:
    """Opponent-independent part of a unit's game weights, plus what the projection needs."""
    if rows.empty:
        return None
    rec = np.clip(np.power(0.5, rows["weeks_ago"].to_numpy(float) / p.half_life), 1e-4, 1)
    wx = rows["wx_d2"].apply(lambda d: 1.0 if d is None or pd.isna(d) else math.exp(-d / 2)).to_numpy(float)
    st = np.clip(rows["site_base"].to_numpy(float) * wx, 1e-4, 1)
    ros = (np.where(rows["qb_match"] >= 1, 1.0, p.qb_miss)
           * np.where(rows["rb_match"] >= 1, 1.0, p.skill_miss)
           * np.where(rows["wr_match"] >= 1, 1.0, p.skill_miss))
    fixed = rec ** p.a_rec * st ** p.a_set * ros ** p.a_ros
    nf = len(SIM_FEATURES)
    V = np.array([vecs.get((o, other), np.full(nf, np.nan)) for o in rows.opponent], dtype=float).reshape(-1, nf)
    x_adj = rows["epa_play"].to_numpy(float) - p.adj * (rows["opp_level"].to_numpy(float) - rows["lg_epa"].to_numpy(float))
    return {"fixed": fixed, "V": V, "x_adj": x_adj, "plays": rows["plays"].to_numpy(float),
            "mean_plays": float(rows["plays"].mean())}


def _epa_vs_all(ua: dict | None, baseline: pd.Series, targets: np.ndarray, p: Params) -> tuple[np.ndarray, np.ndarray]:
    """epa_proj and n_eff of one unit against each target opponent vector (rows of `targets`)."""
    T = len(targets)
    b = baseline.get("epa_base", baseline["epa_play"])
    if ua is None:
        return np.full(T, b), np.zeros(T)
    wts = np.array([w for _, w in SIM_FEATURES])
    diff = ua["V"][None, :, :] - targets[:, None, :]                       # T x games x features
    d = np.sqrt(np.sum(wts * diff ** 2, axis=2) / wts.sum())
    bad = np.isnan(ua["V"]).any(axis=1)[None, :] | np.isnan(targets).any(axis=1)[:, None]
    d = np.where(bad, 3.0, d)
    sim = np.clip(np.exp(-(d ** 2) / (2 * p.sim_bw ** 2)), 1e-4, 1)
    w = sim ** p.a_opp * ua["fixed"][None, :]                              # T x games
    adj_w = (w * ua["plays"] * ua["x_adj"]).sum(1) / (w * ua["plays"]).sum(1)
    n_eff = w.sum(1) ** 2 / (w ** 2).sum(1)
    lam = n_eff / (n_eff + p.k)
    epa = lam * adj_w + (1 - lam) * b if not pd.isna(b) else adj_w
    return epa, n_eff


def power_ratings(season: int, asof: pd.Timestamp, p: Params, pm: PointsModel,
                  bl: Blend | None = None) -> tuple[pd.DataFrame, np.ndarray, list]:
    teams = sorted(fbs_teams(season))
    prof = profiles_asof(season, asof.isoformat())
    lg = prof.attrs.get("lg_epa", 0.0) if not prof.empty else 0.0
    scales = feature_scales()
    vecs = {(r.team, r.side): np.array([getattr(r, c) / scales[c] for c, _ in SIM_FEATURES], dtype=float)
            for r in prof.itertuples(index=False)}
    nf = len(SIM_FEATURES)
    U = {}
    for t in teams:
        qb, key = last_qb(t, season, asof), key_players(t, season, asof)
        km = key_player_models(t, season, asof)
        for side in ("offense", "defense"):
            off = side == "offense"
            rows = unit_ingredients(t, side, season, asof, t, "neutral", GOOD_WEATHER,
                                    qb if off else None, key if off else None)
            if off and p.lineup and km and not rows.empty:   # same lineup handling as matchup_features
                kk = {pos: {**mm, "d_epa": mm["d_epa_raw"] * mm["touches"] / (mm["touches"] + (p.k_rb if pos == "rb" else p.k_wr)),
                            "d_sr": mm["d_sr_raw"] * mm["touches"] / (mm["touches"] + (p.k_rb if pos == "rb" else p.k_wr))}
                      for pos, mm in km.items()}
                rows = lineup_adjust(rows, kk, {pos: mm["expected"] for pos, mm in km.items()}, p.lineup)
            U[(t, side)] = (_unit_arrays(rows, p, vecs, "defense" if off else "offense"),
                            baseline_for(t, side, season, prof))
    # Targets: each team's defense (what an offense faces) and offense (what a defense faces)
    tgt = {s: np.array([vecs.get((t, s), np.full(nf, np.nan)) for t in teams]) for s in ("offense", "defense")}
    n = len(teams)
    E_off = np.zeros((n, n)); N_off = np.zeros((n, n))    # [i, j]: i's offense vs j's defense
    E_def = np.zeros((n, n)); N_def = np.zeros((n, n))    # [j, i]: j's defense vs i's offense
    P_off = np.zeros(n); P_def = np.zeros(n)
    for i, t in enumerate(teams):
        ua, base = U[(t, "offense")]
        E_off[i], N_off[i] = _epa_vs_all(ua, base, tgt["defense"], p)
        P_off[i] = ua["mean_plays"] if ua else 65.0
        ud, based = U[(t, "defense")]
        E_def[i], N_def[i] = _epa_vs_all(ud, based, tgt["offense"], p)
        P_def[i] = ud["mean_plays"] if ud else 65.0
    # points[i, j] = i's projected points against j (neutral site)
    e = E_off + E_def.T - lg
    plays = (P_off[:, None] + P_def[None, :]) / 2
    pts = pm.a + pm.b * e + pm.c * (plays - 65)
    neff = np.minimum(N_off, N_def.T)
    margin = pts - pts.T
    n_game = np.minimum(neff, neff.T)
    off_mask = ~np.eye(n, dtype=bool)
    k = off_mask.sum(1)
    pbp_rating = (margin * off_mask).sum(1) / k
    R = results_ratings(season, asof.isoformat())["rating"].reindex(teams).fillna(0.0).to_numpy()
    rgap = R[:, None] - R[None, :]
    if bl is not None:        # blend with the results rating (neutral site: no home term); totals unchanged
        total = pts + pts.T
        margin = bl.a * margin + bl.b * rgap
        pts = (total + margin) / 2
        sd = bl.sd0 * np.sqrt(1 + bl.sd_k / np.maximum(n_game, 0.5))
    else:
        sd = pm.sd0 * np.sqrt(1 + pm.sd_k / np.maximum(n_game, 0.5))
    wp = 0.5 * (1 + np.vectorize(math.erf)(margin / sd / math.sqrt(2)))
    df = pd.DataFrame({
        "team": teams,
        "rating": (margin * off_mask).sum(1) / k,
        "pbp_rating": pbp_rating,                              # play-by-play only, points vs avg FBS team
        "results_rating": (rgap * off_mask).sum(1) / k,         # results only, same scale
        "pts_for": (pts * off_mask).sum(1) / k,
        "pts_against": (pts.T * off_mask).sum(1) / k,
        "win_pct": (wp * off_mask).sum(1) / k,
        "favored": ((margin > 0) & off_mask).sum(1),
        "opponents": k,
    })
    df = df.sort_values("rating", ascending=False).reset_index(drop=True)
    df.insert(0, "rank", np.arange(1, len(df) + 1))
    return df, pts, teams


def check(season: int = 2026, pairs=(("BYU", "Utah"), ("Ohio State", "Indiana"), ("Georgia", "Texas"),
                                     ("Air Force", "UTEP"), ("Hawai'i", "Kent State"))) -> float:
    """Largest difference (points) between the fast round robin and model.project."""
    from engine.export_site import load_tuned
    p, pm, _ = load_tuned()
    asof = pd.Timestamp.now("UTC").floor("h")
    from engine.export_site import load_blend
    bl = load_blend()
    _, pts, teams = power_ratings(season, asof, p, pm, bl)
    ix = {t: i for i, t in enumerate(teams)}
    worst = 0.0
    for h, a in pairs:
        m = Matchup(season, asof, h, a, True, GOOD_WEATHER)
        r = project(m, matchup_features(m, matchup_units(m), p), pm, bl)
        fast_h, fast_a = pts[ix[h], ix[a]], pts[ix[a], ix[h]]
        print(f"{a} vs {h}: model {r['away_pts']:.3f}-{r['home_pts']:.3f}  fast {fast_a:.3f}-{fast_h:.3f}")
        worst = max(worst, abs(fast_h - r["home_pts"]), abs(fast_a - r["away_pts"]))
    print(f"max difference: {worst:.2e} pts")
    return worst


# ---------------------------------------------------------------- strength of record

RECORD_WEIGHT = 0.33     # share of the published ranking that comes from the record rating
RECORD_PRIOR_SD = 14.0   # spread of team strength (points); keeps unbeaten and winless teams finite


def record_rating(even: np.ndarray, won: np.ndarray, sd: float, prior_sd: float = RECORD_PRIOR_SD) -> float:
    """Strength (points vs an average FBS team) that best explains a team's wins and losses alone.

    even: per game, the strength at which the game is a coin flip (opponent strength minus this team's
    venue edge). Win chance = Phi((r - even) / sd), with prior r ~ N(0, prior_sd). The slope of the log
    posterior falls steadily in r, so bisection finds the single best value. No games gives 0."""
    sgn = np.where(won, 1.0, -1.0)

    def slope(r: float) -> float:
        total = -r / prior_sd ** 2
        for g, z in zip(sgn, sgn * (r - even) / sd):
            # normal pdf / cdf; far in the tail the cdf underflows and the ratio tends to -z
            ratio = (math.exp(-z * z / 2) / math.sqrt(2 * math.pi) / (0.5 * math.erfc(-z / math.sqrt(2)))
                     if z > -30 else -z)
            total += g * ratio / sd
        return total

    lo, hi = -150.0, 150.0
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if slope(mid) > 0 else (lo, mid)
    return (lo + hi) / 2


def add_record(df: pd.DataFrame, season: int, asof: pd.Timestamp, pm: PointsModel,
               bl: Blend | None = None, weight: float = RECORD_WEIGHT) -> pd.DataFrame:
    """Re-rank power_ratings() output with strength of record. Rankings only: projections never see this.

    strength = the projected-margin rating; record_rating = see above, centered on the average FBS team;
    rating = (1 - weight) * strength + weight * record_rating."""
    df = df.rename(columns={"rating": "strength"}).drop(columns="rank")
    strength = dict(zip(df.team, df.strength))
    _, g = load()
    c = g[(g.season == season) & (g.date < asof) & (g.completed == True)  # noqa: E712
          & g.homePoints.notna() & g.awayPoints.notna()]
    c = c[c.homeTeam.isin(strength) | c.awayTeam.isin(strength)]
    # Non-FBS opponents aren't in the round robin: put their results rating on the strength scale
    res = results_ratings(season, asof.isoformat())["rating"]
    x, y = df.results_rating.to_numpy(float), df.strength.to_numpy(float)
    b1, b0 = np.polyfit(x, y, 1) if np.std(x) > 0 else (1.0, 0.0)
    # Full home edge and spread of a projected margin, as in model.project
    if bl is not None:
        hfa, sd = bl.a * 2 * pm.hfa + bl.h, bl.sd0
    else:
        hfa, sd = 2 * pm.hfa, pm.sd0
    even: dict[str, list] = {t: [] for t in strength}
    won: dict[str, list] = {t: [] for t in strength}
    for r in c.itertuples(index=False):
        edge = 0.0 if r.neutralSite == True else hfa  # noqa: E712
        for t, o, e, w in ((r.homeTeam, r.awayTeam, edge, r.homePoints > r.awayPoints),
                           (r.awayTeam, r.homeTeam, -edge, r.awayPoints > r.homePoints)):
            if t in strength:
                so = strength[o] if o in strength else b0 + b1 * float(res.get(o, 0.0))
                even[t].append(so - e)
                won[t].append(bool(w))
    rec = np.array([record_rating(np.array(even[t], dtype=float), np.array(won[t], dtype=bool), sd) for t in df.team])
    df["record_rating"] = rec - rec.mean()
    df["rating"] = (1 - weight) * df.strength + weight * df.record_rating
    df = df.sort_values("rating", ascending=False).reset_index(drop=True)
    df.insert(0, "rank", np.arange(1, len(df) + 1))
    return df


if __name__ == "__main__":
    sys.exit(0 if check() < 1e-6 else 1)
