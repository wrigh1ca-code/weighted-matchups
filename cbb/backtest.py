"""Walk-forward backtest for basketball (mirrors engine/backtest.py).

Step 1 (slow, cached): for every completed D-I vs D-I game in the backtest seasons where both teams
have played MIN_GAMES games, collect the pre-game weighting ingredients of all four units using only
data from before that day.
Step 2 (fast): for any parameter set, compute expected efficiency and possessions, fit the points
model on the training season(s) and score the held-out one.

  python -m cbb.backtest collect
  python -m cbb.backtest tune        # writes data/cbb/backtest.json (read by cbb/export_site.py)
"""
from __future__ import annotations

import json
import math
import pickle
import sys
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pandas as pd

from cbb import model
from cbb.model import (Blend, Params, PointsModel, asof_key, baseline_for, d1_teams, key_players, load,
                       profiles_asof, results_ratings, unit_ingredients)

OUT = Path(__file__).resolve().parents[1] / "data" / "cbb"
TRAIN, TEST = (2026,), (2027,)
MIN_GAMES = 4
SITE_DEFAULT_A = {"a_opp": 1.0, "a_rec": 1.0, "a_set": 1.0, "a_ros": 1.0}


def collect(seasons=TRAIN + TEST, sample_every: int = 1) -> list[dict]:
    u, g = load()
    recs = []
    for season in seasons:
        d1 = d1_teams(season)
        gs = g[(g.season == season) & (g.completed == True) & g.homeTeam.isin(d1) & g.awayTeam.isin(d1)]  # noqa: E712
        gs = gs.sort_values("date").iloc[::sample_every]
        su = model.season_units(season)
        su_off = su[su.side == "offense"]
        p0 = Params()
        for i, row in enumerate(gs.itertuples(index=False)):
            date = pd.Timestamp(asof_key(row.date))
            nh = ((su_off.team == row.homeTeam) & (su_off.date < date)).sum()
            na = ((su_off.team == row.awayTeam) & (su_off.date < date)).sum()
            if min(nh, na) < MIN_GAMES:
                continue
            prof = profiles_asof(season, date.isoformat())
            rec = {"gameId": int(row.gameId), "season": season, "date": str(date), "home": row.homeTeam,
                   "away": row.awayTeam, "neutral": bool(row.neutralSite), "home_pts": float(row.homePoints),
                   "away_pts": float(row.awayPoints), "spread_home": row.spread_home, "lg": prof.attrs["lg"],
                   "lg_pace": prof.attrs["lg_pace"], "units": {}}
            for team, opp in ((row.homeTeam, row.awayTeam), (row.awayTeam, row.homeTeam)):
                site = "neutral" if row.neutralSite else ("home" if team == row.homeTeam else "away")
                keys = key_players(team, season, date)
                for side in ("offense", "defense"):
                    r = unit_ingredients(team, side, season, date, opp, site, keys)
                    prev = model.season_final(season - 1)
                    has_prev = not prev.empty and (team, side) in prev.index
                    rp = model.season_end_ratings(season - 1)
                    rec["units"][f"{team}|{side}"] = {
                        "dist": r.dist.to_numpy(), "days_ago": r.days_ago.to_numpy(), "site_base": r.site_base.to_numpy(),
                        "mismatch": r.mismatch.to_numpy(float), "ppp": r.ppp.to_numpy(float), "poss": r.poss.to_numpy(float),
                        "pace": r.pace.to_numpy(float), "minutes": r.minutes.to_numpy(float),
                        "opp_level": r.opp_level.to_numpy(float), "lg": float(prof.attrs["lg"]),
                        # baseline pieces (base_reg is applied at evaluation time)
                        "prev_edge": float(rp[side][team] - rp["lg"]) if team in rp[side].index else np.nan,
                        "prev_pace": float(prev.loc[(team, side), "pace"]) if has_prev else np.nan,
                        "cur_pace": float(prof[prof.is_d1 & (prof.side == side)].pace.mean()),
                    }
            recs.append(rec)
            if i % 500 == 0:
                print(f"  {season}: {i}/{len(gs)}", flush=True)
    with open(OUT / "bt_ingredients.pkl", "wb") as f:
        pickle.dump(recs, f)
    print(f"collected {len(recs)} games")
    return recs


def unit_eval(d: dict, p: Params) -> tuple[float, float, float]:
    """(projected pts/100 level, projected pace, n_eff)"""
    sim = np.clip(np.exp(-(d["dist"] ** 2) / (2 * p.sim_bw ** 2)), 1e-4, 1)
    rec = np.clip(np.power(0.5, d["days_ago"] / p.half_life), 1e-4, 1)
    st = np.clip(d["site_base"], 1e-4, 1)
    ros = np.clip(np.exp(-p.ros_k * d["mismatch"]), 1e-4, 1)
    w = sim ** p.a_opp * rec ** p.a_rec * st ** p.a_set * ros ** p.a_ros
    n = d["poss"]
    x = d["ppp"] - p.adj * (d["opp_level"] - d["lg"])
    weighted = float(np.sum(w * n * x) / np.sum(w * n))
    n_eff = float(w.sum() ** 2 / np.sum(w ** 2))
    lam = n_eff / (n_eff + p.k)
    edge = d["prev_edge"]
    base = d["lg"] + p.base_reg * edge if not math.isnan(edge) else d["lg"] + (3.0 if d.get("side") == "defense" else -3.0)
    lvl = lam * weighted + (1 - lam) * base
    mw = d["minutes"]
    pace_w = float(np.sum(w * mw * d["pace"]) / np.sum(w * mw))
    pb = d["prev_pace"]
    pbase = d["cur_pace"] + p.base_reg * (pb - d["cur_pace"]) if not math.isnan(pb) else d["cur_pace"]
    pace = lam * pace_w + (1 - lam) * pbase
    return lvl, pace, n_eff


def features(recs: list[dict], p: Params) -> pd.DataFrame:
    rows = []
    for r in recs:
        U = r["units"]
        H, A = r["home"], r["away"]
        oh, ph, nh = unit_eval(U[f"{H}|offense"], p)
        dh, _, ndh = unit_eval({**U[f"{H}|defense"], "side": "defense"}, p)
        oa, pa, na = unit_eval(U[f"{A}|offense"], p)
        da, _, nda = unit_eval({**U[f"{A}|defense"], "side": "defense"}, p)
        poss = ph + pa - r["lg_pace"]
        eh, ea = oh + da - r["lg"], oa + dh - r["lg"]
        rows.append({"gameId": r["gameId"], "season": r["season"], "date": r["date"], "home": H, "away": A,
                     "neutral": r["neutral"], "home_pts": r["home_pts"], "away_pts": r["away_pts"],
                     "margin": r["home_pts"] - r["away_pts"], "spread_home": r["spread_home"],
                     "xh": poss * eh / 100, "xa": poss * ea / 100, "n_eff": min(nh, ndh, na, nda)})
    return pd.DataFrame(rows)


def fit_points(df: pd.DataFrame) -> PointsModel:
    """Team points = a + b * expected points + hfa * loc, fit on both teams' rows; then the margin SD."""
    loc = np.where(df.neutral, 0.0, 1.0)
    X = np.vstack([np.column_stack([np.ones(len(df)), df.xh, loc]), np.column_stack([np.ones(len(df)), df.xa, -loc])])
    y = np.concatenate([df.home_pts, df.away_pts])
    a, b, h = np.linalg.lstsq(X, y, rcond=None)[0]
    pm = PointsModel(a=float(a), b=float(b), hfa=float(h))
    mg = predict(df, pm)
    res = df.margin.to_numpy() - mg
    # sd model: residual variance = sd0^2 (1 + sd_k / n_eff); fit by least squares on squared residuals
    inv = 1 / np.maximum(df.n_eff.to_numpy(), 0.5)
    A = np.column_stack([np.ones(len(df)), inv])
    c0, c1 = np.linalg.lstsq(A, res ** 2, rcond=None)[0]
    c0 = max(c0, 1.0)
    pm.sd0, pm.sd_k = float(math.sqrt(c0)), float(max(c1 / c0, 0.0))
    return pm


def predict(df: pd.DataFrame, pm: PointsModel) -> np.ndarray:
    loc = np.where(df.neutral, 0.0, 1.0)
    return (pm.b * (df.xh - df.xa) + 2 * pm.hfa * loc).to_numpy()


def score(margin_pred, df, sd) -> dict:
    y = df.margin.to_numpy()
    wp = 0.5 * (1 + np.vectorize(math.erf)(margin_pred / sd / math.sqrt(2)))
    return {"games": int(len(df)), "mae": float(np.mean(np.abs(y - margin_pred))),
            "rmse": float(np.sqrt(np.mean((y - margin_pred) ** 2))),
            "winner_acc": float(np.mean(np.sign(margin_pred) == np.sign(y))),
            "brier": float(np.mean((wp - (y > 0)) ** 2))}


def sd_of(df, pm):
    return pm.sd0 * np.sqrt(1 + pm.sd_k / np.maximum(df.n_eff.to_numpy(), 0.5))


def evaluate(recs: list[dict], p: Params) -> dict:
    df = features(recs, p)
    tr, te = df[df.season.isin(TRAIN)], df[df.season.isin(TEST)]
    pm = fit_points(tr)
    return {"pm": pm, "train": score(predict(tr, pm), tr, sd_of(tr, pm)),
            "test": score(predict(te, pm), te, sd_of(te, pm)) if len(te) else None, "df": df}


def results_gap(df: pd.DataFrame, metric: str) -> np.ndarray:
    out = []
    for r in df.itertuples(index=False):
        rr = results_ratings(int(r.season), r.date, metric)["rating"]
        out.append(float(rr.get(r.home, 0.0)) - float(rr.get(r.away, 0.0)))
    return np.array(out)


def fit_blend(df: pd.DataFrame, rd: np.ndarray, pm: PointsModel) -> Blend:
    loc = np.where(df.neutral, 0.0, 1.0)
    X = np.column_stack([predict(df, pm), rd, loc])
    a, b, h = np.linalg.lstsq(X, df.margin.to_numpy(), rcond=None)[0]
    bl = Blend(float(a), float(b), float(h))
    res = df.margin.to_numpy() - X @ np.array([a, b, h])
    inv = 1 / np.maximum(df.n_eff.to_numpy(), 0.5)
    c0, c1 = np.linalg.lstsq(np.column_stack([np.ones(len(df)), inv]), res ** 2, rcond=None)[0]
    c0 = max(c0, 1.0)
    bl.sd0, bl.sd_k = float(math.sqrt(c0)), float(max(c1 / c0, 0.0))
    return bl


def blend_pred(df, rd, pm, bl):
    loc = np.where(df.neutral, 0.0, 1.0)
    return bl.a * predict(df, pm) + bl.b * rd + bl.h * loc


def tune(recs: list[dict]) -> dict:
    p = Params()
    best = evaluate(recs, p)
    grid = {
        "adj": [0.75, 1.0, 1.25], "k": [2.0, 4.0, 8.0, 12.0], "base_reg": [0.4, 0.6, 0.8],
        "half_life": [14.0, 28.0, 56.0], "a_rec": [0.0, 0.5, 1.0, 2.0], "a_opp": [0.0, 0.5, 1.0, 2.0],
        "sim_bw": [0.75, 1.0, 1.5], "a_set": [0.0, 0.5, 1.0, 2.0], "a_ros": [0.0, 0.5, 1.0, 2.0], "ros_k": [2.0, 5.0, 10.0],
    }
    for sweep in range(2):
        for name, vals in grid.items():
            for v in vals:
                q = replace(p, **{name: v})
                e = evaluate(recs, q)
                if e["train"]["mae"] < best["train"]["mae"] - 1e-4:
                    p, best = q, e
            print(f"  sweep {sweep} {name}={getattr(p, name)}  train MAE {best['train']['mae']:.3f}", flush=True)
    eq = evaluate(recs, p.equal())
    site = evaluate(recs, replace(p, **SITE_DEFAULT_A))
    df = best["df"]
    tr, te = df.season.isin(TRAIN).to_numpy(), df.season.isin(TEST).to_numpy()
    # results rating: which outcome measure, then the blend
    res = {}
    gaps = {}
    for metric in ("margin", "control", "lead", "all"):
        rd = results_gap(df, metric)
        gaps[metric] = rd
        bl = fit_blend(df[tr], rd[tr], best["pm"])
        res[metric] = {"train_mae": float(np.mean(np.abs(df.margin[tr] - blend_pred(df[tr], rd[tr], best["pm"], bl))))}
        print(f"  results metric {metric}: blended train MAE {res[metric]['train_mae']:.3f}")
    metric = min(res, key=lambda k: res[k]["train_mae"])
    rd = gaps[metric]
    bl = fit_blend(df[tr], rd[tr], best["pm"])
    # site projection = site default sliders + blend
    sdf = site["df"]
    rd_site = results_gap(sdf, metric)
    bl_site = fit_blend(sdf[tr], rd_site[tr], site["pm"])
    mk = df[te & df.spread_home.notna().to_numpy()]
    out = {
        "train_seasons": list(TRAIN), "test_seasons": list(TEST),
        "params": asdict(p), "points_model": asdict(best["pm"]),
        "weighted": {"train": best["train"], "test": best["test"]},
        "equal_weight": {"train": eq["train"], "test": eq["test"]},
        "site_default": {"a": SITE_DEFAULT_A, "test": site["test"], "points_model": asdict(site["pm"])},
        "results_metric": metric, "results_compare": res,
        "blend": {"coef": asdict(bl_site),
                  "test": score(blend_pred(sdf[te], rd_site[te], site["pm"], bl_site), sdf[te],
                                bl_site.sd0 * np.sqrt(1 + bl_site.sd_k / np.maximum(sdf[te].n_eff.to_numpy(), 0.5)))},
        "market": {"test": {"games": int(len(mk)), "mae": float(np.mean(np.abs(mk.margin + mk.spread_home))) if len(mk) else None},
                   "ours_same_games": score(predict(mk, best["pm"]), mk, sd_of(mk, best["pm"])) if len(mk) else None},
    }
    (OUT / "backtest.json").write_text(json.dumps(out, indent=2))
    print(json.dumps({k: out[k] for k in ("params", "weighted", "equal_weight", "results_metric", "market")}, indent=1))
    print(f"blend: {asdict(bl_site)}  test {out['blend']['test']}")
    return out


def main(argv):
    cmd = argv[0] if argv else "tune"
    if cmd == "collect":
        collect(sample_every=int(argv[1]) if len(argv) > 1 else 1)
    elif cmd == "tune":
        with open(OUT / "bt_ingredients.pkl", "rb") as f:
            recs = pickle.load(f)
        tune(recs)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
