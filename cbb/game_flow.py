"""Game flow for basketball: how each game went, not just how it ended.

For every completed game, from the scoring plays:
  avg_lead   the home team's lead averaged over the 40 minutes of regulation (time-weighted, points)
  control    "game control": the home team's chance of winning, averaged over regulation (0-1)

The chance of winning at each moment comes from a simple model with no pregame information: with
lead L and a fraction f of regulation left, the rest of the game moves the margin by a normal amount
with SD SIGMA x sqrt(f), so P(home wins) = Phi(L / (SIGMA x sqrt(f))). Both teams start at 50%, so
control measures what happened on the floor, not who was expected to win. (CBBD's own win
probability is not used: it starts from the pregame line.)

Plays are pulled one date per API call (shooting plays only, ~20-30 MB each), so seasons are filled
in gradually: each run processes at most --max dates that have finished games without game flow.

    python -m cbb.game_flow [--max 30] [--seasons 2025 2026 2027]
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from cbb.client import CFBDError, client

OUT = Path("data/cbb")
REG = 2400.0
SIGMA = 16.0          # SD of the regulation margin still to come over a full 40 minutes, with no team info (measured: ~15-19)
_trap = getattr(np, "trapezoid", None) or np.trapz
COLS = ["gameId", "season", "avg_lead", "control", "reg_margin", "n_plays"]


def _phi(x: np.ndarray) -> np.ndarray:
    return 0.5 * (1 + np.vectorize(math.erf)(x / math.sqrt(2)))


def game_series(plays: list[dict]) -> tuple[np.ndarray, np.ndarray] | None:
    """(elapsed seconds, home lead) at each scoring change in regulation, starting at (0, 0)."""
    pts = []
    for p in plays:
        per, sr = p.get("period"), p.get("secondsRemaining")
        hs, as_ = p.get("homeScore"), p.get("awayScore")
        if per is None or sr is None or hs is None or as_ is None or per > 2:
            continue
        t = (per - 1) * 1200.0 + (1200.0 - min(max(float(sr), 0.0), 1200.0))
        pts.append((t, float(hs) - float(as_)))
    if len(pts) < 20:
        return None
    pts.sort()
    t = np.array([0.0] + [x[0] for x in pts])
    lead = np.array([0.0] + [x[1] for x in pts])
    return t, lead


def flow_stats(t: np.ndarray, lead: np.ndarray, sigma: float = SIGMA) -> dict:
    """Time-weighted average lead and win chance over regulation (the lead holds until it changes)."""
    edges = np.append(np.clip(t, 0, REG), REG)
    dt = np.diff(edges)
    avg_lead = float(np.sum(dt * lead) / REG)
    # integrate the win chance within each constant-lead stretch at a few points (it changes with time left)
    ctl = 0.0
    for a, b, L in zip(edges[:-1], edges[1:], lead):
        if b <= a:
            continue
        ts = np.linspace(a, b, 5)
        f = np.maximum((REG - ts) / REG, 1e-6)
        wp = _phi(L / (sigma * np.sqrt(f)))
        wp = np.where(f <= 1e-6, np.where(L > 0, 1.0, np.where(L < 0, 0.0, 0.5)), wp)
        ctl += float(_trap(wp, ts))
    return {"avg_lead": avg_lead, "control": ctl / REG, "reg_margin": float(lead[-1])}


def lead_at(t: np.ndarray, lead: np.ndarray, x: float) -> float:
    i = np.searchsorted(t, x, side="right") - 1
    return float(lead[max(i, 0)])


def main(argv: list[str]) -> int:
    max_dates = 30
    seasons = None
    if "--max" in argv:
        max_dates = int(argv[argv.index("--max") + 1])
    if "--seasons" in argv:
        i = argv.index("--seasons") + 1
        seasons = []
        while i < len(argv) and not argv[i].startswith("--"):
            seasons.append(int(argv[i])); i += 1
    games = []
    for f in sorted(OUT.glob("games_*.csv")):
        s = int(f.stem.split("_")[1])
        if seasons is None or s in seasons:
            games.append(pd.read_csv(f))
    if not games:
        print("no games files yet")
        return 0
    g = pd.concat(games, ignore_index=True)
    g = g[g.completed == True]  # noqa: E712
    g["date"] = pd.to_datetime(g.startDate, utc=True)
    flow_path = OUT / "game_flow.csv"
    flow = pd.read_csv(flow_path) if flow_path.exists() else pd.DataFrame(columns=COLS)
    tried_path = OUT / "game_flow_dates.csv"     # dates already pulled (so games with no plays aren't re-pulled forever)
    tried = set(pd.read_csv(tried_path).date) if tried_path.exists() else set()
    have = set(flow.gameId)
    need = g[~g.gameId.isin(have)]
    # newest first, so the current season fills in before the backfill
    dates = sorted({d.strftime("%Y-%m-%d") for d in need.date} - tried, reverse=True)
    recent = pd.Timestamp.now("UTC") - pd.Timedelta(days=3)
    dates_recent = sorted({d.strftime("%Y-%m-%d") for d in need.date[need.date >= recent]}, reverse=True)
    todo = list(dict.fromkeys(dates_recent + dates))[:max_dates]
    print(f"game flow: {len(have)} games done, {len(need)} finished games missing, {len(dates)} dates to pull; this run: {len(todo)}")
    if not todo:
        return 0
    c = client(use_cache=False)
    season_of = dict(zip(g.gameId, g.season))
    new, est = [], []
    for d in todo:
        try:
            plays = c.get("/plays/date", date=d, shootingPlaysOnly="true")
        except CFBDError as e:
            print(f"  {d}: {e}")
            continue
        by_game: dict[int, list] = {}
        for p in plays:
            by_game.setdefault(p.get("gameId"), []).append(p)
        n = 0
        for gid, ps in by_game.items():
            if gid not in season_of or gid in have:
                continue
            s = game_series(ps)
            if s is None:
                continue
            t, lead = s
            st = flow_stats(t, lead)
            new.append({"gameId": gid, "season": season_of[gid], **st, "n_plays": len(ps)})
            have.add(gid)
            n += 1
            for x in (600.0, 1200.0, 1800.0):
                est.append((x, st["reg_margin"] - lead_at(t, lead, x)))
        tried.add(d)
        print(f"  {d}: {len(plays):,} plays, {n} games")
        del plays, by_game
    if est:
        e = pd.DataFrame(est, columns=["t", "d"])
        sig = [float(e[e.t == x].d.std() / math.sqrt((REG - x) / REG)) for x in (600.0, 1200.0, 1800.0)]
        print(f"  margin-to-come SD scaled to 40 min (at 10/20/30 min elapsed): {np.round(sig, 2).tolist()}; model uses {SIGMA}")
    if new:
        flow = pd.concat([flow, pd.DataFrame(new)], ignore_index=True).drop_duplicates("gameId", keep="last")
        flow.round(4).to_csv(flow_path, index=False)
    # only remember dates whose games are all over (a later run may add late finishes)
    pd.DataFrame({"date": sorted(tried)}).to_csv(tried_path, index=False)
    print(f"game flow now covers {len(flow)} games; API calls {c.calls}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
