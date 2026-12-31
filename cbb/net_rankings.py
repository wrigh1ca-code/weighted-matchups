"""Official NCAA NET rankings, shown next to ours on the rankings page.

Read from the public table on ncaa.com, matched to our team names, and saved to
data/cbb/net_<season>.json. If a fetch fails or looks wrong, the last saved copy is used,
so a problem on ncaa.com never blocks the site update. NET is display only: it does not
feed the model.

  python -m cbb.net_rankings [season]     # fetch and report any names that don't match
"""
from __future__ import annotations

import json
import re
import sys
import unicodedata
from html.parser import HTMLParser
from pathlib import Path

import pandas as pd
import requests

URL = "https://www.ncaa.com/rankings/basketball-men/d1/ncaa-mens-basketball-net-rankings"
DATA = Path(__file__).resolve().parents[1] / "data" / "cbb"
MIN_TEAMS = 300   # fewer rows than this means the page was incomplete

# NCAA name -> our name, where expanding abbreviations (see _key) isn't enough
ALIASES = {
    "Southern California": "USC", "St. John's (NY)": "St. John's", "Miami (FL)": "Miami", "Saint Mary's (CA)": "Saint Mary's",
    "Western Ky.": "Western Kentucky", "UNCW": "UNC Wilmington", "South Fla.": "South Florida", "Central Ark.": "Central Arkansas",
    "NIU": "Northern Illinois", "Boston U.": "Boston University", "Western Mich.": "Western Michigan", "Penn": "Pennsylvania",
    "Cal St. Fullerton": "Cal State Fullerton", "CSU Bakersfield": "Cal State Bakersfield", "SFA": "Stephen F. Austin", "ETSU": "East Tennessee State",
    "St. Thomas (MN)": "St. Thomas-Minnesota", "Eastern Mich.": "Eastern Michigan", "Lamar University": "Lamar",
    "Middle Tenn.": "Middle Tennessee", "Queens (NC)": "Queens University", "Southern Ill.": "Southern Illinois",
    "Fla. Atlantic": "Florida Atlantic", "Northern Ariz.": "Northern Arizona", "FIU": "Florida International",
    "American": "American University", "CSUN": "Cal State Northridge", "A&M-Corpus Christi": "Texas A&M-Corpus Christi",
    "Col. of Charleston": "Charleston", "LMU (CA)": "Loyola Marymount", "UTRGV": "UT Rio Grande Valley",
    "FGCU": "Florida Gulf Coast", "Western Caro.": "Western Carolina", "IU Indy": "IU Indianapolis", "UNI": "Northern Iowa",
    "Charleston So.": "Charleston Southern", "FDU": "Fairleigh Dickinson", "Eastern Wash.": "Eastern Washington",
    "Central Mich.": "Central Michigan", "Southeastern La.": "SE Louisiana", "N.C. A&T": "North Carolina A&T",
    "Ga. Southern": "Georgia Southern", "Southern Miss.": "Southern Miss", "SIUE": "SIU Edwardsville",
    "North Ala.": "North Alabama", "Northern Ky.": "Northern Kentucky", "Northern Colo.": "Northern Colorado",
    "Eastern Ky.": "Eastern Kentucky", "Southern Ind.": "Southern Indiana", "LIU": "Long Island University",
    "West Ga.": "West Georgia", "Southeast Mo. St.": "Southeast Missouri State", "ULM": "UL Monroe",
    "LSU New Orleans": "New Orleans", "Southern U.": "Southern", "Central Conn. St.": "Central Connecticut",
    "Army West Point": "Army", "Western Ill.": "Western Illinois", "Prairie View": "Prairie View A&M",
    "UIW": "Incarnate Word", "USC Upstate": "South Carolina Upstate", "Mississippi Val.": "Mississippi Valley State",
    "Eastern Ill.": "Eastern Illinois", "N.C. Central": "North Carolina Central", "Alcorn": "Alcorn State",
    "UMES": "Maryland Eastern Shore", "Ark.-Pine Bluff": "Arkansas-Pine Bluff",
}


def _key(name: str) -> str:
    s = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode().lower().strip()
    s = re.sub(r"\bst\.$", "state", s)          # "Utah St." -> "utah state"; "St. John's" is left alone
    return re.sub(r"[^a-z0-9&]+", " ", s.replace("'", "")).strip()


class _Table(HTMLParser):
    """Rows of every table on the page, plus the page text (for the 'Through Games' date)."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.rows, self.text, self._cell = [], [], None

    def handle_starttag(self, tag, attrs):
        if tag == "tr":
            self.rows.append([])
        elif tag in ("td", "th") and self.rows:
            self._cell = []

    def handle_endtag(self, tag):
        if tag in ("td", "th") and self._cell is not None:
            self.rows[-1].append(" ".join("".join(self._cell).split()))
            self._cell = None

    def handle_data(self, data):
        self.text.append(data)
        if self._cell is not None:
            self._cell.append(data)


def parse(html: str) -> tuple[pd.Timestamp, dict[str, int]]:
    """(date the rankings run through, {NCAA name: rank})."""
    t = _Table()
    t.feed(html)
    m = re.search(r"through games\s+([a-z]+)\.?\s+(\d{1,2}),?\s+(\d{4})", " ".join(" ".join(t.text).split()), re.I)
    if not m:
        raise ValueError("no 'Through Games' date on the page")
    through = pd.Timestamp(f"{m[1][:3]} {m[2]} {m[3]}")
    head = next((i for i, r in enumerate(t.rows) if {"rank", "school"} <= {c.lower() for c in r}), None)
    if head is None:
        raise ValueError("no NET table on the page")
    cols = [c.lower() for c in t.rows[head]]
    ri, si = cols.index("rank"), cols.index("school")
    ranks = {r[si]: int(r[ri]) for r in t.rows[head + 1:] if len(r) > max(ri, si) and r[ri].isdigit()}
    if len(ranks) < MIN_TEAMS:
        raise ValueError(f"only {len(ranks)} teams on the page")
    return through, ranks


def match(ranks: dict[str, int], teams) -> tuple[dict[str, int], list[str]]:
    """({our name: rank}, NCAA names we couldn't place)."""
    ours = {_key(t): t for t in teams}
    out, missed = {}, []
    for name, rank in ranks.items():
        team = ours.get(_key(ALIASES.get(name, name)))
        if team is None or team in out:
            missed.append(name)
        else:
            out[team] = rank
    return out, missed


def net_rankings(season: int, teams) -> dict | None:
    """{"through": "YYYY-MM-DD", "ranks": {our name: rank}}, or None if this season has none yet."""
    f = DATA / f"net_{season}.json"
    saved = json.loads(f.read_text()) if f.exists() else None
    try:
        r = requests.get(URL, timeout=30, headers={"User-Agent": "Mozilla/5.0 (compatible; weighted-matchups)"})
        r.raise_for_status()
        through, raw = parse(r.text)
        if through < pd.Timestamp(season - 1, 11, 1):   # before the first release the page still shows last season
            print(f"NET: page is still on last season ({through:%Y-%m-%d})")
            return saved
        ranks, missed = match(raw, teams)
        if missed:
            print(f"NET: no match for {missed}; add them to ALIASES in cbb/net_rankings.py")
        if len(ranks) < MIN_TEAMS:
            raise ValueError(f"only {len(ranks)} teams matched")
        saved = {"through": f"{through:%Y-%m-%d}", "ranks": dict(sorted(ranks.items(), key=lambda x: x[1]))}
        f.write_text(json.dumps(saved, indent=0, ensure_ascii=False) + "\n")
        print(f"NET: {len(ranks)} teams through {saved['through']}")
    except Exception as e:  # never block the site update
        print(f"NET: fetch failed ({e}); " + (f"keeping the copy through {saved['through']}" if saved else "no saved copy"))
    return saved


if __name__ == "__main__":
    from cbb.model import d1_teams
    _s = int(sys.argv[1]) if len(sys.argv) > 1 else (pd.Timestamp.now() + pd.DateOffset(months=3)).year
    net_rankings(_s, d1_teams(_s))
