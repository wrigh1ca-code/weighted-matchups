"""CollegeBasketballData.com (CBBD) client: the CFBD client pointed at the basketball API.

CBBD keys come from the same account as CFBD keys. The key is read from CBBD_API_KEY if set,
otherwise CFBD_API_KEY. Raw responses are cached under data/raw/cbb/ (git-ignored).
"""
from __future__ import annotations

import os

from pipeline.cfbd_client import CFBDClient, CFBDError  # noqa: F401

CBBD_URL = os.environ.get("CBBD_BASE_URL", "https://api.collegebasketballdata.com")


def client(use_cache: bool = True) -> CFBDClient:
    key = os.environ.get("CBBD_API_KEY") or os.environ.get("CFBD_API_KEY")
    return CFBDClient(api_key=key, use_cache=use_cache, base_url=CBBD_URL, cache_dir="data/raw/cbb")
