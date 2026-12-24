"""Live journal indexing & ranking, looked up per journal as it appears in results.

Nothing is downloaded in bulk. Each journal (by ISSN) is checked online the first time
it shows up; the answer is cached for JOURNAL_CACHE_DAYS (default 30) so rankings
stay current while repeat searches stay fast.

Ranking hierarchy (lower tier = better):
  Tier 1  Scopus (Q1–Q4) and/or Web of Science
  Tier 2  DOAJ (other international databases when a live source exists)
  Tier 3  National ranking (e.g. SINTA) when a live source exists
  Tier 4  Not found in any live index

Live sources
  Scopus   Elsevier Serial Title API. Without a key: indexed yes/no + Scopus source page.
           With ELSEVIER_API_KEY (free at dev.elsevier.com): Q1–Q4 from the CiteScore
           percentile (Scopus' own quartile basis: >=75 Q1, >=50 Q2, >=25 Q3, else Q4).
  WoS      Clarivate Web of Science Starter API (WOS_API_KEY, free tier) -> indexed yes/no.
  DOAJ     doaj.org public API (no key) + OpenAlex's DOAJ flag.
  SINTA, EBSCOhost, ProQuest: no public per-journal API. SINTA blocks automated requests
           and its official API needs institutional credentials, so the app shows a
           one-click "Check SINTA" link instead of guessing.
"""
from __future__ import annotations

import asyncio
import json
import os
import re
import time
from pathlib import Path

import httpx

from sources import HEADERS, ISSN_RE, norm_title

CACHE_FILE = Path(__file__).parent / "data" / ".cache" / "journals.json"
SINTA_CACHE = CACHE_FILE.parent / "sinta.json"
OPENSINTA_URL = os.getenv(
    "OPENSINTA_URL",
    "https://raw.githubusercontent.com/firdausmntp/opensinta/main/public/sinta_journals.json",
)
QRANK = {"Q1": 1, "Q2": 2, "Q3": 3, "Q4": 4}
_cache: dict[str, dict] = {}
_sinta: dict = {}
_errors: dict[str, str] = {}
_wos_bad_key: str | None = None
_doaj_sem: asyncio.Semaphore | None = None


async def _none():
    return None


def ttl() -> float:
    return float(os.getenv("JOURNAL_CACHE_DAYS", "30")) * 86400


# ------------------------------------------------------------------ cache ----
def _load():
    if not _cache and CACHE_FILE.exists():
        try:
            _cache.update(json.loads(CACHE_FILE.read_text()))
        except (json.JSONDecodeError, OSError):
            pass


def _save():
    CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)
    CACHE_FILE.write_text(json.dumps(_cache))


def _get(key: str):
    v = _cache.get(key)
    if v and time.time() - v["t"] < ttl():
        return True, v["d"]
    return False, None


def _put(key: str, data):
    _cache[key] = {"t": time.time(), "d": data}


def clear_cache():
    _cache.clear()
    _sinta.clear()
    for f in (CACHE_FILE, SINTA_CACHE):
        if f.exists():
            f.unlink()


# -------------------------------------------------------------- OpenSINTA ----
def _load_sinta_disk() -> bool:
    if _sinta and time.time() - _sinta.get("t", 0) < ttl():
        return True
    if SINTA_CACHE.exists():
        try:
            d = json.loads(SINTA_CACHE.read_text())
            if time.time() - d.get("t", 0) < ttl():
                _sinta.clear()
                _sinta.update(d)
                return True
        except (json.JSONDecodeError, OSError):
            pass
    return False


async def _ensure_sinta(client: httpx.AsyncClient) -> None:
    """Fetch OpenSINTA's journal JSON from GitHub and cache a compact ISSN/title map."""
    if _load_sinta_disk():
        return
    try:
        r = await _req(client, OPENSINTA_URL, timeout=45.0)
        r.raise_for_status()
        rows = r.json()
    except (httpx.HTTPError, ValueError) as e:
        _errors["SINTA (OpenSINTA)"] = f"could not fetch ({type(e).__name__}); will retry next search"
        return

    by_issn: dict[str, dict] = {}
    by_title: dict[str, dict] = {}
    for row in rows:
        m = re.search(r"S([1-6])", str(row.get("Akreditasi Sinta") or ""), re.I)
        if not m:
            continue
        lv = int(m.group(1))
        prof = str(row.get("Profile URL") or "").replace("sinta.kemdikbud.go.id", "sinta.kemdiktisaintek.go.id")
        garuda = row.get("Garuda URL") or None
        entry = {"level": lv, "profile": prof or None, "garuda": garuda}
        for col in ("P-ISSN", "E-ISSN"):
            for a, b in ISSN_RE.findall(str(row.get(col) or "")):
                issn = f"{a}-{b.upper()}"
                if issn not in by_issn or lv < by_issn[issn]["level"]:
                    by_issn[issn] = entry
        name = norm_title(row.get("Nama Jurnal") or "")
        if name and (name not in by_title or lv < by_title[name]["level"]):
            by_title[name] = entry

    data = {"t": time.time(), "count": len(rows), "issn": by_issn, "title": by_title}
    _sinta.clear()
    _sinta.update(data)
    SINTA_CACHE.parent.mkdir(parents=True, exist_ok=True)
    SINTA_CACHE.write_text(json.dumps(data))


def _lookup_sinta(p: dict) -> dict | None:
    if not _sinta:
        return None
    for i in p.get("issns") or []:
        if i in _sinta.get("issn", {}):
            return _sinta["issn"][i]
    if p.get("venue"):
        return _sinta.get("title", {}).get(norm_title(p["venue"]))
    return None


async def _req(client: httpx.AsyncClient, url: str, **kw) -> httpx.Response:
    """GET with fast bounded retries on rate limits / transient server errors."""
    for attempt in range(2):
        r = await client.get(url, **kw)
        if r.status_code not in (429, 500, 502, 503, 504):
            return r
        if attempt == 0:
            wait = r.headers.get("Retry-After")
            await asyncio.sleep(min(float(wait), 2.5) if wait and wait.isdigit() else 0.7)
    return r


# ------------------------------------------------------------ live checks ----
async def _scopus(client: httpx.AsyncClient, issn: str) -> dict | None:
    key = os.getenv("ELSEVIER_API_KEY")
    ck = f"scopus{'+q2' if key else ''}:{issn}"
    hit, val = _get(ck)
    if hit:
        return val
    headers = {"Accept": "application/json"}
    params = {}
    if key:
        headers["X-ELS-APIKey"] = key
        params["view"] = "CITESCORE"
    r = await _req(client, f"https://api.elsevier.com/content/serial/title/issn/{issn}",
                   params=params, headers=headers)
    if r.status_code == 404 or "RESOURCE_NOT_FOUND" in r.text[:300]:
        _put(ck, None)
        return None
    if r.status_code in (401, 403):
        _errors["Scopus"] = "Elsevier rejected the API key: check ELSEVIER_API_KEY"
        return None
    r.raise_for_status()
    entry = r.json()["serial-metadata-response"]["entry"][0]
    if "error" in entry:
        _put(ck, None)
        return None
    source_id = entry.get("source-id")
    for lk in entry.get("link") or []:
        if lk.get("@ref") == "scopus-source" and not source_id:
            m = re.search(r"sourceId=(\d+)", lk.get("@href", ""))
            source_id = m.group(1) if m else None
    best_pct, best_year, citescore = None, -1, None
    for y in (entry.get("citeScoreYearInfoList") or {}).get("citeScoreYearInfo") or []:
        if y.get("@status") != "Complete" or int(y.get("@year", 0)) < best_year:
            continue
        infos = [c for ci in y.get("citeScoreInformationList") or [] for c in ci.get("citeScoreInfo") or []]
        pcts = [float(s["percentile"]) for c in infos for s in c.get("citeScoreSubjectRank") or []
                if s.get("percentile")]
        if pcts:
            best_year, best_pct = int(y["@year"]), max(pcts)
            citescore = next((c.get("citeScore") for c in infos if c.get("citeScore")), None)
    sjr, sjr_year = None, -1
    for item in (entry.get("SJRList") or {}).get("SJR") or []:
        yr = int(item.get("@year", 0) or 0)
        if item.get("$") and yr >= sjr_year:
            sjr_year, sjr = yr, str(item["$"])
    q = None
    if best_pct is not None:
        q = "Q1" if best_pct >= 75 else "Q2" if best_pct >= 50 else "Q3" if best_pct >= 25 else "Q4"
    res = {"title": entry.get("dc:title"), "quartile": q, "source_id": source_id,
           "percentile": best_pct, "citescore": citescore, "sjr": sjr,
           "sjr_year": sjr_year if sjr else None, "year": best_year if q else None}
    _put(ck, res)
    return res


async def _wos(client: httpx.AsyncClient, issn: str) -> dict | None:
    global _wos_bad_key
    key = os.getenv("WOS_API_KEY")
    if not key or key == _wos_bad_key:
        return None
    ck = f"wos:{issn}"
    hit, val = _get(ck)
    if hit:
        return val
    r = await _req(client, "https://api.clarivate.com/apis/wos-starter/v1/journals",
                   params={"issn": issn}, headers={"X-ApiKey": key})
    if r.status_code in (401, 403):
        _wos_bad_key = key
        return None
    if r.status_code == 404:
        _put(ck, None)
        return None
    r.raise_for_status()
    d = r.json()
    hits = d.get("hits") or d.get("data") or d.get("journals") or []
    res = {"title": (hits[0].get("name") or hits[0].get("title")) if hits else None} if hits else None
    _put(ck, res)
    return res


async def _doaj(client: httpx.AsyncClient, issn: str) -> dict | None:
    ck = f"doaj:{issn}"
    hit, val = _get(ck)
    if hit:
        return val
    async with _doaj_sem:
        r = await _req(client, f"https://doaj.org/api/search/journals/issn:{issn}")
    r.raise_for_status()
    res = {"in": True} if r.json().get("total", 0) > 0 else None
    _put(ck, res)
    return res


async def _first_hit(fn, client, issns: list[str], label: str):
    for i in issns[:2]:
        try:
            if (res := await fn(client, i)) is not None:
                return res
        except (httpx.HTTPError, KeyError, ValueError, IndexError):
            pass
    return None


# ---------------------------------------------------------------- ranking ----
def _classify(p: dict, scopus: dict | None, wos: dict | None, doaj: bool, sinta: dict | None) -> dict:
    badges, cats, links = [], [], {}
    issn = (p.get("issns") or [None])[0]
    tier1_q = []
    if scopus:
        q = scopus.get("quartile")
        extra = f" · SJR {scopus['sjr']} ({scopus.get('sjr_year') or scopus.get('year') or ''})" if scopus.get("sjr") else ""
        badges.append({"text": f"Scopus {q}" if q else "Scopus", "tier": 1,
                       "title": f"Best Scopus percentile {scopus.get('percentile')}{extra}" if q
                       else "Indexed in Scopus (add ELSEVIER_API_KEY for the quartile)"})
        cats.append(f"scopus:{q}" if q else "scopus:unranked")
        if q:
            tier1_q.append(QRANK[q])
        if scopus.get("source_id"):
            links["Scopus.com (Quartile)"] = f"https://www.scopus.com/sourceid/{scopus['source_id']}"
        elif issn:
            links["Scopus.com"] = "https://www.scopus.com/sources"
    if wos:
        badges.append({"text": "Web of Science", "tier": 1, "title": "Indexed in Web of Science"})
        cats.append("wos")
    if doaj:
        badges.append({"text": "DOAJ", "tier": 2, "title": "Listed in the Directory of Open Access Journals"})
        cats.append("doaj")
        if issn:
            links["DOAJ"] = f"https://doaj.org/toc/{issn}"
    if sinta:
        lv = sinta["level"]
        badges.append({"text": f"SINTA {lv}", "tier": 3,
                       "title": f"SINTA {lv} accredited (via OpenSINTA)"})
        cats.append(f"sinta:{lv}")
        if sinta.get("profile"):
            links["SINTA Profile"] = sinta["profile"]
        if sinta.get("garuda"):
            links["Garuda"] = sinta["garuda"]
    elif issn:
        links["Check SINTA"] = f"https://sinta.kemdiktisaintek.go.id/journals?q={issn}"
    if issn:
        links["WoS Master Journal List"] = f"https://mjl.clarivate.com/search-results?issn={issn}"

    if scopus or wos:
        tier, sub = 1, (min(tier1_q) if tier1_q else 5)
        label = " · ".join(b["text"] for b in badges if b["tier"] == 1)
    elif doaj:
        tier, sub, label = 2, 1, "DOAJ"
    elif sinta:
        tier, sub, label = 3, sinta["level"], f"SINTA {sinta['level']}"
    else:
        tier, sub, label = 4, 9, "Not found in live indexes"
        cats.append("none")
    return {"tier": tier, "sub": sub, "label": label, "badges": badges,
            "categories": cats, "journal_links": links,
            "quartile": scopus.get("quartile") if scopus else None,
            "scopus_indexed": bool(scopus),
            "scopus_url": (f"https://www.scopus.com/sourceid/{scopus['source_id']}"
                           if scopus and scopus.get("source_id") else None),
            "citescore": scopus.get("citescore") if scopus else None,
            "sjr": scopus.get("sjr") if scopus else None,
            "percentile": scopus.get("percentile") if scopus else None,
            "sinta_level": sinta["level"] if sinta else None}


async def annotate(papers: list[dict]) -> list[str]:
    """Look up each distinct journal live (cached), then attach paper['index']."""
    _load()
    _errors.clear()
    journals: dict[tuple, list[dict]] = {}
    for p in papers:
        journals.setdefault(tuple(p.get("issns") or []), []).append(p)

    sem = asyncio.Semaphore(10)
    global _doaj_sem
    _doaj_sem = asyncio.Semaphore(3)
    results: dict[tuple, tuple] = {}
    async with httpx.AsyncClient(headers=HEADERS, timeout=httpx.Timeout(8.0, connect=4.0)) as client:
        async def check(issns: tuple):
            if not issns:
                results[issns] = (None, None, False)
                return
            known_doaj = any(p.get("in_doaj") for p in journals[issns])
            async with sem:
                s, w, d = await asyncio.gather(
                    _first_hit(_scopus, client, list(issns), "Scopus"),
                    _first_hit(_wos, client, list(issns), "Web of Science"),
                    _none() if known_doaj else _first_hit(_doaj, client, list(issns), "DOAJ"))
            results[issns] = (s, w, known_doaj or bool(d))
        await asyncio.gather(_ensure_sinta(client), *(check(k) for k in journals))
    _save()

    for issns, ps in journals.items():
        s, w, d = results[issns]
        for p in ps:
            p["index"] = _classify(p, s, w, d or p.get("in_doaj"), _lookup_sinta(p))
    return [f"{k}: {v}" for k, v in _errors.items()]


def status() -> dict:
    _load()
    _load_sinta_disk()
    sinta_n = _sinta.get("count", 0)
    return {
        "providers": [
            {"name": "Scopus", "live": True,
             "detail": "Q1–Q4 via CiteScore percentile" if os.getenv("ELSEVIER_API_KEY")
             else "indexed yes/no only (add ELSEVIER_API_KEY for Q1–Q4)",
             "full": bool(os.getenv("ELSEVIER_API_KEY"))},
            {"name": "Web of Science", "live": bool(os.getenv("WOS_API_KEY")),
             "detail": "indexed yes/no" if os.getenv("WOS_API_KEY") else "add WOS_API_KEY (free Starter API)",
             "full": bool(os.getenv("WOS_API_KEY"))},
            {"name": "DOAJ", "live": True, "detail": "public API", "full": True},
            {"name": "SINTA 1–6", "live": True,
             "detail": f"{sinta_n:,} journals via OpenSINTA (GitHub)" if sinta_n
             else "loads automatically via OpenSINTA (GitHub)",
             "full": True},
            {"name": "Google Scholar", "live": bool(os.getenv("SERPAPI_KEY")),
             "detail": "via SerpApi" if os.getenv("SERPAPI_KEY")
             else "add SERPAPI_KEY (direct crawling is blocked by CAPTCHA)",
             "full": bool(os.getenv("SERPAPI_KEY"))},
            {"name": "EBSCOhost / ProQuest", "live": False, "detail": "no public per-journal API", "full": False},
        ],
        "cached_journals": len({k.split(":", 1)[1] for k in _cache}),
        "cache_days": ttl() / 86400,
    }
