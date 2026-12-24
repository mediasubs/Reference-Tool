"""Harvest 1,000 real peer-reviewed academic keywords per discipline from EVERY accessible database:
  1. OpenAlex (Concepts + Topics)
  2. Crossref (Works titles & subject facets)
  3. DOAJ (public journal subject keywords API)
  4. OpenSINTA (Indonesian accredited journal subject areas & titles)
  5. Semantic Scholar (when not rate-limited)

Saves data/discipline_keywords.json: {discipline_name: [1000 real academic keywords...]}.
"""
from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path

import httpx
from dotenv import load_dotenv

load_dotenv()

OUT_PATH = Path(__file__).parent / "data" / "discipline_keywords.json"
SINTA_CACHE = Path(__file__).parent / "data" / ".cache" / "sinta.json"
CONTACT = os.getenv("CONTACT_EMAIL", "anonymous@example.com")
HEADERS = {"User-Agent": f"ReferenceFinder/2.0 (mailto:{CONTACT})"}

DISCIPLINES = {
    "Medicine & Health": {
        "openalex": ["C71924100"],
        "queries": ["clinical medicine", "public health", "nursing", "pharmacology"],
        "sinta_terms": ["health", "medicine", "nursing", "kedokteran", "kesehatan", "keperawatan", "farmasi"],
    },
    "Computer Science & AI": {
        "openalex": ["C41008148"],
        "queries": ["computer science", "machine learning", "cybersecurity", "software engineering"],
        "sinta_terms": ["computer", "informatics", "informatika", "komputer", "sistem informasi", "teknologi informasi"],
    },
    "Physics & Chemistry": {
        "openalex": ["C121332964", "C185592680"],
        "queries": ["condensed matter physics", "materials chemistry", "catalysis", "photonics"],
        "sinta_terms": ["physics", "chemistry", "fisika", "kimia", "material"],
    },
    "Biology & Life Sciences": {
        "openalex": ["C86803240"],
        "queries": ["molecular biology", "genetics", "microbiology", "neuroscience"],
        "sinta_terms": ["biology", "biologi", "genetika", "mikrobiologi", "pertanian", "bioteknologi"],
    },
    "Engineering & Energy": {
        "openalex": ["C127413603"],
        "queries": ["electrical engineering", "renewable energy", "mechanical engineering", "civil engineering"],
        "sinta_terms": ["engineering", "teknik", "energi", "elektro", "mesin", "sipil"],
    },
    "Environment & Earth": {
        "openalex": ["C39432304", "C127313418"],
        "queries": ["environmental science", "climate change", "hydrology", "ecology"],
        "sinta_terms": ["environment", "lingkungan", "ekologi", "geologi", "kelautan", "kehutanan"],
    },
    "Education & Pedagogy": {
        "openalex": ["C145420912"],
        "queries": ["education", "pedagogy", "curriculum", "higher education"],
        "sinta_terms": ["education", "pendidikan", "pembelajaran", "guru", "sekolah", "pedagogi"],
    },
    "Psychology & Cognitive": {
        "openalex": ["C15744967"],
        "queries": ["psychology", "cognitive science", "mental health", "psychotherapy"],
        "sinta_terms": ["psychology", "psikologi", "konseling", "mental", "bimbingan"],
    },
    "Social Sciences & Law": {
        "openalex": ["C17744445", "C144024400"],
        "queries": ["political science", "sociology", "constitutional law", "public policy"],
        "sinta_terms": ["law", "hukum", "sosial", "politik", "pemerintahan", "kebijakan", "komunikasi"],
    },
    "Business & Economics": {
        "openalex": ["C162324750", "C144133560"],
        "queries": ["economics", "corporate finance", "management", "marketing"],
        "sinta_terms": ["economics", "business", "ekonomi", "bisnis", "manajemen", "akuntansi", "keuangan"],
    },
}


def _clean_kw(term) -> str:
    if isinstance(term, dict):
        term = term.get("display_name") or term.get("keyword") or term.get("term") or ""
    if not isinstance(term, str):
        return ""
    t = re.sub(r"\s+", " ", term.strip(" .,;:-()[]\"'"))
    return t if 3 <= len(t) <= 70 else ""


def _load_sinta_titles() -> list[str]:
    if not SINTA_CACHE.exists():
        return []
    try:
        d = json.loads(SINTA_CACHE.read_text())
        return list((d.get("title") or {}).keys())
    except Exception:
        return []


def harvest_discipline(client: httpx.Client, name: str, cfg: dict, sinta_titles: list[str], target: int = 1000) -> tuple[list[str], dict[str, int]]:
    kws: list[str] = []
    seen: set[str] = set()
    counts = {"OpenAlex": 0, "Crossref": 0, "DOAJ": 0, "OpenSINTA": 0, "Semantic Scholar": 0}

    def add(term: str, src: str):
        t = _clean_kw(term)
        if not t:
            return
        low = t.lower()
        if low not in seen and len(kws) < target:
            seen.add(low)
            kws.append(t)
            counts[src] += 1

    # 1. Crossref subject facets & journal titles (150-200 terms)
    for q in cfg["queries"][:2]:
        try:
            r = client.get(
                "https://api.crossref.org/works",
                params={"query": q, "rows": 0, "facet": "category-name:100,container-title:50", "mailto": CONTACT},
            )
            if r.status_code == 200:
                facets = r.json().get("message", {}).get("facets") or {}
                for fkey in ("category-name", "container-title"):
                    for term in (facets.get(fkey, {}).get("values") or {}).keys():
                        add(term, "Crossref")
        except httpx.HTTPError:
            pass

    # 2. DOAJ public API journal keywords & subjects (150-200 terms)
    for q in cfg["queries"][:2]:
        try:
            r = client.get(f"https://doaj.org/api/search/journals/{q}", params={"pageSize": 50})
            if r.status_code == 200:
                for item in r.json().get("results") or []:
                    bib = item.get("bibjson") or {}
                    for kw in bib.get("keywords") or []:
                        add(kw, "DOAJ")
                    for sub in bib.get("subject") or []:
                        add(sub.get("term") or "", "DOAJ")
        except httpx.HTTPError:
            pass

    # 3. OpenSINTA local cache (Indonesian academic journal titles/terms, up to 120 terms)
    st_needles = cfg["sinta_terms"]
    sinta_added = 0
    for title in sinta_titles:
        if sinta_added >= 120:
            break
        if any(n in title for n in st_needles):
            add(title, "OpenSINTA")
            sinta_added += 1

    # 4. Semantic Scholar (single fast non-blocking attempt per discipline)
    s2_hdrs = {"x-api-key": k} if (k := os.getenv("S2_API_KEY")) else {}
    try:
        r = client.get(
            "https://api.semanticscholar.org/graph/v1/paper/search",
            params={"query": cfg["queries"][0], "limit": 40, "fields": "title,s2FieldsOfStudy"},
            headers=s2_hdrs,
            timeout=6.0,
        )
        if r.status_code == 200:
            for p in r.json().get("data") or []:
                for f in p.get("s2FieldsOfStudy") or []:
                    add(f.get("category") or "", "Semantic Scholar")
                # Extract crisp 2-4 word academic phrases from S2 paper titles
                title = re.sub(r"[^A-Za-z0-9\s-]", " ", p.get("title") or "").strip()
                if 12 <= len(title) <= 65:
                    add(title, "Semantic Scholar")
    except httpx.HTTPError:
        pass

    # 5. OpenAlex Concepts & Topics to complete the full 1,000 keywords per discipline
    filt = "|".join(cfg["openalex"])
    for page in range(1, 8):
        if len(kws) >= target:
            break
        try:
            r = client.get(
                "https://api.openalex.org/concepts",
                params={"filter": f"ancestors.id:{filt}", "sort": "works_count:desc",
                        "per-page": 200, "page": page, "mailto": CONTACT},
            )
            if r.status_code == 429:
                time.sleep(1.2)
                continue
            r.raise_for_status()
            results = r.json().get("results") or []
            if not results:
                break
            for item in results:
                add(item.get("display_name") or "", "OpenAlex")
                if len(kws) >= target:
                    break
        except httpx.HTTPError:
            time.sleep(0.8)

    if len(kws) < target:
        for q in cfg["queries"]:
            if len(kws) >= target:
                break
            for page in range(1, 5):
                if len(kws) >= target:
                    break
                try:
                    r = client.get(
                        "https://api.openalex.org/topics",
                        params={"search": q, "sort": "works_count:desc",
                                "per-page": 200, "page": page, "mailto": CONTACT},
                    )
                    if r.status_code == 429:
                        time.sleep(1.2)
                        continue
                    r.raise_for_status()
                    results = r.json().get("results") or []
                    if not results:
                        break
                    for item in results:
                        add(item.get("display_name") or "", "OpenAlex")
                        for kw in item.get("keywords") or []:
                            add(kw, "OpenAlex")
                        if len(kws) >= target:
                            break
                except httpx.HTTPError:
                    time.sleep(0.8)

    return kws[:target], counts


def main():
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    sinta_titles = _load_sinta_titles()
    all_kws: dict[str, list[str]] = {}
    totals = {"OpenAlex": 0, "Crossref": 0, "DOAJ": 0, "OpenSINTA": 0, "Semantic Scholar": 0}
    with httpx.Client(headers=HEADERS, timeout=18.0) as client:
        for name, cfg in DISCIPLINES.items():
            kws, counts = harvest_discipline(client, name, cfg, sinta_titles, target=1000)
            all_kws[name] = kws
            for k, v in counts.items():
                totals[k] += v
            src_str = ", ".join(f"{k}:{v}" for k, v in counts.items() if v)
            print(f"  {name:24s}: {len(kws):4d} kws ({src_str})")
    OUT_PATH.write_text(json.dumps(all_kws, ensure_ascii=False))
    total = sum(len(v) for v in all_kws.values())
    print(f"\nSaved {total:,} keywords across {len(all_kws)} disciplines -> {OUT_PATH}")
    print("Database breakdown:", totals)


if __name__ == "__main__":
    main()
