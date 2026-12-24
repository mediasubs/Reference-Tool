"""Retrieval + verification against real scholarly databases.

Every reference returned by this app originates here — never from the LLM.
"""
from __future__ import annotations

import asyncio
import html as _html
import json
import os
import re
from difflib import SequenceMatcher
from pathlib import Path

import httpx

CONTACT = os.getenv("CONTACT_EMAIL", "").strip()
HEADERS = {"User-Agent": f"ReferenceFinder/2.0 ({f'mailto:{CONTACT}' if CONTACT and 'example.com' not in CONTACT else 'https://localhost'})"}
TIMEOUT = httpx.Timeout(18.0, connect=6.0)
ISSN_RE = re.compile(r"\b(\d{4})-?(\d{3}[\dXx])\b")
DOI_CACHE_FILE = Path(__file__).parent / "data" / ".cache" / "dois.json"
_doi_cache: dict[str, dict] = {}


def _clean_abstract(text: str | None) -> str:
    if not text:
        return ""
    s = _html.unescape(re.sub(r"<[^>]+>", " ", text))
    s = re.sub(r"\s+", " ", s).strip()
    s = re.sub(r"^(abstract|summary|resumen|résumé|abstrak)\s*[:.\-–]?\s*", "", s, flags=re.I)
    return s.strip()


def norm_title(t: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", (t or "").lower(), flags=re.U)).strip()


def title_sim(a: str, b: str) -> float:
    return SequenceMatcher(None, norm_title(a), norm_title(b)).ratio()


def clean_doi(doi: str | None) -> str | None:
    if not doi:
        return None
    doi = re.sub(r"^https?://(dx\.)?doi\.org/", "", doi.strip().lower())
    return doi or None


def issns_from(*values) -> list[str]:
    out: list[str] = []
    for v in values:
        for item in (v if isinstance(v, (list, tuple)) else [v]):
            for a, b in ISSN_RE.findall(str(item or "")):
                s = f"{a}-{b.upper()}"
                if s not in out:
                    out.append(s)
    return out


def _abstract_from_inverted(idx: dict | None) -> str:
    if not idx:
        return ""
    words = sorted((p, w) for w, ps in idx.items() for p in ps)
    return " ".join(w for _, w in words)


def _blank(**kw) -> dict:
    base = {"title": "", "year": None, "authors": [], "venue": None, "publisher": None,
            "issns": [], "doi": None, "url": None, "landing_url": None, "pdf_url": None,
            "is_oa": False, "in_doaj": False, "citations": None, "abstract": "",
            "type": None, "language": None, "sources": []}
    base.update(kw)
    return base


def _detect_lang(text: str, given: str | None = None) -> str:
    if given and len(given.strip()) >= 2:
        return given.strip().lower()[:2]
    s = text or ""
    if re.search(r"[\u4e00-\u9fff]", s):
        return "zh"
    if re.search(r"[\u3040-\u30ff]", s):
        return "ja"
    if re.search(r"[\uac00-\ud7af]", s):
        return "ko"
    if re.search(r"[\u0600-\u06ff]", s):
        return "ar"
    if re.search(r"[\u0400-\u04ff]", s):
        return "ru"
    low = f" {s.lower()} "
    if sum(low.count(w) for w in (" yang ", " dan ", " pada ", " dengan ", " untuk ", " pengaruh ", " penelitian ", " terhadap ")) >= 2:
        return "id"
    if sum(low.count(w) for w in (" de la ", " los ", " las ", " para ", " con ", " del ", " en el ", " resultados ")) >= 2:
        return "es"
    if sum(low.count(w) for w in (" des ", " les ", " dans ", " pour ", " avec ", " une ", " étude ", " résultats ")) >= 2:
        return "fr"
    if sum(low.count(w) for w in (" und ", " der ", " die ", " das ", " für ", " mit ", " eine ", " ergebnisse ")) >= 2:
        return "de"
    if sum(low.count(w) for w in (" dos ", " das ", " para ", " com ", " uma ", " pesquisa ", " análise ", " não ")) >= 2:
        return "pt"
    return "en"


# ---------------------------------------------------------------- search ----
async def _get(client: httpx.AsyncClient, url: str, retries: int = 2, **kw) -> httpx.Response:
    """GET with fast, bounded retries on transient errors."""
    for attempt in range(retries):
        r = await client.get(url, **kw)
        if r.status_code not in (429, 500, 502, 503, 504):
            break
        if attempt + 1 >= retries:
            break
        wait = r.headers.get("Retry-After")
        await asyncio.sleep(min(float(wait), 2.5) if wait and wait.isdigit() else 0.8 * (attempt + 1))
    r.raise_for_status()
    return r


async def search_openalex(client: httpx.AsyncClient, q: str, n: int) -> list[dict]:
    params = {"search": q, "per_page": n}
    if CONTACT and "example.com" not in CONTACT:
        params["mailto"] = CONTACT
    r = await _get(client, "https://api.openalex.org/works", params=params)
    out = []
    for w in r.json().get("results", []):
        loc = w.get("primary_location") or {}
        src = loc.get("source") or {}
        best = w.get("best_oa_location") or {}
        doi = clean_doi(w.get("doi"))
        out.append(_blank(
            title=w.get("display_name") or "",
            year=w.get("publication_year"),
            authors=[a["author"]["display_name"] for a in w.get("authorships", [])[:10]],
            venue=src.get("display_name"),
            publisher=src.get("host_organization_name"),
            issns=issns_from(src.get("issn_l"), src.get("issn")),
            doi=doi,
            url=f"https://doi.org/{doi}" if doi else loc.get("landing_page_url") or w.get("id"),
            landing_url=loc.get("landing_page_url"),
            pdf_url=best.get("pdf_url") or loc.get("pdf_url"),
            is_oa=bool((w.get("open_access") or {}).get("is_oa")),
            in_doaj=bool(src.get("is_in_doaj")),
            citations=w.get("cited_by_count"),
            abstract=_clean_abstract(_abstract_from_inverted(w.get("abstract_inverted_index"))),
            type=w.get("type"),
            language=_detect_lang(f"{w.get('display_name') or ''} {_abstract_from_inverted(w.get('abstract_inverted_index'))[:300]}", w.get("language")),
            sources=["OpenAlex"],
        ))
    return out


async def search_semantic_scholar(client: httpx.AsyncClient, q: str, n: int) -> list[dict]:
    headers = {"x-api-key": k} if (k := os.getenv("S2_API_KEY")) else {}
    r = await _get(
        client, "https://api.semanticscholar.org/graph/v1/paper/search",
        retries=2 if os.getenv("S2_API_KEY") else 1,
        params={"query": q, "limit": n,
                "fields": "title,year,authors,venue,externalIds,citationCount,abstract,url,"
                          "publicationVenue,openAccessPdf,isOpenAccess"},
        headers=headers)
    out = []
    for p in r.json().get("data", []) or []:
        doi = clean_doi((p.get("externalIds") or {}).get("DOI"))
        pv = p.get("publicationVenue") or {}
        out.append(_blank(
            title=p.get("title") or "",
            year=p.get("year"),
            authors=[a["name"] for a in (p.get("authors") or [])[:10]],
            venue=p.get("venue") or pv.get("name"),
            issns=issns_from(pv.get("issn"), pv.get("alternate_issns")),
            doi=doi,
            url=f"https://doi.org/{doi}" if doi else p.get("url"),
            landing_url=p.get("url"),
            pdf_url=(p.get("openAccessPdf") or {}).get("url") or None,
            is_oa=bool(p.get("isOpenAccess")),
            citations=p.get("citationCount"),
            abstract=_clean_abstract(p.get("abstract")),
            language=_detect_lang(f"{p.get('title') or ''} {(p.get('abstract') or '')[:300]}"),
            sources=["Semantic Scholar"],
        ))
    return out


CROSSREF_SELECT = "DOI,title,author,container-title,publisher,ISSN,published-print,published-online,issued,is-referenced-by-count,abstract,resource,type"


async def search_crossref(client: httpx.AsyncClient, q: str, n: int) -> list[dict]:
    params = {"query": q, "rows": n, "select": CROSSREF_SELECT}
    if CONTACT and "example.com" not in CONTACT:
        params["mailto"] = CONTACT
    r = await _get(client, "https://api.crossref.org/works", params=params)
    out = []
    for m in r.json().get("message", {}).get("items", []):
        doi = clean_doi(m.get("DOI"))
        year = None
        for k in ("published-print", "published-online", "issued"):
            parts = (m.get(k) or {}).get("date-parts") or [[None]]
            if parts and parts[0] and parts[0][0]:
                year = parts[0][0]
                break
        abs_clean = _clean_abstract(m.get("abstract"))
        out.append(_blank(
            title=_html.unescape((m.get("title") or [""])[0]),
            year=year,
            authors=[f"{a.get('given', '')} {a.get('family', '')}".strip()
                     for a in (m.get("author") or [])[:10]],
            venue=_html.unescape((m.get("container-title") or [None])[0] or "") or None,
            publisher=m.get("publisher"),
            issns=issns_from(m.get("ISSN")),
            doi=doi,
            url=f"https://doi.org/{doi}" if doi else None,
            landing_url=((m.get("resource") or {}).get("primary") or {}).get("URL"),
            citations=m.get("is-referenced-by-count"),
            abstract=abs_clean,
            type=m.get("type"),
            language=_detect_lang(f"{(m.get('title') or [''])[0]} {abs_clean[:300]}", m.get("language")),
            sources=["Crossref"],
        ))
    return out


async def search_google_scholar(client: httpx.AsyncClient, q: str, n: int) -> list[dict]:
    """Search Google Scholar via SerpApi (direct crawling is blocked by CAPTCHA)."""
    key = os.getenv("SERPAPI_KEY")
    if not key:
        return []
    r = await _get(client, "https://serpapi.com/search.json",
                   params={"engine": "google_scholar", "q": q, "num": min(n, 20), "api_key": key})
    out = []
    for item in r.json().get("organic_results") or []:
        pub = item.get("publication_info") or {}
        summary = pub.get("summary") or ""
        ym = re.search(r"\b(19|20)\d{2}\b", summary)
        year = int(ym.group()) if ym else None
        authors = [a.get("name") for a in (pub.get("authors") or []) if a.get("name")]
        if not authors and " - " in summary:
            authors = [a.strip() for a in summary.split(" - ", 1)[0].split(",") if a.strip()][:8]
        parts = [p.strip() for p in summary.split(" - ")]
        venue = re.sub(r",?\s*\b(19|20)\d{2}\b.*$", "", parts[1]).strip(" ,") if len(parts) > 1 else None
        link = item.get("link")
        dm = re.search(r"10\.\d{4,9}/[-._;()/:A-Za-z0-9]+", f"{link or ''} {item.get('snippet') or ''}")
        doi = clean_doi(dm.group().rstrip(".,)")) if dm else None
        pdf_url = None
        for res in item.get("resources") or []:
            if str(res.get("file_format") or "").upper() == "PDF" and res.get("link"):
                pdf_url = res["link"]
                break
        cites = ((item.get("inline_links") or {}).get("cited_by") or {}).get("total")
        out.append(_blank(
            title=item.get("title") or "",
            year=year,
            authors=authors[:10],
            venue=venue or None,
            doi=doi,
            url=f"https://doi.org/{doi}" if doi else link,
            landing_url=link,
            pdf_url=pdf_url,
            is_oa=bool(pdf_url),
            citations=cites,
            abstract=item.get("snippet") or "",
            language=_detect_lang(f"{item.get('title') or ''} {item.get('snippet') or ''}"),
            sources=["Google Scholar"],
        ))
    return out


# ------------------------------------------------------------ merge/dedupe ----
def merge(papers: list[dict]) -> list[dict]:
    """Deduplicate by DOI, then by near-identical title. Union the evidence."""
    merged: list[dict] = []
    by_doi: dict[str, dict] = {}
    for p in papers:
        if not p["title"] or len(p["title"].strip()) < 4:
            continue
        match = by_doi.get(p["doi"]) if p["doi"] else None
        if match is None:
            nt = norm_title(p["title"])
            for m in merged:
                if nt == norm_title(m["title"]) or title_sim(p["title"], m["title"]) > 0.95:
                    match = m
                    break
        if match is None:
            match = dict(p)
            merged.append(match)
        else:
            match["sources"] = sorted(set(match["sources"]) | set(p["sources"]))
            for k in ("doi", "url", "venue", "publisher", "year", "landing_url",
                      "pdf_url", "type", "language", "citations"):
                if not match.get(k) and p.get(k):
                    match[k] = p[k]
            if len(p.get("abstract") or "") > len(match.get("abstract") or ""):
                match["abstract"] = p["abstract"]
            if len(p["authors"]) > len(match["authors"]):
                match["authors"] = p["authors"]
            match["issns"] = issns_from(match["issns"], p["issns"])
            match["is_oa"] = match["is_oa"] or p["is_oa"]
            match["in_doaj"] = match["in_doaj"] or p["in_doaj"]
        if match.get("doi"):
            by_doi[match["doi"]] = match
    return merged


# ------------------------------------------------------------- verification ----
def _load_doi_cache():
    if not _doi_cache and DOI_CACHE_FILE.exists():
        try:
            _doi_cache.update(json.loads(DOI_CACHE_FILE.read_text()))
        except (json.JSONDecodeError, OSError):
            pass


def _save_doi_cache():
    DOI_CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)
    DOI_CACHE_FILE.write_text(json.dumps(_doi_cache))


async def verify(client: httpx.AsyncClient, paper: dict) -> None:
    """Verify DOI against Crossref (with fast-path for Crossref-origin/multi-DB papers + cache)."""
    paper["verified"] = False
    paper["verification"] = "No DOI; found only in " + ", ".join(paper["sources"])
    doi = paper.get("doi")
    if not doi:
        if len(paper["sources"]) >= 2:
            paper["verified"] = True
            paper["verification"] = "Confirmed by " + " + ".join(paper["sources"])
        return
    # Fast path 1: Paper already came directly from Crossref's authoritative registry
    if "Crossref" in paper["sources"]:
        paper["verified"] = True
        paper["verification"] = "DOI verified directly by Crossref"
        return
    # Fast path 2: Same DOI independently returned by 2+ scholarly databases
    if len(paper["sources"]) >= 2:
        paper["verified"] = True
        paper["verification"] = "DOI confirmed by " + " + ".join(paper["sources"])
        return
    # Fast path 3: Cached Crossref lookup
    if doi in _doi_cache:
        c = _doi_cache[doi]
        sim = title_sim(c.get("title") or "", paper["title"]) if c.get("title") else 1.0
        if c.get("ok") and sim >= 0.8:
            paper["verified"] = True
            paper["verification"] = c.get("msg", "DOI verified (cached)")
            paper["issns"] = issns_from(paper["issns"], c.get("issns"))
            if not paper.get("venue") and c.get("venue"):
                paper["venue"] = c["venue"]
            return
    try:
        r = await client.get(f"https://api.crossref.org/works/{doi}", params={"mailto": CONTACT}, timeout=6.0)
        if r.status_code == 200:
            msg = r.json()["message"]
            real_title = (msg.get("title") or [""])[0]
            sim = title_sim(real_title, paper["title"])
            issns = issns_from(msg.get("ISSN"))
            venue = (msg.get("container-title") or [None])[0]
            if sim >= 0.8:
                paper["verified"] = True
                paper["verification"] = f"DOI resolved at Crossref (title match {sim:.0%})"
                paper["issns"] = issns_from(paper["issns"], issns)
                if not paper.get("venue") and venue:
                    paper["venue"] = venue
                _doi_cache[doi] = {"ok": True, "title": real_title, "issns": issns, "venue": venue, "msg": paper["verification"]}
            else:
                paper["verification"] = f"DOI resolves to a different title ({sim:.0%}): '{real_title}'"
            return
        r = await client.head(f"https://doi.org/{doi}", follow_redirects=False, timeout=5.0)
        if r.status_code in (301, 302, 303, 307, 308):
            paper["verified"] = True
            paper["verification"] = "DOI resolves at doi.org"
            _doi_cache[doi] = {"ok": True, "title": paper["title"], "msg": "DOI resolves at doi.org"}
        else:
            paper["verification"] = f"DOI did not resolve (HTTP {r.status_code})"
    except httpx.HTTPError as e:
        paper["verification"] = f"Verification error: {type(e).__name__}"


async def find_papers(
    queries: list[str], per_source: int = 15, databases: list[str] | None = None
) -> tuple[list[dict], list[str]]:
    _load_doi_cache()
    errors: list[str] = []
    all_dbs = [
        ("openalex", "OpenAlex", search_openalex),
        ("s2", "Semantic Scholar", search_semantic_scholar),
        ("crossref", "Crossref", search_crossref),
        ("scholar", "Google Scholar", search_google_scholar),
    ]
    wanted = set(databases) if databases else None
    active = [(name, fn) for key, name, fn in all_dbs if wanted is None or key in wanted]
    if wanted and "scholar" in wanted and not os.getenv("SERPAPI_KEY"):
        errors.append("Google Scholar: set SERPAPI_KEY in .env (direct crawling is blocked by CAPTCHA)")
    async with httpx.AsyncClient(headers=HEADERS, timeout=TIMEOUT) as client:
        tasks, labels = [], []
        for q in queries:
            for name, fn in active:
                if name == "Google Scholar" and not os.getenv("SERPAPI_KEY"):
                    continue
                tasks.append(fn(client, q, per_source))
                labels.append(f"{name} ('{q}')")
        results = await asyncio.gather(*tasks, return_exceptions=True)
        raw: list[dict] = []
        for label, res in zip(labels, results):
            if isinstance(res, Exception):
                # Suppress transient rate-limit noise unless the user explicitly selected only that database
                if "429" in str(res) and not (wanted and len(wanted) == 1):
                    continue
                errors.append(f"{label.split(' (')[0]}: temporarily unavailable")
            else:
                raw.extend(res)
        if raw:
            errors.clear()
        papers = merge(raw)
        sem = asyncio.Semaphore(20)

        async def _v(p):
            async with sem:
                await verify(client, p)

        await asyncio.gather(*(_v(p) for p in papers))
    _save_doi_cache()
    return papers, errors
