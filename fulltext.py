"""Fetch a paper's text for chat: open-access PDF -> publisher HTML page -> abstract."""
from __future__ import annotations

import asyncio
import io
import re

import httpx
from bs4 import BeautifulSoup

from sources import HEADERS

_cache: dict[str, tuple[str, str]] = {}
BROWSER_UA = {**HEADERS, "Accept": "text/html,application/pdf;q=0.9,*/*;q=0.8"}


PDF_HEADING_RE = re.compile(
    r"^(?:\d+(?:\.\d+)*\.?\s+)?"
    r"(abstract|introduction|background|literature\s+review|theoretical\s+framework|"
    r"hypothes[ie]s|materials?\s+and\s+methods?|methodology|methods?|data\s+and\s+methods?|"
    r"research\s+design|empirical\s+results?|results?|findings?|discussion|"
    r"results?\s+and\s+discussion|implications?|practical\s+implications?|limitations?|"
    r"future\s+(research|studies)|conclusions?|concluding\s+remarks|"
    r"pendahuluan|tinjauan\s+pustaka|metode\s+penelitian|hasil\s+dan\s+pembahasan|kesimpulan|references|bibliography|daftar pustaka|works cited)\s*[:.]?$",
    re.I,
)


def _page_text(pages):
    """Rejoin wrapped lines within a page. Keep document headings and PDF page indices."""
    out = []
    section = "Body"
    for number, raw in enumerate(pages, 1):
        out.append(f"## {section} · PDF p. {number}")
        paragraph = []
        for line in [*raw.splitlines(), ""]:
            line = line.strip()
            heading = PDF_HEADING_RE.fullmatch(line)
            if not line or heading or re.fullmatch(r"\d{1,4}", line):
                if paragraph:
                    out.append(" ".join(paragraph))
                    paragraph = []
                if heading:
                    section = heading[1]
                    if section.lower() in ("references","bibliography","daftar pustaka","works cited"):
                        return "\n".join(out)
                    out.append(f"## {section} · PDF p. {number}")
                continue
            paragraph.append(line)
            if re.search(r"[.!?。]$", line):
                out.append(" ".join(paragraph))
                paragraph = []
    return "\n".join(out)


def _pdf_text(data: bytes) -> str:
    from pypdf import PdfReader
    reader = PdfReader(io.BytesIO(data))
    return _page_text(pg.extract_text() or "" for pg in reader.pages[:40])


BOILERPLATE_RE = re.compile(
    r"(institutional\s+review\s+board|informed\s+consent\s+statement|data\s+availability\s+statement|"
    r"author\s+contributions|conflicts?\s+of\s+interest|funding:|acknowledgments?:|appendix\s+[a-z0-9]|"
    r"disclaimer/publisher|©\s*\d{4}\s+by\s+the\s+authors)",
    re.I,
)


PROSE_DIV_RE = re.compile(r"(^|[\s_-])(html-p|nlm_p|ltx_p|para|paragraph|p)($|[\s_-])", re.I)


def _html_text(html: str) -> str:
    soup = BeautifulSoup(html, "html.parser")
    meta_abs = " ".join(m.get("content", "") for m in soup.find_all(
        "meta", attrs={"name": re.compile(r"(citation_abstract|dc\.description|description)", re.I)}))
    # Strip navigation, TOCs, sidebars, reference lists, and boilerplate containers across all publishers
    for t in soup(["script", "style", "nav", "header", "footer", "aside", "form", "noscript"]):
        t.decompose()
    for bad in soup.find_all(attrs={"class": re.compile(r"(toc|table-of-contents|sidebar|menu|breadcrumb|references|biblio|back-matter|footnote|cookie|share|metrics)", re.I)}):
        bad.decompose()
    for bad in soup.find_all(attrs={"id": re.compile(r"(toc|sidebar|references|biblio|footer|nav)", re.I)}):
        bad.decompose()
    main = soup.find("article") or soup.find("main") or soup.body or soup
    # Universal prose extractor across all publishers (Elsevier, Springer, Nature, Wiley, Taylor & Francis, MDPI, Frontiers, PLOS, PMC, OJS/SINTA, arXiv)
    blocks = []
    for el in main.find_all(["h1", "h2", "h3", "h4", "p", "div"]):
        if el.name == "div":
            cls = " ".join(el.get("class") or [])
            if not PROSE_DIV_RE.search(cls) or el.find(["p", "div"]):
                continue
        txt = el.get_text(" ", strip=True)
        if not txt or (len(txt) < 12 and el.name not in ("h1","h2","h3","h4")):
            continue
        if BOILERPLATE_RE.search(txt):
            # Stop before back-matter statements on MDPI/Frontiers/Springer pages
            if len(blocks) > 8:
                break
            continue
        if el.name in ("h1", "h2", "h3", "h4"):
            blocks.append(f"\n## {txt}\n")
        elif len(txt) >= 18:
            blocks.append(txt)
    body = "\n".join(blocks)
    return (meta_abs + "\n" + body).strip()


async def _fetch_one(client: httpx.AsyncClient, paper: dict) -> tuple[str, str, bool]:
    key = paper.get("doi") or paper.get("url") or paper.get("title", "")
    if key in _cache:
        txt, src = _cache[key]
        return txt, src, not src.startswith("Only ")
    base = f"Title: {paper.get('title')}\nAbstract: {paper.get('abstract') or ''}"
    candidates = [("open-access PDF", paper.get("pdf_url")),
                  ("publisher HTML", paper.get("landing_url")),
                  ("DOI page", f"https://doi.org/{paper['doi']}" if paper.get("doi") else None)]
    for label, url in candidates:
        if not url:
            continue
        try:
            r = await client.get(url)
            if r.status_code != 200 or len(r.content) > 12_000_000:
                continue
            ctype = r.headers.get("content-type", "")
            text = _pdf_text(r.content) if ("pdf" in ctype or r.content[:4] == b"%PDF") \
                else _html_text(r.text)
            if len(text) > 2000:
                res = (base + "\n\nFULL TEXT:\n" + text, f"Full text ({label}): {url}")
                _cache[key] = res
                return res[0], res[1], True
        except Exception:
            continue
    has_abs = bool((paper.get("abstract") or "").strip())
    src = "Only abstract available" if has_abs else "Only title & metadata available"
    res = (base, src)
    _cache[key] = res
    return res[0], res[1], False


async def get_text(paper: dict) -> tuple[str, str]:
    """Returns (text, description of where it came from)."""
    async with httpx.AsyncClient(headers=BROWSER_UA, timeout=httpx.Timeout(25.0),
                                 follow_redirects=True) as client:
        txt, src, _ = await _fetch_one(client, paper)
        return txt, src


async def enrich_papers(papers: list[dict], max_fetch: int = 12, budget_sec: float = 4.0) -> dict[str, str]:
    """Fetch full text concurrently for top OA papers within a strict time budget."""
    fulltexts: dict[str, str] = {}
    for p in papers:
        has_abs = bool((p.get("abstract") or "").strip())
        p["text_scope"] = "abstract_only" if has_abs else "title_only"
        p["text_source"] = "Only abstract available" if has_abs else "Only title & metadata available"

    # Prioritize open-access / PDF papers (paywalled sites waste time returning 403/login pages)
    candidates = [p for p in papers if p.get("pdf_url") or p.get("is_oa")][:max_fetch]
    if len(candidates) < 6:
        extras = [p for p in papers[:8] if p not in candidates]
        candidates.extend(extras[: 6 - len(candidates)])
    if not candidates:
        return fulltexts

    sem = asyncio.Semaphore(8)
    async with httpx.AsyncClient(headers=BROWSER_UA, timeout=httpx.Timeout(3.5, connect=2.0),
                                 follow_redirects=True) as client:
        async def one(p: dict):
            async with sem:
                txt, src, is_full = await _fetch_one(client, p)
            if is_full:
                p["text_scope"] = "fulltext"
                p["text_source"] = src
                fulltexts[p["id"]] = txt

        tasks = [asyncio.create_task(one(p)) for p in candidates]
        done, pending = await asyncio.wait(tasks, timeout=budget_sec)
        for t in pending:
            t.cancel()
    return fulltexts
