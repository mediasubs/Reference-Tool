"""Reference Finder: verified research search (Consensus + Elicit + SciSpace style).

Run:  uvicorn app:app --reload   then open http://127.0.0.1:8000
"""
from __future__ import annotations

import asyncio
import os
import time
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

from fastapi import FastAPI  # noqa: E402
from fastapi.responses import FileResponse, Response  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402

import evidence_review  # noqa: E402
import fulltext  # noqa: E402
import indexing  # noqa: E402
import llm  # noqa: E402
from sources import find_papers  # noqa: E402

app = FastAPI(title="Reference Finder")
STATIC = Path(__file__).parent / "static"


class SearchRequest(BaseModel):
    topic: str = Field(min_length=3, max_length=500)
    mode: str = Field(default="references", pattern="^(stance|references|explain|deep)$")
    verified_only: bool = True
    open_access_only: bool = False
    access_filter: str = Field(default="all", pattern="^(all|pdf_only|scopus_pdf)$")
    year_from: int | None = None
    year_to: int | None = None
    # Index categories: "scopus:Q1".."scopus:Q4", "scopus:unranked", "wos", "doaj", "sinta:1".."sinta:6", "none".
    # Empty = no index filter.
    index_filters: list[str] = []
    # Retrieval databases: "openalex", "crossref", "s2", "scholar". Empty = all available.
    databases: list[str] = []
    columns: list[str] = Field(default_factory=lambda: list(llm.DEFAULT_COLUMNS))
    max_results: int = Field(default=100, ge=1, le=250)


class AskRequest(BaseModel):
    paper: dict
    question: str = Field(min_length=1, max_length=2000)
    history: list[dict] = []


class ExtractColumnRequest(BaseModel):
    question: str = ""
    column: str = Field(min_length=1, max_length=80)
    papers: list[dict]


class ComparisonPaper(BaseModel):
    id: str = Field(pattern=r"^P[1-9]\d*$", max_length=16)
    title: str = Field(default="", max_length=4000)
    abstract: str | None = Field(default=None, max_length=140000)
    doi: str | None = None
    url: str | None = None


class ComparisonRequest(BaseModel):
    question: str = Field(default="", max_length=2000)
    papers: list[ComparisonPaper] = Field(min_length=1, max_length=250)
    must: list[str] = Field(default_factory=list, max_length=12)
    avoid: list[str] = Field(default_factory=list, max_length=12)


class FeedbackRequest(BaseModel):
    kind: str = Field(default="qa", pattern="^(stance|explain|finding|deep|field|qa)$")
    text: str = Field(min_length=3, max_length=2000)
    label: str = Field(min_length=1, max_length=60)
    helpful: bool = True


class ConfigRequest(BaseModel):
    openai_api_key: str | None = None
    openai_model: str | None = None
    elsevier_api_key: str | None = None
    gemini_api_key: str | None = None
    wos_api_key: str | None = None
    serpapi_key: str | None = None
    contact_email: str | None = None


ENV_FILE = Path(__file__).parent / ".env"
CONFIG_MAP = {
    "openai_api_key": "OPENAI_API_KEY",
    "openai_model": "OPENAI_MODEL",
    "elsevier_api_key": "ELSEVIER_API_KEY",
    "gemini_api_key": "GEMINI_API_KEY",
    "wos_api_key": "WOS_API_KEY",
    "serpapi_key": "SERPAPI_KEY",
    "contact_email": "CONTACT_EMAIL",
}


def _save_env(updates: dict[str, str]) -> None:
    lines = ENV_FILE.read_text().splitlines() if ENV_FILE.exists() else []
    seen: set[str] = set()
    out: list[str] = []
    for line in lines:
        if "=" in line and not line.lstrip().startswith("#"):
            k = line.split("=", 1)[0].strip()
            if k in updates:
                seen.add(k)
                if updates[k]:
                    out.append(f"{k}={updates[k]}")
                continue
        out.append(line)
    for k, v in updates.items():
        if k not in seen and v:
            out.append(f"{k}={v}")
    ENV_FILE.write_text("\n".join(out).strip() + "\n")


def _matches(p: dict, req: SearchRequest) -> bool:
    if req.verified_only and not p["verified"]:
        return False
    is_open = bool(p.get("pdf_url") or p.get("is_oa") or p.get("text_scope") == "fulltext")
    if req.open_access_only and not is_open:
        return False
    if req.access_filter == "pdf_only" and not is_open:
        return False
    if req.access_filter == "scopus_pdf" and not (is_open and p["index"].get("scopus_indexed")):
        return False
    y = p.get("year")
    if req.year_from and (not y or y < req.year_from):
        return False
    if req.year_to and (not y or y > req.year_to):
        return False
    if req.index_filters:
        cats = set(p["index"]["categories"])
        wanted = set(req.index_filters)
        if "scopus:any" in wanted and any(c.startswith("scopus") for c in cats):
            return True
        if "sinta:any" in wanted and any(c.startswith("sinta") for c in cats):
            return True
        if "indexed" in wanted and "none" not in cats:
            return True
        return bool(cats & wanted)
    return True


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html", headers={"Cache-Control": "no-store"})


@app.get("/favicon.ico")
def favicon():
    return Response(status_code=204)


@app.get("/api/indexes")
def index_status():
    return indexing.status() | {
        "llm": llm.is_active(),
        "model": llm.active_label(),
        "ai_metrics": llm.local_ai.model_metrics(),
    }


@app.post("/api/indexes/refresh")
def refresh_rankings():
    """Forget cached journal rankings so the next search re-checks them live."""
    indexing.clear_cache()
    return index_status()


@app.post("/api/config")
def save_config(req: ConfigRequest):
    updates = {}
    for field, env_key in CONFIG_MAP.items():
        val = getattr(req, field)
        if val is not None:
            clean = val.strip()
            updates[env_key] = clean
            if clean:
                os.environ[env_key] = clean
            else:
                os.environ.pop(env_key, None)
    if updates:
        if updates.get("OPENAI_API_KEY"):
            updates["AI_ENGINE"] = "openai"
            os.environ["AI_ENGINE"] = "openai"
        _save_env(updates)
        if "ELSEVIER_API_KEY" in updates or "WOS_API_KEY" in updates:
            indexing.clear_cache()
    return index_status()


@app.post("/api/search")
async def search(req: SearchRequest):
    t0 = time.time()
    columns = [c.strip() for c in req.columns if c.strip()][:10]
    errors: list[str] = []
    try:
        queries = await asyncio.to_thread(llm.expand_queries, req.topic, req.mode)
    except Exception as e:
        msg = "Gemini API key is invalid — update it in ⚙️ API Keys" if "API_KEY_INVALID" in str(e) else f"Gemini: {type(e).__name__} {e}"[:200]
        errors.append(msg)
        queries = [req.topic, f"{req.topic} systematic review"] if req.mode == "deep" else [req.topic]
    per_source = 35 if req.mode == "deep" else 25
    papers, find_errors = await find_papers(queries, per_source=per_source, databases=req.databases or None)
    errors += find_errors
    errors += await indexing.annotate(papers)

    tier_counts = {t: sum(1 for p in papers if p["index"]["tier"] == t) for t in (1, 2, 3, 4)}
    found = len(papers)
    papers = [p for p in papers if _matches(p, req)]
    def _sort_key(p: dict):
        is_sc = bool(p["index"].get("scopus_indexed"))
        has_pdf = bool(p.get("pdf_url"))
        is_open = has_pdf or bool(p.get("is_oa")) or p.get("text_scope") == "fulltext"
        # Group 0: Scopus + Open Access (PDF first), Group 1: Any other Open Access (PDF first),
        # Group 2: Scopus Locked, Group 3: Other Locked
        group = 0 if (is_sc and is_open) else (1 if is_open else (2 if is_sc else 3))
        return (group, 0 if has_pdf else 1, p["index"]["tier"], p["index"]["sub"], -(p.get("citations") or 0))

    papers.sort(key=_sort_key)
    # Local AI can analyze all matching papers (not capped at 20-30); cap only at max_results
    pool_limit = min(req.max_results, 250)
    papers = papers[:pool_limit]
    for i, p in enumerate(papers, 1):
        p["id"] = f"P{i}"

    # Fetch full text (open-access PDF / publisher HTML) for top papers so AI summarizes everything
    max_ft = 18 if req.mode == "deep" else 12
    fulltexts = await fulltext.enrich_papers(papers, max_fetch=max_ft)
    # Re-sort now that text_scope ("fulltext") is known, and keep IDs aligned
    papers.sort(key=_sort_key)

    try:
        ai = await asyncio.to_thread(llm.analyze, req.topic, papers, columns, req.mode, fulltexts)
    except Exception as e:  # LLM failure must never break retrieval
        msg = "Gemini API key is invalid — update it in ⚙️ API Keys" if "API_KEY_INVALID" in str(e) else f"Gemini: {type(e).__name__} {e}"[:200]
        if msg not in errors:
            errors.append(msg)
        ai = {"is_yes_no": req.mode == "stance", "summary": "", "report": None, "per_paper": {}}

    for p in papers:
        p["ai"] = ai["per_paper"].get(p["id"])
    if ai["per_paper"]:
        papers = [p for p in papers if (p["ai"] or {}).get("relevance", 5) >= 3]
    papers = papers[:req.max_results]

    meter = {"yes": 0, "possibly": 0, "no": 0}
    for p in papers:
        s = (p["ai"] or {}).get("stance")
        if s in meter:
            meter[s] += 1
    show_meter = req.mode == "stance"
    return {
        "mode": req.mode,
        "elapsed": round(time.time() - t0, 1),
        "queries": queries,
        "headline": ai.get("headline") or "",
        "lead": ai.get("lead") or "",
        "summary": ai["summary"],
        "sections": ai.get("sections") or [],
        "extended": ai.get("extended") or [],
        "fields": ai.get("fields") or [],
        "contributions": ai.get("contributions") or {},
        "report": ai.get("report"),
        "consensus": meter if show_meter else None,
        "columns": columns,
        "papers": papers,
        "stats": {"found": found, "shown": len(papers), "tiers": tier_counts},
        "llm_used": llm.is_active(),
        "ai_model": llm.active_label(),
        "errors": errors,
    }


@app.post("/api/ask")
async def ask(req: AskRequest):
    text, src = await fulltext.get_text(req.paper)
    res = await asyncio.to_thread(llm.ask_paper, req.paper, text, src, req.question, req.history)
    return res | {"text_source": src}


@app.post("/api/extract")
async def extract_column(req: ExtractColumnRequest):
    """Instantly extract a newly added custom column across already-loaded papers."""
    col = req.column.strip()
    ft_map = {}
    for p in req.papers:
        key = p.get("doi") or p.get("url") or p.get("title", "")
        if key in fulltext._cache:
            txt, src = fulltext._cache[key]
            if not src.startswith("Only "):
                ft_map[p["id"]] = txt
    cells = await asyncio.to_thread(llm.local_ai.extract_column_batch, req.papers, col, req.question, ft_map)
    return {"column": col, "cells": cells}


@app.post("/api/compare")
async def compare_papers(req: ComparisonRequest):
    """Use only the selected papers' cached text and supplied abstracts."""
    from fastapi import HTTPException
    if any(len(term)>100 for term in req.must+req.avoid):
        raise HTTPException(422, "Keep each screening phrase under 101 characters.")
    if len({p.id for p in req.papers}) != len(req.papers):
        raise HTTPException(422, "A paper ID occurs more than once.")
    if not any(s.strip() for s in [req.question,*req.must,*req.avoid]):
        raise HTTPException(422, "Enter a question or screening phrase.")
    cached = {}
    for p in req.papers:
        key = p.doi or p.url or p.title
        if key in fulltext._cache:
            text, source = fulltext._cache[key]
            if source.startswith("Full text"):
                cached[p.id] = text
    return await asyncio.to_thread(evidence_review.compare, [p.model_dump() for p in req.papers],
                                   req.question, req.must, req.avoid, cached)


@app.post("/api/feedback")
def record_feedback(req: FeedbackRequest):
    """Log user feedback so train_ai.py continuously learns from real usage."""
    import json
    fb_file = Path(__file__).parent / "data" / "user_feedback.jsonl"
    fb_file.parent.mkdir(parents=True, exist_ok=True)
    with fb_file.open("a", encoding="utf-8") as f:
        f.write(json.dumps(req.model_dump(), ensure_ascii=False) + "\n")
    return {"saved": True}
