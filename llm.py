"""Gemini features, all grounded in retrieved text.

* expand_queries     topic -> search queries (no paper titles allowed)
* analyze            Consensus-style stance meter + Elicit-style extraction table
                     + overview summary, over a CLOSED list of retrieved papers
* ask_paper          SciSpace-style chat with one paper's full text / abstract

Anti-hallucination guards
  1. The model never creates references; it cites only IDs like [P3] from the list.
  2. Every extracted value / stance must carry a verbatim quote, which is checked
     against the source text. Values whose quote can't be found are removed.
  3. Citations to unknown IDs are stripped from summaries.
  4. Without GEMINI_API_KEY the app still works (search + verify + rank).
"""
from __future__ import annotations

import json
import os
import re

import httpx
import local_ai

MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
OPENAI_BASE = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
DEFAULT_COLUMNS = ["Study type", "Population / sample", "Methods", "Key findings"]


def engine_name() -> str:
    eng = (os.getenv("AI_ENGINE") or "").strip().lower()
    if eng:
        return eng
    if os.getenv("OPENAI_API_KEY"):
        return "openai"
    return "local"


def _openai_key() -> str | None:
    if engine_name() != "openai":
        return None
    return (os.getenv("OPENAI_API_KEY") or "").strip() or None


def active_label() -> str:
    eng = engine_name()
    if eng == "openai" and _openai_key():
        return f"ChatGPT ({os.getenv('OPENAI_MODEL', OPENAI_MODEL)})"
    if eng == "gemini" and client() is not None:
        return f"Gemini ({MODEL})"
    return "Built-in Reference AI (local, zero-key)"


def is_active() -> bool:
    return True


def has_llm() -> bool:
    return bool(_openai_key() or client() is not None)


def client():
    if engine_name() != "gemini":
        return None
    key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not key:
        return None
    from google import genai
    return genai.Client(api_key=key)


def _json_call(prompt: str) -> dict | None:
    # 1. ChatGPT / OpenAI API (direct httpx call, zero extra dependencies)
    if key := _openai_key():
        model = os.getenv("OPENAI_MODEL", OPENAI_MODEL)
        base = os.getenv("OPENAI_BASE_URL", OPENAI_BASE).rstrip("/")
        r = httpx.post(
            f"{base}/chat/completions",
            headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
            json={
                "model": model,
                "temperature": 0.15,
                "response_format": {"type": "json_object"},
                "messages": [
                    {"role": "system", "content": "You are a strict, zero-hallucination academic research assistant. Always respond with valid JSON only, grounded strictly in the provided text."},
                    {"role": "user", "content": prompt},
                ],
            },
            timeout=60.0,
        )
        r.raise_for_status()
        text = r.json()["choices"][0]["message"]["content"]
        try:
            return json.loads(text)
        except (json.JSONDecodeError, TypeError):
            m = re.search(r"\{.*\}", text or "", re.S)
            return json.loads(m.group()) if m else None

    # 2. Gemini API (optional)
    c = client()
    if c is None:
        return None
    from google.genai import types
    resp = c.models.generate_content(
        model=MODEL, contents=prompt,
        config=types.GenerateContentConfig(response_mime_type="application/json", temperature=0.1))
    try:
        return json.loads(resp.text)
    except (json.JSONDecodeError, TypeError):
        m = re.search(r"\{.*\}", resp.text or "", re.S)
        return json.loads(m.group()) if m else None


# ----------------------------------------------------------- quote checks ----
def quote_ok(quote: str, source: str) -> bool:
    """Numbers, negation and punctuation must survive unchanged."""
    return (isinstance(quote, str) and len(quote.strip()) >= 12 and quote in (source or "")
            and not re.search(r"\[[QP]\d+\]", quote))


# --------------------------------------------------------------- queries ----
def expand_queries(topic: str, mode: str = "references") -> list[str]:
    if not has_llm():
        return local_ai.expand_queries(topic, mode)
    if mode == "stance":
        prompt = (
            "You help search academic databases to evaluate a claim or statement. "
            "Rewrite the user's statement/keywords into 3 short academic search queries (3-8 words each): "
            "one general empirical query, one targeting supporting/positive effects, and one targeting "
            "null, negative, or contradictory findings so both sides are represented. "
            "Keep the user's language and add an English query if not in English. "
            "Do NOT include paper titles or author names. "
            'Respond as JSON: {"queries": ["..."]}\n\nStatement/Keywords: ' + topic
        )
        limit = 4
    elif mode == "deep":
        prompt = (
            "You help conduct a deep academic literature review. Break the user's topic into "
            "4 distinct, focused academic search queries (3-8 words each) covering: "
            "(1) core empirical studies, (2) systematic reviews or meta-analyses, "
            "(3) mechanisms or theoretical frameworks, and (4) limitations, debates, or edge cases. "
            "Keep the user's language and add an English query if not in English. "
            "Do NOT include paper titles or author names. "
            'Respond as JSON: {"queries": ["..."]}\n\nTopic: ' + topic
        )
        limit = 5
    else:
        prompt = (
            "You help search academic databases. Rewrite the user's research question into "
            "2-3 short keyword search queries (3-8 words each) that would find relevant peer-reviewed "
            "papers. Keep the user's language and also add an English query if the topic is not in "
            "English. Do NOT include paper titles or author names. "
            'Respond as JSON: {"queries": ["..."]}\n\nQuestion: ' + topic
        )
        limit = 4
    data = _json_call(prompt)
    qs = [q.strip() for q in (data or {}).get("queries", []) if isinstance(q, str) and q.strip()]
    if not qs and mode == "deep":
        qs = [f"{topic} systematic review", f"{topic} meta-analysis"]
    return list(dict.fromkeys([topic] + qs))[:limit]


def _clean_cites(text: str, valid_ids: set[str]) -> str:
    return re.sub(r"\[(P\d+)\]", lambda m: m.group(0) if m.group(1) in valid_ids else "", str(text or "")).strip()


# --------------------------------------------------------------- analyze ----
def analyze(
    question: str,
    papers: list[dict],
    columns: list[str],
    mode: str = "references",
    fulltexts: dict[str, str] | None = None,
) -> dict:
    """Returns {"is_yes_no", "summary", "report", "per_paper": {id: {...}}}."""
    # Always run fast local_ai first so discipline tags, per-paper explanations & extended synthesis are populated
    local_res = local_ai.analyze(question, papers, columns, mode, fulltexts=fulltexts)
    if not has_llm() or not papers:
        return local_res
    # Send top 20 papers to ChatGPT/Gemini for fluent synthesis, while preserving local metadata for all papers
    subset = papers[:20]
    catalog = "\n\n".join(
        f"[{p['id']}] {p['title']} ({p.get('year') or 'n.d.'}). Journal: {p.get('venue') or 'n/a'}.\n"
        f"Text: {((fulltexts or {}).get(p['id']) or p.get('abstract') or 'NO ABSTRACT AVAILABLE')[:1800]}"
        for p in subset
    )
    cols_spec = ", ".join(f'"{c}": {{"value": "...", "quote": "..."}}' for c in columns)

    mode_instructions = ""
    report_schema = ""
    if mode == "stance":
        mode_instructions = (
            "\nSPECIAL MODE — AGREE / DISAGREE EVALUATION:\n"
            "- Treat the user's input as a claim/statement to evaluate against the papers.\n"
            "- Set is_yes_no to true.\n"
            "- For every paper that addresses the claim, classify stance strictly as:\n"
            '  "yes" (agrees / supports the statement), "possibly" (mixed, conditional, or partial support),\n'
            '  "no" (disagrees / contradicts / finds no effect), or "na" (does not address the claim).\n'
            "- You MUST include a verbatim stance_quote from that paper's abstract proving its stance.\n"
            "- In summary, explicitly contrast what the agreeing papers find vs. the disagreeing/mixed papers.\n"
        )
    elif mode == "deep":
        mode_instructions = (
            "\nSPECIAL MODE — DEEP RESEARCH REPORT:\n"
            "- Produce a thorough, structured literature review in the \"report\" field.\n"
            "- Synthesize across multiple papers in every section, citing papers like [P1][P4].\n"
            "- Never invent findings or cite any paper not in the closed list.\n"
        )
        report_schema = (
            ',\n  "report": {'
            '"executive_summary": "1 concise paragraph answering the research topic with [P#] citations", '
            '"themes": [{"title": "Theme title", "body": "3-5 sentences synthesizing evidence with [P#] citations"}], '
            '"agreements_and_debates": "Where the papers agree and where they conflict or show mixed results, with [P#]", '
            '"evidence_quality": "Assessment of study designs, sample sizes, and methodological strength across the papers, with [P#]", '
            '"gaps_and_limitations": "Key limitations and unanswered questions directly noted in the abstracts, with [P#]", '
            '"conclusion": "2-3 sentence grounded takeaway with [P#]"}'
        )

    data = _json_call(f"""You are a rigorous research assistant. Below is a CLOSED list of papers
retrieved from scholarly databases. Strict rules:
1. Refer ONLY to papers in this list, by ID, e.g. [P2]. Never mention any other paper or author.
2. Use ONLY the title and abstract given. Do not use outside knowledge.
3. Every "quote" must be copied VERBATIM (exact contiguous words) from that paper's abstract or title.
   If the information is not in the abstract, set value to "Not reported" and quote to "".
4. "stance" answers whether the paper agrees with the user's question/statement: "yes", "possibly", "no", or "na".
5. relevance: 0 (unrelated) to 10 (directly addresses the input).{mode_instructions}

Input: {question}

Papers:
{catalog}

Respond as JSON:
{{"is_yes_no": true/false,
  "headline": "Short crisp editorial headline (6-12 words)",
  "lead": "1-2 sentence bold takeaway summarizing the main answer with [P#] citations",
  "summary": "4-6 sentence synthesis citing papers like [P1][P3]",
  "sections": [{{"heading": "Short section title", "body": "3-4 sentences synthesizing evidence with [P#] citations"}}],
  "papers": [{{"id": "P1", "relevance": 0-10, "takeaway": "one-sentence main finding",
              "stance": "yes|possibly|no|na", "stance_quote": "verbatim sentence",
              "columns": {{{cols_spec}}}}}]{report_schema}}}""") or {}

    by_id = {p["id"]: p for p in subset}
    valid_ids = set(by_id)
    per: dict[str, dict] = {}
    for item in data.get("papers") or []:
        pid = item.get("id")
        if pid not in by_id:
            continue          # model referred to a paper we never gave it
        src = f"{by_id[pid]['title']}\n{by_id[pid].get('abstract') or ''}"
        src += "\n" + ((fulltexts or {}).get(pid) or "")
        stance = item.get("stance") if item.get("stance") in ("yes", "possibly", "no") else "na"
        squote = item.get("stance_quote") or ""
        if stance != "na" and not quote_ok(squote, src):
            stance, squote = "na", ""
        cols = {}
        for c in columns:
            cell = (item.get("columns") or {}).get(c) or {}
            val, q = str(cell.get("value") or "").strip(), str(cell.get("quote") or "").strip()
            if not val or val.lower().startswith("not reported"):
                cols[c] = {"value": "Not reported in abstract", "quote": "", "status": "absent"}
            elif quote_ok(q, src) and val.casefold() in q.casefold():
                cols[c] = {"value": val, "quote": q, "status": "verified"}
            elif local_res["per_paper"].get(pid, {}).get("columns", {}).get(c, {}).get("status") == "verified":
                cols[c] = local_res["per_paper"][pid]["columns"][c]
            else:
                cols[c] = {"value": "", "quote": "", "status": "removed"}
        try:
            rel = max(0, min(10, int(item.get("relevance", 5))))
        except (TypeError, ValueError):
            rel = 5
        per[pid] = {"relevance": rel, "takeaway": str(item.get("takeaway") or "")[:400],
                    "stance": stance, "stance_quote": squote, "columns": cols}

    summary = _clean_cites(data.get("summary") or "", valid_ids)
    headline = _clean_cites(data.get("headline") or "", valid_ids)
    lead = _clean_cites(data.get("lead") or "", valid_ids)
    sections = []
    for s in data.get("sections") or []:
        if isinstance(s, dict) and (s.get("heading") or s.get("body")):
            sections.append({
                "heading": str(s.get("heading") or "").strip(),
                "body": _clean_cites(s.get("body") or "", valid_ids),
            })
    report = None
    if mode == "deep" and isinstance(data.get("report"), dict):
        rep = data["report"]
        themes = []
        for t in rep.get("themes") or []:
            if isinstance(t, dict) and (t.get("title") or t.get("body")):
                themes.append({
                    "title": str(t.get("title") or "").strip(),
                    "body": _clean_cites(t.get("body") or "", valid_ids),
                })
        report = {
            "executive_summary": _clean_cites(rep.get("executive_summary") or "", valid_ids),
            "themes": themes,
            "agreements_and_debates": _clean_cites(rep.get("agreements_and_debates") or "", valid_ids),
            "evidence_quality": _clean_cites(rep.get("evidence_quality") or "", valid_ids),
            "gaps_and_limitations": _clean_cites(rep.get("gaps_and_limitations") or "", valid_ids),
            "conclusion": _clean_cites(rep.get("conclusion") or "", valid_ids),
        }
    # Merge LLM per-paper results onto local_res so fields/explanations/remaining papers stay intact
    merged_per = dict(local_res["per_paper"])
    for pid, vals in per.items():
        base = dict(merged_per.get(pid) or {})
        base.update(vals)
        merged_per[pid] = base

    return {
        "is_yes_no": True if mode == "stance" else bool(data.get("is_yes_no")),
        "headline": headline or local_res["headline"],
        "lead": lead or local_res["lead"],
        "summary": summary or local_res["summary"],
        "sections": sections or local_res["sections"],
        "extended": local_res.get("extended") or [],
        "fields": local_res.get("fields") or [],
        "contributions": local_res.get("contributions") or {},
        "report": report or local_res.get("report"),
        "per_paper": merged_per,
    }


# ------------------------------------------------------------- ask paper ----
def ask_paper(paper: dict, text: str, text_source: str, question: str, history: list[dict]) -> dict:
    if not has_llm():
        return local_ai.ask_paper(paper, text, text_source, question, history)
    hist = "\n".join(f"{h.get('role', 'user').upper()}: {str(h.get('text', ''))[:1000]}"
                     for h in history[-8:])
    try:
        data = _json_call(f"""You are having a helpful, in-depth academic conversation about ONE research paper using ONLY the text below ({text_source}).
Strict rules:
- NEVER invent facts or use outside knowledge. If the paper does not mention something, say so plainly.
- Give a thorough, natural, multi-paragraph conversational answer that directly addresses the user's question.
- Explicitly mention which section of the paper each point comes from (e.g., **📍 Section: Results**) and cite verbatim supporting quotes as [Q1], [Q2], etc.
- Every quote in "quotes" MUST be copied VERBATIM from the text below.
- Suggest 3 helpful follow-up questions the user could ask next about this paper.

Paper: {paper.get('title')} ({paper.get('year')}), {paper.get('venue') or ''}

--- TEXT START ---
{text[:90000]}
--- TEXT END ---

Conversation so far:
{hist}

USER: {question}

Respond as JSON: {{"answer": "detailed conversational answer citing sections and [Q1]...", "quotes": ["verbatim quote 1", "..."], "followups": ["follow-up 1", "follow-up 2", "follow-up 3"]}}""") or {}
    except Exception:
        return local_ai.ask_paper(paper, text, text_source, question, history)
    answer = str(data.get("answer") or "")
    if not answer.strip():
        return local_ai.ask_paper(paper, text, text_source, question, history)
    quotes = [str(q) for q in data.get("quotes") or []]
    kept, mapping = [], {}
    for i, q in enumerate(quotes, 1):
        if quote_ok(q, text):
            kept.append(q)
            mapping[f"Q{i}"] = f"Q{len(kept)}"
    cited = set(re.findall(r"\[(Q\d+)\]",answer))
    if not cited or not cited.issubset(mapping) or len(kept) != len(quotes) or re.search(r"\[P\d+\]",answer):
        # Do not silently remove a bad citation and leave the claim behind.
        fallback = local_ai.ask_paper(paper, text, text_source, question, history)
        fallback["removed"] += len(quotes)-len(kept)
        return fallback
    answer = re.sub(r"\[(Q\d+)\]", lambda m: f"[{mapping[m.group(1)]}]" if m.group(1) in mapping else "", answer)
    followups = [str(f).strip() for f in (data.get("followups") or []) if isinstance(f, str) and f.strip()][:3]
    return {"answer": answer.strip(), "quotes": kept, "removed": len(quotes) - len(kept), "followups": followups}
