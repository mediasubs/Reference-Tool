"""Built-in specialized Academic Reference AI (100% local, zero API key, zero hallucination).

Designed specifically for scholarly retrieval, stance detection, structured extraction,
multi-paper synthesis, and paper Q&A using BM25 information retrieval, academic NLP
patterns, and extractive multi-document synthesis.

Every quote, takeaway, stance, and finding comes verbatim from the retrieved papers.
"""
from __future__ import annotations

import math
import re
from collections import Counter
import json
from pathlib import Path

from scale_corpus import glossary
from hard_training import focus
from train_ai import normalize_qa, PURPOSE, NULL_CLAIM, RESTRICTED, MODEL_PATH, QA_SIGNALS, predict as _ml_predict

_BUNDLE: dict | None = None
_BUNDLE_MTIME: float = 0.0


def _get_bundle() -> dict:
    global _BUNDLE, _BUNDLE_MTIME
    if MODEL_PATH.exists():
        mt = MODEL_PATH.stat().st_mtime
        if _BUNDLE is None or mt != _BUNDLE_MTIME:
            try:
                _BUNDLE = json.loads(MODEL_PATH.read_text())
                _BUNDLE_MTIME = mt
            except (json.JSONDecodeError, OSError):
                _BUNDLE = {}
    return _BUNDLE or {}


def _get_model(kind: str = "stance") -> dict | None:
    return (_get_bundle().get("models") or {}).get(kind)


def model_metrics() -> dict:
    return _get_bundle().get("metrics") or {}

STOPWORDS = {
    # English
    "the", "and", "for", "with", "from", "that", "this", "into", "over", "under", "about",
    "between", "their", "there", "what", "which", "when", "where", "does", "have", "has",
    "had", "are", "was", "were", "will", "can", "how", "why", "who", "not", "but", "its",
    "our", "your", "they", "them", "these", "those", "been", "being", "than", "then",
    "also", "more", "most", "such", "only", "both", "each", "other", "some", "very",
    "influence", "affect", "effect", "effects", "impact", "impacts", "relationship",
    "study", "studies", "research", "paper", "article", "using", "based", "analysis",
    # Indonesian / Malay
    "dan", "yang", "pada", "untuk", "dengan", "dari", "atau", "dalam", "oleh", "sebagai",
    "adalah", "ini", "itu", "tidak", "ada", "akan", "juga", "bagi", "bisa", "dapat",
    "bagaimana", "apakah", "pengaruh", "terhadap", "penelitian", "analisis", "kajian",
    "tersebut", "antara", "serta", "telah", "secara", "melalui", "bahwa", "karena",
    # Spanish / Portuguese
    "los", "las", "del", "una", "uno", "para", "con", "por", "como", "entre", "sobre",
    "este", "esta", "estos", "estas", "son", "fue", "fueron", "puede", "pueden", "estudio",
    "análisis", "investigación", "efecto", "efectos", "impacto", "relación", "cómo",
    "dos", "das", "com", "uma", "pesquisa", "análise", "estudo", "efeito", "sobre", "não",
    # French
    "les", "des", "une", "dans", "pour", "avec", "par", "sur", "est", "sont", "cette",
    "étude", "analyse", "recherche", "effet", "effets", "comment", "entre", "plus",
    # German
    "der", "die", "das", "und", "für", "mit", "von", "auf", "eine", "einer", "eines",
    "ist", "sind", "wird", "werden", "durch", "über", "zwischen", "studie", "analyse",
    "forschung", "wirkung", "einfluss", "wie",
}

QUESTION_LEAD = re.compile(
    r"^(how\s+does|how\s+do|does|do|is|are|can|what\s+is\s+the\s+effect\s+of|"
    r"what\s+is\s+the\s+impact\s+of|what\s+are\s+the\s+effects\s+of|why\s+does|"
    r"apakah|bagaimana\s+pengaruh|bagaimana|pengaruh|"
    r"cómo\s+influye|cómo\s+afecta|cuál\s+es\s+el\s+efecto\s+de|como\s+influencia|"
    r"comment\s+influence|quel\s+est\s+l['’]effet\s+de|"
    r"wie\s+beeinflusst|welchen\s+einfluss\s+hat)\s+",
    re.I,
)

# Bilingual academic bridge across ALL 10 disciplines
BILINGUAL_BRIDGE = [
    # Education & Psychology
    ("pendidikan karakter", "character education"),
    ("sekolah dasar", "elementary school"),
    ("pembelajaran", "learning"),
    ("mahasiswa", "university students"),
    ("siswa", "students"),
    ("guru", "teachers"),
    ("kelelahan kerja", "burnout"),
    ("kesehatan mental", "mental health"),
    # Medicine & Biology
    ("perawat", "nurses"),
    ("rumah sakit", "hospital"),
    ("hipertensi", "hypertension"),
    ("kanker", "cancer"),
    ("mikrobioma", "microbiome"),
    ("rekayasa genetika", "genetic engineering"),
    # CS, Engineering & Physics
    ("kecerdasan buatan", "artificial intelligence"),
    ("pembelajaran mesin", "machine learning"),
    ("keamanan siber", "cybersecurity"),
    ("energi terbarukan", "renewable energy"),
    ("baterai litium", "lithium battery"),
    ("sel surya", "solar cell"),
    # Environment, Law & Business
    ("perubahan iklim", "climate change"),
    ("mikroplastik", "microplastics"),
    ("lingkungan", "environment"),
    ("keberlanjutan", "sustainability"),
    ("hukum konstitusi", "constitutional law"),
    ("kebijakan publik", "public policy"),
    ("kemiskinan", "poverty"),
    ("kinerja keuangan", "financial performance"),
    ("kinerja perusahaan", "firm performance"),
    ("ekonomi", "economy"),
    # Spanish / French / German
    ("rendimiento financiero", "financial performance"),
    ("desempenho financeiro", "financial performance"),
    ("performance financière", "financial performance"),
    ("finanzielle leistung", "financial performance"),
    ("cambio climático", "climate change"),
    ("salud mental", "mental health"),
    ("santé mentale", "mental health"),
    ("inteligencia artificial", "artificial intelligence"),
    ("educación", "education"),
    ("éducation", "education"),
    ("bildung", "education"),
]

STUDY_PATTERNS = [
    ("Meta-Analysis", r"\b(meta-?analys[ie]s|meta-?an[aá]lisis|m[eé]ta-?analyse|meta-?analisis|pooled\s+analysis)\b|荟萃分析|メタ分析"),
    ("Systematic Review", r"\b(systematic\s+(literature\s+)?review|prisma|scoping\s+review|revisi[oó]n\s+sistem[aá]tica|revue\s+syst[eé]matique|systematische\s+[uü]bersicht|tinjauan\s+sistematis|kajian\s+sistematis)\b|系统综述|システマティックレビュー"),
    ("Literature Review", r"\b(literature\s+review|narrative\s+review|bibliometric|umbrella\s+review|tinjauan\s+pustaka|studi\s+literatur|revisi[oó]n\s+de\s+la\s+literatura|revue\s+de\s+la\s+litt[eé]rature|literatur[uü]bersicht)\b|文献综述"),
    ("Randomized Controlled Trial", r"\b(randomi[sz]ed\s+controlled\s+trial|rct\b|randomi[sz]ed\s+trial|ensayo\s+cl[ií]nico\s+aleatorizado|essai\s+contr[oô]l[eé]\s+randomis[eé]|uji\s+coba\s+terkontrol\s+acak)\b|随机对照试验"),
    ("Longitudinal / Panel Study", r"\b(longitudinal|panel\s+data|cohort\s+study|panel\s+study|fixed[\s-]effects|data\s+panel|estudio\s+longitudinal|datos\s+de\s+panel|[eé]tude\s+longitudinale|l[aä]ngsschnittstudie|paneldaten)\b|面板数据|纵向研究"),
    ("Experimental Study", r"\b(quasi-?experiment|experimental\s+(study|design)|pretest[\s-]posttest|eksperimen|cuasi-?experimental|exp[eé]rimental|experimentelle\s+studie)\b|实验研究"),
    ("Cross-Sectional / Survey", r"\b(cross-?sectional|survey\s+(of|study|data)|questionnaire|kuesioner|survei|transversal|encuesta|enqu[eê]te|querschnittstudie|umfrage)\b|横断面|问卷调查"),
    ("Qualitative / Case Study", r"\b(qualitative|case\s+study|interview|ethnograph|phenomenolog|kualitatif|studi\s+kasus|cualitativ[oa]|estudio\s+de\s+caso|[eé]tude\s+de\s+cas|qualitativ|fallstudie)\b|定性研究|案例研究"),
]

SAMPLE_RE = re.compile(
    r"(\bn\s*=\s*[\d,.]+|\b[\d,.]+\s+(participants|adolescents|volunteers|households|patients|nurses|students|firms|companies|"
    r"schools|respondents|studies|articles|papers|observations|employees|teachers|adults|"
    r"children|samples|hospitals|banks|siswa|guru|responden|perusahaan|sampel|mahasiswa|pasien|"
    r"participantes|pacientes|estudiantes|empresas|estudios|encuestados|"
    r"participants|entreprises|[eé]tudiants|[eé]tudes|"
    r"teilnehmer|unternehmen|studien|patienten|sch[uü]ler)\b)",
    re.I,
)

METHOD_RE = re.compile(
    r"\b(regression|sem\b|structural\s+equation|anova|t-?test|chi-?square|ols\b|gmm\b|"
    r"panel\s+data|random\s+forest|machine\s+learning|prisma|survey|questionnaire|"
    r"interview|focus\s+group|content\s+analysis|thematic\s+analysis|meta-?analysis|"
    r"longitudinal|cross-?sectional|quasi-?experiment|metode|kuantitatif|kualitatif|"
    r"regresi|wawancara|observasi|angket|regresi[oó]n|encuesta|entrevista|cuantitativ|"
    r"r[eé]gression|enqu[eê]te|entretien|methode|regression|befragung|umfrage)\b|回归|问卷|实证|分析方法",
    re.I,
)

FINDING_RE = re.compile(
    r"\b(results?\s+(show|indicate|reveal|demonstrate|suggest|confirm|found)|"
    r"findings?\s+(show|indicate|reveal|demonstrate|suggest|confirm)|"
    r"we\s+find|this\s+study\s+found|conclude|conclusion|evidence\s+shows|"
    r"significantly|positively\s+associated|negatively\s+associated|no\s+significant|"
    r"hasil\s+(penelitian|menunjukkan)|menunjukkan\s+bahwa|berpengaruh|disimpulkan|"
    r"los\s+resultados\s+(muestran|indican|revelan|confirman|sugieren)|se\s+encontr[oó]|concluye|"
    r"les\s+r[eé]sultats\s+(montrent|indiquent|r[eé]v[eè]lent|confirment)|nous\s+constatons|"
    r"die\s+ergebnisse\s+(zeigen|deuten|belegen|best[aä]tigen)|signifikant|"
    r"os\s+resultados\s+(mostram|indicam|revelam|confirmam)|conclui-se)\b|"
    r"结果表明|研究发现|显著|正相关|负相关|結果から|明らかに|أظهرت\s+النتائج|توصّ?لت\s+الدراسة",
    re.I,
)

LIMITATION_RE = re.compile(
    r"\b(limitation|limitations|future\s+research|further\s+research|further\s+stud|"
    r"small\s+sample|caution|under-?explored|gap|remains\s+unclear|inconclusive|"
    r"heterogeneity|bias|keterbatasan|penelitian\s+selanjutnya|"
    r"limitaci[oó]n|limitaciones|futuras\s+investigaciones|"
    r"limites|recherches\s+futures|einschr[aä]nkungen|zuk[uü]nftige\s+forschung|"
    r"limita[cç][oõ]es|pesquisas\s+futuras)\b|局限|未来研究|今後の課題",
    re.I,
)

POS_STANCE_RE = re.compile(
    r"\b(positively\s+(associated|correlated|related|affects?|influences?|impacts?)|"
    r"positive\s+(effect|impact|association|relationship|correlation|link)|"
    r"significantly\s+(improv|increas|enhanc|reduc|decreas|lower|boost|support|predict)|"
    r"supports?\s+the|confirms?\s+the|effective\s+(in|at|for)|beneficial|favorable|"
    r"strong\s+evidence|consistent\s+with|"
    r"berpengaruh\s+positif|berpengaruh\s+signifikan|meningkatkan|efektif\s+dalam|berdampak\s+positif|"
    r"efecto\s+positivo|impacto\s+positivo|asociaci[oó]n\s+positiva|influye\s+positivamente|significativamente\s+positiv|"
    r"effet\s+positif|impact\s+positif|association\s+positive|am[eé]liore\s+significativement|"
    r"positiven?\s+(einfluss|effekt|zusammenhang|wirkung)|signifikant\s+positiv|"
    r"efeito\s+positivo|impacto\s+positivo|rela[cç][aã]o\s+positiva)\b|"
    r"显著正|正相关|积极影响|有效提升|促進|正の影響|تأثير\s+إيجابي|علاقة\s+إيجابية",
    re.I,
)

NEG_STANCE_RE = re.compile(
    r"\b(no\s+significant\s+(effect|impact|difference|association|relationship|correlation)|"
    r"not\s+significantly\s+(associated|related|correlated|affect|improve|reduce)|"
    r"no\s+(evidence|effect|relationship|association|impact)\s+(was\s+found|between|of)|"
    r"negatively\s+(associated|correlated|affects?|influences?|impacts?)|"
    r"negative\s+(effect|impact|association|relationship)|"
    r"contradict|refute|failed\s+to\s+find|ineffective|insignificant|null\s+effect|"
    r"tidak\s+berpengaruh|tidak\s+signifikan|berpengaruh\s+negatif|tidak\s+efektif|"
    r"no\s+tuvo\s+efecto|sin\s+efecto\s+significativo|efecto\s+negativo|no\s+significativ|"
    r"aucun\s+effet\s+significatif|effet\s+n[eé]gatif|non\s+significatif|"
    r"kein\s+signifikanter\s+(einfluss|effekt)|negativen?\s+(einfluss|effekt)|nicht\s+signifikant|"
    r"sem\s+efeito\s+significativo|efeito\s+negativo|n[aã]o\s+significativ)\b|"
    r"无显著|没有显著|负相关|负面影响|有意な差はない|لا\s+يوجد\s+تأثير|تأثير\s+سلبي",
    re.I,
)

MIXED_STANCE_RE = re.compile(
    r"\b(mixed\s+(results?|findings?|evidence)|partially|conditional|depends?\s+on|"
    r"varies\s+(by|across|with)|moderated\s+by|mediated\s+by|non-?linear|u-?shaped|"
    r"inconclusive|limited\s+evidence|only\s+(for|in|when)|ambiguous|heterogeneous|"
    r"sebagian|tergantung\s+pada|bervariasi|hasil\s+yang\s+beragam|"
    r"resultados\s+mixtos|parcialmente|depende\s+de|no\s+concluyente|"
    r"r[eé]sultats\s+mitig[eé]s|partiellement|d[eé]pend\s+de|"
    r"gemischte\s+ergebnisse|teilweise|h[aä]ngt\s+ab|uneinheitlich|"
    r"resultados\s+mistos|parcialmente|depende\s+de)\b|"
    r"结果不一|混合|取决于|非线性|部分支持|混在|نتائج\s+متباينة",
    re.I,
)

NEG_QUERY_RE = re.compile(r"\b(reduc|decreas|lower|prevent|mitigat|harm|worsen|negativ|menurunkan|mengurangi)\w*", re.I)


# --------------------------------------------------------------- helpers ----
CJK_RE = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af]+")


def _tokens(text: str) -> list[str]:
    """Unicode-aware tokenizer supporting Latin, diacritics, Arabic, Cyrillic, and CJK bigrams."""
    low = (text or "").lower()
    words = [w for w in re.findall(r"[^\W\d_]{3,}|\d{4}", low, flags=re.U) if w not in STOPWORDS]
    # Add CJK character bigrams so Chinese/Japanese/Korean BM25 matching works without a segmenter
    for seg in CJK_RE.findall(low):
        if len(seg) <= 2:
            words.append(seg)
        else:
            words.extend(seg[i:i + 2] for i in range(len(seg) - 1))
    return words


def _sentences(text: str) -> list[str]:
    text = re.sub(r"\s+", " ", (text or "")).strip()
    if not text:
        return []
    # Protect decimals (0.05) and common academic abbreviations (et al., e.g., i.e., Fig., p.)
    protected = re.sub(r"(?<=\d)\.(?=\d)", "·", text)
    protected = re.sub(r"\b(et\s+al|e\.g|i\.e|vs|Dr|Prof|Fig|Eq|No|Vol|pp|p)\.", r"\1·", protected, flags=re.I)
    parts = re.split(r"(?<=[.!?])(?:\s+|$)|(?<=[。！？؟])\s*", protected)
    return [s.replace("·", ".").strip() for s in parts if len(s.strip()) >= 18]


def _bm25_scores(query: str, docs: list[str], k1: float = 1.5, b: float = 0.75) -> list[float]:
    q_terms = _tokens(query)
    if not q_terms or not docs:
        return [0.0] * len(docs)
    tok_docs = [_tokens(d) for d in docs]
    N = len(tok_docs)
    avgdl = sum(len(d) for d in tok_docs) / max(N, 1)
    df = Counter()
    for d in tok_docs:
        for w in set(d):
            df[w] += 1
    scores = []
    for d in tok_docs:
        tf = Counter(d)
        dl = len(d) or 1
        s = 0.0
        for w in q_terms:
            if w not in tf:
                continue
            idf = math.log(1 + (N - df[w] + 0.5) / (df[w] + 0.5))
            s += idf * (tf[w] * (k1 + 1)) / (tf[w] + k1 * (1 - b + b * dl / max(avgdl, 1)))
        scores.append(s)
    return scores


# Longest matches first, so "pembelajaran mesin" is not translated as
# separate words. Replace once only, never a substring within another word.
_TERM_MAP = {src.casefold(): dst.casefold() for src,dst in BILINGUAL_BRIDGE}
_REVERSE_MAP = {dst.casefold(): src.casefold() for src,dst in BILINGUAL_BRIDGE[:16]}
for _pairs in glossary().values():
    for _en,_id in _pairs:
        _TERM_MAP[_id.casefold()] = _en.casefold()
        _REVERSE_MAP[_en.casefold()] = _id.casefold()


def _term_pattern(mapping):
    return re.compile(r"(?<!\w)(?:" + "|".join(map(re.escape, sorted(mapping,key=len,reverse=True))) + r")(?!\w)", re.I)


_TO_EN = _term_pattern(_TERM_MAP)
_FROM_EN = _term_pattern(_REVERSE_MAP)


def _bridge_query(text: str) -> str | None:
    low = text.casefold()
    for rx, mapping in ((_TO_EN, _TERM_MAP), (_FROM_EN, _REVERSE_MAP)):
        result = rx.sub(lambda m: mapping.get(m[0],m[0]), low)
        if result != low:
            return result.strip()
    return None


def _bridge_terms(text):
    # Add the alternate topic only to query scoring, never to quoted text.
    return " ".join(mapping[m[0].casefold()] for rx,mapping in
                    ((_TO_EN, _TERM_MAP), (_FROM_EN, _REVERSE_MAP))
                    for m in rx.finditer(text) if m[0].casefold() in mapping)


# --------------------------------------------------------------- queries ----
def expand_queries(topic: str, mode: str = "references") -> list[str]:
    clean = QUESTION_LEAD.sub("", topic.strip()).strip(" ?.!\"'？。")
    core_words = _tokens(clean)
    core = " ".join(core_words[:7]) if len(core_words) >= 2 else clean
    qs = [core or topic.strip()]
    if bridged := _bridge_query(clean):
        qs.append(bridged)
    if mode == "stance":
        qs.append(f"{core} negative OR mixed OR no effect")
    elif mode == "explain":
        qs.append(f"{core} mechanism OR review")
    elif mode == "deep":
        qs.append(f"{core} systematic review")
        qs.append(f"{core} meta-analysis")
    limit = 3 if mode == "deep" else 2
    return list(dict.fromkeys(q for q in qs if len(q) >= 3))[:limit]


# ------------------------------------------------------- paper analysis ----
def _finding_sentences(sents: list[str], query: str, limit: int = 2) -> list[str]:
    """Return verbatim sentences that report empirical findings matching the query (powered by trained finding_model)."""
    if not sents:
        return []
    bm = _bm25_scores(query, sents)
    q_terms = set(_tokens(query))
    f_model = _get_model("finding")
    n = len(sents)
    scored = []
    for i, s in enumerate(sents):
        if PURPOSE.search(s) or re.search(r"\b(?:we hypothesi[sz]e|aims? to|we will)\b",s,re.I):
            continue
        overlap = len(q_terms & set(_tokens(s)))
        rule_finding = bool(FINDING_RE.search(s) or POS_STANCE_RE.search(s) or NEG_STANCE_RE.search(s) or MIXED_STANCE_RE.search(s))
        ml_finding = 0.0
        if f_model:
            lbl, probs = _ml_predict(f_model, s, kind="finding")
            ml_finding = probs.get("finding", 0.0)
            if lbl in ("method", "background", "limitation") and probs.get(lbl, 0) >= 0.75 and not rule_finding:
                continue
        if not (rule_finding or ml_finding >= 0.55):
            continue
        if q_terms and overlap == 0 and bm[i] <= 0:
            continue
        sc = bm[i] * 2.0 + overlap * 0.8 + ml_finding * 2.8 + (1.2 if i >= n // 2 else 0.0)
        scored.append((sc, i, s))
    if not scored:
        return []
    scored.sort(key=lambda x: -x[0])
    chosen = sorted(scored[:limit], key=lambda x: x[1])
    return [s for _, _, s in chosen]


def _best_sentence(sents: list[str], query: str, pattern: re.Pattern | None = None, prefer_end: bool = False) -> str:
    if not sents:
        return ""
    bm = _bm25_scores(query, sents)
    best_s, best_sc = "", -1.0
    n = len(sents)
    for i, s in enumerate(sents):
        sc = bm[i] * 1.5
        if pattern and pattern.search(s):
            sc += 3.5
        if prefer_end and i >= n // 2:
            sc += 0.8
        if sc > best_sc:
            best_sc, best_s = sc, s
    return best_s


_UP = re.compile(r"\b(?:improv\w*|increas\w*|rais\w*|enhanc\w*|boost\w*|higher|rose|gains?|positiv\w*|meningkat\w*|kenaikan|naik|positif)\b", re.I)
_DOWN = re.compile(r"\b(?:reduc\w*|decreas\w*|lower\w*|declin\w*|drop(?:ped|s)?|fell|negativ\w*|menurun\w*|mengurangi|berkurang|negatif)\b", re.I)
_NULL = re.compile(r"\b(?:did not|does not|was not|were not|no (?:statistically )?(?:significant|difference|effect|evidence)|not associated|failed to|tidak (?:ada|berpengaruh|signifikan|meningkatkan|menurunkan|terkait))\b", re.I)
_SPECULATIVE = re.compile(r"\b(?:hypothesiz\w*|hypothesis|we (?:will|plan|aim)|may|might|could|whether|apakah|bertujuan|diharapkan)\b",re.I)
_STANCE_SKIP = {"study","studies","effect","influence","difference","effects","association","significant","positive","negative","between","associated","related","compared","does","affects","results","effective","evidence","relationship","significantly","berpengaruh","hubungan","signifikan","penelitian","menyebabkan","terkait","memengaruhi"}


def _stance_topics(question):
    def content(q):
        return set(_tokens(_UP.sub(" ",_DOWN.sub(" ",q)))) - _STANCE_SKIP
    return [t for t in (content(question),content(_bridge_query(question) or "")) if t]


def _relevant_claim(topics, sentence):
    if not topics:
        return False
    words = set(_tokens(sentence))
    return any(len(t & words) >= min(len(t),max(2,math.ceil(len(t)*0.6))) for t in topics)


def _classify_stance(question: str, sents: list[str]) -> tuple[str, str]:
    if not sents:
        return "na", ""
    q_terms = set(_tokens(question))
    topics = _stance_topics(question)
    q_up, q_down = bool(_UP.search(question)), bool(_DOWN.search(question))
    directed = q_up != q_down
    model = _get_model("stance")
    best_stance, best_quote, best_score = "na", "", 0.0

    for i, s in enumerate(sents):
        if len(s) < 12:
            continue
        overlap = len(q_terms & set(_tokens(s)))
        claim = focus(s)
        if not _relevant_claim(topics,claim):
            continue
        if _SPECULATIVE.search(claim) and not re.search(r"\b(?:observed|found|showed|estimated|menunjukkan)\b",claim,re.I):
            continue
        if PURPOSE.search(claim) and not re.search(r"\b(found|showed|menunjukkan)\b", claim, re.I):
            continue
        pos = len(POS_STANCE_RE.findall(claim))
        neg = len(NEG_STANCE_RE.findall(claim))
        mix = len(MIXED_STANCE_RE.findall(claim))
        if NULL_CLAIM.search(claim):
            pos, neg = 0, max(neg, 1)
        if RESTRICTED.search(claim):
            mix += 3

        ml_label, ml_probs = _ml_predict(model, s, kind="stance") if model else ("neutral", {"yes": 0, "possibly": 0, "no": 0, "neutral": 1})
        ml_conf = ml_probs.get(ml_label, 0.0)

        if not (pos or neg or mix or _NULL.search(claim) or _UP.search(claim) or _DOWN.search(claim)) and (ml_label == "neutral" or ml_conf < 0.65):
            continue
        # Compare the sign of a reported change to the question. A reduction
        # can support a reduction claim or contradict an increase claim.
        up, down = bool(_UP.search(claim)), bool(_DOWN.search(claim))
        if not (pos or neg or mix or up or down or _NULL.search(claim)):
            continue

        end_bonus = 0.5 if i >= len(sents) // 2 else 0.0
        pos_weight = pos + ml_probs.get("yes", 0) * 2.5 + end_bonus + overlap * 0.4
        neg_weight = neg + ml_probs.get("no", 0) * 2.5 + end_bonus + overlap * 0.4
        mix_weight = mix + ml_probs.get("possibly", 0) * 2.5 + (0.4 if (pos and neg) else 0) + end_bonus + overlap * 0.4

        if (pos and neg) or (mix_weight >= pos_weight and mix_weight >= neg_weight and (mix or ml_probs.get("possibly", 0) >= 0.55)):
            st, sc = "possibly", mix_weight + 1.0
        elif pos_weight >= neg_weight:
            st, sc = "yes", pos_weight + 1.0
        else:
            st, sc = "no", neg_weight + 1.0

        if mix or (up and down):
            st = "possibly"
        elif _NULL.search(claim):
            st = "no"
        elif directed and up != down:
            st = "yes" if q_up == up else "no"
        if sc > best_score:
            best_stance, best_quote, best_score = st, s, sc

    return best_stance, best_quote


COUNTRY_RE = re.compile(
    r"\b(indonesia|united\s+states|usa|u\.s\.|china|chinese|uk|united\s+kingdom|europe|european|"
    r"germany|france|spain|italy|japan|korea|india|brazil|australia|canada|malaysia|singapore|"
    r"thailand|vietnam|philippines|netherlands|sweden|switzerland|turkey|saudi\s+arabia|"
    r"south\s+africa|nigeria|mexico|global|international|developing\s+countries|emerging\s+markets)\b",
    re.I,
)


STATISTICS = [
    (re.compile(r"\bp[ -]?values?\b|nilai p"), re.compile(r"\bp\s*(?:[<=>≤≥]|&lt;)\s*0?[.,]\d+",re.I)),
    (re.compile(r"confidence interval|\bci\b|interval kepercayaan"), re.compile(
        r"(?:\d+(?:\.\d+)?%\s*)?(?:CI|confidence interval)\s*[:,=]?\s*[\[(]?\s*[-−]?\d*\.?(?:\d+)\s*(?:to|,|–|−|-)\s*[-−]?\d*\.?\d+[\])]?",re.I)),
    (re.compile(r"effect size|odds ratio|hazard ratio|relative risk|ukuran efek"), re.compile(
        r"\b(?:effect size|Cohen[’']?s d|Hedges[’']? g|odds ratio|hazard ratio|relative risk|OR|HR|RR)\s*(?:of|was|=|:)\s*[-−]?\d*\.?\d+",re.I)),
]


def _extract_columns(paper: dict, sents: list[str], columns: list[str], question: str, raw_text: str = "") -> dict:
    title = paper.get("title") or ""
    full_text = raw_text or (paper.get("abstract") or "")
    section_map = {s:sec for sec,s in _parse_paper_sections(full_text)} if raw_text else {}
    sents = [s for s in sents if s in full_text and not re.search(r"\[[PQ]\d+\]", s)]
    scope_miss = "Not reported in full text" if raw_text else "Not reported in abstract"
    out = {}
    for col in columns:
        cl = col.lower()
        numeric_role = next((rx for name,rx in STATISTICS if name.search(cl)), None)
        if numeric_role:
            typed = re.search(r"odds ratio|hazard ratio|relative risk",cl)
            restrict = {"odds ratio": r"odds ratio|OR", "hazard ratio": r"hazard ratio|HR",
                        "relative risk": r"relative risk|RR"}.get(typed[0] if typed else "")
            match = next(((s, m[0]) for s in sents for m in numeric_role.finditer(s)
                          if not restrict or re.match(restrict,m[0],re.I)), None)
            out[col] = ({"value":match[1], "quote":match[0], "status":"verified"} if match else
                        {"value":scope_miss, "quote":"", "status":"absent"})
        elif re.search(r"\b(?:design|study type|type of study|jenis penelitian)\b", cl):
            found = None
            for label, pat in STUDY_PATTERNS:
                rx = re.compile(pat, re.I)
                q = next((s for s in [title, *sents] if rx.search(s) and not re.search(r"\b(?:previous|prior|earlier|not a)\b", s, re.I)), "")
                if q:
                    found = (label, q)
                    break
            if found:
                out[col] = {"value": found[0], "quote": found[1], "status": "verified"}
            else:
                out[col] = {"value": scope_miss, "quote": "", "status": "absent"}
        elif re.search(r"population|sample|participants?|sampel|responden", cl):
            hit = next((s for s in sents if SAMPLE_RE.search(s)), "")
            if hit:
                m = SAMPLE_RE.search(hit)
                val = m.group(1) if m else hit[:90]
                out[col] = {"value": val, "quote": hit, "status": "verified"}
            else:
                out[col] = {"value": scope_miss, "quote": "", "status": "absent"}
        elif "method" in cl or cl in ("data","approach","metode"):
            hit = next((s for s in sents if METHOD_RE.search(s)), "")
            if hit:
                terms = list(dict.fromkeys(m.group(0) for m in METHOD_RE.finditer(hit)))[:3]
                out[col] = {"value": ", ".join(terms), "quote": hit, "status": "verified"}
            else:
                out[col] = {"value": scope_miss, "quote": "", "status": "absent"}
        elif "finding" in cl or "result" in cl or "outcome" in cl or "conclusion" in cl:
            candidates = [s for s in sents if FINDING_RE.search(s) and not PURPOSE.search(s)]
            hit = _best_sentence(candidates, question, FINDING_RE, prefer_end=True)
            if hit:
                val = hit if len(hit) <= 160 else hit[:157] + "…"
                out[col] = {"value": val, "quote": hit, "status": "verified"}
            else:
                out[col] = {"value": scope_miss, "quote": "", "status": "absent"}
        elif re.search("limit|gap|future|weak|recommend|implication|saran|keterbatasan",cl):
            pattern = FUTURE_REC_RE if re.search("future|recommend|implication|saran",cl) else LIMITATION_RE
            hit = next((s for s in sents if pattern.search(s)), "")
            if hit:
                out[col] = {"value": hit if len(hit) <= 150 else hit[:147] + "…", "quote": hit, "status": "verified"}
            else:
                out[col] = {"value": scope_miss, "quote": "", "status": "absent"}
        elif "country" in cl or "region" in cl or "location" in cl or "negara" in cl:
            hit = next((s for s in sents if COUNTRY_RE.search(s)), "")
            if not hit and COUNTRY_RE.search(paper.get("title") or ""):
                hit = paper["title"]
            if hit:
                places = list(dict.fromkeys(m.group(0).title() for m in COUNTRY_RE.finditer(hit)))[:3]
                out[col] = {"value": ", ".join(places), "quote": hit, "status": "verified"}
            else:
                out[col] = {"value": scope_miss, "quote": "", "status": "absent"}
        else:
            # Custom user column: BM25 match column keywords against sentences (title + abstract/fulltext)
            pool = ([paper.get("title", "")] if paper.get("title") else []) + sents
            terms = _question_terms(col)
            pool = [s for s in pool if terms and terms <= _question_terms(s)]
            bm = _bm25_scores(col, pool) if pool else []
            if bm and max(bm) > 0:
                best_i = max(range(len(bm)), key=lambda i: bm[i])
                s = pool[best_i]
                out[col] = {"value": s if len(s) <= 140 else s[:137] + "…", "quote": s, "status": "verified"}
            else:
                out[col] = {"value": scope_miss, "quote": "", "status": "absent"}
    for cell in out.values():
        if cell["status"] == "verified":
            quote = cell["quote"]
            if not quote or (quote != title and quote not in full_text) or re.search(r"\[[PQ]\d+\]",quote):
                cell.update(value=scope_miss,quote="",status="absent")
            else:
                cell["section"] = "Title" if quote == title else section_map.get(quote, "Body" if raw_text else "Abstract")
    return out


def extract_column_batch(papers: list[dict], column: str, question: str, fulltexts: dict[str, str] | None = None) -> dict[str, dict]:
    """Fast extraction of a single newly added column across already-retrieved papers."""
    ft_map = fulltexts or {}
    cells: dict[str, dict] = {}
    for p in papers:
        pid = p["id"]
        ft = ft_map.get(pid) or ""
        body = ft[:45000] if ft else (p.get("abstract") or "")
        sents = [s for _,s in _parse_paper_sections(body)][:220]
        cells[pid] = _extract_columns(p, sents, [column], question, raw_text=ft[:45000])[column]
    return cells


# --------------------------------------------------------------- analyze ----
def analyze(
    question: str,
    papers: list[dict],
    columns: list[str],
    mode: str = "references",
    fulltexts: dict[str, str] | None = None,
) -> dict:
    if not papers:
        return {"is_yes_no": mode == "stance", "headline": "", "lead": "", "summary": "",
                "sections": [], "report": None, "per_paper": {}}

    ft_map = fulltexts or {}
    docs = [
        f"{p.get('title', '')} {p.get('title', '')} {(ft_map.get(p['id']) or p.get('abstract') or '')[:12000]}"
        for p in papers
    ]
    bm_raw = _bm25_scores(question, docs)
    max_bm = max(bm_raw) or 1.0

    per: dict[str, dict] = {}
    yes_ids, mix_ids, no_ids = [], [], []
    study_counts: Counter = Counter()
    contrib_counts: Counter = Counter()
    field_counts: Counter = Counter()
    lim_notes: list[tuple[str, str]] = []
    fulltext_count = 0

    f_model = _get_model("finding")
    d_model = _get_model("deep")
    fld_model = _get_model("field")
    CONTRIB_LABELS = {
        "review_synthesis": "Review / Synthesis",
        "empirical_primary": "Primary Empirical",
        "theoretical_framework": "Theoretical Framework",
        "policy_practice": "Policy & Practice",
    }

    for p, bm in zip(papers, bm_raw):
        pid = p["id"]
        ft = ft_map.get(pid) or ""
        if ft:
            fulltext_count += 1
        # Use full text (up to 45k chars) whenever available; otherwise fall back to abstract
        body_text = ft[:45000] if ft else (p.get("abstract") or "")
        sents = [s for _,s in _parse_paper_sections(body_text)][:220]
        rel = max(3, min(10, round(3 + 7 * (bm / max_bm)))) if bm > 0 else 4
        stance, squote = _classify_stance(question, sents) if mode == "stance" else ("na", "")
        if stance == "yes":
            yes_ids.append(pid)
        elif stance == "possibly":
            mix_ids.append(pid)
        elif stance == "no":
            no_ids.append(pid)

        cols = _extract_columns(p, sents, columns, question, raw_text=ft[:45000])
        st_type = cols.get("Study type", {})
        if st_type.get("status") == "verified":
            study_counts[st_type["value"]] += 1

        find_sents = _finding_sentences(sents, question, limit=3)
        matched_findings = find_sents[:2]
        if stance != "na" and squote and squote not in matched_findings:
            matched_findings = [squote] + matched_findings[:1]

        # Build a concise paper summary from full text (or abstract)
        takeaway = matched_findings[0] if matched_findings else _best_sentence(sents, question, FINDING_RE, prefer_end=True)
        if not takeaway and sents:
            takeaway = sents[0]
        if len(takeaway) > 260:
            takeaway = takeaway[:257] + "…"

        # Classify paper's academic field & contribution type using trained models
        meta_blob = f"{p.get('title', '')}. {p.get('venue') or ''}. {(p.get('abstract') or '')[:600]}"
        paper_field = None
        if fld_model:
            fl, fp = _ml_predict(fld_model, meta_blob, kind="field")
            if fp.get(fl, 0) >= 0.30:
                paper_field = fl
                field_counts[fl] += 1
        paper_contrib = None
        if d_model:
            cl, cp = _ml_predict(d_model, meta_blob, kind="deep")
            if cp.get(cl, 0) >= 0.45:
                paper_contrib = CONTRIB_LABELS.get(cl, cl)
                contrib_counts[paper_contrib] += 1

        # Structured per-paper explanation using trained finding_model (background/method/finding/limitation)
        obj_sent, meth_sent, lim = "", "", ""
        if f_model and sents:
            for s in sents[:25]:
                flbl, fprobs = _ml_predict(f_model, s, kind="finding")
                if flbl == "background" and not obj_sent and fprobs.get("background", 0) >= 0.55:
                    obj_sent = s
                elif flbl == "method" and not meth_sent and fprobs.get("method", 0) >= 0.55:
                    meth_sent = s
                elif flbl == "limitation" and not lim and fprobs.get("limitation", 0) >= 0.55:
                    lim = s
        if not obj_sent:
            obj_sent = next((s for s in sents[:4] if re.search(r"\b(aim|purpose|objective|examine|investigate|explore|study|bertujuan|mengkaji|objetivo|examine|untersucht)\w*", s, re.I)), sents[0] if sents else "")
        if not meth_sent:
            meth_sent = next((s for s in sents if METHOD_RE.search(s) or SAMPLE_RE.search(s)), "")
        if not lim:
            lim = next((s for s in sents if LIMITATION_RE.search(s)), "")
        if lim:
            lim_notes.append((pid, lim))

        per[pid] = {
            "relevance": rel,
            "takeaway": takeaway,
            "matched_findings": matched_findings,
            "stance": stance,
            "stance_quote": squote,
            "columns": cols,
            "analyzed_fulltext": bool(ft),
            "field": paper_field,
            "contribution": paper_contrib,
            "explanation": {
                "context": obj_sent,
                "methods": meth_sent,
                "findings": find_sents,
                "limitations": lim,
            },
        }

    # Build rich, multi-section Consensus-style synthesis strictly from ALL retrieved papers
    n_tot = len(papers)
    n_verified = sum(bool(p.get("verified")) for p in papers)
    n_abstract = sum(bool(p.get("abstract")) and not ft_map.get(p["id"]) for p in papers)
    n_metadata = n_tot - fulltext_count - n_abstract
    n_stance = len(yes_ids) + len(mix_ids) + len(no_ids)
    top_ranked = sorted(papers, key=lambda p: (-(per[p["id"]]["relevance"]), p["index"]["tier"], -(p.get("citations") or 0)))
    top_cited = sorted([p for p in papers if (p.get("citations") or 0) > 0], key=lambda p: -(p.get("citations") or 0))
    top_ids = [f"[{p['id']}]" for p in top_ranked[:6]]
    yrs = [p["year"] for p in papers if p.get("year")]
    yr_span = f"{min(yrs)}–{max(yrs)}" if yrs else "recent years"
    t1 = sum(1 for p in papers if p["index"]["tier"] == 1)
    q1_cnt = sum(1 for p in papers if p["index"].get("quartile") == "Q1")
    t2 = sum(1 for p in papers if p["index"]["tier"] == 2)
    t3 = sum(1 for p in papers if p["index"].get("sinta_level"))
    langs = Counter(p.get("language") or "en" for p in papers)
    non_en = sum(v for k, v in langs.items() if k != "en")

    clean_q = QUESTION_LEAD.sub("", question.strip()).strip(" ?.!\"'")
    topic_title = clean_q[:1].upper() + clean_q[1:] if clean_q else question

    # ---------- SPECIALIZED EXPLANATION MODE (trained explain_model) ----------
    if mode == "explain":
        ex_model = _get_model("explain")
        q_terms = set(_tokens(question))
        buckets: dict[str, list[tuple[float, str, str]]] = {"definition": [], "mechanism": [], "application": []}
        for p in top_ranked[:40]:
            pid = p["id"]
            ft = ft_map.get(pid) or ""
            sents = [s for _, s in _parse_paper_sections(ft[:35000] if ft else (p.get("abstract") or ""))][:140]
            if not sents:
                continue
            bm = _bm25_scores(question, sents)
            for i, s in enumerate(sents):
                if len(s) < 28 or len(s) > 360:
                    continue
                overlap = len(q_terms & set(_tokens(s)))
                if q_terms and overlap == 0 and bm[i] <= 0:
                    continue
                if ex_model:
                    lbl, probs = _ml_predict(ex_model, s, kind="explain")
                    conf = probs.get(lbl, 0.0)
                else:
                    lbl, conf = "other", 0.0
                if lbl in buckets and conf >= 0.55:
                    score = conf * 3.0 + bm[i] * 1.5 + overlap * 0.6 + (0.4 if p["index"]["tier"] == 1 else 0)
                    buckets[lbl].append((score, pid, s))

        def _pick(role: str, limit: int) -> list[tuple[str, str]]:
            items = sorted(buckets[role], key=lambda x: -x[0])
            out, seen_p, seen_s = [], set(), set()
            for _, pid, s in items:
                if pid in seen_p or s[:40].lower() in seen_s:
                    continue
                seen_p.add(pid)
                seen_s.add(s[:40].lower())
                out.append((pid, s))
                if len(out) >= limit:
                    break
            return out

        defs = _pick("definition", 3)
        mechs = _pick("mechanism", 5)
        apps = _pick("application", 4)

        headline = f"How {topic_title} Works" if not re.match(r"^(how|what|why|bagaimana|apa)\b", question.strip(), re.I) else question.strip().rstrip("?")
        if defs and mechs:
            lead = f"{defs[0][1].rstrip('.')} [{defs[0][0]}]. {mechs[0][1].rstrip('.')} [{mechs[0][0]}]."
        elif mechs:
            lead = f"{mechs[0][1].rstrip('.')} [{mechs[0][0]}]."
        elif defs:
            lead = f"{defs[0][1].rstrip('.')} [{defs[0][0]}]."
        else:
            lead = f"Based on {n_tot} papers ({yr_span}), here is how {topic_title} is explained in the literature {' '.join(top_ids[:4])}."

        summary = " ".join(f"{s.rstrip('.')} [{pid}]." for pid, s in (defs[1:2] + mechs[1:3]))
        if not summary:
            summary = " ".join(f"{per[p['id']]['takeaway'].rstrip('.')} [{p['id']}]." for p in top_ranked[:4] if per[p["id"]]["takeaway"])

        ex_sections = []
        if defs:
            ex_sections.append({
                "heading": "Definition & Core Concept",
                "body": " ".join(f"{s.rstrip('.')} [{pid}]." for pid, s in defs),
            })
        if mechs:
            ex_sections.append({
                "heading": "How It Works (Mechanisms & Pathways)",
                "body": " ".join(f"{s.rstrip('.')} [{pid}]." for pid, s in mechs),
            })
        if apps:
            ex_sections.append({
                "heading": "Key Factors, Conditions & Applications",
                "body": " ".join(f"{s.rstrip('.')} [{pid}]." for pid, s in apps),
            })
        if top_cited:
            rev_bits = [f"\"{p['title']}\" ({p.get('citations') or 0:,} citations) [{p['id']}]" for p in top_cited[:4]]
            ex_sections.append({
                "heading": "Key Reference Papers & Reviews",
                "body": f"Synthesized from {n_tot} papers ({yr_span}; {t1} in Scopus/WoS, {fulltext_count} analyzed from full text). Notable foundational references include " + "; ".join(rev_bits) + ".",
            })

        return {
            "is_yes_no": False,
            "headline": headline,
            "lead": lead,
            "summary": summary,
            "sections": ex_sections,
            "extended": _build_extended(question, top_ranked, per, ft_map, study_counts, lim_notes, top_cited),
            "fields": [f for f, _ in field_counts.most_common(3)],
            "contributions": dict(contrib_counts),
            "report": None,
            "per_paper": per,
        }

    if mode == "stance" and n_stance >= 2:
        yp, mp, np_ = round(100 * len(yes_ids) / n_stance), round(100 * len(mix_ids) / n_stance), round(100 * len(no_ids) / n_stance)
        if yp >= 60:
            headline = f"Majority Supporting Evidence on {topic_title}"
            lead = (f"Across {n_tot} papers ({yr_span}), {n_stance} studies report explicit empirical findings on this topic: "
                    f"{yp}% ({len(yes_ids)}) provide evidence in the proposed direction {' '.join(f'[{i}]' for i in yes_ids[:4])}, "
                    f"{mp}% ({len(mix_ids)}) report mixed or conditional outcomes, and {np_}% ({len(no_ids)}) report contrary or null results.")
        elif np_ >= 50:
            headline = f"Contradictory or Null Evidence on {topic_title}"
            lead = (f"Across {n_tot} papers ({yr_span}), {n_stance} studies report explicit empirical findings: "
                    f"{np_}% ({len(no_ids)}) report contrary or null results {' '.join(f'[{i}]' for i in no_ids[:4])}, "
                    f"compared with {yp}% ({len(yes_ids)}) supporting and {mp}% ({len(mix_ids)}) mixed/conditional.")
        else:
            headline = f"Mixed & Conditional Evidence on {topic_title}"
            lead = (f"Across {n_tot} papers ({yr_span}), the {n_stance} empirical studies with directional findings show a nuanced picture: "
                    f"{yp}% ({len(yes_ids)}) supporting {' '.join(f'[{i}]' for i in yes_ids[:3])}, "
                    f"{mp}% ({len(mix_ids)}) mixed or conditional {' '.join(f'[{i}]' for i in mix_ids[:3])}, "
                    f"and {np_}% ({len(no_ids)}) contrary or null {' '.join(f'[{i}]' for i in no_ids[:3])}.")
    else:
        headline = f"Comprehensive Research Evidence on {topic_title}"
        lead = (f"Synthesized {n_tot} papers published between {yr_span}, including {t1} in Scopus/WoS"
                + (f" ({q1_cnt} in Q1)" if q1_cnt else "")
                + (f", {t2} in DOAJ" if t2 else "")
                + (f", and {t3} in SINTA 1–6" if t3 else "")
                + (f" ({fulltext_count} analyzed from full text)" if fulltext_count else "")
                + f". Leading studies include {' '.join(top_ids)}.")

    # Longer, richer summary synthesizing top 5–6 distinct findings
    take_bits = []
    seen_tk: set[str] = set()
    for p in top_ranked[:12]:
        tk = (per[p["id"]]["matched_findings"][0] if per[p["id"]]["matched_findings"] else per[p["id"]]["takeaway"]).strip()
        if tk and tk[:45] not in seen_tk:
            seen_tk.add(tk[:45])
            take_bits.append(f"{tk.rstrip('.')} [{p['id']}].")
        if len(take_bits) >= 5:
            break
    summary = " ".join(take_bits) if take_bits else f"Retrieved {n_tot} papers spanning {yr_span} {' '.join(top_ids)}."

    # Detailed multi-paragraph editorial sections (Consensus.ai style)
    sections = []
    if mode == "stance" and (yes_ids or mix_ids or no_ids):
        parts = []
        if yes_ids:
            ex = []
            for pid in yes_ids[:3]:
                q = per[pid]["stance_quote"]
                if q:
                    ex.append(f"\"{q.rstrip('.')}\" [{pid}]")
            more = f" Additional supporting evidence appears in {' '.join(f'[{i}]' for i in yes_ids[3:8])}." if len(yes_ids) > 3 else ""
            parts.append(f"Supporting studies ({len(yes_ids)} of {n_stance}) consistently point to positive or confirming outcomes: {'; '.join(ex)}.{more}")
        if mix_ids:
            ex = [f"\"{per[pid]['stance_quote'].rstrip('.')}\" [{pid}]" for pid in mix_ids[:2] if per[pid]["stance_quote"]]
            more = f" Related conditional findings appear in {' '.join(f'[{i}]' for i in mix_ids[2:6])}." if len(mix_ids) > 2 else ""
            parts.append(f"Mixed or conditional studies ({len(mix_ids)} of {n_stance}) emphasize context-dependent or moderated effects: {'; '.join(ex)}.{more}")
        if no_ids:
            ex = [f"\"{per[pid]['stance_quote'].rstrip('.')}\" [{pid}]" for pid in no_ids[:2] if per[pid]["stance_quote"]]
            more = f" Similar null or negative findings are reported in {' '.join(f'[{i}]' for i in no_ids[2:6])}." if len(no_ids) > 2 else ""
            parts.append(f"Contradictory or null studies ({len(no_ids)} of {n_stance}) report non-significant or inverse relationships: {'; '.join(ex)}.{more}")
        sections.append({"heading": "Overall Evidence & Effect Direction", "body": " ".join(parts)})

    # Key Findings & Landmark / High-Citation Papers
    if top_cited:
        lm_bits = []
        for p in top_cited[:4]:
            tk = per[p["id"]]["takeaway"]
            cites = p.get("citations") or 0
            q_lbl = f", {p['index']['quartile']}" if p["index"].get("quartile") else ""
            if tk:
                lm_bits.append(f"A widely cited study ({cites:,} citations{q_lbl}) reports that {tk[0].lower() + tk[1:].rstrip('.')} [{p['id']}].")
            else:
                lm_bits.append(f"A highly cited reference ({cites:,} citations{q_lbl}) examines \"{p['title']}\" [{p['id']}].")
        if lm_bits:
            sections.append({"heading": "Landmark & Most-Cited Studies", "body": " ".join(lm_bits)})

    # Study Designs, Samples & Corpus Coverage
    samples = [f"{per[p['id']]['columns']['Population / sample']['value']} [{p['id']}]"
               for p in top_ranked[:20]
               if per[p["id"]]["columns"].get("Population / sample", {}).get("status") == "verified"][:5]
    design_text = (f"This analysis spans {n_tot} papers published from {yr_span}"
                   + (f", including {non_en} non-English sources" if non_en else "")
                   + f": {t1} in Tier 1 (Scopus/WoS" + (f", {q1_cnt} Q1" if q1_cnt else "") + f"), {t2} in Tier 2 (DOAJ), and {t3} in SINTA 1–6. "
                   + f"DOI verified for {n_verified}. Coverage includes {fulltext_count} full texts, {n_abstract} abstracts and {n_metadata} metadata-only records. ")
    if study_counts:
        design_text += "Detected study designs include " + ", ".join(f"{k} ({v})" for k, v in study_counts.most_common(6)) + ". "
    if contrib_counts:
        design_text += "Literature breakdown: " + ", ".join(f"{v} {k}" for k, v in contrib_counts.most_common(4)) + ". "
    if samples:
        design_text += "Reported sample sizes across studies include " + ", ".join(samples) + "."
    sections.append({"heading": "Study Designs, Samples & Evidence Quality", "body": design_text.strip()})

    if lim_notes:
        lim_body = " ".join(f"{txt.rstrip('.')} [{pid}]." for pid, txt in lim_notes[:4])
        sections.append({"heading": "Limitations & Research Gaps", "body": lim_body})

    # Deep Research Report (rich multi-theme clustering across ALL papers)
    report = None
    if mode == "deep":
        q_set = set(_tokens(question))
        term_papers: dict[str, list[dict]] = {}
        for p in top_ranked[:60]:
            words = set(_tokens(f"{p.get('title', '')} {p.get('abstract', '')}")) - q_set
            for w in words:
                if len(w) >= 4:
                    term_papers.setdefault(w, []).append(p)
        used_pids: set[str] = set()
        themes = []
        for term, plist in sorted(term_papers.items(), key=lambda kv: -len(kv[1])):
            fresh = [p for p in plist if p["id"] not in used_pids]
            if len(fresh) < 2:
                continue
            chosen = fresh[:6]
            used_pids.update(p["id"] for p in chosen)
            snippets = [f"{per[p['id']]['takeaway'].rstrip('.')} [{p['id']}]." for p in chosen if per[p["id"]]["takeaway"]]
            cites = " ".join(f"[{p['id']}]" for p in chosen)
            body = " ".join(snippets[:4]) or f"Examined across {len(chosen)} studies {cites}."
            themes.append({"title": f"Theme: {term.capitalize()} ({len(plist)} papers)", "body": body})
            if len(themes) >= 6:
                break

        agreements = sections[0]["body"] if (yes_ids or mix_ids or no_ids) else f"Key findings across the top studies {' '.join(top_ids)} are detailed in the thematic sections above."
        gaps = (" ".join(f"{txt.rstrip('.')} [{pid}]." for pid, txt in lim_notes[:5])
                if lim_notes else f"Most retrieved abstracts did not explicitly state methodological limitations; review the full texts of {' '.join(top_ids[:4])} for detailed constraints.")
        report = {
            "executive_summary": f"{lead} {summary}",
            "themes": themes,
            "agreements_and_debates": agreements,
            "evidence_quality": design_text.strip(),
            "gaps_and_limitations": gaps,
            "conclusion": f"{lead} This review covers {n_tot} records spanning {yr_span} {' '.join(top_ids[:4])}.",
        }

    return {
        "is_yes_no": mode == "stance" or n_stance >= 3,
        "headline": headline,
        "lead": lead,
        "summary": summary,
        "sections": sections,
        "extended": _build_extended(question, top_ranked, per, ft_map, study_counts, lim_notes, top_cited),
        "fields": [f for f, _ in field_counts.most_common(3)],
        "contributions": dict(contrib_counts),
        "report": report,
        "per_paper": per,
    }


def _build_extended(
    question: str,
    top_ranked: list[dict],
    per: dict[str, dict],
    ft_map: dict[str, str],
    study_counts: Counter,
    lim_notes: list[tuple[str, str]],
    top_cited: list[dict],
) -> list[dict]:
    """Build an in-depth extended explanation across up to 15 papers (zero re-query needed)."""
    ext = []
    # 1. Extended empirical findings across top 12 distinct papers
    deep_findings = []
    seen = set()
    for p in top_ranked[:25]:
        pid = p["id"]
        fs = per[pid]["explanation"]["findings"]
        for s in fs[:1]:
            if s and s[:40].lower() not in seen:
                seen.add(s[:40].lower())
                q_tag = f" ({p['index']['quartile']})" if p["index"].get("quartile") else (f" (SINTA {p['index']['sinta_level']})" if p["index"].get("sinta_level") else "")
                deep_findings.append(f"{s.rstrip('.')} [{pid}]{q_tag}.")
                break
        if len(deep_findings) >= 10:
            break
    if deep_findings:
        ext.append({"heading": "Extended Empirical Evidence (Top 10 Studies)", "body": " ".join(deep_findings)})

    # 2. Methodological & Sample Comparison across papers
    meth_bits = []
    for p in top_ranked[:20]:
        pid = p["id"]
        ms = per[pid]["explanation"]["methods"]
        if ms:
            meth_bits.append(f"{ms.rstrip('.')} [{pid}].")
        if len(meth_bits) >= 5:
            break
    if meth_bits:
        ext.append({"heading": "Detailed Methodologies & Samples", "body": " ".join(meth_bits)})

    # 3. Extended Mechanisms & Conceptual Explanations
    ex_model = _get_model("explain")
    if ex_model:
        mech_bits, seen_p = [], set()
        for p in top_ranked[:25]:
            pid = p["id"]
            if pid in seen_p:
                continue
            txt = ft_map.get(pid) or p.get("abstract") or ""
            for _, s in _parse_paper_sections(txt[:15000])[:60]:
                if len(s) < 30 or len(s) > 320:
                    continue
                lbl, probs = _ml_predict(ex_model, s, kind="explain")
                if lbl in ("mechanism", "definition") and probs.get(lbl, 0) >= 0.65:
                    mech_bits.append(f"{s.rstrip('.')} [{pid}].")
                    seen_p.add(pid)
                    break
            if len(mech_bits) >= 5:
                break
        if mech_bits:
            ext.append({"heading": "Underlying Mechanisms & Definitions", "body": " ".join(mech_bits)})

    # 4. Extended Limitations & Open Questions
    if lim_notes:
        ext.append({
            "heading": "Detailed Limitations & Future Research Directions",
            "body": " ".join(f"{txt.rstrip('.')} [{pid}]." for pid, txt in lim_notes[:7]),
        })
    return ext


# ------------------------------------------------------------- ask paper ----
NOISE_LINE_RE = re.compile(
    r"(https?://|www\.|@|©|all\s+rights\s+reserved|creative\s+commons|creativecommons|"
    r"corresponding\s+author|received:\s*\d|accepted:\s*\d|published:\s*\d|"
    r"institutional\s+review\s+board|informed\s+consent|data\s+availability|"
    r"author\s+contributions|conflicts?\s+of\s+interest|appendix\s+[a-z0-9]|"
    r"doi:\s*10\.|issn\s*:?\s*\d{4}|volume\s+\d+,\s+issue|pp\.\s*\d+|table\s+of\s+contents)",
    re.I,
)
REF_TAIL_RE = re.compile(r"\n\s*(?:#+\s*)?(references|bibliography|daftar\s+pustaka|works\s+cited)\s*\n", re.I)
HEADING_END_RE = re.compile(r"\s+\d+(\.\d+)*\.?$")
PROSE_VERB_RE = re.compile(
    r"\b(is|are|was|were|be|been|has|have|had|can|could|may|might|should|will|would|must|"
    r"show|shows|showed|find|finds|found|indicate|indicates|reveal|reveals|suggest|suggests|"
    r"demonstrate|demonstrates|confirm|confirms|exert|exerts|affect|affects|influence|influences|"
    r"increase|increases|decrease|decreases|reduce|reduces|improve|improves|use|uses|used|"
    r"examine|examines|analyze|analyzes|recommend|recommends|propose|proposes|require|requires|"
    r"adalah|merupakan|menunjukkan|berpengaruh|menggunakan|menyarankan|ditemukan|dapat|perlu)\b",
    re.I,
)


def _is_heading_or_toc(s: str) -> bool:
    """Reject section headings & Table-of-Contents items (Title Case, no verb, trailing section number)."""
    if HEADING_END_RE.search(s):
        return True
    words = re.findall(r"[A-Za-z]+", s)
    if len(words) < 6:
        return True
    title_case = sum(1 for w in words if w[0].isupper()) / len(words)
    if title_case > 0.50 and not PROSE_VERB_RE.search(s):
        return True
    if not PROSE_VERB_RE.search(s) and len(words) < 14:
        return True
    return False


def _parse_paper_sections(text: str) -> list[tuple[str, str]]:
    """Parse paper into (section_name, clean_sentence) pairs, stripping TOCs & bibliography."""
    body = text[:140000]
    m = REF_TAIL_RE.search(body)
    if m:
        body = body[:m.start()]
    body = re.sub(r"^Title:.*?\nAbstract:\s*", "## Abstract\n", body, flags=re.S)
    body = body.replace("\n\nFULL TEXT:\n", "\n## Body\n")

    body = re.sub(r"(?im)(?:^|(?<=[.!?])\s+)(BACKGROUND|OBJECTIVES?|METHODS?|RESULTS?|FINDINGS|LIMITATIONS|CONCLUSIONS?|METODE|HASIL|KESIMPULAN)\s*:\s+",
                  lambda m: "\n## " + m[1].title() + "\n", body)
    current_sec = "Abstract" if "## Abstract" in body else "Provided text"
    out: list[tuple[str, str]] = []
    seen: set[str] = set()
    for line in body.splitlines():
        line = line.strip()
        if not line:
            continue
        # Structured abstracts often put several labelled sections on one line.
        if re.fullmatch(r"(?:#+\s*)?(?:references|bibliography|daftar pustaka|works cited):?", line, re.I):
            break
        if re.fullmatch(r"(?:abstract|introduction|background|methods?|materials and methods|results?|findings|discussion|limitations?|conclusions?|abstrak|pendahuluan|metode|hasil|pembahasan|kesimpulan):?", line, re.I):
            current_sec = line.rstrip(":")
            continue
        if line.startswith("## "):
            if re.search(r"\[[QP]\d+\]", line):
                current_sec = "Provided text"
                continue
            current_sec = re.sub(r"^\d+(\.\d+)*\.?\s*", "", line[3:]).strip() or current_sec
            continue
        # Recover original whitespace after segmentation so quotes stay exact.
        for s in _sentences(line):
            if s not in line and re.search(r"\s{2,}|\t", line):
                original = re.search(r"\s+".join(map(re.escape, s.split())), line)
                if original:
                    s = original.group()
            if s not in line or re.search(r"\[[QP]\d+\]", s):
                continue
            if len(s) > 520:
                continue
            if NOISE_LINE_RE.search(s) or (_is_heading_or_toc(s) and not s.endswith((".", "。"))):
                continue
            alpha_ratio = sum(ch.isalpha() for ch in s) / max(len(s), 1)
            if alpha_ratio < 0.65 and not (alpha_ratio >= 0.42 and (SAMPLE_RE.search(s) or any(rx.search(s) for _,rx in STATISTICS))):
                continue
            key = s.casefold()
            if key not in seen:
                seen.add(key)
                out.append((current_sec, s))
    return out


SECTION_HINTS = {
    "methods":           re.compile(r"(method|data|sample|empirical|model|design|material|procedure|metode)", re.I),
    "sample":            re.compile(r"(sample|data|method|participant|population|empirical|sampel)", re.I),
    "variables":         re.compile(r"(variable|measure|metric|method|data|model|empirical|abstract)", re.I),
    "findings":          re.compile(r"(result|finding|discussion|conclusion|empirical|hasil|kesimpulan)", re.I),
    "limitations":       re.compile(r"(limit|discussion|conclusion|caveat|keterbatasan)", re.I),
    "implications":      re.compile(r"(implication|future|recommendation|conclusion|policy|practical|saran|rekomendasi)", re.I),
    "mechanism":         re.compile(r"(intro|theory|framework|discussion|mechanism|literature|hypothesis|abstract)", re.I),
    "compare_subgroups": re.compile(r"(result|finding|discussion|sector|robustness|heterogeneit|subgroup|comparison)", re.I),
}

VAR_RE = re.compile(
    r"\b(independent\s+variable|dependent\s+variable|moderat(ing|or)|mediat(ing|or)|control\s+variable|"
    r"metric|metrics|indicator|proxy|proxies|measured\s+(by|using)|roa\b|roe\b|tobin|scale|index|score|"
    r"variabel|indikator|pengukuran)\b",
    re.I,
)

COMPARE_RE = re.compile(
    r"\b(compar|differ|difference|whereas|while|contrast|between\s+\w+\s+and|sector|sectors|subgroup|"
    r"banks?\s+and|large\s+.*small|developed\s+.*emerging|higher\s+in|lower\s+in|stronger\s+in|"
    r"berbeda|perbedaan|dibandingkan|antar\s+sektor)\b",
    re.I,
)

FUTURE_REC_RE = re.compile(
    r"\b(future\s+(stud(?:y|ies)|research|work|investigations?)|recommend|recommendations?|"
    r"should\s+(explore|investigate|examine|consider|focus|incorporate|adopt|expand|extend|integrate)|"
    r"suggest(s|ed)?\s+that\s+future|further\s+(research|studies|investigation)|"
    r"practical\s+implication|policy\s+implication|policymakers?\s+should|managers?\s+should|practitioners?\s+should|"
    r"penelitian\s+(?:selanjutnya|mendatang|berikutnya)|disarankan|rekomendasi|implikasi\s+praktis)\b",
    re.I,
)

QA_SYNONYMS = {
    "downside": "adverse negative risk limitation",
    "downsides": "adverse negative risk limitation",
    "upside": "positive benefit gain improvement",
    "benefit": "positive gain improve advantage",
    "benefits": "positive gain improve advantage",
    "harm": "adverse negative impair reduce",
    "company": "firm corporate business enterprise",
    "companies": "firms corporate business enterprises",
    "money": "financial profitability return ROA ROE revenue",
    "profit": "profitability ROA ROE financial performance",
    "managers": "management practical implications corporate governance",
    "government": "policy policymakers regulation regulatory",
    "trust": "reliable credibility sample methodology",
    "big": "sample size participants firms observations",
}


def _expand_qa_query(q: str) -> str:
    extra = [QA_SYNONYMS[w] for w in re.findall(r"[a-z]+", q.lower()) if w in QA_SYNONYMS]
    return f"{q} {' '.join(extra)}".strip() if extra else q


def _suggest_followups(intent: str, history: list[dict]) -> list[str]:
    asked = " ".join(h.get("text", "").lower() for h in (history or []) if h.get("role") == "user")
    pool = [
        ("findings",          "What are the key findings?"),
        ("methods",           "How did the authors test this?"),
        ("variables",         "What variables & metrics were used?"),
        ("compare_subgroups", "How do results differ across groups or sectors?"),
        ("implications",      "What are the practical implications & future recommendations?"),
        ("limitations",       "What are the study's main limitations?"),
        ("critique_quality",  "How strong & reliable is this paper?"),
        ("cite_use",          "Give me an APA citation & sentence for my paper"),
    ]
    out = []
    for key, text in pool:
        if key == intent:
            continue
        if any(w in asked for w in text.lower().split()[:3] if len(w) > 4):
            continue
        out.append(text)
        if len(out) >= 3:
            break
    return out


ASSIGNMENT_RE = re.compile(r"\b(?:assign(?:ed|ment)?|allocat(?:e|ed|ion)|randomi[sz]ed|dibagi|dialokasikan)\b", re.I)
LOCATION_RE = re.compile(r"\b(?:live|lived|reside|resided|located|based|tinggal)\s+(?:in|near|at|di)\s+\w+", re.I)
COUNT_QUERY = re.compile(r"\b(?:how many|berapa(?: jumlah)?)\s+(?:(?:of|the|total|there|jumlah)\s+)*([\w-]+)", re.I)
COUNT_FILLERS = {"did", "were", "are", "of", "yang", "was", "is", "besar", "banyak", "ukuran"}
COUNT_AGGREGATES = {"participants","people","subjects","individuals","sampel","responden","peserta"}

# A statistic must occur in the same clause as the outcome. A co-occurrence
# elsewhere in the section, or even the same sentence, is insufficient.
_CLAUSE_BOUNDARY = re.compile(
    r";|,?\s+\b(?:whereas|while|but|however|sedangkan|namun|tetapi|sementara)\b|"
    r"(?:(?<=[),%])|(?<=\d)|(?<=ed)|(?<=rose)|(?<=fell))\s+(?:and|dan)\s+", re.I)
_OTHER_STUDY = re.compile(
    r"\b(?:(?:previous|earlier|prior|another|separate|past|future|further|forthcoming)\s+"
    r"(?:stud(?:y|ies)|trials?|work|research|analys[ie]s|reports?|surveys?)|"
    r"penelitian (?:sebelumnya|terdahulu|mendatang|selanjutnya)|"
    r"(?:planned|planning|aimed|expected|intend(?:ed)?|propose[ds]?) to|"
    r"(?:will|would|should|must|could) (?:include|recruit|enroll?|survey|collect|estimate)|"
    r"target sample|sample size (?:calculation|target)|berencana|akan merekrut)\b", re.I)
_METRIC = re.compile(
    r"\b(?:p[ -]?values?|nilai p|(?:\d+(?:\.\d+)?%\s*)?(?:confidence interval|ci|interval kepercayaan)|"
    r"odds ratio|hazard ratio|relative risk|risiko relatif|effect size|ukuran efek|(?-i:OR|HR|RR))\b", re.I)
_RATIO_NAMES = {"odds ratio": "or", "hazard ratio": "hr", "relative risk": "rr", "risiko relatif":"rr"}
_METRIC_TOPIC = re.compile(r"\b(?:for|of|untuk|pada)\s+(.+)$", re.I)
_TOPIC_FOLLOWUP = re.compile(r"^(?:and for|what about|how about|bagaimana dengan|dan untuk)\s+(.+)$", re.I)
_PRONOUN = re.compile(r"\b(?:its|that outcome['’]s)\b", re.I)


def _metric_followup(question, history):
    """Carry only the requested statistic or outcome, never a previous answer."""
    prior = ""
    # Resolve short chains within recent user questions. An unrelated turn
    # resets the context. Require a unique metric and an explicit target.
    turns = [m.get("text","").strip() for m in (history or [])[-8:] if m.get("role") == "user"]
    for request in [*turns, question]:
        new_topic = _TOPIC_FOLLOWUP.match(request)
        pronoun = _METRIC.search(request) and _PRONOUN.search(request)
        metrics = list(_METRIC.finditer(prior))
        if len(metrics) == 1 and prior.count("?") <= 1:
            metric = metrics[0]
            topic = _METRIC_TOPIC.search(prior[metric.end():].rstrip("?.!"))
            if new_topic and not _METRIC.search(request):
                request = f"{metric[0]} for {new_topic[1]}"
            elif pronoun and topic:
                request = f"{_PRONOUN.sub('', request).rstrip('?.!')} for {topic[1]}?"
                pronoun = False
        prior = "" if pronoun else request
    return prior


def _metric_reported(metric, clause):
    """Check the statistic type, confidence level and numeric presentation."""
    metric = metric.lower()
    if STATISTICS[0][0].search(metric):
        return bool(STATISTICS[0][1].search(clause))
    if STATISTICS[1][0].search(metric):
        level = re.match(r"\d+(?:\.\d+)?%", metric)
        return any(not level or m[0].startswith(level[0]) for m in STATISTICS[1][1].finditer(clause))
    for match in STATISTICS[2][1].finditer(clause):
        name = _METRIC.match(match[0])
        if metric in ("effect size", "ukuran efek"):
            return True
        if name and _RATIO_NAMES.get(metric, metric) == _RATIO_NAMES.get(name[0].lower(), name[0].lower()):
            return True
    return False


def _count_evidence(question, sentence):
    """Require a count of the requested entity, not just any number in a passage."""
    match = COUNT_QUERY.search(question)
    if not match:
        return bool(SAMPLE_RE.search(sentence))
    noun = match.group(1).casefold()
    if noun in COUNT_FILLERS or noun in COUNT_AGGREGATES:
        # A count of institutions, papers, or observations is not a headcount.
        if noun in COUNT_AGGREGATES - {"sampel"}:
            return bool(re.search(
                r"\b[\d,]+\s+(?:participants|respondents|individuals|subjects|students|people|"
                r"volunteers|patients|children|adults|nurses|teachers|adolescents|peserta|siswa|"
                r"responden|pasien|mahasiswa)\b", sentence, re.I))
        return bool(SAMPLE_RE.search(sentence))
    # Use the noun phrase up to the first auxiliary, so e.g. 'rural schools'
    # cannot be satisfied by a count of all schools.
    phrase = re.split(r"\b(?:are|were|was|did|does|do|had|have|has|yang|participated|took|received|contributed|di|in|from)\b",
                      question[match.start(1):], maxsplit=1, flags=re.I)[0]
    words = re.findall(r"[\w-]+", phrase.casefold())
    if not words:
        return False
    unit = r"\s+".join(map(re.escape, words[:3]))
    number = r"(?<![.\d])\d[\d,]*"
    return bool(re.search(rf"{number}\s+{unit}\b|\b{unit}\s*\(n\s*=\s*{number}\)", sentence, re.I))


def _question_terms(text):
    # Only normalize regular inflections. Preserve acronyms and numeric constraints.
    def stem(word):
        if len(word) > 5 and word.endswith("s") and not word.endswith(("ss","is","us")):
            return word[:-1]
        return word
    return {stem(w) for w in _tokens(text)} | set(re.findall(r"\b(?:[A-Z]{2}|\d+(?:\.\d+)?)\b", text))


def _answer_parts(paper, text, text_source, questions, history):
    """Answer independent questions separately. Unsupported parts stay explicit."""
    quotes, blocks, suggestions = [], [], []
    context = list(history or [])
    for i, part in enumerate(questions, 1):
        result = _ask_one(paper, text, text_source, part, context)
        context.append({"role": "user", "text": part})
        positions = {}
        for number, sentence in enumerate(result["quotes"], 1):
            if sentence not in quotes:
                quotes.append(sentence)
            positions[number] = quotes.index(sentence) + 1
        answer = re.sub(r"\[Q(\d+)\]", lambda m: f"[Q{positions[int(m[1])]}]"
                        if int(m[1]) in positions else "", result["answer"])
        blocks.append(f"**{i}.** {answer}")
        suggestions.extend(result["followups"])
    return {"answer": "\n\n".join(blocks), "quotes": quotes, "removed": 0,
            "followups": list(dict.fromkeys(suggestions))[:3]}


def ask_paper(paper: dict, text: str, text_source: str, question: str, history: list[dict]) -> dict:
    parts = [x.strip() for x in re.split(r"(?<=[?？])\s+(?=(?:what|why|where|when|which|who|how|apa|berapa|bagaimana|mengapa|and for|dan untuk)\b)",
                                        question.strip(), flags=re.I)]
    if 1 < len(parts) <= 4:
        return _answer_parts(paper, text, text_source, parts, history)
    return _ask_one(paper, text, text_source, question, history)


def _ask_one(paper: dict, text: str, text_source: str, question: str, history: list[dict]) -> dict:
    """Conversational, 12-intent, section-aware, strictly zero-hallucination Paper Q&A."""
    sec_sents = _parse_paper_sections(text)
    if text_source.lower().startswith(("abstract","only abstract")):
        sec_sents = [("Abstract" if sec == "Provided text" else sec, sentence)
                     for sec, sentence in sec_sents]
    scope_lbl = text_source.split(":")[0].lower()
    if scope_lbl.startswith("only abstract"):
        scope_lbl = "abstract"
    title = paper.get("title") or "this paper"
    authors = [a for a in paper.get("authors") or [] if a and a.strip()]
    first_auth = authors[0].split()[-1] if authors else "Author"
    auth_short = f"{first_auth} et al." if len(authors) > 2 else (" & ".join(a.split()[-1] for a in authors) if authors else "Author")
    year = paper.get("year") or "n.d."

    # Always allow citation / quality questions even if abstract is short
    qa_model = _get_model("qa")
    qp_model = _get_model("qa_passage")
    f_model = _get_model("finding")
    ex_model = _get_model("explain")

    resolved = _metric_followup(question.strip(), history)
    eff_question = normalize_qa(resolved)
    followup_re = re.compile(
        r"^(tell\s+me\s+more|more\s+detail|elaborate|explain\s+(that|more|further)|why\??|how\s+so\??|what\s+else\??|continue|go\s+deeper|jelaskan\s+lebih)[.!?]*$",
        re.I,
    )
    is_followup = bool(followup_re.fullmatch(eff_question))
    prev_used = {h.get("text", "") for h in (history or []) if h.get("role") == "assistant"}
    if is_followup and history:
        prev_u = next((h.get("text", "") for h in reversed(history) if h.get("role") == "user" and not followup_re.fullmatch(h.get("text", "").strip())), "")
        if prev_u:
            eff_question = normalize_qa(prev_u)

    intent = "general"
    metric_requests = _METRIC.findall(eff_question)
    # A typed statistic is a constraint, not part of the topic to match.
    # Its value can be expressed as an abbreviation in the actual paper.
    if metric_requests:
        eff_question = _METRIC.sub(" ", eff_question)
    asks_change = re.search(
        r"\b(?:how much|berapa(?: persen)?)\b.*\b(increase|decrease|rise|fall|change|decline|peningkatan|penurunan|perubahan)\b",
        eff_question, re.I)
    assignment = bool(ASSIGNMENT_RE.search(eff_question) and re.search(r"\b(?:how|which|what|bagaimana|apa)\b",eff_question,re.I))
    asks_count = not metric_requests and not asks_change and bool(COUNT_QUERY.search(eff_question))
    if metric_requests:
        intent = "findings"
    elif re.search(r"\b(?:recommendations?|future (?:study|studies|research|work)|saran|rekomendasi|penelitian (?:mendatang|selanjutnya))\b",eff_question,re.I):
        intent = "implications"
    elif asks_count:
        intent = "sample"
    elif assignment:
        intent = "methods"
    elif asks_change:
        intent = "findings"
    elif re.search(r"\bhow did (?:the authors|they) (?:test|conduct|analy[sz]e)", eff_question, re.I):
        intent = "methods"
    elif re.search(r"\bwhat did (?:the authors|they|the study) (?:find|conclude)\b", eff_question, re.I):
        intent = "findings"
    elif qa_model and any(rx.search(eff_question) for _, rx in QA_SIGNALS):
        lbl, probs = _ml_predict(qa_model, eff_question, kind="qa")
        if probs.get(lbl, 0.0) >= 0.45:
            intent = lbl

    GENERIC_QA_WORDS = {
        "paper", "study", "article", "author", "authors", "research", "journal", "text",
        "summary", "summarize", "overview", "simple", "simply", "plain", "english", "jargon",
        "finding", "findings", "result", "results", "conclusion", "conclude", "main", "key",
        "method", "methods", "methodology", "design", "model", "analyze", "analysis", "test",
        "sample", "size", "population", "participants", "dataset", "data", "many", "much",
        "variable", "variables", "metric", "metrics", "measure", "measured", "indicator",
        "limitation", "limitations", "weakness", "bias", "future", "studies", "recommend",
        "recommendation", "recommendations", "implication", "implications", "practical",
        "mechanism", "work", "works", "why", "how", "what", "when", "where", "which", "who",
        "reliable", "quality", "strong", "strength", "cite", "citation", "apa", "thesis",
        "group", "groups", "sector", "sectors", "differ", "compare", "tell", "more", "explain",
        "penelitian", "jurnal", "hasil", "metode", "sampel", "keterbatasan", "saran", "variabel",
        "major", "did", "used", "use", "give", "brief", "points", "found", "find", "show", "report",
        "reported", "describe", "tested", "there", "any", "please", "could", "would", "they",
        "walk", "through", "tldr", "beginner", "like", "simplify", "idea", "down", "break",
        "tentang", "mengenai", "tolong", "artikel", "dilaporkan", "penulis", "ringkas", "inti", "utama", "singkat", "digunakan", "berapa", "jumlah", "ukuran",
        "jelaskan", "bahasa", "sederhana", "kesimpulan", "temuan", "responden", "studi",
        "designed", "conducted", "conclusions", "weaknesses", "caveats", "acknowledge",
        "datasets", "people", "included", "involved", "enrolled", "takeaways", "sentence",
        "reference", "style", "format", "citing", "mengutip", "sitasi", "cara", "evidence",
    }
    specific_q_terms = set(_tokens(eff_question)) - GENERIC_QA_WORDS
    if intent == "summary":
        specific_q_terms.difference_update({"gist", "synopsis", "general", "pokok", "gambaran", "umum"})
    if intent == "simple_explain":
        specific_q_terms.difference_update({"awam", "pemula", "orang", "everyday", "language", "words"})
    if intent == "variables":
        specific_q_terms.difference_update({"indikator", "diukur", "pengukuran", "instruments", "measures"})
    if intent == "methods":
        specific_q_terms.difference_update({"techniques", "technique", "teknik", "prosedur", "dipakai", "dilakukan"})

    if intent == "implications":
        specific_q_terms.difference_update({"directions","next","steps","further","work","practitioners",
                                            "suggest","propose","rekomendasi","selanjutnya","mendatang",
                                            "berikutnya","implikasi","praktis","penulis"})
    if intent == "sample":
        specific_q_terms.difference_update({"participated", "recruited", "surveyed", "investigate", "study", "examine", "participate", "take", "part", "involve", "cover", "include", "peserta", "berpartisipasi"})
    if assignment and not asks_count:
        specific_q_terms.difference_update({"assigned", "allocated", "assignment", "allocation"})
        sec_sents = [(sec,s) for sec,s in sec_sents if ASSIGNMENT_RE.search(s)]
    magnitude = None
    if asks_change:
        verb = asks_change.group(1).lower()
        specific_q_terms.difference_update({verb,"persen"})
        stems = {"rise": "ris(?:e|en)|rose", "fall": "fall(?:en)?|fell",
                 "peningkatan": "meningkat|naik|peningkatan", "penurunan":"menurun|turun|penurunan",
                 "perubahan":"berubah|perubahan"}
        change = re.compile(r"\b(?:" + stems.get(verb, verb + "d?") + r")\b", re.I)
        # Reject a year or sample size elsewhere in the sentence as a magnitude.
        magnitude = re.compile(rf"(?:{change.pattern})\s+(?:(?:by|of|about|approximately|nearly|over|roughly|from|sebesar|sebanyak|sekitar)\s+){{0,3}}[+-]?\d[\d,.]*(?:%|\b)|"
                               rf"\d+(?:\.\d+)?(?:%|\s+(?:percent|points?))\s+(?:{change.pattern})", re.I)

    def abstain():
        note = "another passage" if is_followup else "a passage"
        return {"answer": f"I couldn't find {note} that answers this in the available {scope_lbl}.",
                "quotes": [], "removed": 0, "followups": _suggest_followups(intent, history)}

    if not resolved:
        return abstain()

    # Require concrete terms together, including short acronyms and numeric constraints.
    specific_q_terms.update(re.findall(r"\b(?:[A-Z]{2}|\d+(?:\.\d+)?)\b", eff_question))
    required = _question_terms(" ".join(sorted(specific_q_terms)))
    # Preserve every requested concept when searching a translated topic.
    alternate = _bridge_query(eff_question)
    translated = None
    if alternate:
        untouched = specific_q_terms - set(_tokens(eff_question))
        omitted = set(_tokens(eff_question)) - specific_q_terms
        translated = _question_terms(" ".join((set(_tokens(alternate)) - GENERIC_QA_WORDS - omitted) | untouched))
        # Only use the alternate if it preserves all non-topic restrictions.
        if not translated:
            translated = None

    def supports(sentence):
        terms = _question_terms(sentence)
        return required <= terms or (translated is not None and translated <= terms)

    if metric_requests or asks_change or asks_count or intent == "sample":
        def matches_quantity(clause):
            if _OTHER_STUDY.search(clause) or not supports(clause):
                return False
            if magnitude and not magnitude.search(clause):
                return False
            if asks_count and not (_count_evidence(eff_question, clause) or
                                   (alternate and _count_evidence(alternate, clause))):
                return False
            return all(_metric_reported(name, clause) for name in metric_requests)

        # Match within a clause; quote the entire sentence to preserve caveats.
        sec_sents = [(sec, s) for sec, s in sec_sents if any(
            matches_quantity(clause) for clause in _CLAUSE_BOUNDARY.split(s))]
        if not sec_sents:
            return abstain()
    if assignment and not sec_sents:
        return abstain()
    if re.search(r"\b(where|when|which country|what year|kapan|di mana)\b", eff_question, re.I):
        # A recruitment count or design alone cannot support a place or date.
        if re.search(r"\b(where|which country|di mana)\b", eff_question, re.I):
            sec_sents = [(sec, s) for sec, s in sec_sents if COUNTRY_RE.search(s) or (LOCATION_RE.search(s) and not re.search(r"which country", eff_question, re.I))]
        else:
            sec_sents = [(sec, s) for sec, s in sec_sents if re.search(r"\b(?:19|20)\d{2}\b", s)]
        if not sec_sents:
            return abstain()
    if is_followup:
        sec_sents = [(sec, s) for sec, s in sec_sents if not any(s in prev for prev in prev_used)]
    if specific_q_terms:
        sec_sents = [(sec, s) for sec, s in sec_sents if supports(s)]
        if not sec_sents:
            return abstain()
    if is_followup and not sec_sents:
        return abstain()

    # 1. Citation & Literature-Review Usage helper
    if intent == "cite_use":
        a_str = ", ".join(authors[:6]) + (", et al." if len(authors) > 6 else "") if authors else "Unknown Author"
        venue = f" *{paper['venue']}*." if paper.get("venue") else ""
        doi = f" https://doi.org/{paper['doi']}" if paper.get("doi") else ""
        apa_ref = f"{a_str} ({year}). {title}.{venue}{doi}"
        if specific_q_terms or not paper.get("title"):
            return abstain()
        return {
            "answer": f"Here’s the reference from the available metadata.\n\n{apa_ref}",
            "quotes": [],
            "removed": 0,
            "followups": _suggest_followups(intent, history),
        }

    # 2. Evidence Quality & Reliability Critique (uses real journal metrics + study design + limitations)
    if intent == "critique_quality":
        ix = paper.get("index") or {}
        pts = []
        if ix.get("scopus_indexed"):
            q = f" ({ix['quartile']})" if ix.get("quartile") else ""
            sjr = f", SJR {ix['sjr']}" if ix.get("sjr") else ""
            pts.append(f"**Journal standing:** Indexed in Scopus{q}{sjr}.")
        elif ix.get("sinta_level"):
            pts.append(f"**Journal standing:** Accredited at SINTA {ix['sinta_level']} in Indonesia.")
        elif ix.get("tier") == 2:
            pts.append("**Journal standing:** Listed in DOAJ (peer-reviewed open-access journal).")
        else:
            pts.append("**Journal standing:** I have no verified ranking here.")
        if paper.get("citations") is not None:
            pts.append(f"**Scholarly impact:** {paper['citations']:,} recorded citations (published {year}).")
        quotes = []
        for label, pattern in (("Study design", METHOD_RE), ("Sample", SAMPLE_RE), ("Limitations", LIMITATION_RE)):
            for sec, sentence in sec_sents:
                if pattern.search(sentence) and sentence not in quotes:
                    quotes.append(sentence)
                    pts.append(f"**{label}** {sentence} [Q{len(quotes)}] (📍 Section: {sec})")
                    break
        pts.append(f"**Text checked:** {text_source}.")
        return {
            "answer": f"Here's an objective credibility check of **{auth_short} ({year})**:\n\n" + "\n\n".join(f"• {x}" for x in pts),
            "quotes": quotes,
            "removed": 0,
            "followups": _suggest_followups(intent, history),
        }

    if not sec_sents:
        return {
            "answer": "I don't have readable text (abstract or full text) for this paper yet, so I can't answer content questions without guessing. You can still ask me how to cite it or open the original source directly.",
            "quotes": [],
            "removed": 0,
            "followups": ["Give me an APA citation for this paper", "How strong & reliable is this paper?"],
        }

    sents = [s for _, s in sec_sents]

    # 3. Conversational Summary & Plain-English Simple Explanation (rich, multi-section)
    if intent in ("summary", "simple_explain"):
        def passages(pattern, section, limit=1):
            return [(sec, s) for sec, s in sec_sents
                    if pattern.search(s) or re.fullmatch(section, sec.split(" · PDF p.")[0], re.I)][:limit]

        simple = intent == "simple_explain"
        hdr = f"Here are the main points from the {scope_lbl} of **{title}**, in the authors’ words."
        slots = [
            ("What the authors asked" if simple else "Objective",
             passages(re.compile(r"\b(aims?|objective|purpose|bertujuan)\b", re.I), "objectives?")),
            ("How they studied it" if simple else "Methods and sample",
             passages(METHOD_RE, "methods?|metode") + passages(SAMPLE_RE, "sample|sampel")
             + passages(VAR_RE, "variables")),
            ("What they found" if simple else "Findings",
             passages(FINDING_RE, "results?|findings|hasil", 3)),
            ("What to keep in mind" if simple else "Limitations and next steps",
             passages(LIMITATION_RE, "limitations?|keterbatasan") + passages(FUTURE_REC_RE, "recommendations")),
        ]
        if not any(items for _, items in slots):
            slots = [("From the paper", sec_sents[:3])]
        chosen, parts = [], []
        for heading, items in slots:
            lines = []
            for sec, s in items:
                if s and s not in chosen:
                    chosen.append(s)
                    lines.append(f"{s} [Q{len(chosen)}] (📍 Section: {sec})")
            if lines:
                parts.append(f"**{heading}**\n" + " ".join(lines))
        avail = list(dict.fromkeys(sec for sec, _ in sec_sents))[:6]
        footer = f"\n\n*Sections read: {', '.join(avail)}.*" if avail else ""
        return {
            "answer": f"{hdr}\n\n" + "\n\n".join(parts) + footer,
            "quotes": chosen,
            "removed": 0,
            "followups": _suggest_followups(intent, history),
        }

    # 4. Flexible, synonym-expanded, section-aware deep retrieval for all other intents + open questions
    expanded_q = _expand_qa_query(eff_question) + " " + _bridge_terms(eff_question)
    bm = _bm25_scores(expanded_q, sents)
    q_terms = set(_tokens(expanded_q))
    sec_rx = SECTION_HINTS.get(intent)
    scored = []

    # A classifier score can rank passages but cannot establish evidence.
    evidence = {
        "sample": SAMPLE_RE, "methods": METHOD_RE, "variables": VAR_RE,
        "findings": FINDING_RE, "limitations": LIMITATION_RE,
        "implications": FUTURE_REC_RE, "compare_subgroups": COMPARE_RE,
        "mechanism": re.compile(r"\b(mechanism|through|mediated|via|mekanisme|melalui)\b", re.I),
    }
    for i, (sec, s) in enumerate(sec_sents):
        overlap = len(q_terms & set(_tokens(s)))
        if intent in evidence:
            section_name = sec.split(" · PDF p.")[0].lower()
            has_evidence = evidence[intent].search(s) or section_name == intent
            if intent == "findings":
                has_evidence = has_evidence or metric_requests or asks_change or section_name in ("results", "hasil")
            elif intent == "sample":
                has_evidence = asks_count or has_evidence
                if not asks_count and re.search(r"size|ukuran", eff_question, re.I):
                    has_evidence = SAMPLE_RE.search(s)
            elif intent == "methods":
                has_evidence = has_evidence or assignment
            if not has_evidence:
                continue
        elif not specific_q_terms or not overlap:
            continue

        sec_boost = 2.4 if (sec_rx and sec_rx.search(sec)) else 0.0
        role_score = 0.0

        # Dual-model scoring: combine trained qa_passage role probability + rule signals
        if qp_model and intent in ("methods", "sample", "variables", "findings", "limitations", "implications", "mechanism"):
            qpl, qpp = _ml_predict(qp_model, s, kind="qa_passage")
            if qpl == intent and qpp.get(intent, 0) >= 0.45:
                role_score += qpp[intent] * 4.5

        if intent == "methods":
            if METHOD_RE.search(s):
                role_score += 3.2
            if f_model:
                fl, fp = _ml_predict(f_model, s, kind="finding")
                if fl == "method" and fp.get("method", 0) >= 0.55:
                    role_score += fp["method"] * 3.0
        elif intent == "sample":
            if SAMPLE_RE.search(s) or COUNTRY_RE.search(s):
                role_score += 4.2
        elif intent == "variables":
            if VAR_RE.search(s):
                role_score += 4.5
        elif intent == "findings":
            if FINDING_RE.search(s):
                role_score += 3.5
            if f_model:
                fl, fp = _ml_predict(f_model, s, kind="finding")
                if fl == "finding" and fp.get("finding", 0) >= 0.55:
                    role_score += fp["finding"] * 3.2
        elif intent == "limitations":
            if LIMITATION_RE.search(s):
                role_score += 4.2
            if f_model:
                fl, fp = _ml_predict(f_model, s, kind="finding")
                if fl == "limitation" and fp.get("limitation", 0) >= 0.55:
                    role_score += fp["limitation"] * 3.2
        elif intent == "implications":
            if FUTURE_REC_RE.search(s):
                role_score += 5.2
            if LIMITATION_RE.search(s):
                role_score += 2.2
        elif intent == "mechanism":
            if ex_model:
                el, ep = _ml_predict(ex_model, s, kind="explain")
                if el in ("mechanism", "definition") and ep.get(el, 0) >= 0.52:
                    role_score += ep[el] * 3.5
        elif intent == "compare_subgroups":
            if COMPARE_RE.search(s):
                role_score += 4.2

        total = bm[i] * 2.2 + overlap * 0.9 + role_score + sec_boost
        scored.append((total, i, sec, s))

    if not scored:
        return abstain()

    by_section = {}
    quotes = []
    for _, _, sec, sentence in sorted(scored, reverse=True)[:5]:
        quotes.append(sentence)
        by_section.setdefault(sec, []).append((len(quotes), sentence))

    sec_blocks = []
    for sec_name, entries in by_section.items():
        paras = "\n\n".join(f"{para} [Q{qnum}]" for qnum, para in entries)
        sec_blocks.append(f"**📍 Section: {sec_name}**\n{paras}")

    intro = {
        "methods": "Here’s how the authors describe their approach.",
        "sample": "Here’s what the paper reports about the sample.",
        "findings": "Here’s what the authors report.",
        "variables": "These passages describe the measures used.",
        "limitations": "These passages are worth keeping in mind when interpreting the results.",
        "implications": "Here’s what the authors suggest.",
    }.get(intent, "Here’s the closest evidence I found.")
    if re.search(r"\b(?:apa|bagaimana|berapa|jelaskan|mengapa|tolong|saran|ringkas)\b", eff_question, re.I):
        intro = {"findings":"Berikut hasil yang dilaporkan penulis.",
                 "implications":"Berikut saran yang disampaikan penulis.",
                 "methods":"Berikut metode yang dijelaskan penulis.",
                 "sample":"Berikut keterangan tentang sampel penelitian."}.get(intent, "Berikut kutipan yang relevan dari artikel.")
    if is_followup:
        intro = "I found additional detail in the paper."
    return {
        "answer": intro + "\n\n" + "\n\n".join(sec_blocks),
        "quotes": quotes,
        "removed": 0,
        "followups": _suggest_followups(intent, history),
    }
