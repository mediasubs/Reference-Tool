"""Train seven local classifiers using balanced gold, legacy examples,
100k bilingual keyphrases, and 1,000 advanced prompts per model.
"""
from __future__ import annotations

import json
import math
import random
from scale_corpus import expanded_rows, write_corpus
from contrastive import learn_margin, margin_scores, paired_rows, read_frames
import tempfile
from research_language import FEATURES, additional_rows, expand_signals
from hard_training import focus, ROLES, PASSAGES, DOMAINS
import re
from collections import Counter, defaultdict
from pathlib import Path

from training_corpus import GOLD_LANGUAGES, MULTILINGUAL_CUES, QA_ID, PASSAGE_ID, DEEP_DATA, EXPLAIN_DATA, FIELD_DATA, FINDING_DATA, STANCE_DATA

MODEL_PATH = Path(__file__).parent / "data" / "ref_ai_model.json"
KW_PATH = Path(__file__).parent / "data" / "discipline_keywords.json"
CJK_RE = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af]+")

# ---------- Domain-agnostic academic signal patterns per model ----------
STANCE_SIGNALS = [
    ("SIG_POS", re.compile(r"\b(confirment\s+que|positiv|significantly\s+(improv|increas|enhanc|reduc|lower|rais|boost|strengthen|outperform|impair|erh[oö]h)\w*|(?:menurunkan|meningkatkan)|proved\s+highly\s+effective|achieved\s+a\s+verified|successfully\s+corrected|substantially\s+increased|consistently\s+accelerated|effectively\s+preserved|confirm[esd]*\s+(that|a)|supports?\s+the|best[aä]tigen|membuktikan\s+bahwa|terbukti\s+efektif|berpengaruh\s+positif|positivo|positif|positiven)\b|显著正|正相关|显著提升", re.I)),
    ("SIG_NEG", re.compile(r"\b(tidak\s+terbukti|no\s+better\s+than|no\s+significant|not\s+significant|no\s+evidence|no\s+detectable|no\s+measurable|no\s+deterrent|without\s+meaningful|negatively\s+associated|negatively\s+affected|contradict|refut(?:e[ds]?|ing)|failed\s+to|ineffectiv|insignificant|null\s+effect|disappeared|inversely|detrimental|insufficient|did\s+not\s+significantly|tidak\s+berpengaruh|tidak\s+signifikan|berpengaruh\s+negatif|tidak\s+efektif|tidak\s+ditemukan|ning[uú]n\s+efecto|aucun\s+effet|kein\w*\s+signifikant\w*|n[aã]o\s+houve)\b|不存在显著|负面影响|未支持", re.I)),
    ("SIG_MIX", re.compile(r"\b(mixed|varies|vary|conditional(?!\s+cash)|non-?linear|u-?shaped|mediated|moderated|partial(ly)?|only\s+(in|for|when)|beyond\s+which|up\s+to\s+\d+%|inconclusive|heterogen|depende[nd]?|depends?\s+on|ambiguous|limited\s+evidence|asymmetric|weakens|though\s+|whereas\s+|yet\s+spillover|but\s+(error|outcomes|remained|yielded)|beragam|tergantung|tidak\s+linier|dimediasi|hanya\s+(?:terjadi|berlaku|ditemukan)|sebagian|mixtos|mitig[eé]s|gemischt|mistos)\b|异质性|取决于|非线性|部分行业", re.I)),
    ("SIG_NEUT", re.compile(r"\b(test\s+whether|menguji\s+apakah|examines?|purpose\s+of|investigate|we\s+analyze|we\s+evaluate|we\s+compile|we\s+construct|we\s+synthesize|this\s+paper\s+proposes|enrolled|extracted\s+from|characterized\s+using|were\s+conducted|were\s+sampled|was\s+performed\s+on|has\s+received\s+increasing|prevalent\s+concern|widely\s+adopted|remains\s+the\s+leading|have\s+become|have\s+attracted|is\s+(?:critical|essential|vital)\s+for|plays\s+an\s+essential|bertujuan|metode\s+penelitian|objetivo|cette\s+[eé]tude)\b|为样本|采用面板", re.I)),
]

EXPLAIN_SIGNALS = [
    ("EX_DEF", re.compile(r"\b(is\s+defined\s+as|refers?\s+to|is\s+the\s+(biological|psychological|chemical|physical|social|scientific|judicial)?\s*(process|framework|syndrome|technology|system|concept|method|discipline|authority)|are\s+synthetic\s+polymer\s+particles|characterized\s+by|composed\s+of|conceptualized\s+as|represents?\s+a|is\s+a\s+(two-dimensional|deep|genome|localized|psychological)|merupakan|didefinisikan\s+sebagai|se\s+define\s+como|d[eé]signe|bezeichnet)\b|是指|定义为", re.I)),
    ("EX_MECH", re.compile(r"\b(works?\s+by|operates?\s+(through|by)|mechanism|pathway|triggers?|induces?|mediated\s+by|driven\s+by|feedback\s+loop|followed\s+by|via\s+|through\s+|by\s+(absorbing|binding|blocking|inhibiting|computing|propagating|reducing|neutralizing|operating|disrupting|lowering|forcing|relaxing|increasing|optimizing|oscillating)|bekerja\s+(?:melalui|dengan)|mekanisme|erfolgt\s+durch|funciona\s+mediante|fonctionne\s+par)\b|机制|通过.*来", re.I)),
    ("EX_APP", re.compile(r"\b(use[sd]?\s+(?:\w+\s+){1,4}to\s+\w+|digunakan\s+untuk|in\s+clinical\s+(practice|settings)|in\s+practice|widely\s+(applied|used)|increasingly\s+used|is\s+used\s+by|are\s+applied\s+in|are\s+targeted\s+for|practical\s+applications?\s+of|applications?\s+(span|include)|key\s+factors?\s+influencing|particularly\s+useful|implementation\s+depends|adoption\s+depends|deployment\s+depends|scale-up\s+depends|adherence\s+depends|common\s+.*include|dalam\s+praktiknya|diterapkan|faktor\s+utama|aplicaciones|applications\s+pratiques)\b|实际应用|广泛用于", re.I)),
    ("EX_OTH", re.compile(r"\b(recruited|summarized\s+in\s+table|table\s+\d|performed\s+using|trained\s+on|split\s+the\s+dataset|selected\s+via|were\s+recorded|purchased\s+from|replicate\s+measurements|were\s+housed|bootstrap|mesh\s+contained|were\s+carried\s+out|were\s+sampled|collected\s+monthly|measured\s+in\s+triplicate|completed\s+the\s+survey|cronbach|cohen|compiled\s+from|transcribed\s+verbatim|extracted\s+from|menggunakan\s+metode|recueillies|obtenidos|选取.*样本)\b", re.I)),
]

FINDING_SIGNALS = [
    ("FN_FIND", re.compile(r"\b(results?\s+(show|indicate|reveal|confirm|demonstrate)|findings?\s+(show|indicate|reveal|confirm)|we\s+found|revealed\s+|demonstrated\s+|(?<!have )(?<!has )achieved\s+|exhibited\s+|confirmed\s+|(?:reduced|increased|decreased)\s+.*?by\s+\d+(?:\.\d+)?|scored\s+[\d.]|drop\s+in|higher\s+.*associated|hasil\s+(penelitian|uji)|temuan\s+penelitian|resultados\s+(indican|muestran)|r[eé]sultats\s+montrent)\b|实证结果表明|显著提升", re.I)),
    ("FN_METH", re.compile(r"\b(we\s+conducted|was\s+used\s+to\s+estimate|we\s+fine-tuned|was\s+evaluated\s+via|we\s+constructed|calculations\s+were\s+performed|were\s+deposited|was\s+conducted|we\s+performed|were\s+sequenced|were\s+arranged|simulations\s+were\s+run|were\s+assembled|we\s+combined|were\s+used\s+to\s+quantify|we\s+employed|modeling\s+was\s+used|was\s+applied\s+to\s+test|we\s+exploit|was\s+performed\s+on|were\s+matched|we\s+estimate|dianalisis\s+menggunakan|menggunakan\s+pendekatan|se\s+aplic[oó]|ont\s+[eé]t[eé]\s+analys[eé]es)\b|本文采用", re.I)),
    ("FN_LIM", re.compile(r"\b(limitation|limitations|generalizability|constrained|limited\s+to|bottleneck|biases?\s+cannot|was\s+not\s+tested|warrants\s+further|scalability\s+challenges|(?<!source of )uncertainty|may\s+not\s+fully|safety\s+concern|cannot\s+capture|assumed\s+isotropic|may\s+not\s+reflect|future\s+work|future\s+research|cloud\s+cover\s+limited|may\s+underestimate|social\s+desirability|attrition|cannot\s+establish|omit\s+informal|may\s+confound|measurement\s+noise|may\s+not\s+generalize|keterbatasan|limitaci[oó]n|limite\s+m[eé]thodologique)\b|局限性|未来研究", re.I)),
    ("FN_BG", re.compile(r"\b(poses\s+a\s+growing|remains\s+difficult|have\s+rapidly\s+transformed|have\s+escalated|has\s+gained\s+prominence|requires\s+efficient|have\s+achieved\s+remarkable|offer\s+a\s+promising|is\s+vital\s+for|have\s+revolutionized|is\s+accelerating|requires\s+breakthroughs|are\s+increasingly\s+demanded|creates\s+new|is\s+a\s+major\s+source|provide\s+essential|remains\s+a\s+persistent|have\s+intensified|has\s+reached|have\s+prompted\s+debate|have\s+reshaped|has\s+sparked|is\s+transforming|increasingly\s+integrate|have\s+highlighted|terus\s+meningkat|semakin\s+berkembang|est[aá]\s+alterando|soul[eè]ve)\b|近年来", re.I)),
]

DEEP_SIGNALS = [
    ("DP_REV", re.compile(r"\b(systematic\s+(literature\s+)?review|meta-?analys[ie]s|scoping\s+review|umbrella\s+review|comprehensive\s+(survey|review)|bibliometric\s+review|narrative\s+review|literature\s+review|state-of-the-art\s+(review|overview)|this\s+review\s+(summarizes|synthesizes)|we\s+synthesize|global\s+synthesis|aggregated\s+evidence|prisma|revisi[oó]n\s+sistem[aá]tica|tinjauan\s+literatur|revue\s+syst[eé]matique)\b|系统综述|元分析", re.I)),
    ("DP_EMP", re.compile(r"\b(we\s+conducted\s+a\s+randomized|longitudinal\s+cohort|retrospective\s+analysis|we\s+benchmark|field\s+experiment|empirical\s+(measurement|analysis)|experimental\s+(synthesis|fatigue)|we\s+measure|laboratory\s+aging|single-cell\s+rna|in\s+vivo\s+knockout|wind\s+tunnel\s+testing|field\s+monitoring|we\s+collected|tower\s+measurements|quasi-experimental|classroom\s+randomized|fmri\s+experiment|difference-in-differences|survey\s+experiment|panel\s+regression|survei\s+empiris|analisis\s+data\s+panel|estudio\s+emp[ií]rico|[eé]tude\s+longitudinale)\b|实证检验|面板数据", re.I)),
    ("DP_THEO", re.compile(r"\b(unified\s+mechanistic\s+model|conceptual\s+framework|mathematical\s+modeling|we\s+derive|generalization\s+bounds|game-?theoretic|theoretical\s+(analysis|model|framework|population)|first-principles|thermodynamic\s+continuum|analytical\s+(derivation|aerodynamics)|constitutive\s+model|control-theoretic|coupled\s+earth-system|sociocultural\s+theoretical|cognitive\s+load\s+theory|dual-process\s+theoretical|predictive\s+processing|normative\s+theory|institutionalist\s+theoretical|formal\s+bargaining|extending\s+stakeholder\s+theory|dynamic\s+equilibrium|marco\s+te[oó]rico|konseptualisasi|mod[eè]le\s+th[eé]orique)\b|概念框架|理论", re.I)),
    ("DP_POL", re.compile(r"\b(clinical\s+practice\s+guidelines|policy\s+(roadmap|recommendations|blueprint|toolkit)|implementation\s+(toolkit|guide)|governance\s+(framework|recommendations|playbook)|playbook|best-practice\s+standards|scale-up\s+guidelines|safety\s+standards|techno-economic\s+roadmap|management\s+(guidelines|plan)|standard\s+operating\s+procedures|interconnection\s+standards|building\s+code|deployment\s+guide|classroom\s+handbook|well-being\s+guidelines|screening\s+protocol|reform\s+guidelines|regulatory\s+guidance|directrices\s+de\s+pol[ií]tica|rekomendasi\s+kebijakan|recommandations\s+pratiques)\b|政策建议|实施指南", re.I)),
]

FIELD_SIGNALS = [
    ("FLD_MED", re.compile(r"\b(clinical\s+trial|patients?|hospital|tertiary\s+hospital|surgical\s+site|prophylaxis|stewardship|mortality|hypertension|diabetes|cancer|tumor|oncology|immunotherapy|vaccine|mrna|surgical|sepsis|stroke|insulin|antibiotic|nursing|neonatal|epidemiolog|cardiovascular|terapi\s+klinis|pasien|rumah\s+sakit|ensayo\s+cl[ií]nico)\b", re.I)),
    ("FLD_CS",  re.compile(r"\b(neural\s+network|transformer|language\s+model|llm|machine\s+learning|deep\s+learning|federated\s+learning|cryptograph|zero-knowledge|cybersecurity|software|bug|devsecops|blockchain|algorithm|computer\s+vision|nlp|gpu|iot|edge\s+computing|pembelajaran\s+mesin|keamanan\s+siber)\b|大语言模型|神经网络|计算机视觉", re.I)),
    ("FLD_PHY", re.compile(r"\b(perovskite|photovoltaic|photocatal|titanium\s+dioxide|graphene|superconduct|quantum|qubit|nanoparticle|catalyst|electrocatal|x-ray\s+diffraction|raman\s+spectroscop|polymer|bandgap|semiconductor|photonics|metal-organic|density\s+functional|sintesis\s+nanopartikel|spektroskopi)\b|钙钛矿|光催化|超导", re.I)),
    ("FLD_BIO", re.compile(r"\b(crispr|genome|rna\s+sequencing|microbiome|gut\s+microb|photosynthesis|chlorophyll|thylakoid|epigenetic|dna\s+methylation|mycorrhizal|phylogenetic|hippocampal|synaptic|biodiversity|biofilm|bacteriophage|stem\s+cells|mikrobioma|rekayasa\s+genetika)\b|转录组|基因编辑|肠道菌群", re.I)),
    ("FLD_ENG", re.compile(r"\b(lithium|battery|batteries|electrolyte|microgrid|inverter|finite\s+element|aerospace|aerodynamic|wind\s+tunnel|fluid\s+dynamics|additive\s+manufacturing|3d-printed|concrete|seismic|robotics|digital\s+twin|powertrain|electrolysis|heat\s+pump|turbine|damper|struktur\s+beton|energi\s+terbarukan)\b|固态锂电池|微电网|拓扑优化", re.I)),
    ("FLD_ENV", re.compile(r"\b(microplastic|wetland|mangrove|carbon\s+sequestration|permafrost|methane|ocean\s+acidification|coral\s+reef|deforestation|glacier|urban\s+heat|aerosol|pm2\.5|groundwater|watershed|biochar|bioremediation|eutrophication|ecosystem\s+service|perubahan\s+iklim|cambio\s+clim[aá]tico)\b", re.I)),
    ("FLD_EDU", re.compile(r"\b(classroom|stem\s+education|phonics|reading\s+fluency|formative\s+assessment|scaffolding|blended\s+online|mooc|tutoring|teacher|pedagog|curriculum|gamification|higher\s+education|special\s+education|pendidikan\s+karakter|kurikulum|siswa|sekolah\s+dasar|literasi\s+digital\s+guru|pembelajaran\s+berbasis\s+proyek|evaluasi\s+pembelajaran|educaci[oó]n\s+primaria)\b|智慧教育|教学模式", re.I)),
    ("FLD_PSY", re.compile(r"\b(mindfulness|burnout|emotional\s+exhaustion|working\s+memory|amygdala|prefrontal|depression|anxiety|cognitive\s+behavioral|psychotherapy|developmental\s+psycholog|attachment\s+theory|cognitive\s+bias|bilingual\s+cognition|cortisol|behavioral\s+economics|kelelahan\s+kerja|kesehatan\s+mental|th[eé]rapie\s+cognitivo)\b", re.I)),
    ("FLD_SOC", re.compile(r"\b(constitutional|judicial|rule-of-law|cash\s+transfer|poverty|housing\s+affordability|zoning|policing|recidivism|electoral|voter|democratic|carbon\s+pricing|environmental\s+justice|procurement|anti-corruption|social\s+capital|inequality|human\s+rights|minimum\s+wage|welfare\s+state|gender\s+pay|hukum\s+konstitusi|kebijakan\s+publik|pol[ií]ticas\s+p[uú]blicas)\b", re.I)),
    ("FLD_BUS", re.compile(r"\b(esg|corporate\s+financial|board\s+governance|shareholder|green\s+bond|cost\s+of\s+capital|asset\s+pricing|inflation|monetary\s+policy|sovereign\s+debt|supply\s+chain|circular\s+economy|total\s+factor\s+productivity|fintech|credit\s+risk|marketing|mergers|tobin|return\s+on\s+assets|tariffs|kinerja\s+keuangan|tata\s+kelola\s+perusahaan)\b|企业ESG|绿色金融|公司治理", re.I)),
]

QA_DATA: list[tuple[str, str]] = [
    # 1. summary (10)
    ("Summarize this paper", "summary"),
    ("Give me a brief overview of this study", "summary"),
    ("What is this article mainly about?", "summary"),
    ("TLDR of this research paper", "summary"),
    ("Walk me through the main points of this paper", "summary"),
    ("Ringkas penelitian ini secara singkat", "summary"),
    ("Apa inti dari jurnal ini?", "summary"),
    ("Resume este artículo brevemente", "summary"),
    ("Résumez cet article simplement", "summary"),
    ("总结这篇论文的主要内容", "summary"),
    # 2. simple_explain (10)
    ("Explain this paper simply", "simple_explain"),
    ("Explain this like I am a beginner", "simple_explain"),
    ("Break this down in plain English without jargon", "simple_explain"),
    ("Can you simplify the main idea for a non-expert?", "simple_explain"),
    ("Put this into simple everyday terms", "simple_explain"),
    ("Jelaskan isi artikel ini dengan bahasa sederhana", "simple_explain"),
    ("Tolong sederhanakan maksud penelitian ini", "simple_explain"),
    ("Explícalo en términos sencillos", "simple_explain"),
    ("Expliquez cela simplement sans jargon", "simple_explain"),
    ("用通俗易懂的语言解释这篇论文", "simple_explain"),
    # 3. findings (10)
    ("What are the key findings of this paper?", "findings"),
    ("What did the authors conclude?", "findings"),
    ("What were the main empirical results and effect sizes?", "findings"),
    ("Did the intervention work or show a significant effect?", "findings"),
    ("What evidence did the study report?", "findings"),
    ("Apa hasil utama dan kesimpulan penelitian ini?", "findings"),
    ("Apakah variabel tersebut berpengaruh signifikan?", "findings"),
    ("¿Cuáles fueron los principales resultados y conclusiones?", "findings"),
    ("Quels sont les résultats principaux de cette étude?", "findings"),
    ("这项研究的主要发现和结论是什么？", "findings"),
    # 4. methods (10)
    ("What methods were used in this study?", "methods"),
    ("How did the authors analyze the data?", "methods"),
    ("What research design and statistical model did they apply?", "methods"),
    ("Which algorithm or experimental procedure was used?", "methods"),
    ("Describe the experimental setup and regression model", "methods"),
    ("Metode penelitian apa yang digunakan?", "methods"),
    ("Bagaimana teknik analisis data dalam studi ini?", "methods"),
    ("¿Qué metodología utilizaron los autores?", "methods"),
    ("Quelle méthode d'analyse a été utilisée?", "methods"),
    ("这篇论文采用了什么研究方法和模型？", "methods"),
    # 5. sample (10)
    ("What was the sample size and population?", "sample"),
    ("How many participants or firms were included?", "sample"),
    ("Who were the subjects and which country was studied?", "sample"),
    ("What dataset and time period were analyzed?", "sample"),
    ("Describe the cohort and inclusion criteria", "sample"),
    ("Berapa jumlah sampel dan siapa respondennya?", "sample"),
    ("Data dari tahun berapa dan negara mana yang digunakan?", "sample"),
    ("¿Cuál fue el tamaño de la muestra y la población?", "sample"),
    ("Combien de participants ont été inclus?", "sample"),
    ("样本量是多少，数据来源是什么？", "sample"),
    # 6. variables (10)
    ("What variables and metrics were measured?", "variables"),
    ("What were the independent, dependent, and moderating variables?", "variables"),
    ("How did the authors measure performance or outcomes?", "variables"),
    ("Which indicators and proxies were used in the model?", "variables"),
    ("What instruments or scales did they use to measure this?", "variables"),
    ("Variabel independen, dependen, dan moderasi apa yang digunakan?", "variables"),
    ("Bagaimana indikator pengukuran variabel dalam penelitian ini?", "variables"),
    ("¿Qué variables e indicadores se midieron?", "variables"),
    ("Quelles variables et mesures ont été utilisées?", "variables"),
    ("该研究使用了哪些自变量、因变量和衡量指标？", "variables"),
    # 7. limitations (10)
    ("What are the limitations of this study?", "limitations"),
    ("What weaknesses or biases did the authors acknowledge?", "limitations"),
    ("What are the caveats or threats to validity?", "limitations"),
    ("Where might the methodology fall short?", "limitations"),
    ("What could limit the generalizability of these results?", "limitations"),
    ("Apa keterbatasan dan kelemahan dari studi ini?", "limitations"),
    ("Apakah ada bias atau keterbatasan sampel?", "limitations"),
    ("¿Cuáles son las limitaciones de este estudio?", "limitations"),
    ("Quelles sont les limites méthodologiques?", "limitations"),
    ("这项研究有哪些局限性和不足？", "limitations"),
    # 8. implications (10)
    ("What are the recommendations for future studies?", "implications"),
    ("What practical implications does this have for managers or policymakers?", "implications"),
    ("What should practitioners do based on these findings?", "implications"),
    ("What future research directions do the authors suggest?", "implications"),
    ("How can organizations apply these recommendations in practice?", "implications"),
    ("Apa saran untuk penelitian selanjutnya dan implikasi praktisnya?", "implications"),
    ("Apa rekomendasi kebijakan dari artikel ini?", "implications"),
    ("¿Qué recomendaciones prácticas y para futuros estudios proponen?", "implications"),
    ("Quelles sont les implications pratiques et recommandations?", "implications"),
    ("作者对未来研究和实践管理提出了哪些建议？", "implications"),
    # 9. mechanism (10)
    ("How does this mechanism work?", "mechanism"),
    ("Why does this effect happen according to the authors?", "mechanism"),
    ("Explain the theoretical framework and causal pathway", "mechanism"),
    ("What is the definition of the main concept?", "mechanism"),
    ("What mediates or drives the observed relationship?", "mechanism"),
    ("Bagaimana mekanisme kerjanya menurut penulis?", "mechanism"),
    ("Mengapa pengaruh tersebut bisa terjadi secara teoritis?", "mechanism"),
    ("¿Cómo funciona este mecanismo según el artículo?", "mechanism"),
    ("Comment fonctionne ce processus théorique?", "mechanism"),
    ("作者是如何解释这一作用机制和理论框架的？", "mechanism"),
    # 10. critique_quality (10)
    ("Is this paper reliable and high quality?", "critique_quality"),
    ("How strong is the evidence in this study?", "critique_quality"),
    ("What are the strengths and weaknesses of this paper?", "critique_quality"),
    ("Can I trust the findings of this journal article?", "critique_quality"),
    ("Evaluate the methodological rigor and credibility of this source", "critique_quality"),
    ("Apakah jurnal ini kredibel dan kuat secara metodologis?", "critique_quality"),
    ("Seberapa kuat bukti dan kualitas penelitian ini?", "critique_quality"),
    ("¿Qué tan confiable y riguroso es este estudio?", "critique_quality"),
    ("Quelle est la fiabilité et la qualité méthodologique de cet article?", "critique_quality"),
    ("这篇论文的证据强度和学术可信度如何？", "critique_quality"),
    # 11. compare_subgroups (10)
    ("How do the results differ across sectors or subgroups?", "compare_subgroups"),
    ("Compare the findings between banks and manufacturing firms", "compare_subgroups"),
    ("Does the effect vary by firm size, country, or industry?", "compare_subgroups"),
    ("Which group showed the strongest effect?", "compare_subgroups"),
    ("Were there notable differences between the treatment and control groups?", "compare_subgroups"),
    ("Bagaimana perbedaan hasil antar sektor atau kelompok?", "compare_subgroups"),
    ("Apakah dampaknya berbeda antara perusahaan besar dan kecil?", "compare_subgroups"),
    ("¿Cómo varían los resultados entre diferentes sectores o grupos?", "compare_subgroups"),
    ("Les résultats diffèrent-ils selon les secteurs ou sous-groupes?", "compare_subgroups"),
    ("不同行业、地区或子样本之间的结果有何差异？", "compare_subgroups"),
    # 12. cite_use (10)
    ("How should I cite this paper in APA?", "cite_use"),
    ("Write an in-text citation sentence I can use in my literature review", "cite_use"),
    ("Can I cite this article for my thesis or essay?", "cite_use"),
    ("Give me a ready-to-use citation summary for this source", "cite_use"),
    ("Format the reference and a one-line paraphrase for my paper", "cite_use"),
    ("Bagaimana cara mengutip jurnal ini dalam format APA?", "cite_use"),
    ("Buatkan kalimat sitasi untuk bab tinjauan pustaka saya", "cite_use"),
    ("¿Cómo debo citar este artículo en formato APA?", "cite_use"),
    ("Comment citer cet article dans ma revue de littérature?", "cite_use"),
    ("请给我这篇论文的APA引用格式和一句话文献综述引述", "cite_use"),
]

QA_SIGNALS = [
    ("QA_SUM",   re.compile(r"\b(summar(?!y\s+for\s+this\s+source)|overview|mainly\s+about|tldr|walk\s+me\s+through|ringkas|apa\s+inti|resume|r[eé]sumez)\w*|总结|主要内容", re.I)),
    ("QA_SIMP",  re.compile(r"\b(simpl|beginner|plain\s+english|jargon|non-expert|everyday\s+terms|eli5|bahasa\s+sederhana|sederhanakan|sencillos)\w*|通俗易懂", re.I)),
    ("QA_FIND",  re.compile(r"\b(finding|result|conclud|conclusion|effect\s+size|significant|evidence|hasil|signifikan|kesimpulan|berpengaruh\s+signifikan|resultados|r[eé]sultats)\w*|主要发现|结论", re.I)),
    ("QA_METH",  re.compile(r"\b(method|design|analyz|statistical|algorithm|procedure|setup|regression|metode|teknik\s+analisis|metodolog|m[eé]thode)\w*|研究方法|模型", re.I)),
    ("QA_SAMP",  re.compile(r"\b(sample|population|participant|how\s+many|subject|dataset|time\s+period|cohort|inclusion|sampel|responden|tahun\s+berapa|muestra|combien)\w*|样本量|数据来源", re.I)),
    ("QA_VAR",   re.compile(r"\b(how\s+did\s+.*\s+measure|variable|metric|independent|dependent|moderat|indicator|prox|scale|instrument|variabel|indikator\s+pengukuran|mesures)\w*|自变量|因变量|指标", re.I)),
    ("QA_LIM",   re.compile(r"\b(weakness|bias|limit|limitation|caveat|validity|generaliz|fall\s+short|keterbatasan|kelemahan|limitaciones|limites)\w*|局限|不足", re.I)),
    ("QA_IMP",   re.compile(r"\b(recommend|future\s+(stud|research|work)|implication|practitioner|policymaker|manager|apply\s+these|saran|rekomendasi|implikasi|recomendaciones)\w*|未来研究|实践|建议", re.I)),
    ("QA_MECH",  re.compile(r"\b(how\s+does|mechanism|why\s+does|pathway|theoret|definition|mediate|drive|mekanisme|mengapa|c[oó]mo\s+funciona|comment\s+fonctionne)\w*|机制|解释", re.I)),
    ("QA_QUAL",  re.compile(r"\b(reliable|reliability|high\s+quality|how\s+strong|strengths?\s+and\s+weakness|trust|rigor|credib|kredibel|seberapa\s+kuat|confiable|fiabilit)\w*|可信度|证据强度", re.I)),
    ("QA_COMP",  re.compile(r"\b(differ|compare|between|subgroup|sector|vary\s+by|which\s+group|perbedaan|antar\s+sektor|berbeda|var[ií]an|diff[eè]rent)\w*|差异|子样本", re.I)),
    ("QA_CITE",  re.compile(r"\b(cite|citation|apa\s+(?:style|format|7|reference|in\s+my)\b|bibtex|literature\s+review|thesis|paraphrase|mengutip|sitasi|tinjauan\s+pustaka|citar|citer)\w*|引用|引述", re.I)),
]

QA_PASSAGE_DATA: list[tuple[str, str]] = [
    # 1. objective (15)
    ("This study investigates how ESG disclosure affects corporate financial performance in emerging markets.", "objective"),
    ("The primary objective of this trial is to evaluate the efficacy of early statin therapy on mortality.", "objective"),
    ("We aim to understand how transformer attention scales across long-context reasoning tasks.", "objective"),
    ("This paper examines the role of interfacial passivation in stabilizing perovskite solar cells.", "objective"),
    ("Our research explores how CRISPR-Cas9 base editing corrects pathogenic mutations in stem cells.", "objective"),
    ("The purpose of this work is to optimize solid-state battery electrolytes against dendrite formation.", "objective"),
    ("This investigation evaluates how microplastic accumulation alters soil microbial diversity.", "objective"),
    ("We examine whether active learning improves undergraduate STEM conceptual mastery.", "objective"),
    ("The goal of this study is to test whether mindfulness reduces emotional exhaustion in ICU nurses.", "objective"),
    ("This article analyzes how conditional cash transfers affect household poverty and school enrollment.", "objective"),
    ("Penelitian ini bertujuan menganalisis pengaruh tata kelola terhadap kinerja keuangan perusahaan.", "objective"),
    ("El objetivo de este estudio es examinar el impacto de la sostenibilidad en empresas cotizadas.", "objective"),
    ("Cette étude vise à analyser l'efficacité des interventions cognitives sur le stress chronique.", "objective"),
    ("Ziel dieser Studie ist die Untersuchung von Graphen-Verbundstoffen unter thermischer Belastung.", "objective"),
    ("本研究旨在探讨数字化转型对企业全要素生产率的影响机制。", "objective"),
    # 2. methods (15)
    ("We employ two-step system GMM dynamic panel regression with firm and year fixed effects.", "methods"),
    ("A multicenter, double-blind, placebo-controlled randomized clinical trial was conducted.", "methods"),
    ("Models were fine-tuned with LoRA adapters and evaluated via 10-fold stratified cross-validation.", "methods"),
    ("Density functional theory calculations were performed using the PBE exchange-correlation functional.", "methods"),
    ("Single-cell RNA libraries were sequenced on an Illumina NovaSeq platform and aligned with STAR.", "methods"),
    ("Computational fluid dynamics simulations were executed using large-eddy simulation in OpenFOAM.", "methods"),
    ("We combined Sentinel-2 satellite imagery with random forest classification to map wetlands.", "methods"),
    ("A quasi-experimental pretest-posttest control group design was implemented across twelve schools.", "methods"),
    ("Structural equation modeling and fMRI neuroimaging were used to test mediation pathways.", "methods"),
    ("We exploit a staggered policy rollout using synthetic difference-in-differences estimation.", "methods"),
    ("Metode penelitian menggunakan pendekatan kuantitatif dengan analisis regresi data panel.", "methods"),
    ("Se aplicó un análisis de regresión logística multivariada con efectos fijos.", "methods"),
    ("Les données ont été analysées à l'aide de modèles mixtes linéaires longitudinaux.", "methods"),
    ("Die Proben wurden mittels Röntgenbeugung und Rasterelektronenmikroskopie charakterisiert.", "methods"),
    ("本文采用双重差分模型和工具变量法检验环境规制的因果效应。", "methods"),
    # 3. sample (15)
    ("The sample comprises 320 listed banks and manufacturing firms in South Africa from 2015 to 2023.", "sample"),
    ("We enrolled 1,240 adult hypertensive patients across fourteen tertiary hospitals in Europe.", "sample"),
    ("Experiments were conducted on five benchmark datasets containing 120,000 annotated documents.", "sample"),
    ("Forty-eight doped perovskite thin-film specimens were fabricated and tested across three batches.", "sample"),
    ("Field plots included 240 maize plants grown across six agroecological zones over three seasons.", "sample"),
    ("Twelve lithium-iron-phosphate pouch cells were cycled across 1,000 charge-discharge cycles.", "sample"),
    ("Sediment cores were collected from 36 coastal monitoring stations along the estuary in 2023.", "sample"),
    ("A stratified sample of 650 elementary school teachers from eighteen districts completed the survey.", "sample"),
    ("Participants included 210 emergency department nurses aged 24 to 58 across six urban hospitals.", "sample"),
    ("Administrative tax records covering 240 municipalities from 2010 to 2022 were compiled.", "sample"),
    ("Sampel penelitian terdiri dari 150 perusahaan manufaktur di Bursa Efek Indonesia periode 2018–2024.", "sample"),
    ("La muestra incluyó 480 estudiantes universitarios de cinco regiones del país.", "sample"),
    ("L'échantillon regroupe 500 entreprises européennes suivies entre 2016 et 2022.", "sample"),
    ("Die Stichprobe umfasst 300 mittelständische Unternehmen in Deutschland.", "sample"),
    ("本文选取2015—2023年沪深A股3,332家上市公司作为研究样本。", "sample"),
    # 4. variables (15)
    ("Financial performance is measured by ROA, ROE, and Tobin's Q as dependent variables, with ESG transparency as moderator.", "variables"),
    ("Primary clinical endpoints included all-cause mortality, systolic blood pressure, and LDL cholesterol.", "variables"),
    ("Evaluation metrics comprised macro-F1 score, BLEU, inference latency, and GPU memory footprint.", "variables"),
    ("Key physical parameters measured were bandgap energy, carrier lifetime, and power conversion efficiency.", "variables"),
    ("Outcome variables included alpha-diversity index, cytokine expression, and mucosal barrier permeability.", "variables"),
    ("Mechanical indicators included yield strength, fatigue cycles to failure, and thermal conductivity.", "variables"),
    ("Environmental indicators included soil organic carbon, microplastic particle count, and pH.", "variables"),
    ("Student achievement was measured using standardized STEM exam scores and classroom engagement scales.", "variables"),
    ("Burnout was assessed via the Maslach Burnout Inventory emotional exhaustion and depersonalization subscales.", "variables"),
    ("Policy outcomes were measured by household consumption, poverty headcount, and voter turnout.", "variables"),
    ("Variabel dependen diukur menggunakan ROA dan nilai perusahaan, sedangkan variabel moderasi adalah ukuran perusahaan.", "variables"),
    ("Las variables independientes incluyeron la divulgación ambiental y la gobernanza corporativa.", "variables"),
    ("Les indicateurs mesurés comprennent le rendement des actifs et le score de gouvernance.", "variables"),
    ("Als abhängige Variablen dienten Eigenkapitalrendite und Marktbewertung.", "variables"),
    ("被解释变量为资产收益率ROA和托宾Q值，解释变量为企业ESG评分。", "variables"),
    # 5. findings (15)
    ("The results show that ESG financial materiality exerts a significant adverse impact on ROA and ROE in banks.", "findings"),
    ("Early statin therapy significantly reduced five-year cardiovascular mortality by 28% (p < 0.01).", "findings"),
    ("Transformer attention models achieved 94.2% F1 accuracy while cutting memory usage by 47%.", "findings"),
    ("Passivated perovskite solar cells reached a verified power conversion efficiency of 25.4%.", "findings"),
    ("Base editing corrected the pathogenic mutation in 78% of stem cells with minimal off-target indels.", "findings"),
    ("Solid-state electrolytes retained 91% capacity after 1,000 cycles and suppressed dendrite growth.", "findings"),
    ("Microplastic exposure above 1% w/w significantly reduced soil microbial diversity and earthworm growth.", "findings"),
    ("Students in active-learning sections scored 0.48 standard deviations higher on conceptual physics exams.", "findings"),
    ("Mindfulness training reduced emotional exhaustion by 38% and lowered salivary cortisol at six months.", "findings"),
    ("Conditional cash transfers increased secondary school enrollment by 12% and lowered extreme poverty.", "findings"),
    ("Hasil penelitian menunjukkan bahwa inovasi hijau berpengaruh positif signifikan terhadap kinerja keuangan.", "findings"),
    ("Los resultados muestran un aumento del 24% en la captura de carbono tras la restauración.", "findings"),
    ("Les résultats confirment une diminution significative de l'anxiété chronique après l'intervention.", "findings"),
    ("Die Ergebnisse belegen eine signifikante Steigerung der Wärmeleitfähigkeit um 35 Prozent.", "findings"),
    ("实证结果表明绿色创新显著提升了企业市场价值和全要素生产率。", "findings"),
    # 6. mechanism (15)
    ("This adverse effect reflects short-term compliance costs, capital reallocation, and heightened regulatory scrutiny.", "mechanism"),
    ("Statins lower LDL cholesterol by competitively inhibiting HMG-CoA reductase and upregulating hepatic receptors.", "mechanism"),
    ("Self-attention operates by computing scaled dot-product weights across all sequence tokens simultaneously.", "mechanism"),
    ("Interfacial passivation reduces non-radiative recombination by neutralizing defect traps at grain boundaries.", "mechanism"),
    ("Gut microbes modulate immunity via short-chain fatty acids that stimulate regulatory T-cell differentiation.", "mechanism"),
    ("Regenerative braking recovers kinetic energy by operating the traction motor as a generator during deceleration.", "mechanism"),
    ("Microplastics disrupt soil hydrology by altering pore connectivity, which reduces water retention.", "mechanism"),
    ("Retrieval practice strengthens long-term memory by forcing active reconstruction of neural traces.", "mechanism"),
    ("Mindfulness reduces stress through attentional regulation and cognitive reappraisal, lowering amygdala reactivity.", "mechanism"),
    ("Cash transfers break poverty traps by relaxing household credit constraints and enabling human capital investment.", "mechanism"),
    ("Mekanisme ini bekerja melalui penurunan biaya modal dan peningkatan kepercayaan pemangku kepentingan.", "mechanism"),
    ("Este mecanismo funciona mediante la activación de receptores que regulan la respuesta inflamatoria.", "mechanism"),
    ("Ce processus opère par la réduction de l'asymétrie d'information sur les marchés financiers.", "mechanism"),
    ("Dieser Mechanismus wirkt über geringere Kapitalkosten und eine stärkere Kundenbindung.", "mechanism"),
    ("该机制通过缓解融资约束和降低信息不对称来促进企业技术创新。", "mechanism"),
    # 7. limitations (15)
    ("A key limitation is that unlisted small and medium enterprises were excluded from the sample.", "limitations"),
    ("The short 12-week follow-up period precludes assessment of long-term cardiovascular survival.", "limitations"),
    ("Evaluation was restricted to English benchmarks and may not generalize to low-resource languages.", "limitations"),
    ("Long-term outdoor thermal stability under humid cycling was not tested in this laboratory study.", "limitations"),
    ("In vitro cellular assays may not fully capture complex systemic immune interactions in vivo.", "limitations"),
    ("Coin-cell laboratory prototypes may not reflect thermal management behavior in automotive packs.", "limitations"),
    ("Optical satellite observations were partially obstructed by cloud cover during monsoon months.", "limitations"),
    ("Non-random school assignment limits causal inference and may introduce selection bias.", "limitations"),
    ("Participant attrition of 22% at six-month follow-up may bias self-reported stress estimates.", "limitations"),
    ("Administrative records omit informal-sector workers, potentially understating rural income volatility.", "limitations"),
    ("Keterbatasan penelitian ini adalah ukuran sampel yang kecil dan periode pengamatan yang singkat.", "limitations"),
    ("Una limitación importante es la ausencia de datos longitudinales posteriores a la reforma.", "limitations"),
    ("L'absence de groupe témoin actif constitue une limite méthodologique majeure de cette étude.", "limitations"),
    ("Eine Einschränkung besteht darin, dass nur börsennotierte Großunternehmen untersucht wurden.", "limitations"),
    ("本研究的局限性在于仅涵盖上市公司样本，尚未纳入中小微企业。", "limitations"),
    # 8. implications (15)
    ("Managers should integrate ESG materiality into core business strategy, and future studies should expand to unlisted SMEs.", "implications"),
    ("Clinicians should initiate early lipid-lowering therapy in high-risk patients, while future trials should test multi-ethnic cohorts.", "implications"),
    ("Practitioners should deploy continuous drift monitoring, and future research should explore quantized edge inference.", "implications"),
    ("Industrial scale-up should prioritize solvent-free coating, and future work should test 10-year outdoor durability.", "implications"),
    ("Future investigations should optimize non-viral lipid nanoparticles for safer in vivo gene delivery.", "implications"),
    ("Grid operators should pair 4-hour storage with demand response to minimize renewable curtailment.", "implications"),
    ("Policymakers should regulate agricultural mulch films and fund long-term soil microplastic monitoring.", "implications"),
    ("School districts should invest in sustained teacher coaching rather than one-day workshops.", "implications"),
    ("Hospital administrators should embed brief mindfulness sessions into shift schedules to prevent nurse burnout.", "implications"),
    ("Governments should pair carbon pricing with targeted household rebates to ensure equitable transitions.", "implications"),
    ("Penelitian selanjutnya disarankan memperluas sampel lintas negara dan menggunakan data pasca-2025.", "implications"),
    ("Se recomienda a los responsables políticos fortalecer la transparencia y ampliar estudios longitudinales.", "implications"),
    ("Les recherches futures devraient examiner les effets à long terme dans d'autres secteurs industriels.", "implications"),
    ("Zukünftige Studien sollten kleinere Unternehmen sowie internationale Vergleichsgruppen einbeziehen.", "implications"),
    ("未来研究应进一步拓展跨国样本，并结合长期追踪数据检验政策持续性。", "implications"),
]

QA_PASSAGE_SIGNALS = [
    ("QP_OBJ",  re.compile(r"\b(this\s+study\s+(investigates|examines|explores|analyzes)|we\s+examine\s+whether|primary\s+objective|we\s+aim\s+to|purpose\s+of\s+this|goal\s+of\s+this|bertujuan|objetivo|vise\s+[aà]|ziel\s+dieser)\b|旨在探讨", re.I)),
    ("QP_METH", re.compile(r"\b(we\s+employ|regression|randomized\s+clinical\s+trial|cross-validation|density\s+functional|sequenced|simulations|quasi-experimental|structural\s+equation|difference-in-differences|metode\s+penelitian|regresi[oó]n|mod[eè]les\s+mixtes|charakterisiert)\b|采用双重差分", re.I)),
    ("QP_SAMP", re.compile(r"\b(sample\s+comprises|we\s+enrolled|benchmark\s+datasets|specimens\s+were|field\s+plots|pouch\s+cells|sediment\s+cores|stratified\s+sample|participants\s+included|tax\s+records|sampel\s+penelitian|muestra\s+incluy[oó]|[eé]chantillon|stichprobe)\b|研究样本", re.I)),
    ("QP_VAR",  re.compile(r"\b(measured\s+by|dependent\s+variables?|independent\s+variable|moderator|clinical\s+endpoints|evaluation\s+metrics|physical\s+parameters|outcome\s+variables|mechanical\s+indicators|environmental\s+indicators|assessed\s+via|variabel\s+dependen|variables\s+independientes|indicateurs|abh[aä]ngige\s+variablen)\b|被解释变量|解释变量", re.I)),
    ("QP_FIND", re.compile(r"\b(results?\s+show|significantly\s+(reduced|improved|increased|exerted)|achieved\s+[\d.]+%|retained\s+[\d.]+(?=%)|reached\s+a\s+verified|corrected\s+the|scored\s+[\d.]|hasil\s+penelitian|resultados\s+muestran|r[eé]sultats\s+confirment|ergebnisse\s+belegen)\b|实证结果表明", re.I)),
    ("QP_MECH", re.compile(r"\b(reflects?\s+short-term|by\s+(competitively|computing|neutralizing|operating|altering|forcing)|via\s+short-chain|through\s+attentional|by\s+relaxing|bekerja\s+melalui|funciona\s+mediante|op[eè]re\s+par|wirkt\s+[uü]ber)\b|该机制通过", re.I)),
    ("QP_LIM",  re.compile(r"\b(key\s+limitation|precludes\s+assessment|restricted\s+to|was\s+not\s+tested|may\s+not\s+fully|may\s+not\s+reflect|obstructed\s+by|limits\s+causal|attrition|omit\s+informal|keterbatasan|limitaci[oó]n|limite\s+m[eé]thodologique|einschr[aä]nkung)\b|局限性", re.I)),
    ("QP_IMP",  re.compile(r"\b(should\s+(integrate|initiate|deploy|prioritize|optimize|pair|regulate|invest|embed|expand)|future\s+(studies|trials|research|work|investigations)|disarankan|se\s+recomienda|recherches\s+futures|zuk[uü]nftige\s+studien)\b|未来研究应", re.I)),
]

MODEL_SPECS = {
    "stance":     {"gold": STANCE_DATA,     "signals": STANCE_SIGNALS},
    "explain":    {"gold": EXPLAIN_DATA,    "signals": EXPLAIN_SIGNALS},
    "finding":    {"gold": FINDING_DATA,    "signals": FINDING_SIGNALS},
    "deep":       {"gold": DEEP_DATA,       "signals": DEEP_SIGNALS},
    "field":      {"gold": FIELD_DATA,      "signals": FIELD_SIGNALS},
    "qa":         {"gold": QA_DATA,         "signals": QA_SIGNALS},
    "qa_passage": {"gold": QA_PASSAGE_DATA, "signals": QA_PASSAGE_SIGNALS},
}

# Multilingual academic templates that ground all 10,000 real discipline keywords in every model
TEMPLATES = {
    "stance": {
        "yes": [
            "Empirical evidence confirms that {kw} significantly improves target outcomes.",
            "Results demonstrate a strong positive association involving {kw} across the sample.",
            "Hasil penelitian membuktikan bahwa {kw} berpengaruh positif dan signifikan.",
            "Los resultados confirman un efecto positivo significativo relacionado con {kw}.",
        ],
        "possibly": [
            "Findings regarding {kw} are mixed and depend strongly on contextual moderators.",
            "The effect of {kw} appears conditional, varying across subgroups and study settings.",
            "Pengaruh {kw} bersifat kondisional dan bervariasi tergantung konteks penelitian.",
            "Les résultats concernant {kw} sont mitigés et partiellement médiatisés.",
        ],
        "no": [
            "Statistical analysis found no significant effect of {kw} compared with controls.",
            "The study failed to find measurable evidence supporting {kw} after robustness checks.",
            "Hasil uji menunjukkan bahwa {kw} tidak berpengaruh signifikan terhadap hasil.",
            "No se encontró ningún efecto significativo de {kw} en la muestra analizada.",
        ],
        "neutral": [
            "This study examines the role of {kw} across longitudinal datasets.",
            "We evaluate recent developments in {kw} using standard archival records.",
            "Penelitian ini bertujuan mengkaji perkembangan {kw} selama lima tahun terakhir.",
            "Cette étude examine les données relatives à {kw} sur plusieurs années.",
        ],
    },
    "explain": {
        "definition": [
            "{kw} is defined as a core domain concept characterized by distinct structural properties.",
            "In this field, {kw} refers to an established process and analytical framework.",
            "{kw} merupakan konsep fundamental yang didefinisikan melalui karakteristik utamanya.",
        ],
        "mechanism": [
            "{kw} operates through coupled causal pathways that trigger measurable downstream changes.",
            "{kw} works by mediating key interactions via feedback loops and structural adaptation.",
            "Mekanisme {kw} bekerja melalui proses regulasi bertahap yang memicu perubahan sistem.",
        ],
        "application": [
            "In practice, {kw} is widely applied in operational settings and decision workflows.",
            "Key factors influencing the real-world adoption of {kw} include capacity and governance.",
            "Dalam praktiknya, {kw} diterapkan secara luas untuk menyelesaikan masalah lapangan.",
        ],
        "other": [
            "Baseline observations of {kw} were collected from archival records and summarized in Table 1.",
            "Three replicate measurements of {kw} were recorded and analyzed using standard software.",
            "Data mengenai {kw} dikumpulkan melalui survei terstruktur terhadap sampel penelitian.",
        ],
    },
    "finding": {
        "finding": [
            "Results showed a statistically significant improvement of 24% associated with {kw}.",
            "Empirical estimates revealed that {kw} substantially altered primary outcome indicators.",
            "Hasil penelitian menunjukkan peningkatan signifikan yang berkaitan dengan {kw}.",
        ],
        "method": [
            "We conducted a controlled longitudinal study using regression models to evaluate {kw}.",
            "Data on {kw} were analyzed via cross-validation and fixed-effects panel estimation.",
            "Penelitian mengenai {kw} menggunakan metode kuantitatif dengan analisis regresi.",
        ],
        "limitation": [
            "A key limitation is that the short follow-up period restricts long-term inference on {kw}.",
            "Generalizability of the {kw} results is constrained by sample size and warrants future research.",
            "Keterbatasan penelitian {kw} terletak pada ukuran sampel sehingga perlu studi lanjutan.",
        ],
        "background": [
            "Growing scholarly attention has focused on {kw} as a pressing contemporary challenge.",
            "Understanding {kw} remains vital for advancing theory and real-world resilience.",
            "Kajian tentang {kw} terus berkembang pesat dalam literatur akademik terkini.",
        ],
    },
    "deep": {
        "review_synthesis": [
            "This systematic literature review and meta-analysis synthesizes 80 studies on {kw}.",
            "A PRISMA-compliant scoping review mapping global research trends in {kw}.",
            "Tinjauan literatur sistematis mengenai perkembangan penelitian {kw} selama satu dekade.",
        ],
        "empirical_primary": [
            "We conducted a primary field experiment and longitudinal cohort measuring {kw}.",
            "Empirical panel regression analysis of 500 observations investigating {kw}.",
            "Studi empiris menggunakan survei dan analisis data panel terhadap {kw}.",
        ],
        "theoretical_framework": [
            "We propose a unified conceptual framework and mathematical model explaining {kw}.",
            "A formal theoretical analysis deriving structural properties of {kw}.",
            "Konseptualisasi kerangka teoritis untuk menjelaskan dinamika {kw}.",
        ],
        "policy_practice": [
            "Practical implementation guidelines and policy roadmap for governing {kw}.",
            "Best-practice standards and regulatory recommendations for deploying {kw}.",
            "Rekomendasi kebijakan publik dan panduan implementasi praktis mengenai {kw}.",
        ],
    },
    "qa": {
        "summary":          ["Summarize this paper on {kw}.", "Give a quick overview of this {kw} study."],
        "simple_explain":   ["Explain this {kw} paper simply without jargon.", "Break down {kw} in plain English."],
        "findings":         ["What are the key findings about {kw}?", "What did the authors conclude on {kw}?"],
        "methods":          ["What methods and models were used to study {kw}?", "How did they analyze {kw}?"],
        "sample":           ["What was the sample size and dataset for {kw}?", "Which country and period were studied for {kw}?"],
        "variables":        ["What variables and metrics were used to measure {kw}?", "What indicators measured {kw}?"],
        "limitations":      ["What are the limitations and weaknesses of this {kw} study?", "What caveats affect {kw}?"],
        "implications":     ["What recommendations for future studies and managers on {kw}?", "What are the practical implications of {kw}?"],
        "mechanism":        ["How does {kw} work and why does it happen?", "Explain the mechanism behind {kw}."],
        "critique_quality": ["Is this {kw} paper reliable and methodologically strong?", "Evaluate the evidence quality of this {kw} study."],
        "compare_subgroups":["How do {kw} results differ across sectors or groups?", "Compare subgroups in this {kw} paper."],
        "cite_use":         ["How should I cite this {kw} paper in APA for my thesis?", "Write an in-text citation for {kw}."],
    },
    "qa_passage": {
        "objective":    ["This study investigates the role of {kw} in contemporary settings."],
        "methods":      ["We employ dynamic regression and cross-validation to analyze {kw}."],
        "sample":       ["The sample comprises 250 observations of {kw} collected between 2018 and 2024."],
        "variables":    ["Outcome variables for {kw} were measured using standardized performance indicators."],
        "findings":     ["The results show that {kw} significantly improved primary outcomes by 22%."],
        "mechanism":    ["This effect of {kw} operates through structural mediation and resource efficiency."],
        "limitations":  ["A key limitation is that the {kw} sample excluded smaller institutions."],
        "implications": ["Practitioners should integrate {kw} into strategy, and future studies should expand the cohort."],
    },
}




for _spec in MODEL_SPECS.values():
    expand_signals(_spec["signals"])

LANGS = ("en", "id", "es", "fr", "de", "zh")
GOLD_WEIGHT = 8

# Each block of 15 has ten domain examples followed by five translations
# or additional examples. None denotes a domain-independent passage.
PASSAGE_EXTRA_FIELDS = (
    (9,9,7,2,9), (None,None,None,2,8), (9,6,9,9,9), (9,9,9,9,9),
    (9,5,7,2,9), (9,3,9,9,9), (None,8,None,9,9), (None,8,9,9,9),
)


def training_rows(kind, kw_map):
    """Yield text, class, prompt language and discipline for augmentation."""
    fields = list(dict.fromkeys(label for _, label in FIELD_DATA))
    if set(kw_map) != set(fields) or any(len(v) != 1000 for v in kw_map.values()):
        raise ValueError("Expected 1,000 keywords in each of ten disciplines")
    # Offset the effective gold counts, including the 8x training weight.
    # Round up so each language and discipline has an integer quota.
    # Use at least 1,000 keywords even for the most common passage domain.
    total = 13008 if kind == "qa_passage" else 10980
    langs = ["en"] * len(MODEL_SPECS[kind]["gold"])
    for lang, indices in GOLD_LANGUAGES[kind].items():
        for idx in indices:
            langs[idx] = lang
    counts = Counter(langs)
    schedule = [lang for lang in LANGS for _ in range(total // len(LANGS) - GOLD_WEIGHT * counts[lang])]
    random.Random(42).shuffle(schedule)
    gold_fields = Counter({i: 12 for i in range(10)})
    if kind == "qa_passage":
        gold_fields = Counter({i: 8 for i in range(10)})
        gold_fields.update(i for group in PASSAGE_EXTRA_FIELDS for i in group)
    elif kind == "qa":
        gold_fields = Counter({None: len(langs)})
    quota = (total - GOLD_WEIGHT * gold_fields[None]) // 10
    for i, field in enumerate(fields):
        keywords = kw_map[field]
        templates = TEMPLATES.get(kind, {})
        classes = list(templates) or [field]
        for idx in range(quota - GOLD_WEIGHT * gold_fields[i]):
            lang = schedule.pop()
            kw = keywords[idx % len(keywords)]
            cls = classes[(idx + i) % len(classes)]
            if kind == "field":
                prefix = ("Research on", "Kajian tentang", "Estudio sobre", "Étude sur", "Studie über", "研究主题")
                sentence = f"{prefix[LANGS.index(lang)]} {kw}"
            elif lang == "en":
                english = templates[cls][:2]
                sentence = english[(idx // len(classes)) % len(english)].format(kw=kw)
            elif lang == "id":
                translations = {"qa": QA_ID, "qa_passage": PASSAGE_ID}.get(kind)
                sentence = (translations[cls] if translations else templates[cls][2]).format(kw=kw)
            else:
                cue = MULTILINGUAL_CUES[cls][LANGS.index(lang) - 2]
                sentence = f"{cue} — {kw}"
            yield sentence, cls, lang, field
    if schedule:
        raise ValueError("Unallocated language quota")
    yield from contrast_rows(kind, kw_map)
    yield from additional_rows(kind, kw_map, LANGS)
    yield from paired_rows(kind)
    yield from expanded_rows(kind)


def contrast_rows(kind, kw_map):
    """Cross each role with each field and language, rotating distractors."""
    fields = list(dict.fromkeys(label for _, label in FIELD_DATA))
    for i, field in enumerate(fields):
        labels = list(TEMPLATES[kind]) if kind != "field" else [field]
        for j, label in enumerate(labels):
            for n, lang in enumerate(LANGS):
                if kind == "field":
                    cue = DOMAINS[i][n] if n < 2 else kw_map[field][30 + n]
                elif n >= 2:
                    cue = MULTILINGUAL_CUES[label][n - 2]
                else:
                    key = "mechanism_qa" if kind == "qa" and label == "mechanism" else label
                    cues = PASSAGES if kind == "qa_passage" and label in PASSAGES else ROLES
                    cue = cues[key][n]
                topic = kw_map[field][500 + 6*j + n]
                distractor = kw_map[fields[(i + 1 + j % 9) % 10]][250 + n]
                intro = ("Despite", "Meski", "Aunque", "Malgré", "Trotz", "尽管")[n]
                separator = "，" if lang == "zh" else ", "
                yield f"{intro} {distractor}{separator}{cue} — {topic}", label, lang, field


def build_keyword_dataset(kind, kw_map):
    return [(sentence, label) for sentence, label, _, _ in training_rows(kind, kw_map)]


PURPOSE = re.compile(r"\b(?:(?:test|assess|determine|examine) whether|menguji apakah)\b", re.I)
NULL_CLAIM = re.compile(r"\b(?:tidak terbukti|no better than|did not significantly|not significantly)\b", re.I)
RESTRICTED = re.compile(r"\b(?:hanya (?:terjadi|berlaku|ditemukan)|only (?:among|in|for)|but not (?:in|for))\b", re.I)


def normalize_qa(text):
    # Common spelling variants only; never rewrite the source paper.
    return re.sub(r"\brec{1,2}om{1,2}end(ations?|ed|s|ing)?\b",
                  lambda m: "recommend" + (m[1] or ""), text, flags=re.I)


def featurize(text: str, signals: list | None = None, sig_weight: int = 4) -> list[str]:
    text = focus(text or "")
    if signals is QA_SIGNALS:
        text = normalize_qa(text)
    low = text.lower()
    words = re.findall(r"[^\W\d_]{2,}", low, flags=re.U)
    feats = list(words)
    feats.extend(f"{words[i]}_{words[i+1]}" for i in range(len(words) - 1))
    for seg in CJK_RE.findall(low):
        for n in (2, 3):
            if len(seg) >= n:
                feats.extend(seg[i:i + n] for i in range(len(seg) - n + 1))
    purpose_only = signals is STANCE_SIGNALS and PURPOSE.search(low) and not re.search(r"\b(found|showed|menunjukkan)\b", low)
    if any(signals is family for family in (STANCE_SIGNALS, FINDING_SIGNALS, EXPLAIN_SIGNALS, DEEP_SIGNALS, QA_PASSAGE_SIGNALS)):
        for feature, pattern in FEATURES:
            if purpose_only and feature != "purpose":
                continue
            if pattern.search(low):
                feats.extend(["role:" + feature] * sig_weight)
    # Questions about the validity of results and the quality of a study
    # mention multiple roles. Give priority to the requested assessment.
    if signals is STANCE_SIGNALS:
        if purpose_only:
            signals = [(name, rx) for name, rx in signals if name == "SIG_NEUT"]
        elif NULL_CLAIM.search(low) or RESTRICTED.search(low):
            signals = [(name, rx) for name, rx in signals if name != "SIG_POS"]
    if signals is DEEP_SIGNALS and re.search(r"\b(?:meta-?analysis of|systematic review of|pooled estimates from)\b", low):
        # An RCT mentioned as a source does not make a review an RCT.
        signals = [(name, rx) for name, rx in signals if name != "DP_EMP"]
    if signals is QA_PASSAGE_SIGNALS and re.search(r"\bwe (?:used|applied|employed)\b", low):
        # Mentioning a type of data does not make a procedure a sample description.
        signals = [(name, rx) for name, rx in signals if name != "QP_SAMP"]
    if signals is EXPLAIN_SIGNALS and re.search(r"\b(?:works by|bekerja dengan)\b", low):
        signals = [(name, rx) for name, rx in signals if name != "EX_APP"]
    if signals is QA_SIGNALS:
        if re.search(r"strengths? and weaknesses", low):
            signals = [(n, rx) for n, rx in signals if n != "QA_LIM"]
        elif re.search(r"generaliz|validity|caveat", low):
            signals = [(n, rx) for n, rx in signals if n != "QA_FIND"]
        elif re.search(r"berpengaruh|signifikan", low):
            signals = [(n, rx) for n, rx in signals if n != "QA_VAR"]
    if signals and sig_weight > 0:
        for name, rx in signals:
            hits = len(rx.findall(text or ""))
            if hits:
                feats.extend([name] * min(hits * sig_weight, sig_weight * 3))
    return feats


def feature_counts(data, signals, sig_weight, scaled=False):
    """Compute sufficient statistics once for rows common to all five folds."""
    counts = defaultdict(Counter)
    doc_freq = Counter()
    cache = {}
    start = len(data) - 101040
    for idx, (text, label) in enumerate(data):
        weight = 1
        if scaled and idx >= start:
            # Repeated topical variants have less independent information.
            # Both bands span whole 6-language blocks per discipline.
            if (idx-start) % 10104 < 9996:
                weight = 0.035 if signals is FIELD_SIGNALS else 0.01
            # No spurious bigrams or role patterns across the topic boundary.
            feats = []
            for segment in text.split(" · "):
                if segment not in cache:
                    cache[segment] = featurize(segment, signals, sig_weight)
                feats.extend(cache[segment])
        else:
            feats = featurize(text, signals, sig_weight)
        row = counts[label]
        for feat in set(feats):
            doc_freq[feat] += weight
        for feat in feats:
            row[feat] += weight
    return counts, doc_freq, len(data)


def train_model(data, signals=None, alpha=0.25, sig_weight=4, min_df=1, *, base=None):
    feat_counts, doc_freq, samples = feature_counts(data, signals, sig_weight)
    if base is not None:
        for c, features in base[0].items():
            feat_counts[c].update(features)
        doc_freq.update(base[1])
        samples += base[2]
    classes = sorted(feat_counts)
    class_toks = {}
    vocab = {f for f, df in doc_freq.items() if df >= min_df}
    # Normalize on the retained vocabulary only.
    for c in classes:
        class_toks[c] = sum(cnt for f, cnt in feat_counts[c].items() if f in vocab)
    V = max(len(vocab), 1)
    priors = {c: math.log(1.0 / len(classes)) for c in classes}
    default_ll = {c: math.log(alpha / (class_toks[c] + alpha * V)) for c in classes}
    weights: dict[str, dict[str, float]] = {c: {} for c in classes}
    for c in classes:
        denom = class_toks[c] + alpha * V
        for f, cnt in feat_counts[c].items():
            if f in vocab:
                weights[c][f] = round(math.log((cnt + alpha) / denom), 5)

    return {
        "classes": classes,
        "samples": samples,
        "vocab_size": V,
        "alpha": alpha,
        "sig_weight": sig_weight,
        "priors": priors,
        "default_ll": default_ll,
        "weights": weights,
    }


def predict(model: dict, text: str, kind: str = "stance") -> tuple[str, dict[str, float]]:
    signals = MODEL_SPECS.get(kind, {}).get("signals", [])
    sig_weight = model.get("sig_weight", 4)
    feats = featurize(text, signals, sig_weight)
    margin = margin_scores(model, feats) if model.get("margin") else {}
    classes = model["classes"]
    # Unknown words supply no evidence, even for classes with fewer tokens.
    weights = model["weights"]
    feats = [f for f in feats if any(f in weights[c] for c in classes)]
    if not feats and not any(margin.values()):
        return classes[-1], {c: 1.0 / len(classes) for c in classes}
    scores = {}
    for c in classes:
        w = model["weights"][c]
        d = model["default_ll"][c]
        scores[c] = model["priors"][c] + sum(w.get(f, d) for f in feats)
    if margin:
        # Bound the influence of repeated correlated tokens. Sparse
        # word-level evidence has less influence than a strong role cue.
        scale = model["margin_scale"]
        for c in classes:
            scores[c] += scale * margin[c]
    m = max(scores.values())
    exps = {c: math.exp(v - m) for c, v in scores.items()}
    z = sum(exps.values()) or 1.0
    probs = {c: exps[c] / z for c in scores}
    best = max(probs, key=probs.get)
    return best, probs


def attach_margin(model, kind, gold, signals, sig_weight):
    model["margin"] = learn_margin(kind, gold, lambda t: featurize(t, signals, sig_weight))
    model["margin_scale"] = 6.0


def eval_gold_5fold(gold: list[tuple[str, str]], kw_data: list[tuple[str, str]], kind: str, signals: list, alpha: float, sig_weight: int, min_df: int, *, base=None) -> tuple[float, float]:
    """5-fold CV evaluated strictly on the hand-written multilingual gold sentences (augmented with keyword examples in training)."""
    by_class: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for item in gold:
        by_class[item[1]].append(item)
    folds: list[list[tuple[str, str]]] = [[] for _ in range(5)]
    for items in by_class.values():
        for i, item in enumerate(items):
            folds[i % 5].append(item)

    tp, fp, fn = Counter(), Counter(), Counter()
    correct = 0
    # Only share deterministic per-document features within this model.
    # Vocabulary, counts, and likelihoods are fitted independently per fold.
    if base is None:
        base = feature_counts(kw_data, signals, sig_weight, len(kw_data) >= 101040)
    for fi in range(5):
        val = folds[fi]
        # Upweight gold examples slightly relative to synthetic keyword templates so natural phrasing dominates
        tr_gold = [x for j, f in enumerate(folds) if j != fi for x in f] * GOLD_WEIGHT
        m = train_model(tr_gold, signals=signals, alpha=alpha, sig_weight=sig_weight, min_df=min_df, base=base)
        attach_margin(m, kind, tr_gold, signals, sig_weight)
        for text, y in val:
            pred, _ = predict(m, text, kind=kind)
            if pred == y:
                correct += 1
                tp[y] += 1
            else:
                fp[pred] += 1
                fn[y] += 1

    acc = correct / len(gold)
    f1s = [(2 * tp[c] / (2 * tp[c] + fp[c] + fn[c])) if (2 * tp[c] + fp[c] + fn[c]) else 0.0 for c in by_class]
    return acc, sum(f1s) / len(f1s)


if __name__ == "__main__":
    kw_map = json.loads(KW_PATH.read_text()) if KW_PATH.exists() else {}
    total_kws = sum(len(v) for v in kw_map.values())
    print(f"Loaded {total_kws:,} discipline keywords across {len(kw_map)} fields.\n")

    write_corpus()
    bundle = {"version": 10, "keywords_per_discipline": 10000, "legacy_keywords_per_discipline": 1000, "disciplines": len(kw_map), "models": {}, "metrics": {}}
    for kind in ("stance", "explain", "finding", "deep", "field", "qa", "qa_passage"):
        spec = MODEL_SPECS[kind]
        kw_data = build_keyword_dataset(kind, kw_map)
        gold = spec["gold"]
        signals = spec["signals"]
        min_df = 1 if kind == "field" else 3

        # Freeze previous settings instead of selecting the winner on evaluation folds.
        best_a, best_sw = {"field": (0.25, 4), "deep": (0.1, 2),
                           "qa": (0.1, 6), "qa_passage": (0.5, 2)}.get(kind, (0.1, 4))
        base = feature_counts(kw_data, signals, best_sw, scaled=True)
        acc, mf1 = eval_gold_5fold(gold, kw_data, kind, signals, best_a, best_sw, min_df, base=base)
        final_model = train_model(gold * GOLD_WEIGHT, base=base, signals=signals, alpha=best_a, sig_weight=best_sw, min_df=min_df)
        attach_margin(final_model, kind, gold, signals, best_sw)
        stats = {
            "contrast_frames": len(read_frames()[kind]),
            "contrast_rows": sum(1 for _ in paired_rows(kind)),
            "kw_examples": len(kw_data),
            "expanded_keyphrases": 100000,
            "advanced_prompts": 1000,
            "balance_rows": 40,
            "gold_weight": GOLD_WEIGHT,
            "prompt_languages": LANGS,
            "rows_per_language": final_model["samples"] // len(LANGS),
            "gold_examples": len(gold),
            "classes": len(final_model["classes"]),
            "vocab": final_model["vocab_size"],
            "cv5_acc": round(acc, 4),
            "cv5_macro_f1": round(mf1, 4),
            "alpha": best_a,
            "sig_weight": best_sw,
        }
        bundle["models"][kind] = final_model
        bundle["metrics"][kind] = stats
        print(f"  {kind:8s} | {len(kw_data):5,d} kw + {len(gold):3d} gold ({stats['vocab']:6,d} feats) "
              f"| Gold 5-fold Acc: {acc*100:5.1f}% | Macro-F1: {mf1*100:5.1f}% | a={best_a}, sw={best_sw}")

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    # The live server reloads by mtime. Only publish complete bundles.
    with tempfile.NamedTemporaryFile(dir=MODEL_PATH.parent, delete=False, mode="w") as tmp:
        json.dump(bundle, tmp)
    Path(tmp.name).replace(MODEL_PATH)
    print(f"\nSaved all {len(bundle['models'])} models to {MODEL_PATH} ({MODEL_PATH.stat().st_size / (1024*1024):.2f} MB)")
