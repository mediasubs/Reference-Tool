"""Role examples for academic prose, ordered en/id/es/fr/de/zh.

Use the same topic for all competing roles within a block. Topic words alone
must not predict whether an author is describing methods or reporting results.
"""
import re

BANK = {
"stance": {
"yes":"Participants improved markedly and surpassed controls|Kelompok intervensi menunjukkan perbaikan nyata|El programa mejoró el rendimiento|Le traitement a amélioré les scores|Die Leistung stieg deutlich|干预显著提高了表现",
"no":"Any apparent advantage vanished after adjustment|Tidak ada pengaruh bermakna setelah penyesuaian|No hubo diferencias entre grupos|Aucune différence entre groupes|Kein Unterschied nach Anpassung|调整后两组无显著差异",
"possibly":"The advantage varied by site and was confined to larger centers|Manfaat terbatas pada lokasi tertentu|El beneficio depende del contexto|Les effets varient selon le groupe|Die Wirkung hängt vom Alter ab|效应因地区而异",
"neutral":"We sought to determine if the measures were related|Kami mengkaji apakah terdapat hubungan|Se examinó la relación|Nous étudions cette association|Wir untersuchen den Zusammenhang|本文探讨两者的关系"},
"explain":{
"definition":"This term means a persistent departure from baseline|Konsep ini merujuk pada perubahan yang menetap|El término significa una diferencia estable|Ce terme désigne un changement durable|Der Begriff bezeichnet eine Abweichung|该术语是指持续偏差",
"mechanism":"The response arises because the initial change triggers feedback|Perubahan ini terjadi karena adanya umpan balik|Ocurre porque existe retroalimentación|Cela se produit car le système réagit|Dies geschieht durch Rückkopplung|这种现象源于反馈机制",
"application":"The method was used to guide planning and allows teams to identify gaps|Teknik ini dipakai untuk perencanaan|Se utiliza para la planificación|Cette méthode sert à planifier|Zur Planung wird das Verfahren eingesetzt|该方法可用于制定计划",
"other":"The work took place during two reporting periods|Catatan dikumpulkan sepanjang tahun|Los archivos se guardaron en abril|Les relevés ont été archivés|Die Daten wurden archiviert|记录于年底存档"},
"finding":{
"background":"Missing information remains a major concern worldwide|Masalah ini masih menjadi tantangan besar|Persiste un problema mundial|La situation demeure préoccupante|Ein weltweites Problem bleibt bestehen|这一问题仍然普遍存在",
"method":"We used independent reviewers to code responses and assigned cases randomly|Kami menganalisis data menggunakan dua penilai|Se analizaron datos retrospectivos|Nous avons analysé les observations|Wir analysierten die Daten|我们对数据进行回归分析",
"finding":"Estimates indicate a significant gain and a net decrease in errors|Terjadi penurunan kesalahan sebesar dua persen|Se observó una reducción|Une hausse a été constatée|Die Werte sanken deutlich|结果显示明显改善",
"limitation":"Selection may distort estimates and restrict their generalizability|Hasil sulit digeneralisasi karena bias seleksi|El sesgo limita la interpretación|La sélection limite la généralisation|Die Übertragbarkeit ist eingeschränkt|选择偏差限制了推广性"},
"deep":{
"empirical_primary":"An experimental evaluation using measurements recorded at three sites|Data primer diperoleh dari pengamatan langsung|Análisis de datos originales|Étude de terrain sur données originales|Feldstudie mit neuen Messungen|基于实地调查的研究",
"review_synthesis":"Combining published evidence across prior investigations|Sintesis hasil penelitian sebelumnya|Síntesis de estudios previos|Synthèse des travaux antérieurs|Überblick über frühere Studien|对既往研究进行综合分析",
"theoretical_framework":"A conceptual model derived from general principles|Model konseptual berdasarkan teori|Modelo conceptual de equilibrio|Cadre conceptuel unifié|Ein konzeptionelles Modell|构建概念模型",
"policy_practice":"Implementation guidance and operating standards for local authorities|Petunjuk penerapan bagi pembuat kebijakan|Guía de aplicación práctica|Guide de mise en œuvre|Leitfaden für die Umsetzung|实施指南与政策建议"},
"qa":{
"summary":"What is the gist of the work?|Apa gambaran umum tulisan ini?|Dame un resumen|Donnez un aperçu|Bitte kurz zusammenfassen|请概述文章",
"simple_explain":"Can you put it in everyday words?|Jelaskan untuk orang awam|Explícalo sin tecnicismos|Expliquez sans jargon|Einfach für Laien erklären|请用通俗语言解释",
"findings":"How large was the observed difference?|Apa yang ditemukan dalam kajian?|Qué se encontró|Que révèle cette étude|Was wurde festgestellt|研究发现了什么",
"methods":"Which technique did the researchers employ?|Teknik apa yang digunakan?|Qué procedimiento se utilizó|Quelle technique a été employée|Wie wurde vorgegangen|采用什么研究方法",
"sample":"Who qualified to take part?|Siapa yang menjadi peserta?|Quién participó|Qui a participé|Wer nahm teil|哪些人参加了研究",
"variables":"What indicators measure performance?|Indikator apa yang diukur?|Qué indicadores se midieron|Quels indicateurs ont été mesurés|Welche Messgrößen wurden erhoben|测量了哪些指标",
"limitations":"Could bias explain away the estimates?|Apa batasan analisis?|Qué limitaciones existen|Quelles limites faut-il considérer|Welche Einschränkungen gibt es|有哪些局限性",
"implications":"What steps should follow this work?|Apa tindak lanjut penelitian?|Qué acciones se recomiendan|Quelles suites proposer|Was empfehlen die Autoren|有何实践建议",
"mechanism":"What drives this process?|Bagaimana cara kerjanya?|Cómo funciona esto|Comment cela fonctionne|Wie funktioniert das|原理是什么",
"critique_quality":"Is this evidence convincing?|Bisakah penelitian ini dipercaya?|Es fiable la evidencia|Ces preuves sont-elles crédibles|Wie glaubwürdig ist das|证据可靠吗",
"compare_subgroups":"Who benefited more across the groups?|Kelompok mana yang paling diuntungkan?|Qué grupo mejoró más|Quel groupe a le plus bénéficié|Welche Gruppe profitiert mehr|哪一组获益更多",
"cite_use":"How do I list this in the bibliography?|Bagaimana menulis daftar pustaka?|Cómo lo cito|Comment le citer|Wie zitiere ich das|如何引用本文"},
"qa_passage":{
"objective":"We aimed to establish the direction of association|Tujuan kami menilai hubungan|El propósito era evaluar la asociación|Notre but était de vérifier le lien|Ziel war die Untersuchung|研究目的是评估关联",
"methods":"We used a new procedure to estimate trends in the series|Kami menerapkan metode observasi|Utilizamos un método nuevo|Nous avons utilisé une méthode robuste|Ein neues Verfahren wurde angewandt|采用新的分析方法",
"sample":"The cohort included 370 individuals drawn from three settings|Sebanyak 300 orang berpartisipasi|Participaron 500 personas|La cohorte comptait 120 adultes|Die Gruppe umfasste 230 Personen|共有两百名受试者",
"variables":"The outcome was quantified using an ordinal scale|Luaran diukur berdasarkan skor baku|La variable se midió con una escala|La mesure repose sur un indice|Der Wert wurde per Skala erfasst|采用量表测量结果",
"findings":"There was a marked reduction and participants were more likely to finish|Skor meningkat secara bermakna|Los valores aumentaron|Une différence a été observée|Es gab einen Rückgang|结果显示分数显著增加",
"mechanism":"This pattern may arise because demand exceeds supply|Hal ini terjadi karena peningkatan permintaan|El mecanismo actúa mediante cambios internos|Ce mécanisme agit par rétroaction|Der Effekt entsteht durch Rückkopplung|效应通过反馈产生",
"limitations":"Estimates may be biased by missing records|Bias seleksi membatasi kesimpulan|Los datos incompletos limitan el análisis|Les biais restreignent les conclusions|Die Aussagekraft ist begrenzt|数据缺失限制了分析",
"implications":"Additional investigations should explore alternative settings|Riset berikutnya perlu mencakup wilayah lain|Se aconseja investigar otros lugares|Des études complémentaires sont nécessaires|Weitere Untersuchungen sind nötig|后续研究应扩大范围"}
}

# Additional subject vocabulary for short titles with few contextual clues.
SUBJECTS = {
"Medicine & Health":"Clinical nutrition and cardiac disease|Gizi dan pelayanan klinis|Salud pública y prevención|Médecine et santé|Klinische Versorgung|临床营养与疾病",
"Computer Science & AI":"Computing and natural language processing|Pemrosesan bahasa alami|Ingeniería de software|Informatique distribuée|Künstliche Intelligenz|人工智能与计算",
"Physics & Chemistry":"Astrophysics and molecular dynamics|Fisika material dan kimia|Física de partículas|Chimie moléculaire|Festkörperphysik|粒子物理与化学",
"Biology & Life Sciences":"Ecology and genetic diversity|Genetika tumbuhan|Biología celular|Évolution des espèces|Zellbiologie|生物多样性",
"Engineering & Energy":"Mechanical design and energy systems|Teknik tenaga listrik|Energía renovable|Génie mécanique|Energietechnik|可再生能源工程",
"Environment & Earth":"Glacial retreat and ocean warming|Lingkungan dan perubahan iklim|Contaminación ambiental|Changement climatique|Umweltforschung|气候变化",
"Education & Pedagogy":"Instructional materials and teacher training|Pendidikan dan pengajaran|Formación docente|Pédagogie scolaire|Unterricht und Lernen|课堂教学",
"Psychology & Cognitive":"Affective processing and cognition|Kesehatan psikologis|Psicología cognitiva|Psychologie sociale|Kognitive Psychologie|认知心理学",
"Social Sciences & Law":"Public institutions and legal rights|Kebijakan publik dan hukum|Derecho público|Droit constitutionnel|Öffentliches Recht|公共政策与法律",
"Business & Economics":"Finance and organizational management|Keuangan dan bisnis|Economía de empresas|Gestion financière|Betriebswirtschaft|金融市场与管理"
}

def additional_rows(kind, keywords, languages):
    for field, topics in keywords.items():
        labels = {field: SUBJECTS[field]} if kind == "field" else BANK[kind]
        for label, variants in labels.items():
            for i, (lang, statement) in enumerate(zip(languages, variants.split("|"), strict=True)):
                for topic in topics[720+i:744:6]:
                    yield f"{statement} — {topic}", label, lang, field

# Map related constructions to shared features. Each classifier learns its
# own likelihoods, since the same phrase plays different roles across tasks.
PATTERNS = {
    "percentage": r"\d+(?:[.,]\d+)?%\s+(?:were|of|reported|responded|had|showed|did|experienced|improved|remained)",
    "change": r"(?:significant|marked|net|substantial|measurable) (?:gain|increase|loss|rise|decline|decrease|improvement|reduction)|(?:rose|fell|increased|decreased|declined|improved) by|(?:naik|meningkat|turun|menurun|peningkatan|penurunan) .{0,24}(?:persen|sebesar|signifikan|bermakna)",
    "comparison": r"(?:more|less) likely|odds (?:ratio|of)|twice as|no evidence|we found|estimates? (?:indicate|suggest|show)s?|we observed|first (?:direct )?(?:observation|detection|evidence|demonstration)",
    "procedure": r"we (?:used|applied|employed|propose|assigned|combined|analy[sz]ed|conducted|implemented)|were (?:assigned|randomi[sz]ed|allocated|matched|coded)|kami (?:menggunakan|menerapkan|menganalisis)|data (?:dianalisis|diolah)",
    "purpose": r"we (?:sought|aimed|intended|set out) to|our (?:goal|aim|purpose)|this (?:paper|study) (?:aims|investigates|explores|examines)|(?:tujuan|bertujuan|mengkaji|menelaah)",
    "mechanism": r"(?:arises?|occurs?|happens?|emerges?|operates?|works?) (?:because|via|through|by)|may (?:explain|arise)|because|due to|terjadi (?:karena|melalui)|bekerja (?:dengan|melalui)",
    "utilization": r"(?:used|employed|applied|deployed) (?:in practice )?to|for use in|(?:allows?|enables?) \w+ to|(?:digunakan|dipakai|diterapkan) untuk",
    "estimate": r"(?:was|were|is) (?:quantified|measured|operationali[sz]ed|assessed|defined) (?:as|with|using|by|via)|diukur (?:berdasarkan|menggunakan|dengan)",
    "qualification": r"depend(?:ed|s)? on|var(?:y|ies|ied) (?:with|across|by)|confined to|limited to|restricted to|terbatas pada",
    "null": r"(?:effect|advantage|difference|benefit|association) (?:vanished|disappeared)|no (?:clear |statistically )?(?:difference|evidence|benefit|effect)|tidak ada (?:bukti|pengaruh|perbedaan)",
    "favorable": r"surpassed|outperformed|outscored|improved|higher .{1,35}than|support(?:s|ed)? (?:a|the)|mejoró|perbaikan nyata",
    "observations": r"(?:cross[- ]\w+|panel) analysis|(?:field|experimental|empirical) (?:evaluation|comparison|study|analysis|measurements)|(?:interviews|measurements|data) (?:were )?(?:recorded|collected|obtained)|data primer|original (?:data|interviews)|recorded the",
    "synthesis": r"(?:prior|previously published|published) (?:research|evidence|evaluations|findings|studies|investigations)|synthesis|sintesis|tinjauan|metaanaly\w*",
    "circumstance": r"took place|were (?:logged|recorded|archived|stored)|campaign (?:ran|lasted)|during (?:the|two) .{0,35}(?:season|periods?)|dicatat|disimpan",
    "recruitment": r"(?:sample|cohort|population) (?:consisted|comprised|included|covered)|(?:recruited|enrolled) \d+|sebanyak \d+",
}
FEATURES = [(name, re.compile(r"\b(?:" + rx + r")\b", re.I)) for name,rx in PATTERNS.items()]

# Extend existing feature families rather than introducing untrained labels.
EXPANSIONS = {
"QP_LIM":r"causal (?:inference|attribution)|generalizability|cannot rule out|biased estimates",
"FN_METH":r"experimental study|cross[ -]sectional (?:study|survey|questionnaire)|questionnaire survey|randomly allocated|survey of",

"SIG_NEUT":r"(?:determine|assess|examine|investigate) whether|participants? (?:completed|underwent|provided)|sought to",
"FN_BG":r"(?:current|existing|government|national) (?:guidelines|standards|policies)|remain\w* (?:a |an )?(?:major|persistent|widespread) (?:concern|problem|challenge)",
"FN_FIND":r"(?:associated|correlated) with|(?:estimates?|results?) indicate\w*|we found|first (?:direct )?(?:detection|demonstration|observation)|significant (?:gain|improvement|decline|increase)",
"DP_REV":r"previously published|combined (?:effect sizes|evidence)|pooled (?:results|data)|synthesis of (?:published|prior)",
"DP_THEO":r"axiomatic|conceptual (?:model|account)|theoretical (?:model|account)|mathematical derivation",
"DP_EMP":r"intervention on|observations were|field observations|original measurements|experimental (?:comparison|evaluation)|(?:cross[- ]\w+|panel) analysis|data primer|pengamatan langsung",
"QP_FIND":r"(?:not |positively |negatively )?(?:associated|correlated) with|(?:net|significant|marked) (?:gain|loss|increase|reduction)|we found|first (?:direct )?(?:detection|demonstration|observation)|(?:more|less) likely",
"QP_METH":r"(?:model|models) (?:was|were) (?:fit|fitted|estimated)|questionnaire survey|we (?:used|applied|employed|propose)|were (?:allocated|coded|assigned)|kami menerapkan",
"QA_METH":r"validasi|validation|techniques?|procedur\w*|prosedur|teknik|allocat\w*|assign\w*|how (?:were|was) .{0,40} (?:done|run|conducted|analy[sz]ed)",
"QA_VAR":r"indikator|pengukuran|mengukur|diukur|measures?|measured",
"QA_FIND":r"temuan\w*|ditemukan|how (?:large|big|much)|observed (?:change|difference)|outcomes? changed",
"QA_MECH":r"cara kerja\w*|what (?:drives|replaces|explains|accounts for)|why (?:did|do)",
"QA_CITE":r"bibliography|reference list|daftar pustaka",
"QA_SIMP":r"everyday (?:words|language)|pemula|orang awam",
"QA_SUM":r"gist|synopsis|gambaran umum|garis besar",
"QA_QUAL":r"convincing|credible|dipercaya",
"QA_SAMP":r"who (?:qualified|took part|participated)|siapa|enroll\w*",
"QA_LIM":r"batasan|risks? of bias",
"QA_IMP":r"tindak lanjut|disarankan|next steps",
"FLD_MED":r"clinical|nutrition|gizi|cardiac|anesthes\w*|tuberculosis|fibromyalgia|musculoskeletal|food choices|receptor agonists?|public health",
"FLD_PHY":r"astrophysics|cosmology|gravitational|black holes?|semiconductors?|molecular dynamics|spektroskopi",
"FLD_EDU":r"classrooms?|undergraduate|active learning|instruction\w*|teaching|teacher\w*|pedagogy|educational|school\w*|students?|pendidikan|pengajaran|bahan ajar",
"FLD_BUS":r"csr|employee\w*|finance|financial|organizational|business|stock exchange|accounting|fraud|market returns|profitabilitas|keuangan",
"FLD_ENV":r"ecosystem services?|microplastics?|invasive species|glaci\w*|erosion|pollution|ocean|rainfall|pencemaran|iklim",
"FLD_ENG":r"turbines?|power systems?|converters?|tenaga listrik|mechanical design",
"FLD_CS":r"distributed (?:computing|systems|processes)|language processing|machine translation|algoritma|pemrosesan",
"FLD_BIO":r"genetic\w*|ecology|biodiversity|genetika|keanekaragaman",
"FLD_PSY":r"cogniti\w*|emotional|émotionnelle|psychotherapie|santé mentale|anxiety|cognition|psikolog\w*|emosi|psycholog\w*",
"FLD_SOC":r"public institutions|public policy|legal|voter\w*|prosecutor|money laundering|hukum",
}

def expand_signals(signals):
    for i,(name,rx) in enumerate(signals):
        if name in EXPANSIONS:
            signals[i] = name, re.compile(rx.pattern + r"|\b(?:" + EXPANSIONS[name] + r")\b", rx.flags)
