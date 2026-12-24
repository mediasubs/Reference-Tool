"""Reproducible synthetic training data. No papers or publication claims are generated."""
from collections import Counter
from functools import lru_cache
import json
from pathlib import Path
import random
import re
from research_language import BANK, SUBJECTS

DATA = Path(__file__).parent / "data"
LANGUAGES = ("en","id","es","fr","de","zh")
GAP_FEEDBACK = "what's the study research gap?"
FEEDBACK = "what are the reccomendations for future study?"


@lru_cache(maxsize=1)
def glossary():
    topics = {}
    for line in (DATA/"research_topics.txt").read_text().splitlines():
        if line.startswith("["):
            field = line[1:-1]
            topics[field] = []
        elif line:
            en, ind = line.split("|")
            topics[field].append((en,ind))
    if set(topics) != set(SUBJECTS) or any(len(x)!=50 for x in topics.values()):
        raise ValueError("Expected 50 term pairs per field")
    return topics


@lru_cache(maxsize=1)
def phrases():
    angles = [line.split("|") for line in (DATA/"research_facets.txt").read_text().splitlines()]
    rows = {}
    seen = set()
    for field, pairs in glossary().items():
        terms = [term for pair in pairs for term in pair]
        # Each topic appears once on its own and once with each of 99 research angles.
        for angle in angles:
            terms.extend(f"{term} — {angle[i]}" for pair in pairs for i,term in enumerate(pair))
        if len(terms)!=10000:
            raise ValueError("Invalid topic or angle count")
        for term in terms:
            key = re.sub(r"[\W_]+","",term.casefold())
            if not key or key in seen:
                raise ValueError(f"Duplicate keyphrase: {term}")
            seen.add(key)
        rows[field] = terms
    return rows


# Prompts deliberately distinguish numerical results from study design, purpose
# from demonstrated effect, and practical recommendations from limitations.
PROBES = {
"stance":{
"yes":("The intervention yielded better outcomes than the comparator even after adjustment.","Dibandingkan kelompok kontrol, intervensi menghasilkan perbaikan yang bermakna."),
"no":("With baseline differences accounted for, the intervention did not outperform usual practice.","Setelah penyesuaian, tidak ditemukan perbedaan bermakna antar kelompok."),
"possibly":("The main effect was negligible overall but substantial in one subgroup.","Pola ini hanya tampak pada satu kelompok dan tidak konsisten di lokasi lain."),
"neutral":("The trial was designed to establish whether the initial benefit would persist.","Rancangan ini bertujuan menyelidiki apakah manfaat awal bertahan.")},
"explain":{
"definition":("Here the expression refers specifically to a deviation from a reference value.","Dalam konteks ini istilah tersebut didefinisikan sebagai selisih dari nilai acuan."),
"mechanism":("A plausible explanation is that delayed feedback reinforces the initial response.","Proses ini berlangsung karena umpan balik memperkuat respons sebelumnya."),
"application":("Practitioners can use these estimates to prioritize scarce resources.","Dalam penerapannya praktisi memanfaatkan hasil ini untuk menentukan prioritas."),
"other":("The team entered each observation twice before archiving the files.","Berkas hasil pengamatan dicatat lalu disimpan setelah pemeriksaan.")},
"finding":{
"method":("In this cross sectional study we fitted a model with site-specific intercepts.","Peneliti mengumpulkan data melalui survei potong lintang dengan kuesioner."),
"background":("The burden of this problem has increased over recent decades and baseline estimates remain scarce.","Masalah ini terus berkembang sementara informasi dasar masih terbatas."),
"finding":("After adjustment, exposure was not associated with the outcome and 32% reported no change.","Setelah penyesuaian sebanyak 31% melaporkan perubahan sedangkan sisanya tidak."),
"limitation":("A lack of controls makes it impossible to isolate the intervention effect.","Tanpa kelompok kontrol, efek perlakuan tidak dapat dipastikan.")},
"deep":{
"review_synthesis":("We screened published reports and pooled their effect estimates without collecting new observations.","Kami menyeleksi artikel yang sudah terbit dan menggabungkan estimasi efeknya."),
"empirical_primary":("We conducted a prospective evaluation at four sites and collected original measurements.","Kami melakukan pengukuran langsung di empat lokasi selama setahun."),
"theoretical_framework":("A formal account derives testable predictions from a set of assumptions.","Pengembangan model teoretis ini bertolak dari serangkaian asumsi."),
"policy_practice":("Operational guidance for converting current evidence into local implementation standards.","Pedoman teknis untuk menerapkan bukti dalam kebijakan daerah.")},
"qa":{
"summary":("What is the central message in a few lines?","Apa pokok bahasan artikel ini secara ringkas?"),
"simple_explain":("Could you translate the argument into words a newcomer would understand?","Tolong jelaskan maksudnya dengan kata yang mudah dipahami pemula."),
"findings":("Did the estimated effect survive adjustment for confounders?","Setelah variabel lain dikendalikan, bagaimana hasil akhirnya?"),
"methods":("How did the team account for baseline differences in the analysis?","Bagaimana cara peneliti mengendalikan perbedaan awal?"),
"sample":("Who was eligible and how many remained after exclusions?","Berapa peserta tersisa sesudah proses seleksi?"),
"variables":("How was the primary endpoint operationalized and scored?","Bagaimana definisi operasional dan pengukuran variabel utama?"),
"limitations":("What prevents these conclusions from generalizing to a new setting?","Faktor apa yang membatasi generalisasi hasil ini?"),
"implications":("What follow-up research do the authors propose?","Apa saran penulis untuk penelitian berikutnya?"),
"mechanism":("Through what process might the exposure affect the outcome?","Melalui mekanisme apa hubungan ini terjadi?"),
"critique_quality":("Is the evidence strong enough to support their interpretation?","Seberapa dapat diandalkan kesimpulan penulis?"),
"compare_subgroups":("Were the changes comparable in the two age strata?","Bagaimana perbandingan hasil kedua kelompok usia?"),
"cite_use":("How should this source appear in my bibliography?","Bagaimana menuliskan sumber ini dalam daftar rujukan?")},
"qa_passage":{
"objective":("The aim was to determine whether reported differences persist over time.","Kami bermaksud menguji apakah perbedaan itu bertahan."),
"methods":("This experimental study used a cross-sectional questionnaire and adjusted for age.","Penelitian ini menggunakan kuesioner terstruktur dan analisis multivariat."),
"sample":("At baseline the analytic sample contained 312 respondents across five sites.","Sampel akhir mencakup 375 responden dari lima wilayah."),
"variables":("We defined the primary endpoint as change from baseline on a validated scale.","Indikator utama dihitung dari selisih skor awal dan akhir."),
"findings":("Forty percent improved and 18% were unchanged after six months.","Sebanyak 28 persen mengalami perbaikan dan sisanya tidak berubah."),
"limitations":("The estimates may not transfer to other regions because all sites were urban.","Keterwakilan wilayah pedesaan terbatas sehingga hasil sulit digeneralisasi."),
"implications":("Further investigations should test whether these gains are sustained.","Penelitian mendatang perlu menilai dampak jangka panjang."),
"mechanism":("The effect may be explained by a reduction in competing demands.","Hubungan ini terjadi melalui pengurangan beban yang saling bersaing.")}
}

CONTEXTS = (
    ("A follow-up to a prior review", "Against an inconsistent literature", "Revisiting an earlier null result", "With few prior observations"),
    ("Mengacu pada tinjauan terdahulu", "Dengan bukti yang beragam", "Meninjau hasil awal", "Dalam konteks lokal"),
    ("Tras una revisión anterior","Ante resultados dispares","A partir de los datos iniciales","En el contexto local"),
    ("Après une revue antérieure","Face à des résultats divergents","À partir des premières données","Dans le contexte local"),
    ("Nach einer früheren Übersicht","Bei gemischter Evidenz","Ausgehend von ersten Daten","Im lokalen Kontext"),
    ("参考以往文献","面对不一致的结果","根据初步数据","在当地环境下")
)


def expanded_rows(kind):
    """100k topical contexts + 1k hard prompts + 40 rows to complete language blocks."""
    langs = LANGUAGES
    for field_index,(field,terms) in enumerate(phrases().items()):
        rng = random.Random(923 + field_index)
        labels = list(BANK[kind]) if kind!="field" else [field]
        # Each prompt language receives a balanced cycle of roles. Shuffle topics
        # independently to avoid accidental correlations with a particular role.
        role_bank = BANK.get(kind, SUBJECTS)
        stems = {k:role_bank[k].split("|") for k in labels}
        order = list(range(10000))
        rng.shuffle(order)
        # Preserve a balanced EN/ID mix among the 100 extra challenge topics.
        order += rng.sample(range(100),100) + rng.sample(range(100,10000),4)
        extra = [0]*6
        for i, index in enumerate(order):
            lang = (i + field_index) % 6
            label = labels[(i//6 + lang + field_index) % len(labels)]
            stem = stems[label][lang]
            topic = terms[index]
            if i>=10000:
                seq = extra[lang]
                extra[lang] += 1
                if kind != "field" and lang<2:
                    stem = PROBES[kind][label][lang]
                if kind == "qa" and i < 10100 and lang == 0 and label == "implications" and field_index == 0:
                    # Audited 2026-12-23: this is a request for future work, not a
                    # factual label from the disliked answer. Keep the misspelling.
                    stem = FEEDBACK
                # The user requested a gap in prior work. Use the broader
                # limitations intent for classification and exact gap evidence
                # in chat. Replace one English slot to keep the quotas.
                if kind == "qa" and i < 10100 and lang == 0 and label == "limitations" and field_index == 0:
                    stem = GAP_FEEDBACK
                context = CONTEXTS[lang][seq%4]
                if kind=="field":
                    # A method from another area is a distractor, not the topic.
                    foreign = list(glossary().values())[(field_index + 1 + seq%9)%10][seq%50][index%2]
                    stem = f"{stem} ({foreign})"
                text = stem if stem in (FEEDBACK, GAP_FEEDBACK) else f"{context} · {topic} · {stem}"
            elif kind=="field":
                text = f"{stem} · {topic}"
            else:
                text = f"{topic} · {stem}"
            yield text, label, langs[lang], field


def write_corpus():
    terms=phrases()
    (DATA/"research_keyphrases.json").write_text(json.dumps(terms,ensure_ascii=False,indent=2)+"\n")
    with (DATA/"research_prompts.jsonl").open("w") as out:
        for kind in [*BANK,"field"]:
            rows = [item for i,item in enumerate(expanded_rows(kind)) if 10000<=i%10104<10100]
            if len({x[0] for x in rows})!=1000 or len(Counter(x[3] for x in rows))!=10:
                raise ValueError(kind)
            for text,label,lang,field in rows:
                out.write(json.dumps(dict(model=kind,field=field,language=lang,label=label,text=text),ensure_ascii=False)+"\n")

if __name__ == "__main__":
    write_corpus()
