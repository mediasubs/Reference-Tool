"""Training-only main clauses. The trainer pairs these with competing topics."""
import re

# Only remove introductory clauses with a clear boundary. Preserve contrasts
# within a result (e.g. a treatment works in one subgroup but not another).
INTRO = re.compile(
    r"^(?:although|though|despite|even though|unlike|rather than|given|beyond|"
    r"leaving aside|ignoring|before|after|to avoid|drawing on|using|inspired by|"
    r"in practice|meski\w*|walau\w*|berbeda dari|dalam praktik\w*|setelah|"
    r"untuk mengatasi|berdasarkan|selain|dengan|sebelum|aunque|malgré|trotz)\b"
    r"[^,;.!?]{0,100},\s+(?=\S+\s+\S+)|^尽管[^，]{1,50}，", re.I)

def focus(text):
    return INTRO.sub("", text.strip(), count=1)

# Each pair describes the same role in two languages.
ROLES = {
"neutral": ("Our aim is to test whether", "Tujuan riset ini menguji apakah"),
"yes": ("The intervention cut costs by a third and improved access", "Intervensi terbukti efektif menekan biaya"),
"no": ("The treatment was no better than usual care", "Program tidak terbukti efektif dalam uji lanjutan"),
"possibly": ("The benefit appeared in adults but not in children", "Manfaat hanya terjadi pada sebagian peserta"),
"definition": ("The term denotes a measurable property", "Istilah ini berarti suatu sifat terukur"),
"mechanism": ("It works by blocking a feedback signal", "Sistem bekerja dengan mengubah sinyal"),
"application": ("Practitioners use the technique to guide decisions", "Alat digunakan untuk mendukung keputusan"),
"other": ("Investigators archived the original files", "Seluruh catatan disimpan dalam arsip"),
"background": ("Unequal access remains a persistent global challenge", "Akses masih menjadi masalah utama"),
"finding": ("We observed a substantial decline in error rates", "Kami menemukan peningkatan kinerja"),
"method": ("We randomly assigned participants to two arms", "Kami menggunakan regresi untuk estimasi"),
"limitation": ("Sampling bias prevents generalization", "Cakupan terbatas membatasi generalisasi"),
"empirical_primary": ("We collected original survey data in three provinces", "Tim melakukan eksperimen lapangan terkontrol"),
"policy_practice": ("We propose implementation guidelines for agencies", "Pedoman pelaksanaan program pemerintah"),
"review_synthesis": ("We pooled estimates from independent studies", "Peneliti menyintesis bukti dari artikel terbitan"),
"theoretical_framework": ("We derive a formal model from first principles", "Kami menyusun kerangka konseptual baru"),
"cite_use": ("How can I reference the source?", "Bagaimana mengutip karya tersebut?"),
"compare_subgroups": ("Did outcomes vary by region?", "Apa perbedaan antar wilayah?"),
"critique_quality": ("Can readers trust this evidence?", "Seberapa kredibel bukti tersebut?"),
"findings": ("What emerged from this investigation?", "Apa temuan penelitian?"),
"implications": ("What should teachers do next?", "Apa saran untuk praktisi?"),
"limitations": ("What threatens external validity?", "Apa kelemahan penelitian?"),
"mechanism_qa": ("Why does the program work?", "Apa mekanisme kerjanya?"),
"methods": ("How was the trial run?", "Prosedur apa yang digunakan?"),
"sample": ("Who was enrolled?", "Siapa yang menjadi responden?"),
"simple_explain": ("Explain it for beginners", "Jelaskan dalam bahasa sederhana"),
"summary": ("Give us the big picture", "Ringkas pokok kajian"),
"variables": ("How was satisfaction measured?", "Indikator apa yang diukur?"),
"objective": ("Our goal was to evaluate the program", "Tujuan studi adalah menilai program"),
}
PASSAGES = {
"sample": ("We recruited 42 volunteers", "Sampel terdiri atas 65 keluarga"),
"methods": ("We applied a resampling procedure", "Kami menggunakan regresi panel"),
"variables": ("The response was measured using a scale", "Variabel utama diukur dengan indeks"),
"findings": ("We observed a rise in output", "Hasil menunjukkan kenaikan produksi"),
"limitations": ("Nonresponse may bias these estimates", "Sampel sempit membatasi generalisasi"),
"implications": ("Future studies should examine replication", "Pemerintah disarankan melakukan evaluasi"),
}
DOMAINS = [
("patient care and clinical outcomes","perawatan pasien klinis"),
("algorithm efficiency and inference latency","efisiensi algoritma komputer"),
("material conductivity and thermal properties","konduktivitas dan struktur material"),
("cell growth and gene expression","pertumbuhan sel dan ekspresi gen"),
("turbine control and power generation","kendali turbin dan pembangkit listrik"),
("sea level and shoreline erosion","erosi pantai dan iklim"),
("classroom learning and instruction","pembelajaran di kelas"),
("memory and emotional regulation","memori dan regulasi emosi"),
("voting rights and public law","hak pilih dan hukum publik"),
("market returns and valuation","imbal hasil dan nilai perusahaan")]
