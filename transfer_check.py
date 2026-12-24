"""Post-training transfer check. Do not feed these examples into training."""
from challenge import evaluate
import json

TRANSFER = {
"stance": {
"neutral":["Investigators sought to determine whether reminders improved adherence."],
"no":["The apparent benefit vanished after controlling for age."],
"possibly":["Benefits were confined to patients under forty."],
"yes":["Los resultados confirman un efecto positivo sobre la asistencia."]},
"explain":{
"definition":["La biodiversité désigne la variété des formes de vie."],
"mechanism":["The coating releases heat by absorbing infrared radiation."],
"application":["Dokter menggunakan pemindaian untuk mendeteksi kelainan."],
"other":["The technician logged the readings in a spreadsheet."]},
"finding":{
"method":["To avoid measurement error, two observers independently coded responses."],
"finding":["Despite low enrollment, the index fell by twelve points."],
"background":["Food insecurity continues to threaten rural livelihoods."],
"limitation":["La perte de participants limite la portée des conclusions."]},
"deep":{
"review_synthesis":["We combined effect sizes reported in previously published evaluations."],
"policy_practice":["Implementation toolkit for municipal transport authorities."],
"empirical_primary":["Kami mengumpulkan data primer melalui wawancara dengan petani."],
"theoretical_framework":["The article develops an axiomatic account of collective choice."]},
"field":{
"Medicine & Health":["Risk of postoperative infection following abdominal surgery."],
"Computer Science & AI":["Efficient routing algorithms for distributed database queries."],
"Physics & Chemistry":["Spectroscopic characterization of crystalline molecular solids."],
"Biology & Life Sciences":["Microbial ecology and evolutionary adaptation of yeast."],
"Engineering & Energy":["Power converter efficiency in offshore wind farms."],
"Environment & Earth":["Changes in watershed runoff after glacial retreat."],
"Education & Pedagogy":["Evaluasi pembelajaran matematika di sekolah dasar."],
"Psychology & Cognitive":["Attentional bias in adolescents with anxiety."],
"Social Sciences & Law":["Judicial independence and election oversight."],
"Business & Economics":["Exchange rate shocks and household spending."]},
"qa":{
"cite_use":["How would this entry look in my bibliography?"],
"summary":["What is the gist of this article?"],
"simple_explain":["Bisakah kamu menjelaskan ini untuk orang awam?"],
"findings":["Which outcomes changed significantly?"],
"methods":["How were the observations analyzed?"],
"sample":["Who qualified for enrollment?"],
"variables":["Which scales captured fatigue?"],
"limitations":["What caveats should readers keep in mind?"],
"implications":["What are the next steps for policymakers?"],
"mechanism":["What pathway accounts for this association?"],
"critique_quality":["Is the evidence convincing enough to rely on?"],
"compare_subgroups":["Did the trend differ across income brackets?"]},
"qa_passage":{
"objective":["Our purpose was to assess literacy in remote villages."],
"sample":["The cohort consisted of 412 retired workers."],
"methods":["A Bayesian model was fitted to the responses."],
"variables":["We quantified distress with a six-item scale."],
"findings":["Hasil penelitian memperlihatkan penurunan biaya sebesar 14 persen."],
"mechanism":["The compound acts by blocking cellular uptake."],
"limitations":["Selection into treatment makes causal attribution difficult."],
"implications":["Further work should examine outcomes after graduation."]}}
if __name__ == "__main__":
    print(json.dumps(evaluate(TRANSFER, chat=()), indent=2))
