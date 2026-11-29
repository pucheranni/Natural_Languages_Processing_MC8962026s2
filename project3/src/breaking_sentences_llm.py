"""
breaking_sentences_llm.py — Motor Multi-Modelo de Breaking Sentences & Raciocínio Generativo (MC896 PLN 2026.2).
Correções M3, R3 e R4 aplicadas:
- Gabarito ampliado de 8 para 20 sentenças clínicas reais (MultiCaRe + Cabot 1906).
- Avaliador estrito (`score_breaking_predictions`):
  * Valor vazio NUNCA pontua como acerto contra gabarito não-vazio.
  * Valor e unidade são avaliados SEPARADAMENTE (`value_acc`, `unit_acc`) e em conjunto (`quant_acc`).
  * Omissões (entidades do gabarito não recuperadas) contam como erro no denominador de valor, unidade e asserção.
  * Falhas de formato JSON são registradas explicitamente (`format_valid`).
- Cache reprodutível (R4): chave inclui backend, modelo, versão/digest, temperatura, max_tokens, num_ctx, think e prompt.
- Rastreabilidade de modelo (R3): registra `requested_model`, `executed_model` e `fallback_used` (nunca mascara fallback GPU->CPU).
"""

import hashlib
import json
import os
import re
import time
from pathlib import Path
from typing import Any, Optional

import httpx

PROJ3_DIR = Path(__file__).resolve().parent.parent
CACHE_FILE = PROJ3_DIR / "data" / "interim" / "llm_response_cache_v2.jsonl"
LEGACY_CACHE_FILE = PROJ3_DIR / "data" / "interim" / "llm_response_cache.jsonl"
CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)


# 20 sentenças reais: 8 originais da atividade `breaking-sentences.md` + 12 sentenças clínicas densas do MultiCaRe & Cabot 1906
BREAKING_SENTENCES_GOLD_BENCHMARK = [
    {
        "id": "BS_01_PMC5137649_EXAMS",
        "case_id": "PMC5137649_01",
        "category": "Exams_Multi_Biomarker",
        "sentence": "FNA of the cyst demonstrated no evidence of malignancy but did show the presence of extracellular mucin as well as a carcinoembryonic antigen (CEA) level of 12,476.5ng/ml and a carbohydrate antigen (CA) 19-9 level of 6iu/ml, suggesting the diagnosis of a mucinous pancreatic cystic neoplasm.",
        "gold_atomic_facts": [
            {"entity": "malignancy", "type": "Finding", "value": "", "unit": "", "assertion": "NEGATED"},
            {"entity": "extracellular mucin", "type": "Finding", "value": "present", "unit": "", "assertion": "AFFIRMED"},
            {"entity": "carcinoembryonic antigen (CEA)", "type": "LabResult", "value": "12,476.5", "unit": "ng/ml", "assertion": "AFFIRMED"},
            {"entity": "carbohydrate antigen (CA) 19-9", "type": "LabResult", "value": "6", "unit": "iu/ml", "assertion": "AFFIRMED"},
            {"entity": "mucinous pancreatic cystic neoplasm", "type": "Diagnosis", "value": "", "unit": "", "assertion": "HYPOTHETICAL"},
        ],
    },
    {
        "id": "BS_02_PMC5137649_PATHOLOGY",
        "case_id": "PMC5137649_01",
        "category": "Exams_3D_Morphology",
        "sentence": "Final pathology revealed a 9.5cm x 4.5cm x 2.0cm cyst with a smooth internal cyst wall consistent with a GDC (Figs 3-5).",
        "gold_atomic_facts": [
            {"entity": "cyst", "type": "Finding", "value": "9.5 x 4.5 x 2.0", "unit": "cm", "assertion": "AFFIRMED"},
            {"entity": "smooth internal cyst wall", "type": "Finding", "value": "", "unit": "", "assertion": "AFFIRMED"},
            {"entity": "GDC", "type": "Diagnosis", "value": "", "unit": "", "assertion": "AFFIRMED"},
        ],
    },
    {
        "id": "BS_03_PMC4782471_VITALS",
        "case_id": "PMC4782471_01",
        "category": "Exams_Vital_Signs",
        "sentence": "The temperature was 39 C, heart rate was 140/m, respiratory rate was 30/min, and blood pressure was 100/60 mm Hg on admission.",
        "gold_atomic_facts": [
            {"entity": "temperature", "type": "LabResult", "value": "39", "unit": "C", "assertion": "AFFIRMED"},
            {"entity": "heart rate", "type": "LabResult", "value": "140", "unit": "/m", "assertion": "AFFIRMED"},
            {"entity": "respiratory rate", "type": "LabResult", "value": "30", "unit": "/min", "assertion": "AFFIRMED"},
            {"entity": "blood pressure", "type": "LabResult", "value": "100/60", "unit": "mm Hg", "assertion": "AFFIRMED"},
        ],
    },
    {
        "id": "BS_04_PMC4782471_SIGNS",
        "case_id": "PMC4782471_01",
        "category": "Exams_Mixed_Negation",
        "sentence": "A new systolic murmur (3/6) was detected in the lower left sternal border with no organomegaly, no splinter hemorrhages or Roth's spots detected.",
        "gold_atomic_facts": [
            {"entity": "systolic murmur", "type": "SymptomObservation", "value": "3/6", "unit": "", "assertion": "AFFIRMED"},
            {"entity": "organomegaly", "type": "Finding", "value": "", "unit": "", "assertion": "NEGATED"},
            {"entity": "splinter hemorrhages", "type": "Finding", "value": "", "unit": "", "assertion": "NEGATED"},
            {"entity": "Roth's spots", "type": "Finding", "value": "", "unit": "", "assertion": "NEGATED"},
        ],
    },
    {
        "id": "BS_05_PMC4782471_LABS",
        "case_id": "PMC4782471_01",
        "category": "Exams_Dense_Labs",
        "sentence": "Laboratory investigations showed an elevated erythrocyte sedimentation rate of 120 mm/h, C-reactive protein of 91 mg/dl, a white blood cell count of 28,000/mm3 and normal platelet count as well as hemoglobin of 6 g% for which she received blood transfusion.",
        "gold_atomic_facts": [
            {"entity": "erythrocyte sedimentation rate", "type": "LabResult", "value": "120", "unit": "mm/h", "assertion": "AFFIRMED"},
            {"entity": "C-reactive protein", "type": "LabResult", "value": "91", "unit": "mg/dl", "assertion": "AFFIRMED"},
            {"entity": "white blood cell count", "type": "LabResult", "value": "28,000", "unit": "/mm3", "assertion": "AFFIRMED"},
            {"entity": "platelet count", "type": "LabResult", "value": "normal", "unit": "", "assertion": "AFFIRMED"},
            {"entity": "hemoglobin", "type": "LabResult", "value": "6", "unit": "g%", "assertion": "AFFIRMED"},
            {"entity": "blood transfusion", "type": "ProcedureInstance", "value": "", "unit": "", "assertion": "AFFIRMED"},
        ],
    },
    {
        "id": "BS_06_PMC3437073_MEDS",
        "case_id": "PMC3437073_01",
        "category": "Medications_Polypharmacy_Coref",
        "sentence": "The patient was started on Isoniazid (INH) 300 mg OD, Rifampin 600 mg OD, Ethambutol 600 mg OD and Pyrazinamide 500 mg OD for 5 weeks, then maintained on the former two drugs.",
        "gold_atomic_facts": [
            {"entity": "Isoniazid (INH)", "type": "DrugAdministration", "value": "300", "unit": "mg OD", "assertion": "AFFIRMED"},
            {"entity": "Rifampin", "type": "DrugAdministration", "value": "600", "unit": "mg OD", "assertion": "AFFIRMED"},
            {"entity": "Ethambutol", "type": "DrugAdministration", "value": "600", "unit": "mg OD", "assertion": "AFFIRMED"},
            {"entity": "Pyrazinamide", "type": "DrugAdministration", "value": "500", "unit": "mg OD", "assertion": "AFFIRMED"},
        ],
    },
    {
        "id": "BS_07_PMC4782471_PROPHYLAXIS",
        "case_id": "PMC4782471_01",
        "category": "Medications_Weight_Dosing",
        "sentence": "She was given 50 mg/Kg of cefatoxime before the procedure and a similar dose 12 h later.",
        "gold_atomic_facts": [
            {"entity": "cefatoxime", "type": "DrugAdministration", "value": "50", "unit": "mg/Kg", "assertion": "AFFIRMED"},
        ],
    },
    {
        "id": "BS_08_CABOT1906_URINE_BLOOD",
        "case_id": "CABOT_1906_001",
        "category": "Historical_1906_Labs",
        "sentence": "Pulse 100, regular, of good quality. Temperature 98.4. Urine, sp. gr. 1020, acid, no sugar, no albumen, Hg. 50%, red cells 3,172,000, no nucleated cells. Leucocytes 9200.",
        "gold_atomic_facts": [
            {"entity": "Pulse", "type": "LabResult", "value": "100", "unit": "", "assertion": "AFFIRMED"},
            {"entity": "Temperature", "type": "LabResult", "value": "98.4", "unit": "", "assertion": "AFFIRMED"},
            {"entity": "sugar", "type": "LabResult", "value": "", "unit": "", "assertion": "NEGATED"},
            {"entity": "albumen", "type": "LabResult", "value": "", "unit": "", "assertion": "NEGATED"},
            {"entity": "Hg", "type": "LabResult", "value": "50", "unit": "%", "assertion": "AFFIRMED"},
            {"entity": "red cells", "type": "LabResult", "value": "3,172,000", "unit": "", "assertion": "AFFIRMED"},
            {"entity": "nucleated cells", "type": "Finding", "value": "", "unit": "", "assertion": "NEGATED"},
            {"entity": "Leucocytes", "type": "LabResult", "value": "9200", "unit": "", "assertion": "AFFIRMED"},
        ],
    },
    {
        "id": "BS_09_PMC4835621_CBC",
        "case_id": "PMC4835621_01",
        "category": "Exams_Dense_Labs",
        "sentence": "Laboratory diagnostic tests revealed a white blood cell count of 6100 per microliter with 73% neutrophils, hemoglobin of 11.3 g/dL with a mean corpuscular volume (MVC) 94 femtoliters, and a reticulocyte count of 2.4%.",
        "gold_atomic_facts": [
            {"entity": "white blood cell count", "type": "LabResult", "value": "6100", "unit": "per microliter", "assertion": "AFFIRMED"},
            {"entity": "neutrophils", "type": "LabResult", "value": "73", "unit": "%", "assertion": "AFFIRMED"},
            {"entity": "hemoglobin", "type": "LabResult", "value": "11.3", "unit": "g/dL", "assertion": "AFFIRMED"},
            {"entity": "mean corpuscular volume (MVC)", "type": "LabResult", "value": "94", "unit": "femtoliters", "assertion": "AFFIRMED"},
            {"entity": "reticulocyte count", "type": "LabResult", "value": "2.4", "unit": "%", "assertion": "AFFIRMED"},
        ],
    },
    {
        "id": "BS_10_PMC5833205_ANEMIA_PANEL",
        "case_id": "PMC5833205_01",
        "category": "Exams_Multi_Biomarker",
        "sentence": "Laboratory studies obtained in the emergency department were consistent with a microcytic anemia (hemoglobin of 6.4 mg/dL with mean corpuscular volume of 69 fL), iron deficiency (ferritin of 4.9 ng/L), and hypoproteinemia (albumin of 1.6 g/dL, total protein of 3.0 g/dL).",
        "gold_atomic_facts": [
            {"entity": "microcytic anemia", "type": "Diagnosis", "value": "", "unit": "", "assertion": "AFFIRMED"},
            {"entity": "hemoglobin", "type": "LabResult", "value": "6.4", "unit": "mg/dL", "assertion": "AFFIRMED"},
            {"entity": "mean corpuscular volume", "type": "LabResult", "value": "69", "unit": "fL", "assertion": "AFFIRMED"},
            {"entity": "ferritin", "type": "LabResult", "value": "4.9", "unit": "ng/L", "assertion": "AFFIRMED"},
            {"entity": "albumin", "type": "LabResult", "value": "1.6", "unit": "g/dL", "assertion": "AFFIRMED"},
            {"entity": "total protein", "type": "LabResult", "value": "3.0", "unit": "g/dL", "assertion": "AFFIRMED"},
        ],
    },
    {
        "id": "BS_11_PMC3917415_IMMUNOSUPP",
        "case_id": "PMC3917415_01",
        "category": "Medications_Historical",
        "sentence": "She had been treated as an out-patient with a daily prednisolone dose of 7.5mg and cyclophosphamide of 50mg/day before the onset.",
        "gold_atomic_facts": [
            {"entity": "prednisolone", "type": "DrugAdministration", "value": "7.5", "unit": "mg", "assertion": "HISTORICAL"},
            {"entity": "cyclophosphamide", "type": "DrugAdministration", "value": "50", "unit": "mg/day", "assertion": "HISTORICAL"},
        ],
    },
    {
        "id": "BS_12_PMC7718649_GLYCEMIA",
        "case_id": "PMC7718649_01",
        "category": "Exams_Endocrine",
        "sentence": "Glycosylated hemoglobin was 7.1%, and postprandial blood sugar was higher than 11.1 mmol/L.",
        "gold_atomic_facts": [
            {"entity": "Glycosylated hemoglobin", "type": "LabResult", "value": "7.1", "unit": "%", "assertion": "AFFIRMED"},
            {"entity": "postprandial blood sugar", "type": "LabResult", "value": "11.1", "unit": "mmol/L", "assertion": "AFFIRMED"},
        ],
    },
    {
        "id": "BS_13_PMC9529523_ANTIPHOSPHOLIPID",
        "case_id": "PMC9529523_01",
        "category": "Exams_Mixed_Negation",
        "sentence": "Antiphospholipid antibodies including lupus anticoagulant, anti-beta-2-glycoprotein, and anticardiolipin were negative; inflammatory markers were elevated; erythrocyte sedimentation rate (ESR) was 77 mm, and C-reactive protein (CRP) was 6.2 mg/dL.",
        "gold_atomic_facts": [
            {"entity": "lupus anticoagulant", "type": "LabResult", "value": "", "unit": "", "assertion": "NEGATED"},
            {"entity": "anti-beta-2-glycoprotein", "type": "LabResult", "value": "", "unit": "", "assertion": "NEGATED"},
            {"entity": "anticardiolipin", "type": "LabResult", "value": "", "unit": "", "assertion": "NEGATED"},
            {"entity": "erythrocyte sedimentation rate (ESR)", "type": "LabResult", "value": "77", "unit": "mm", "assertion": "AFFIRMED"},
            {"entity": "C-reactive protein (CRP)", "type": "LabResult", "value": "6.2", "unit": "mg/dL", "assertion": "AFFIRMED"},
        ],
    },
    {
        "id": "BS_14_PMC3950436_MONITORING",
        "case_id": "PMC3950436_01",
        "category": "Exams_Vital_Signs",
        "sentence": "In the high dependency unit, 2 h before surgery, sedation was initiated under full monitoring with baseline non-invasive blood pressure (BP) 111/74 mmHg, heart rate (HR) 92/min, oxygen hemoglobin saturation 98% and respiratory rate (RR) 17/min.",
        "gold_atomic_facts": [
            {"entity": "blood pressure (BP)", "type": "LabResult", "value": "111/74", "unit": "mmHg", "assertion": "AFFIRMED"},
            {"entity": "heart rate (HR)", "type": "LabResult", "value": "92", "unit": "/min", "assertion": "AFFIRMED"},
            {"entity": "oxygen hemoglobin saturation", "type": "LabResult", "value": "98", "unit": "%", "assertion": "AFFIRMED"},
            {"entity": "respiratory rate (RR)", "type": "LabResult", "value": "17", "unit": "/min", "assertion": "AFFIRMED"},
        ],
    },
    {
        "id": "BS_15_PMC4828947_ANTIEPILEPTICS",
        "case_id": "PMC4828947_01",
        "category": "Medications_Polypharmacy",
        "sentence": "The seizures were treated with oxcarbazepine 1200 mg/day and valproic acid 1500 mg/day.",
        "gold_atomic_facts": [
            {"entity": "seizures", "type": "SymptomObservation", "value": "", "unit": "", "assertion": "AFFIRMED"},
            {"entity": "oxcarbazepine", "type": "DrugAdministration", "value": "1200", "unit": "mg/day", "assertion": "AFFIRMED"},
            {"entity": "valproic acid", "type": "DrugAdministration", "value": "1500", "unit": "mg/day", "assertion": "AFFIRMED"},
        ],
    },
    {
        "id": "BS_16_PMC5804616_ABG",
        "case_id": "PMC5804616_01",
        "category": "Exams_Dense_Labs",
        "sentence": "Preoperative arterial blood gas analysis showed a partial oxygen tension (PaO2) of 80.5 mmHg, partial carbon dioxide tension (PaCO2) of 38.8 mmHg, and pH of 7.44.",
        "gold_atomic_facts": [
            {"entity": "partial oxygen tension (PaO2)", "type": "LabResult", "value": "80.5", "unit": "mmHg", "assertion": "AFFIRMED"},
            {"entity": "partial carbon dioxide tension (PaCO2)", "type": "LabResult", "value": "38.8", "unit": "mmHg", "assertion": "AFFIRMED"},
            {"entity": "pH", "type": "LabResult", "value": "7.44", "unit": "", "assertion": "AFFIRMED"},
        ],
    },
    {
        "id": "BS_17_PMC3897989_IMMUNOGLOBULINS",
        "case_id": "PMC3897989_01",
        "category": "Exams_Dense_Labs",
        "sentence": "Serum IgG and IgM were 3,180 mg/dL (694-1620 mg/dL) and 344 mg/dL (60-263 mg/dL), respectively.",
        "gold_atomic_facts": [
            {"entity": "Serum IgG", "type": "LabResult", "value": "3,180", "unit": "mg/dL", "assertion": "AFFIRMED"},
            {"entity": "IgM", "type": "LabResult", "value": "344", "unit": "mg/dL", "assertion": "AFFIRMED"},
        ],
    },
    {
        "id": "BS_18_PMC7519975_HEMODYNAMICS",
        "case_id": "PMC7519975_01",
        "category": "Exams_Mixed_Negation",
        "sentence": "The patient's mean arterial blood pressure was noted to be 60 mmHg without any vasopressor agents and heart rate was 62 bpm, sinus rhythm with spontaneous respiration at a rate of 12 breaths per minute.",
        "gold_atomic_facts": [
            {"entity": "mean arterial blood pressure", "type": "LabResult", "value": "60", "unit": "mmHg", "assertion": "AFFIRMED"},
            {"entity": "vasopressor agents", "type": "DrugAdministration", "value": "", "unit": "", "assertion": "NEGATED"},
            {"entity": "heart rate", "type": "LabResult", "value": "62", "unit": "bpm", "assertion": "AFFIRMED"},
            {"entity": "respiration", "type": "LabResult", "value": "12", "unit": "breaths per minute", "assertion": "AFFIRMED"},
        ],
    },
    {
        "id": "BS_19_CABOT1906_014_RIGIDITY",
        "case_id": "CABOT_1906_014",
        "category": "Historical_1906_Vitals",
        "sentence": "He found his pulse 90, temperature 101°, abdomen of board-like rigidity, tender everywhere, but much more tender in the epigastrium.",
        "gold_atomic_facts": [
            {"entity": "pulse", "type": "LabResult", "value": "90", "unit": "", "assertion": "AFFIRMED"},
            {"entity": "temperature", "type": "LabResult", "value": "101", "unit": "°", "assertion": "AFFIRMED"},
            {"entity": "board-like rigidity", "type": "Finding", "value": "", "unit": "", "assertion": "AFFIRMED"},
            {"entity": "tender in the epigastrium", "type": "SymptomObservation", "value": "", "unit": "", "assertion": "AFFIRMED"},
        ],
    },
    {
        "id": "BS_20_CABOT1906_017_URINE",
        "case_id": "CABOT_1906_017",
        "category": "Historical_1906_Negation",
        "sentence": "The urine, 44 ounces in 24 hours, contains neither sugar nor albumen.",
        "gold_atomic_facts": [
            {"entity": "urine", "type": "LabResult", "value": "44", "unit": "ounces", "assertion": "AFFIRMED"},
            {"entity": "sugar", "type": "LabResult", "value": "", "unit": "", "assertion": "NEGATED"},
            {"entity": "albumen", "type": "LabResult", "value": "", "unit": "", "assertion": "NEGATED"},
        ],
    },
]


def build_breaking_prompt(sentence: str, strategy: str = "few_shot") -> str:
    schema_note = (
        'Return ONLY a valid JSON array of objects, each with exact keys: '
        '{"entity": string, "type": "LabResult"|"DrugAdministration"|"Finding"|"SymptomObservation"|"Diagnosis"|"ProcedureInstance", '
        '"value": string, "unit": string, "assertion": "AFFIRMED"|"NEGATED"|"HYPOTHETICAL"|"HISTORICAL"}.'
    )
    if strategy == "zero_shot":
        return f"""Decompose the following clinical sentence into atomic clinical facts (exams, vital signs, lab values, findings, diagnoses, or medications). Pay strict attention to negations (e.g. "no evidence of X", "neither X nor Y", "negative") and exact numeric values and units.
{schema_note}

Sentence: "{sentence}"
JSON:"""

    few_shot_block = """Example 1:
Sentence: "Blood pressure was 110/70 mmHg, serum sodium was 138 mEq/L, with no evidence of pleural effusion, and she received 50 mg of diltiazem IV."
JSON:
[
  {"entity": "blood pressure", "type": "LabResult", "value": "110/70", "unit": "mmHg", "assertion": "AFFIRMED"},
  {"entity": "serum sodium", "type": "LabResult", "value": "138", "unit": "mEq/L", "assertion": "AFFIRMED"},
  {"entity": "pleural effusion", "type": "Finding", "value": "", "unit": "", "assertion": "NEGATED"},
  {"entity": "diltiazem", "type": "DrugAdministration", "value": "50", "unit": "mg IV", "assertion": "AFFIRMED"}
]
Example 2:
Sentence: "She had previously taken metformin 500 mg/day; current hemoglobin was 10.2 g/dL, with neither hematuria nor proteinuria, suggesting possible anemia."
JSON:
[
  {"entity": "metformin", "type": "DrugAdministration", "value": "500", "unit": "mg/day", "assertion": "HISTORICAL"},
  {"entity": "hemoglobin", "type": "LabResult", "value": "10.2", "unit": "g/dL", "assertion": "AFFIRMED"},
  {"entity": "hematuria", "type": "Finding", "value": "", "unit": "", "assertion": "NEGATED"},
  {"entity": "proteinuria", "type": "Finding", "value": "", "unit": "", "assertion": "NEGATED"},
  {"entity": "anemia", "type": "Diagnosis", "value": "", "unit": "", "assertion": "HYPOTHETICAL"}
]"""

    if strategy == "few_shot":
        return f"""You are a biomedical knowledge graph extractor performing atomic "Breaking Sentences" decomposition.
{schema_note}

{few_shot_block}

Now decompose this sentence:
Sentence: "{sentence}"
JSON:"""

    # Chain-of-Thought (CoT — Aula 23/11)
    return f"""You are a biomedical knowledge graph extractor performing atomic "Breaking Sentences" decomposition.
Think briefly step by step (max 4 short bullet points):
1. Split coordinated clauses and identify adversative conjunctions ("but", "however", "with no", "neither/nor") so negation does not leak across clauses.
2. List every individual lab exam, vital sign, lesion dimension, symptom, diagnosis, or drug dosage separately.
3. Attach exact numeric values, units, and assertion status ("AFFIRMED", "NEGATED", "HYPOTHETICAL", "HISTORICAL") to each item.
4. Immediately output the complete JSON array inside ```json ... ```.

{few_shot_block}

Sentence: "{sentence}"
Concise step-by-step reasoning and final ```json``` array:"""


class UnifiedLLMClient:
    """Calls Ollama (7B/8B-R1/9B), local HuggingFace SLMs (0.6B), or external API with full-config deterministic cache (R3 & R4)."""

    def __init__(self, ollama_url: str = "http://127.0.0.1:11434"):
        self.ollama_url = ollama_url.rstrip("/")
        self._cache: dict[str, dict] = {}
        self._hf_pipes: dict[str, Any] = {}
        self._ollama_digests: dict[str, str] = {}
        self._load_cache()

    def _load_cache(self):
        if CACHE_FILE.exists():
            for line in CACHE_FILE.read_text(encoding="utf-8", errors="replace").splitlines():
                if line.strip():
                    try:
                        obj = json.loads(line)
                        if "key" in obj:
                            self._cache[obj["key"]] = obj
                    except Exception:
                        pass

    def _save_cache_entry(self, entry: dict):
        self._cache[entry["key"]] = entry
        with open(CACHE_FILE, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, ensure_ascii=False) + "\n")

    def get_ollama_model_version(self, model: str) -> str:
        """Returns short SHA digest of the Ollama model for reproducible cache keys (R4)."""
        if model in self._ollama_digests:
            return self._ollama_digests[model]
        try:
            with httpx.Client(timeout=3.0) as client:
                r = client.get(f"{self.ollama_url}/api/tags")
                if r.status_code == 200:
                    for m in r.json().get("models", []):
                        self._ollama_digests[m.get("name", "")] = str(m.get("digest", ""))[:12]
        except Exception:
            pass
        return self._ollama_digests.get(model, "unknown")

    @staticmethod
    def _make_key(
        backend: str,
        model: str,
        prompt: str,
        temperature: float,
        max_tokens: int = 700,
        num_ctx: int = 2048,
        think: Optional[bool] = None,
        model_version: str = "",
    ) -> str:
        raw = (
            f"{backend}|{model}|{model_version}|{temperature:.3f}|"
            f"max={int(max_tokens)}|ctx={int(num_ctx)}|think={think}|{prompt}"
        )
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:32]

    def unload_ollama_model(self, model: str) -> None:
        """Forces Ollama to immediately evict a model from RTX 2060 VRAM."""
        try:
            with httpx.Client(timeout=15.0) as client:
                client.post(
                    f"{self.ollama_url}/api/generate",
                    json={"model": model, "keep_alive": 0},
                )
        except Exception:
            pass

    def unload_hf_models(self) -> None:
        """Frees local HuggingFace CausalLM models and clears CUDA cache."""
        import gc
        import torch

        self._hf_pipes.clear()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def generate(
        self,
        prompt: str,
        model: str = "qwen2.5-coder:7b",
        backend: str = "ollama",
        temperature: float = 0.0,
        max_tokens: int = 700,
        num_ctx: int = 2048,
        think: Optional[bool] = None,
        api_key: Optional[str] = None,
        use_cache: bool = True,
        keep_alive: str = "2m",
    ) -> dict:
        effective_think = think
        if effective_think is None and backend == "ollama" and "qwen35" in model.lower():
            effective_think = False
        model_version = self.get_ollama_model_version(model) if backend == "ollama" else "hf_or_api"

        key = self._make_key(
            backend=backend,
            model=model,
            prompt=prompt,
            temperature=temperature,
            max_tokens=max_tokens,
            num_ctx=num_ctx,
            think=effective_think,
            model_version=model_version,
        )
        if use_cache and key in self._cache:
            cached = dict(self._cache[key])
            cached["cached"] = True
            return cached

        t0 = time.perf_counter()
        raw_text = ""
        think_trace = ""
        executed_model = model
        fallback_used = False

        if backend == "ollama":
            active_model = model
            last_err = None
            for attempt in range(3):
                payload: dict[str, Any] = {
                    "model": active_model,
                    "prompt": prompt,
                    "stream": False,
                    "keep_alive": keep_alive,
                    "options": {
                        "temperature": temperature,
                        "num_predict": max_tokens,
                        "num_ctx": num_ctx,
                    },
                }
                if effective_think is not None:
                    payload["think"] = effective_think
                try:
                    with httpx.Client(timeout=240.0) as client:
                        r = client.post(f"{self.ollama_url}/api/generate", json=payload)
                        if r.status_code >= 500:
                            raise httpx.HTTPStatusError(
                                f"Server error '{r.status_code}'", request=r.request, response=r
                            )
                        r.raise_for_status()
                        data = r.json()
                        raw_text = data.get("response", "")
                        executed_model = active_model
                        fallback_used = active_model != model
                        last_err = None
                        break
                except (httpx.HTTPStatusError, httpx.ReadTimeout, httpx.ConnectError) as exc:
                    last_err = exc
                    self.unload_ollama_model(active_model)
                    time.sleep(2.0)
                    if attempt >= 1 and active_model == "qwen35-estavel-gpu12:latest":
                        active_model = "qwen35-estavel-cpu:latest"
            if last_err is not None:
                raise last_err
        elif backend == "hf_local":
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer

            if model not in self._hf_pipes:
                tok = AutoTokenizer.from_pretrained(model)
                dev = "cuda" if torch.cuda.is_available() else "cpu"
                dtype = torch.float16 if dev == "cuda" else torch.float32
                try:
                    mdl = AutoModelForCausalLM.from_pretrained(model, torch_dtype=dtype).to(dev)
                except Exception:
                    dev = "cpu"
                    mdl = AutoModelForCausalLM.from_pretrained(model, torch_dtype=torch.float32).to(dev)
                mdl.eval()
                self._hf_pipes[model] = (tok, mdl, dev)
            tok, mdl, dev = self._hf_pipes[model]
            if hasattr(tok, "apply_chat_template") and tok.chat_template:
                msgs = [{"role": "user", "content": prompt}]
                try:
                    rendered = tok.apply_chat_template(
                        msgs, tokenize=False, add_generation_prompt=True, enable_thinking=bool(effective_think)
                    )
                except TypeError:
                    rendered = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            else:
                rendered = prompt
            inputs = tok(rendered, return_tensors="pt").to(dev)
            try:
                with torch.no_grad():
                    out_ids = mdl.generate(
                        **inputs,
                        max_new_tokens=max_tokens,
                        do_sample=(temperature > 0.0),
                        temperature=max(temperature, 1e-4) if temperature > 0.0 else None,
                        pad_token_id=tok.eos_token_id,
                    )
            except Exception:
                mdl = mdl.to("cpu").float()
                inputs = {k: v.to("cpu") for k, v in inputs.items()}
                self._hf_pipes[model] = (tok, mdl, "cpu")
                fallback_used = True
                with torch.no_grad():
                    out_ids = mdl.generate(
                        **inputs,
                        max_new_tokens=max_tokens,
                        do_sample=(temperature > 0.0),
                        pad_token_id=tok.eos_token_id,
                    )
            gen_ids = out_ids[0][inputs["input_ids"].shape[1] :]
            raw_text = tok.decode(gen_ids, skip_special_tokens=True)
        elif backend == "gemini":
            key_val = api_key or os.environ.get("GEMINI_API_KEY", "")
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={key_val}"
            with httpx.Client(timeout=60.0) as client:
                r = client.post(
                    url,
                    json={
                        "contents": [{"parts": [{"text": prompt}]}],
                        "generationConfig": {"temperature": temperature, "maxOutputTokens": max_tokens},
                    },
                )
                r.raise_for_status()
                raw_text = r.json()["candidates"][0]["content"]["parts"][0]["text"]
        elif backend in ("openai", "groq"):
            base = "https://api.groq.com/openai/v1" if backend == "groq" else "https://api.openai.com/v1"
            key_val = api_key or os.environ.get("GROQ_API_KEY" if backend == "groq" else "OPENAI_API_KEY", "")
            with httpx.Client(timeout=60.0) as client:
                r = client.post(
                    f"{base}/chat/completions",
                    headers={"Authorization": f"Bearer {key_val}"},
                    json={
                        "model": model,
                        "messages": [{"role": "user", "content": prompt}],
                        "temperature": temperature,
                        "max_tokens": max_tokens,
                    },
                )
                r.raise_for_status()
                raw_text = r.json()["choices"][0]["message"]["content"]
        else:
            raise ValueError(f"Backend desconhecido: {backend}")

        elapsed = round(time.perf_counter() - t0, 3)

        m_think = re.search(r"<think>([\s\S]*?)</think>", raw_text)
        if m_think:
            think_trace = m_think.group(1).strip()
            clean_text = (raw_text[: m_think.start()] + raw_text[m_think.end() :]).strip()
        else:
            clean_text = raw_text.strip()

        entry = {
            "key": key,
            "backend": backend,
            "requested_model": model,
            "executed_model": executed_model,
            "model": executed_model,  # accurately records the model actually used (R3)
            "fallback_used": fallback_used,
            "model_version": model_version,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "num_ctx": num_ctx,
            "think": effective_think,
            "latency_sec": elapsed,
            "think_trace": think_trace,
            "response": clean_text,
            "cached": False,
        }
        if use_cache:
            self._save_cache_entry(entry)
        return entry


def parse_json_array_from_llm(text: str) -> list[dict]:
    """Robustly extracts a JSON list of atomic clinical objects from LLM/SLM output."""
    if not text:
        return []
    fenced = re.findall(r"```(?:json)?\s*([\s\S]*?)```", text)
    candidates = fenced + [text]
    for cand in candidates:
        m = re.search(r"\[[\s\S]*\]", cand)
        if m:
            snippet = m.group(0)
            snippet_fixed = re.sub(r",\s*([\]}])", r"\1", snippet)
            try:
                parsed = json.loads(snippet_fixed)
                if isinstance(parsed, list):
                    return [x for x in parsed if isinstance(x, dict) and str(x.get("entity", "")).strip()]
            except Exception:
                continue
    return []


def _norm_value(val: Any) -> str:
    s = str(val or "").strip().lower()
    s = re.sub(r"[,\s]+", "", s)
    s = s.replace("×", "x")
    return s


def _norm_unit(unit: Any) -> str:
    s = str(unit or "").strip().lower()
    s = re.sub(r"\s+", " ", s)
    # Canonicalize benign orthographic variants (NEVER mask wrong units!)
    replacements = {
        "mm hg": "mmhg",
        "°c": "c",
        "deg c": "c",
        "degrees c": "c",
        "°f": "f",
        "°": "deg",
        "per microliter": "/ul",
        "/µl": "/ul",
        "/ul": "/ul",
        "femtoliters": "fl",
        "fl": "fl",
        "beats/min": "/min",
        "breaths/min": "/min",
        "breaths per minute": "/min",
        "bpm": "/min",
        "/m": "/min",
        "mg/dl": "mg/dl",
        "g/dl": "g/dl",
        "ng/ml": "ng/ml",
        "iu/ml": "iu/ml",
        "mg/kg": "mg/kg",
        "mmol/l": "mmol/l",
        "mg od": "mg od",
        "mg/day": "mg/day",
        "oz": "ounces",
    }
    s_no_space = s.replace(" ", "")
    if s in replacements:
        return replacements[s]
    if s_no_space in replacements:
        return replacements[s_no_space]
    return s_no_space


def _values_match(pred_val: Any, gold_val: Any) -> bool:
    """Strict value comparison: empty prediction NEVER matches non-empty gold value (fixes M3)."""
    gv = _norm_value(gold_val)
    pv = _norm_value(pred_val)
    if not gv:
        return True
    if not pv:
        return False
    if pv == gv:
        return True
    # Allow minor formatting like "9.5cmx4.5cmx2.0cm" vs "9.5x4.5x2.0" by extracting numeric sequence
    g_nums = re.findall(r"\d+(?:\.\d+)?", gv)
    p_nums = re.findall(r"\d+(?:\.\d+)?", pv)
    if g_nums and p_nums and g_nums == p_nums:
        return True
    return False


def _units_match(pred_unit: Any, pred_val: Any, gold_unit: Any) -> bool:
    """Strict unit comparison: missing or wrong unit scores False (fixes M3)."""
    gu = _norm_unit(gold_unit)
    if not gu:
        return True
    pu = _norm_unit(pred_unit)
    if pu:
        if pu == gu:
            return True
        # Allow e.g. gold "mg od" matched by pred "mg" ONLY? No, require head+qualifier or exact normalized unit!
        # Accept "mg" when gold is "mg od" only if "od" is absent? No, keep strict: require exact normalized match or clear containment of gold unit in pred unit (e.g. "mg od" in "mg od daily")
        if gu in pu and len(pu) <= len(gu) + 6:
            return True
        return False
    # If unit was attached directly inside value string (e.g. value="120 mm/h", unit="") check value suffix
    pv_raw = str(pred_val or "").lower().replace(" ", "")
    if pv_raw and gu in pv_raw:
        return True
    return False


def score_breaking_predictions(predicted: list[dict], gold: list[dict]) -> dict:
    """
    Strict Breaking Sentences evaluator (fixes M3):
    - Entity Span Match Precision / Recall / F1
    - `value_acc`: exact value match over ALL gold facts that have a non-empty value (omissions count as errors!)
    - `unit_acc`: exact unit match over ALL gold facts that have a non-empty unit (omissions & wrong units count as errors!)
    - `quant_acc`: BOTH value AND unit correct over ALL gold facts with value or unit (omissions count as errors!)
    - `assertion_acc`: exact assertion match over ALL gold facts (omissions count as errors!)
    """
    gold_val_total = sum(1 for g in gold if str(g.get("value", "")).strip())
    gold_unit_total = sum(1 for g in gold if str(g.get("unit", "")).strip())
    gold_quant_total = sum(1 for g in gold if str(g.get("value", "")).strip() or str(g.get("unit", "")).strip())
    gold_total = len(gold)

    if not gold and not predicted:
        return {
            "tp": 0,
            "pred_count": 0,
            "gold_count": 0,
            "precision": 1.0,
            "recall": 1.0,
            "f1": 1.0,
            "value_acc": 1.0,
            "unit_acc": 1.0,
            "quant_acc": 1.0,
            "assertion_acc": 1.0,
            "format_valid": True,
        }
    if not predicted:
        return {
            "tp": 0,
            "pred_count": 0,
            "gold_count": gold_total,
            "precision": 0.0,
            "recall": 0.0,
            "f1": 0.0,
            "value_acc": 0.0 if gold_val_total > 0 else 1.0,
            "unit_acc": 0.0 if gold_unit_total > 0 else 1.0,
            "quant_acc": 0.0 if gold_quant_total > 0 else 1.0,
            "assertion_acc": 0.0 if gold_total > 0 else 1.0,
            "format_valid": False,
        }

    def _norm(s: str) -> str:
        return re.sub(r"[^a-z0-9]+", " ", str(s or "").lower()).strip()

    matched_gold = set()
    tp = 0
    val_hits = 0
    unit_hits = 0
    quant_hits = 0
    assert_hits = 0

    for p in predicted:
        p_ent = _norm(p.get("entity", ""))
        if not p_ent:
            continue
        best_g_idx = None
        for gi, g in enumerate(gold):
            if gi in matched_gold:
                continue
            g_ent = _norm(g["entity"])
            p_toks, g_toks = set(p_ent.split()), set(g_ent.split())
            overlap = len(p_toks & g_toks) / max(1, min(len(p_toks), len(g_toks)))
            if p_ent == g_ent or (len(p_ent) >= 3 and p_ent in g_ent) or (len(g_ent) >= 3 and g_ent in p_ent) or overlap >= 0.6:
                best_g_idx = gi
                break
        if best_g_idx is not None:
            matched_gold.add(best_g_idx)
            tp += 1
            g = gold[best_g_idx]
            if _norm(p.get("assertion", "AFFIRMED")) == _norm(g.get("assertion", "AFFIRMED")):
                assert_hits += 1

            has_g_val = bool(str(g.get("value", "")).strip())
            has_g_unit = bool(str(g.get("unit", "")).strip())
            v_ok = _values_match(p.get("value", ""), g.get("value", "")) if has_g_val else True
            u_ok = _units_match(p.get("unit", ""), p.get("value", ""), g.get("unit", "")) if has_g_unit else True

            if has_g_val and v_ok:
                val_hits += 1
            if has_g_unit and u_ok:
                unit_hits += 1
            if (has_g_val or has_g_unit) and v_ok and u_ok:
                quant_hits += 1

    prec = tp / len(predicted) if predicted else 0.0
    rec = tp / gold_total if gold_total else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return {
        "tp": tp,
        "pred_count": len(predicted),
        "gold_count": gold_total,
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "value_acc": round(val_hits / gold_val_total, 4) if gold_val_total > 0 else 1.0,
        "unit_acc": round(unit_hits / gold_unit_total, 4) if gold_unit_total > 0 else 1.0,
        "quant_acc": round(quant_hits / gold_quant_total, 4) if gold_quant_total > 0 else 1.0,
        "assertion_acc": round(assert_hits / gold_total, 4) if gold_total > 0 else 1.0,
        "format_valid": True,
    }
