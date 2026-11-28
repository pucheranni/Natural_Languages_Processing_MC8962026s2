"""
breaking_sentences_llm.py — Motor Multi-Modelo de Breaking Sentences & Raciocínio Generativo (MC896 PLN 2026.2).
Integra diretamente as Aulas de 18/11 (Decoder & Generative), 23/11 (Instruction Following, Prompting Zero/Few-Shot/CoT)
e a atividade oficial `breaking-sentences.md` do Prof. André Santanchè.

Modelos suportados de forma unificada e reprodutível (com cache determinístico em disco):
- Ollama GPU Local: `qwen2.5-coder:7b` (7B), `deepseek-r1-8b:latest` (8B Reasoning <think>), `qwen35-estavel-gpu12:latest` / `qwen-fable:latest` (9B)
- HuggingFace Local SLM: `Qwen/Qwen3-0.6B` / `HuggingFaceTB/SmolLM2-360M-Instruct` (0.6B/0.36B CPU/GPU)
- Plug-in Opcional de API Externa: Gemini / OpenAI / Groq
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
CACHE_FILE = PROJ3_DIR / "data" / "interim" / "llm_response_cache.jsonl"
CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)


# Os casos oficiais da atividade `breaking-sentences.md` do Prof. Santanchè + casos complexos adicionais do MultiCaRe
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
            {"entity": "systolic murmur", "type": "SymptomObservation", "value": "3/6", "unit": "grade", "assertion": "AFFIRMED"},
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
            {"entity": "Pulse", "type": "LabResult", "value": "100", "unit": "bpm", "assertion": "AFFIRMED"},
            {"entity": "Temperature", "type": "LabResult", "value": "98.4", "unit": "F", "assertion": "AFFIRMED"},
            {"entity": "sugar", "type": "LabResult", "value": "", "unit": "", "assertion": "NEGATED"},
            {"entity": "albumen", "type": "LabResult", "value": "", "unit": "", "assertion": "NEGATED"},
            {"entity": "Hg", "type": "LabResult", "value": "50", "unit": "%", "assertion": "AFFIRMED"},
            {"entity": "red cells", "type": "LabResult", "value": "3,172,000", "unit": "/mm3", "assertion": "AFFIRMED"},
            {"entity": "nucleated cells", "type": "Finding", "value": "", "unit": "", "assertion": "NEGATED"},
            {"entity": "Leucocytes", "type": "LabResult", "value": "9200", "unit": "/mm3", "assertion": "AFFIRMED"},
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
        return f"""Decompose the following clinical sentence into atomic clinical facts (exams, vital signs, lab values, findings, diagnoses, or medications). Pay strict attention to negations (e.g. "no evidence of X") and numeric units.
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
Let's think step by step:
1. Split coordinated clauses and identify adversative conjunctions ("but", "however", "with no") so negation does not leak across clauses.
2. List every individual lab exam, vital sign, lesion dimension, symptom, diagnosis, or drug dosage separately.
3. Attach exact numeric values, units, and assertion status ("AFFIRMED", "NEGATED", "HYPOTHETICAL", "HISTORICAL") to each item.
4. Finally, output the JSON array inside ```json ... ```.

{few_shot_block}

Sentence: "{sentence}"
Step-by-step reasoning and final ```json``` array:"""


class UnifiedLLMClient:
    """Calls Ollama (7B/8B-R1/9B), local HuggingFace SLMs (0.6B/0.36B), or optional Gemini/OpenAI/Groq API with disk cache."""

    def __init__(self, ollama_url: str = "http://127.0.0.1:11434"):
        self.ollama_url = ollama_url.rstrip("/")
        self._cache: dict[str, dict] = {}
        self._hf_pipes: dict[str, Any] = {}
        self._load_cache()

    def _load_cache(self):
        if CACHE_FILE.exists():
            for line in CACHE_FILE.read_text(encoding="utf-8", errors="replace").splitlines():
                if line.strip():
                    try:
                        obj = json.loads(line)
                        self._cache[obj["key"]] = obj
                    except Exception:
                        pass

    def _save_cache_entry(self, entry: dict):
        self._cache[entry["key"]] = entry
        with open(CACHE_FILE, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, ensure_ascii=False) + "\n")

    @staticmethod
    def _make_key(backend: str, model: str, prompt: str, temperature: float) -> str:
        raw = f"{backend}|{model}|{temperature:.2f}|{prompt}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]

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
        api_key: Optional[str] = None,
        use_cache: bool = True,
        keep_alive: str = "2m",
    ) -> dict:
        key = self._make_key(backend, model, prompt, temperature)
        if use_cache and key in self._cache:
            cached = dict(self._cache[key])
            resp_txt = str(cached.get("response", ""))
            # Invalidate stale Qwen3.5 thinking-truncated cache entries
            is_stale_qwen35 = "qwen35" in model.lower() and (
                resp_txt.startswith("Thinking Process:") or resp_txt.startswith("The user wants me to act")
            )
            if not is_stale_qwen35:
                cached["cached"] = True
                return cached

        t0 = time.perf_counter()
        raw_text = ""
        think_trace = ""

        if backend == "ollama":
            active_model = model
            last_err = None
            for attempt in range(3):
                payload = {
                    "model": active_model,
                    "prompt": prompt,
                    "stream": False,
                    "keep_alive": keep_alive,
                    "options": {
                        "temperature": temperature,
                        "num_predict": max_tokens,
                        "num_ctx": 2048,
                    },
                }
                if "qwen35" in active_model.lower():
                    payload["think"] = False
                try:
                    with httpx.Client(timeout=180.0) as client:
                        r = client.post(f"{self.ollama_url}/api/generate", json=payload)
                        if r.status_code >= 500:
                            raise httpx.HTTPStatusError(
                                f"Server error '{r.status_code}'", request=r.request, response=r
                            )
                        r.raise_for_status()
                        data = r.json()
                        raw_text = data.get("response", "")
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
                        msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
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
                        temperature=max(temperature, 1e-4),
                        pad_token_id=tok.eos_token_id,
                    )
            except Exception:
                mdl = mdl.to("cpu").float()
                inputs = {k: v.to("cpu") for k, v in inputs.items()}
                self._hf_pipes[model] = (tok, mdl, "cpu")
                with torch.no_grad():
                    out_ids = mdl.generate(
                        **inputs,
                        max_new_tokens=max_tokens,
                        do_sample=(temperature > 0.0),
                        temperature=max(temperature, 1e-4),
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

        # Extract <think>...</think> reasoning trace (DeepSeek-R1 / Qwen3)
        m_think = re.search(r"<think>([\s\S]*?)</think>", raw_text)
        if m_think:
            think_trace = m_think.group(1).strip()
            clean_text = (raw_text[: m_think.start()] + raw_text[m_think.end() :]).strip()
        else:
            clean_text = raw_text.strip()

        entry = {
            "key": key,
            "backend": backend,
            "model": model,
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
    # Prefer fenced ```json ... ```
    fenced = re.findall(r"```(?:json)?\s*([\s\S]*?)```", text)
    candidates = fenced + [text]
    for cand in candidates:
        m = re.search(r"\[[\s\S]*\]", cand)
        if m:
            snippet = m.group(0)
            # Clean trailing commas before ] or }
            snippet_fixed = re.sub(r",\s*([\]}])", r"\1", snippet)
            try:
                parsed = json.loads(snippet_fixed)
                if isinstance(parsed, list):
                    return [x for x in parsed if isinstance(x, dict) and x.get("entity")]
            except Exception:
                continue
    return []


def score_breaking_predictions(predicted: list[dict], gold: list[dict]) -> dict:
    """Computes Entity Span Match F1, Quantitative Value+Unit Accuracy, and Assertion Accuracy."""
    if not gold and not predicted:
        return {"precision": 1.0, "recall": 1.0, "f1": 1.0, "quant_acc": 1.0, "assertion_acc": 1.0}
    if not predicted:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0, "quant_acc": 0.0, "assertion_acc": 0.0}

    def _norm(s: str) -> str:
        return re.sub(r"[^a-z0-9]+", " ", str(s or "").lower()).strip()

    matched_gold = set()
    tp = 0
    quant_hits = 0
    quant_total = 0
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
            # Substring or token overlap >= 0.5
            p_toks, g_toks = set(p_ent.split()), set(g_ent.split())
            overlap = len(p_toks & g_toks) / max(1, min(len(p_toks), len(g_toks)))
            if p_ent in g_ent or g_ent in p_ent or overlap >= 0.6:
                best_g_idx = gi
                break
        if best_g_idx is not None:
            matched_gold.add(best_g_idx)
            tp += 1
            g = gold[best_g_idx]
            if _norm(p.get("assertion", "AFFIRMED")) == _norm(g.get("assertion", "AFFIRMED")):
                assert_hits += 1
            if g.get("value"):
                quant_total += 1
                p_val = re.sub(r"[\s,]", "", str(p.get("value", "")).lower())
                g_val = re.sub(r"[\s,]", "", str(g["value"]).lower())
                # Also check if value was included inside unit or entity
                combined_p = re.sub(r"[\s,]", "", (str(p.get("value", "")) + str(p.get("unit", "")) + str(p.get("entity", ""))).lower())
                if g_val in p_val or p_val in g_val or g_val in combined_p:
                    quant_hits += 1

    prec = tp / len(predicted) if predicted else 0.0
    rec = tp / len(gold) if gold else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return {
        "tp": tp,
        "pred_count": len(predicted),
        "gold_count": len(gold),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "quant_acc": round(quant_hits / max(1, quant_total), 4) if quant_total > 0 else 1.0,
        "assertion_acc": round(assert_hits / max(1, tp), 4) if tp > 0 else 0.0,
    }
