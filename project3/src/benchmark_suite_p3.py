"""
benchmark_suite_p3.py — Orquestrador Científico Completo do Projeto 3 (MC896 PLN 2026.2).
Todas as correções C1–C7 e M1–M8 integradas com intervalos de confiança 95% (bootstrap por caso):
- C1: Extração de KG avaliando 100% dos pares candidatos LoRA (sem corte `[:20]`), separando modelo vs regra.
- C2: Construção do KG dos 56 casos longitudinais COM LLM generativo (`few_shot`) e comparação direta com versão sem LLM.
- C3: NER limpo no MACCROBAT (`clean_pubmedbert_ner`, sem vazamento) + avaliação independente nos 12 casos fora do MACCROBAT.
- C4/C5: Consome `maccrobat_lora_re_benchmark.json` com E->T resolvido, 0 falsos NONE, split 140/30/30 e 3 seeds.
- C6: Diagnóstico mascarado em 36 casos curados manualmente (18 na T-Box + 18 FORA da T-Box, incluindo 8 Cabot 1906),
      mesma entrada para todos os modos, Text-RAG real com LLM, baselines aleatório e frequência de coorte (sem vazamento).
- C7: Auditoria bilíngue por cláusula no Paciente Virtual (14 cenários), protegendo AFFIRMED + HYPOTHETICAL,
      comparando contra baseline justo com o mesmo prontuário em texto bruto.
- M1: Reavaliação justa P1 vs P3 nos MESMOS casos, sem quebrar termos MeSH por vírgula.
- M2: Precisão, Recall e F1 no Cabot 1906 (6 casos anotados) COM vs SEM pontes diacrônicas de 1906.
- M3: Breaking Sentences em 20 sentenças, valor e unidade separados, omissões contadas como erro,
      ablação de prompt isolada (mesmo modelo) e ablação de escala isolada (mesma família Qwen, mesmo prompt).
- M4: Calibração do Entity Linker (30 menções anotadas com casos NIL) comparando PubMedBERT vs SapBERT.
- M8: Embedding World em 16 frases clínicas (4 especialidades) com estatística consistente (média intra - média inter).
- Ação 5: Ablação incremental de componentes no mesmo gabarito independente de 12 casos (Regras -> +NER -> +LoRA -> +LLM -> Completo).
"""

import gc
import json
import os
import random
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

PROJ3_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = PROJ3_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from project3.src.breaking_sentences_llm import (
    BREAKING_SENTENCES_GOLD_BENCHMARK,
    UnifiedLLMClient,
    build_breaking_prompt,
    parse_json_array_from_llm,
    score_breaking_predictions,
)
from project3.src.clinical_graphrag_engine import ClinicalGraphRAGEngine
from project3.src.encoder_ner_linker import BiomedicalEncoderExtractor, ContrastiveBiomedicalEmbedder
from project3.src.lora_trainer_re import LoRAClinicalRelationPredictor
from project3.src.ner_trainer_clean import P1_GAZ_TYPE_MAP, score_typed_spans
from project3.src.neuro_symbolic_kg_p3 import QUANT_ATOMIC_REGEX, NeuroSymbolicKGPipelineP3, _clean_regex_entity_name

PROC_DIR = PROJ3_DIR / "data" / "processed"
IMG_DIR = PROJ3_DIR / "assets" / "images"
IMG_DIR.mkdir(parents=True, exist_ok=True)


def bootstrap_mean_ci(values: list[float], n_boot: int = 1000, seed: int = 42) -> list[float]:
    if not values:
        return [0.0, 0.0]
    arr = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = arr[idx].mean(axis=1)
    return [round(float(np.percentile(means, 2.5)), 4), round(float(np.percentile(means, 97.5)), 4)]


# ==============================================================================
# M8: Embedding World Lab (16 sentences, 4 specialties, consistent mean-based spread)
# ==============================================================================
def run_embedding_world_lab_check() -> dict:
    """Expanded 16-sentence Embedding World experiment with consistent intra-mean minus inter-mean spread (fixes M8)."""
    print("\n[Lab 16/11 - M8] Executando Embedding World ampliado (16 frases, 4 especialidades, spread consistente)...")
    labeled_sents = [
        ("Gastroenterology", "A 44-year-old woman presented with severe epigastric abdominal pain and nausea, and CT revealed a pancreatic cyst."),
        ("Gastroenterology", "The patient reported upper abdominal pain after meals with elevated serum amylase suggestive of acute pancreatitis."),
        ("Gastroenterology", "Upper gastrointestinal endoscopy showed a bleeding duodenal ulcer with melena and low hemoglobin."),
        ("Gastroenterology", "Abdominal ultrasound demonstrated gallstones and gallbladder wall thickening consistent with acute cholecystitis."),
        ("Cardiology", "Retrosternal chest pain radiating to the left arm with ST-segment elevation and elevated troponin confirmed myocardial infarction."),
        ("Cardiology", "Echocardiography revealed a mobile vegetation on the mitral valve and a new systolic murmur consistent with infective endocarditis."),
        ("Cardiology", "The patient presented with orthopnea, bilateral leg edema, and elevated BNP due to decompensated heart failure."),
        ("Cardiology", "Electrocardiogram showed atrial fibrillation with rapid ventricular response controlled after intravenous diltiazem."),
        ("Neurology", "Electroencephalography demonstrated generalized epileptiform discharges consistent with a tonic-clonic seizure."),
        ("Neurology", "Brain MRI revealed an acute ischemic infarction in the left middle cerebral artery territory causing right hemiparesis."),
        ("Neurology", "Lumbar puncture showed elevated cerebrospinal fluid protein with albuminocytologic dissociation in Guillain-Barre syndrome."),
        ("Neurology", "A 32-year-old man presented with thunderclap headache and subarachnoid hemorrhage on non-contrast head CT."),
        ("Pulmonology", "Chest radiograph revealed right lower lobe consolidation with fever and productive cough indicating bacterial pneumonia."),
        ("Pulmonology", "CT pulmonary angiography demonstrated a large saddle embolus in the main pulmonary artery with acute dyspnea."),
        ("Pulmonology", "Sputum acid-fast bacilli smear and cavitary upper lobe lesion confirmed active pulmonary tuberculosis."),
        ("Pulmonology", "Spirometry showed reversible airway obstruction with wheezing and eosinophilia in bronchial asthma."),
    ]
    labels = [s[0] for s in labeled_sents]
    texts = [s[1] for s in labeled_sents]

    configs = [
        ("DistilBERT_MLM_CLS", "distilbert-base-uncased", "cls"),
        ("BGE_Small_Contrastive_CLS", "BAAI/bge-small-en-v1.5", "cls"),
        ("PubMedBERT_Contrastive_Mean", "NeuML/pubmedbert-base-embeddings", "mean"),
    ]
    out = {"num_sentences": len(texts), "num_specialties": 4, "models": {}}
    for label, mname, pool in configs:
        emb = ContrastiveBiomedicalEmbedder(model_name=mname, pooling=pool)
        vecs = emb.encode(texts)
        sim = vecs @ vecs.T
        intra, inter = [], []
        for i in range(len(texts)):
            for j in range(i + 1, len(texts)):
                if labels[i] == labels[j]:
                    intra.append(float(sim[i, j]))
                else:
                    inter.append(float(sim[i, j]))
        mean_intra = float(np.mean(intra))
        mean_inter = float(np.mean(inter))
        spread = round(mean_intra - mean_inter, 4)
        out["models"][label] = {
            "model": mname,
            "pooling": pool,
            "mean_intra_specialty_sim": round(mean_intra, 4),
            "mean_inter_specialty_sim": round(mean_inter, 4),
            "min_inter_specialty_sim": round(float(np.min(inter)), 4),
            "discriminative_spread": spread,
            "spread_formula": "mean_intra_specialty_sim - mean_inter_specialty_sim",
        }
        print(f"  -> {label}: intra_mean={mean_intra:.4f} | inter_mean={mean_inter:.4f} | spread={spread:.4f}")
        del emb
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return out


# ==============================================================================
# M1: Fair MeSH Comparison (P1 vs P3 on IDENTICAL cases, fixed '|' splitting)
# ==============================================================================
def _parse_pipe_descriptors(raw_val: str) -> set[str]:
    """Splits pipe-delimited MeSH/keyword strings WITHOUT breaking commas inside headings like 'Tomography, X-Ray Computed' (fixes M1)."""
    if not raw_val or str(raw_val).lower() == "nan":
        return set()
    generic_mesh = {
        "humans", "male", "female", "adult", "middle aged", "aged", "aged, 80 and over",
        "young adult", "adolescent", "child", "child, preschool", "infant", "infant, newborn",
        "case reports", "review", "treatment outcome", "follow-up studies", "retrospective studies",
        "diagnosis, differential",
    }
    out = set()
    for part in str(raw_val).split("|"):
        head = part.split("/")[0].strip().strip("[]'\"* ").lower()
        if len(head) >= 3 and head not in generic_mesh:
            out.add(head)
    return out


def evaluate_mesh_benchmark_56_fair(nodes_p3_56: pd.DataFrame, cases_56: pd.DataFrame) -> dict:
    """Re-evaluates BOTH P1 (`project1/data/output/nodes.csv`) and P3 on the EXACT same cases & criterion (fixes M1)."""
    print("\n[Prova 1A - M1] Reavaliando P1 vs P3 nos MESMOS casos MultiCaRe com separador '|' preservando vírgulas...")
    p1_nodes_path = REPO_ROOT / "project1" / "data" / "output" / "nodes.csv"
    p1_nodes = pd.read_csv(p1_nodes_path) if p1_nodes_path.exists() else pd.DataFrame()
    p1_edges_path = REPO_ROOT / "project1" / "data" / "output" / "edges.csv"
    p1_edges_count = len(pd.read_csv(p1_edges_path)) if p1_edges_path.exists() else 0

    def _eval_subset(include_keywords: bool):
        p1_p, p1_r, p1_f1, p1_j = [], [], [], []
        p3_p, p3_r, p3_f1, p3_j = [], [], [], []
        eval_case_ids = []

        for _, row in cases_56.iterrows():
            cid = str(row["case_id"])
            gold = _parse_pipe_descriptors(row.get("mesh_terms_str", ""))
            if include_keywords:
                gold |= _parse_pipe_descriptors(row.get("keywords_str", ""))
            if not gold:
                continue
            eval_case_ids.append(cid)

            # Extract P1 non-negated terms for this exact case
            p1_terms = set()
            if not p1_nodes.empty:
                sub1 = p1_nodes[p1_nodes["case_id"].astype(str) == cid]
                for _, nr in sub1.iterrows():
                    if str(nr.get("type", "")) == "Patient":
                        continue
                    attrs = {}
                    try:
                        attrs = json.loads(nr.get("attributes", "{}"))
                    except Exception:
                        pass
                    if attrs.get("assertion") == "NEGATED":
                        continue
                    lbl = str(nr.get("label", "")).strip().lower()
                    if len(lbl) >= 3:
                        p1_terms.add(lbl)

            # Extract P3 non-negated terms for this exact case
            p3_terms = set()
            sub3 = nodes_p3_56[
                (nodes_p3_56["case_id"].astype(str) == cid)
                & (nodes_p3_56["assertion"] != "NEGATED")
                & (nodes_p3_56["type"] != "Patient")
            ]
            for _, nr in sub3.iterrows():
                attrs = {}
                try:
                    attrs = json.loads(nr.get("attributes", "{}"))
                except Exception:
                    pass
                canon = str(attrs.get("canonical_label", "") or "").strip().lower()
                lbl = str(nr.get("label", "")).strip().lower()
                if len(canon) >= 3:
                    p3_terms.add(canon)
                elif len(lbl) >= 3:
                    p3_terms.add(lbl)

            for pred_set, pl, rl, f1l, jl in (
                (p1_terms, p1_p, p1_r, p1_f1, p1_j),
                (p3_terms, p3_p, p3_r, p3_f1, p3_j),
            ):
                if not pred_set:
                    pl.append(0.0); rl.append(0.0); f1l.append(0.0); jl.append(0.0)
                    continue
                mg, mp = set(), set()
                for pt in pred_set:
                    for gt in gold:
                        if pt == gt or (len(pt) >= 5 and pt in gt) or (len(gt) >= 5 and gt in pt):
                            mg.add(gt); mp.add(pt)
                prec = len(mp) / len(pred_set)
                rec = len(mg) / len(gold)
                f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
                jac = len(mg) / max(1, len(gold | pred_set))
                pl.append(prec); rl.append(rec); f1l.append(f1); jl.append(jac)

        return {
            "evaluated_cases": len(eval_case_ids),
            "p1_recomputed_same_cases": {
                "nodes": int(len(p1_nodes)),
                "edges": int(p1_edges_count),
                "precision_pct": round(float(np.mean(p1_p)) * 100, 2) if p1_p else 0.0,
                "recall_pct": round(float(np.mean(p1_r)) * 100, 2) if p1_r else 0.0,
                "f1_pct": round(float(np.mean(p1_f1)) * 100, 2) if p1_f1 else 0.0,
                "f1_ci95_pct": [round(x * 100, 2) for x in bootstrap_mean_ci(p1_f1)],
                "jaccard_pct": round(float(np.mean(p1_j)) * 100, 2) if p1_j else 0.0,
            },
            "p3_neuro_symbolic_same_cases": {
                "nodes": int(len(nodes_p3_56)),
                "precision_pct": round(float(np.mean(p3_p)) * 100, 2) if p3_p else 0.0,
                "recall_pct": round(float(np.mean(p3_r)) * 100, 2) if p3_r else 0.0,
                "f1_pct": round(float(np.mean(p3_f1)) * 100, 2) if p3_f1 else 0.0,
                "f1_ci95_pct": [round(x * 100, 2) for x in bootstrap_mean_ci(p3_f1)],
                "jaccard_pct": round(float(np.mean(p3_j)) * 100, 2) if p3_j else 0.0,
            },
        }

    mesh_plus_kw = _eval_subset(include_keywords=True)
    mesh_only = _eval_subset(include_keywords=False)
    print(
        f"  -> MeSH+Keywords (n={mesh_plus_kw['evaluated_cases']} mesmos casos): "
        f"P1 F1={mesh_plus_kw['p1_recomputed_same_cases']['f1_pct']}% (Rec={mesh_plus_kw['p1_recomputed_same_cases']['recall_pct']}%) vs "
        f"P3 F1={mesh_plus_kw['p3_neuro_symbolic_same_cases']['f1_pct']}% (Rec={mesh_plus_kw['p3_neuro_symbolic_same_cases']['recall_pct']}%)"
    )
    return {
        "evaluated_cases": mesh_plus_kw["evaluated_cases"],
        "mesh_plus_keywords_same_cases": mesh_plus_kw,
        "mesh_only_same_cases": mesh_only,
        "p1_reference": mesh_plus_kw["p1_recomputed_same_cases"],
        "p3_neuro_symbolic_56": mesh_plus_kw["p3_neuro_symbolic_same_cases"],
        "p2_reference": {
            "nodes": 1652,
            "edges": 3991,
            "note": "P2 não mediu MeSH Gold; apenas Macro-F1 relacional silver (CV) foi reportado.",
            "relation_cv_macro_f1_silver": 0.6173,
        },
    }


# ==============================================================================
# M4: Entity Linker Calibration (PubMedBERT vs SapBERT on 30 annotated mentions + NIL)
# ==============================================================================
def run_m4_entity_linker_calibration(curated_sets: dict) -> dict:
    """Evaluates type-safe MeSH linking + NIL abstention comparing PubMedBERT vs SapBERT (fixes M4)."""
    print("\n[M4] Calibrando Entity Linker MeSH (30 menções anotadas incl. 10 NIL): PubMedBERT vs SapBERT...")
    eval_items = curated_sets["linker_eval_30"]
    tbox = json.loads((PROJ3_DIR / "data" / "external" / "canonical_biomedical_tbox.json").read_text(encoding="utf-8"))

    # Build catalog lists once
    entries, surfaces = [], []
    exact_map = {}
    for c in tbox.get("concepts", []):
        for s in dict.fromkeys([c["canonical"]] + list(c.get("synonyms", []))):
            if s.strip():
                e = {"mesh_id": c["id"], "canonical": c["canonical"], "concept_type": c["type"], "synonym": s.strip()}
                entries.append(e); surfaces.append(s.strip()); exact_map[s.strip().lower()] = e
    for k, info in tbox.get("diachronic_1906_to_2026", {}).items():
        e = {"mesh_id": info["mesh_id"], "canonical": info["canonical"], "concept_type": info["type"], "synonym": k, "is_diachronic_1906": True}
        entries.append(e); surfaces.append(k); exact_map[k.lower()] = e

    from project3.src.encoder_ner_linker import COMPATIBLE_CONCEPT_TYPES

    models_cfg = [
        ("PubMedBERT_Contrastive_Mean", "NeuML/pubmedbert-base-embeddings", "mean"),
        ("SapBERT_UMLS_CLS", "cambridgeltl/SapBERT-from-PubMedBERT-fulltext", "cls"),
    ]
    out = {"num_mentions": len(eval_items), "num_nil_out_of_catalog": sum(1 for x in eval_items if not x["gold_mesh_id"]), "models": {}}

    for mlabel, mname, pool in models_cfg:
        try:
            emb = ContrastiveBiomedicalEmbedder(model_name=mname, pooling=pool)
        except Exception as exc:
            out["models"][mlabel] = {"error": str(exc)}
            continue
        cat_vecs = emb.encode(surfaces)
        m_vecs = emb.encode([x["mention"] for x in eval_items])
        sims = m_vecs @ cat_vecs.T

        thr_results = {}
        for thr in (0.62, 0.75, 0.82, 0.88):
            correct = 0
            nil_correct = 0
            nil_total = 0
            in_cat_correct = 0
            in_cat_total = 0
            wrong_examples = []
            for item, sim_row in zip(eval_items, sims):
                low = item["mention"].lower().strip()
                mtype = item["type"]
                allowed = COMPATIBLE_CONCEPT_TYPES.get(mtype, set())
                pred_id = ""
                pred_lbl = "NIL"
                if low in exact_map and (not allowed or exact_map[low]["concept_type"] in allowed or exact_map[low].get("is_diachronic_1906")):
                    pred_id = exact_map[low]["mesh_id"]
                    pred_lbl = exact_map[low]["canonical"]
                elif len(low) > 3 and not (item["mention"].isupper() and len(item["mention"]) <= 4):
                    b_idx, b_sim = -1, -1.0
                    for idx, e in enumerate(entries):
                        if e["concept_type"] in allowed and float(sim_row[idx]) > b_sim:
                            b_sim = float(sim_row[idx]); b_idx = idx
                    eff_thr = max(thr, 0.90) if mtype == "DrugAdministration" else thr
                    if b_idx >= 0 and b_sim >= eff_thr:
                        pred_id = entries[b_idx]["mesh_id"]
                        pred_lbl = entries[b_idx]["canonical"]

                is_ok = pred_id == item["gold_mesh_id"]
                if is_ok:
                    correct += 1
                else:
                    wrong_examples.append({"mention": item["mention"], "gold": item["gold_label"], "pred": pred_lbl})
                if item["gold_mesh_id"]:
                    in_cat_total += 1
                    if is_ok:
                        in_cat_correct += 1
                else:
                    nil_total += 1
                    if is_ok:
                        nil_correct += 1

            thr_results[str(thr)] = {
                "overall_accuracy": round(correct / len(eval_items), 4),
                "in_catalog_accuracy": round(in_cat_correct / max(1, in_cat_total), 4),
                "nil_rejection_accuracy": round(nil_correct / max(1, nil_total), 4),
                "errors": wrong_examples[:5],
            }
        out["models"][mlabel] = {"model": mname, "pooling": pool, "by_threshold": thr_results}
        print(f"  -> {mlabel} @0.82: overall={thr_results['0.82']['overall_accuracy']:.4f} | NIL_rej={thr_results['0.82']['nil_rejection_accuracy']:.4f}")
        del emb
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return out


# ==============================================================================
# C3 + M2 + Action 5: Independent 12-Case Gold Evaluation & Component Ablation
# ==============================================================================
def run_independent_gold_12_and_ablation(
    curated_sets: dict,
    encoder_d4: BiomedicalEncoderExtractor,
    lora_pred: LoRAClinicalRelationPredictor,
    llm_client: UnifiedLLMClient,
) -> dict:
    """
    Evaluates on the 12 independent clinical excerpts (6 MultiCaRe + 6 Cabot 1906, completely outside MACCROBAT):
    1. Independent NER comparison (C3): P1 Gazetteer vs Clean PubMedBERT NER vs d4data BioNER (Strict & Relaxed typed F1 + 95% CI).
    2. Cabot 1906 Quality Benchmark (M2): Precision, Recall, F1 on the 6 annotated Cabot cases WITH vs WITHOUT 1906 bridges!
    3. Incremental Component Ablation (Action 5): Rules (P1) -> +CleanNER -> +d4data -> +LoRA -> +LLM -> Full Neuro-Symbolic P3.
    """
    print("\n[Ação 5 / C3 / M2] Avaliando gabarito independente de 12 casos (6 MultiCaRe + 6 Cabot 1906) + Ablação Incremental...")
    gold_docs = curated_sets["independent_gold_12"]

    # Load clean PubMedBERT NER trained strictly on MACCROBAT train split (C3)
    clean_ner_dir = PROJ3_DIR / "models" / "clean_pubmedbert_ner"
    encoder_clean = BiomedicalEncoderExtractor(ner_model_name=str(clean_ner_dir)) if clean_ner_dir.exists() else None

    # Build P1 gazetteer matcher with entity types
    p1_gaz = json.loads((REPO_ROOT / "project1" / "data" / "vocabularies" / "clinical_gazetteer.json").read_text(encoding="utf-8"))
    term_to_type = {}
    for c in p1_gaz:
        mt = P1_GAZ_TYPE_MAP.get(str(c.get("type", "")), "Finding")
        for s in [c["canonical"]] + list(c.get("synonyms", [])):
            if len(s.strip()) >= 3:
                term_to_type[s.strip().lower()] = mt
    gaz_re = re.compile(r"\b(?:" + "|".join(re.escape(t) for t in sorted(term_to_type.keys(), key=len, reverse=True)) + r")\b", re.I)

    def _eval_ner_extractor(pred_fn, docs_subset):
        strict_f1s, relaxed_f1s = [], []
        tp_s = fp_s = fn_s = 0
        tp_r = fp_r = fn_r = 0
        for doc in docs_subset:
            gold_spans = [(e["start"], e["end"], e["type"]) for e in doc["gold_entities"]]
            pred_spans = pred_fn(doc)
            a, b, c_ = score_typed_spans(pred_spans, gold_spans, mode="strict")
            tp_s += a; fp_s += b; fn_s += c_
            sp = a / max(1, a + b); sr = a / max(1, a + c_)
            strict_f1s.append(2 * sp * sr / max(1e-9, sp + sr))

            a2, b2, c2 = score_typed_spans(pred_spans, gold_spans, mode="relaxed")
            tp_r += a2; fp_r += b2; fn_r += c2
            rp = a2 / max(1, a2 + b2); rr = a2 / max(1, a2 + c2)
            relaxed_f1s.append(2 * rp * rr / max(1e-9, rp + rr))

        def _micro(tp, fp, fn, per_doc_f1s):
            p = tp / max(1, tp + fp); r = tp / max(1, tp + fn)
            return {
                "tp": tp, "fp": fp, "fn": fn,
                "precision": round(p, 4), "recall": round(r, 4),
                "f1": round(2 * p * r / max(1e-9, p + r), 4),
                "f1_ci95": bootstrap_mean_ci(per_doc_f1s),
            }
        return {"strict_typed": _micro(tp_s, fp_s, fn_s, strict_f1s), "relaxed_typed": _micro(tp_r, fp_r, fn_r, relaxed_f1s)}

    def _p1_pred(doc):
        return [(m.start(), m.end(), term_to_type[m.group(0).lower()]) for m in gaz_re.finditer(doc["text"])]

    def _enc_pred(enc, include_dia: bool):
        def _fn(doc):
            ents = enc.extract_case_entities(doc["case_id"], doc["text"], include_diachronic_scan=include_dia)
            return [(e["start"], e["end"], e["type"]) for e in ents if e["type"] not in ("Qualifier", "TemporalAnchor", "HistoricalContext")]
        return _fn

    mc_docs = [d for d in gold_docs if d["corpus"] == "MultiCaRe_2026"]
    cb_docs = [d for d in gold_docs if d["corpus"] == "Cabot_1906"]

    ner_indep = {
        "all_12_cases": {
            "P1_Symbolic_Gazetteer": _eval_ner_extractor(_p1_pred, gold_docs),
            "P3_Clean_PubMedBERT_NER_NoDia": _eval_ner_extractor(_enc_pred(encoder_clean, False), gold_docs) if encoder_clean else {},
            "P3_d4data_BioNER_NoDia": _eval_ner_extractor(_enc_pred(encoder_d4, False), gold_docs),
            "P3_d4data_BioNER_With1906Bridges": _eval_ner_extractor(_enc_pred(encoder_d4, True), gold_docs),
        },
        "multicare_6_cases": {
            "P1_Symbolic_Gazetteer": _eval_ner_extractor(_p1_pred, mc_docs),
            "P3_Clean_PubMedBERT_NER": _eval_ner_extractor(_enc_pred(encoder_clean, False), mc_docs) if encoder_clean else {},
            "P3_d4data_BioNER": _eval_ner_extractor(_enc_pred(encoder_d4, False), mc_docs),
        },
        "cabot_1906_6_cases_M2": {
            "P1_Symbolic_Gazetteer": _eval_ner_extractor(_p1_pred, cb_docs),
            "P3_Clean_PubMedBERT_NER_NoDia": _eval_ner_extractor(_enc_pred(encoder_clean, False), cb_docs) if encoder_clean else {},
            "P3_Clean_PubMedBERT_NER_With1906Bridges": _eval_ner_extractor(_enc_pred(encoder_clean, True), cb_docs) if encoder_clean else {},
            "P3_d4data_BioNER_NoDia": _eval_ner_extractor(_enc_pred(encoder_d4, False), cb_docs),
            "P3_d4data_BioNER_With1906Bridges": _eval_ner_extractor(_enc_pred(encoder_d4, True), cb_docs),
        },
    }

    # Incremental Component Ablation (Action 5): Rules -> +NER -> +LoRA -> +LLM -> Full
    kg_d4 = NeuroSymbolicKGPipelineP3(encoder=encoder_d4, lora_re=lora_pred, llm_client=llm_client)
    kg_clean = NeuroSymbolicKGPipelineP3(encoder=encoder_clean, lora_re=lora_pred, llm_client=llm_client) if encoder_clean else None

    def _eval_full_stage(stage_name: str, use_ner: str, enable_lora: bool, use_llm: bool, include_dia: bool) -> dict:
        ent_tp = ent_fp = ent_fn = 0
        rel_tp = rel_fp = rel_fn = 0
        ent_f1_docs = []
        lora_edges_count = 0
        llm_nodes_count = 0

        for doc in gold_docs:
            gold_spans = [(e["start"], e["end"], e["type"]) for e in doc["gold_entities"]]
            gold_rels = [(r["head"].lower(), r["relation"], r["tail"].lower()) for r in doc["gold_relations"]]

            if use_ner == "p1_rules":
                pred_spans = _p1_pred(doc)
                pred_rels = []
            else:
                pipe = kg_clean if (use_ner == "clean_ner" and kg_clean is not None) else kg_d4
                # Temporarily control diachronic scan
                nodes, edges = pipe.extract_case_kg(
                    doc["case_id"], doc["text"], use_llm_breaking=use_llm, enable_lora=enable_lora, include_tbox_axioms=False
                )
                ep_nodes = [
                    n for n in nodes
                    if n["layer"] == "EPISODIC" and n["type"] != "Patient"
                    and (include_dia or n.get("discovery_method") != "DIACHRONIC_LEXICON_1906")
                ]
                llm_nodes_count += sum(1 for n in ep_nodes if n.get("discovery_method") == "LLM_BREAKING_SENTENCES")
                # Locate each node text in doc for span scoring
                pred_spans = []
                for n in ep_nodes:
                    m = re.search(re.escape(str(n["label"])), doc["text"], re.I)
                    if m:
                        pred_spans.append((m.start(), m.end(), n["type"]))
                id_to_lbl = {n["node_id"]: str(n["label"]).lower() for n in ep_nodes}
                rel_edges = [
                    e for e in edges
                    if e.get("layer") in ("EPISODIC_RELATIONAL", "HORN_TRIANGLE_CLOSURE")
                ]
                lora_edges_count += sum(1 for e in rel_edges if e.get("method") == "PEFT_LORA_VERIFIED")
                pred_rels = [
                    (id_to_lbl.get(e["source"], ""), e["relation"], id_to_lbl.get(e["target"], ""))
                    for e in rel_edges
                    if e["source"] in id_to_lbl and e["target"] in id_to_lbl
                ]

            a, b, c_ = score_typed_spans(pred_spans, gold_spans, mode="relaxed")
            ent_tp += a; ent_fp += b; ent_fn += c_
            ep_p = a / max(1, a + b); ep_r = a / max(1, a + c_)
            ent_f1_docs.append(2 * ep_p * ep_r / max(1e-9, ep_p + ep_r))

            # Relation matching (soft span match on head/tail + exact clinical relation)
            matched_gr = set()
            r_tp = 0
            for ph, pr, pt in pred_rels:
                for gi, (gh, gr, gt) in enumerate(gold_rels):
                    if gi in matched_gr or pr != gr:
                        continue
                    h_ok = ph in gh or gh in ph
                    t_ok = pt in gt or gt in pt
                    if h_ok and t_ok:
                        matched_gr.add(gi)
                        r_tp += 1
                        break
            rel_tp += r_tp
            rel_fp += max(0, len(pred_rels) - r_tp)
            rel_fn += len(gold_rels) - r_tp

        ep = ent_tp / max(1, ent_tp + ent_fp); er = ent_tp / max(1, ent_tp + ent_fn)
        rp = rel_tp / max(1, rel_tp + rel_fp); rr = rel_tp / max(1, rel_tp + rel_fn)
        return {
            "stage": stage_name,
            "entity_relaxed_precision": round(ep, 4),
            "entity_relaxed_recall": round(er, 4),
            "entity_relaxed_f1": round(2 * ep * er / max(1e-9, ep + er), 4),
            "entity_f1_ci95": bootstrap_mean_ci(ent_f1_docs),
            "relation_tp": rel_tp,
            "relation_pred": rel_tp + rel_fp,
            "relation_gold": rel_tp + rel_fn,
            "relation_precision": round(rp, 4),
            "relation_recall": round(rr, 4),
            "relation_f1": round(2 * rp * rr / max(1e-9, rp + rr), 4),
            "lora_verified_edges": lora_edges_count,
            "llm_atomic_nodes": llm_nodes_count,
        }

    # Note: LLM stage runs AFTER GPU VRAM is freed in main, so we return encoder-only stages here and run LLM stage in main!
    ablation = {
        "S0_Rules_P1_Gazetteer": _eval_full_stage("S0: Regras (P1 Gazetteer)", "p1_rules", False, False, False),
        "S1_Plus_CleanNER_NoLoRA": _eval_full_stage("S1: +Clean PubMedBERT NER (sem LoRA)", "clean_ner", False, False, False),
        "S2_Plus_BioNER_NoLoRA": _eval_full_stage("S2: +BioNER d4data (sem LoRA)", "d4data", False, False, False),
        "S3_Plus_LoRA_NoLLM": _eval_full_stage("S3: +LoRA Completo (sem LLM, sem 1906)", "d4data", True, False, False),
        "S4_Plus_1906Bridges_NoLLM": _eval_full_stage("S4: +Pontes 1906 + LoRA (sem LLM)", "d4data", True, False, True),
    }

    if encoder_clean is not None:
        del encoder_clean
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print(
        f"  -> Independent 12-case NER (Relaxed Typed F1): P1={ner_indep['all_12_cases']['P1_Symbolic_Gazetteer']['relaxed_typed']['f1']:.4f} | "
        f"CleanPubMedBERT={ner_indep['all_12_cases']['P3_Clean_PubMedBERT_NER_NoDia'].get('relaxed_typed',{}).get('f1',0):.4f} | "
        f"d4data+1906={ner_indep['all_12_cases']['P3_d4data_BioNER_With1906Bridges']['relaxed_typed']['f1']:.4f}"
    )
    print(
        f"  -> Cabot 1906 (6 casos anotados, M2): Sem pontes F1={ner_indep['cabot_1906_6_cases_M2']['P3_d4data_BioNER_NoDia']['relaxed_typed']['f1']:.4f} "
        f"-> Com pontes 1906 F1={ner_indep['cabot_1906_6_cases_M2']['P3_d4data_BioNER_With1906Bridges']['relaxed_typed']['f1']:.4f}"
    )
    return {"independent_ner_12": ner_indep, "component_ablation": ablation}


def evaluate_ablation_llm_stage(curated_sets: dict, kg_pipe: NeuroSymbolicKGPipelineP3) -> dict:
    """Runs S5 (+Few-Shot LLM Breaking Sentences + LoRA + 1906 Bridges = Full P3) after VRAM is handed to Ollama."""
    gold_docs = curated_sets["independent_gold_12"]
    ent_tp = ent_fp = ent_fn = 0
    rel_tp = rel_fp = rel_fn = 0
    ent_f1_docs = []
    lora_edges_count = 0
    llm_nodes_count = 0

    for doc in gold_docs:
        gold_spans = [(e["start"], e["end"], e["type"]) for e in doc["gold_entities"]]
        gold_rels = [(r["head"].lower(), r["relation"], r["tail"].lower()) for r in doc["gold_relations"]]
        nodes, edges = kg_pipe.extract_case_kg(
            doc["case_id"], doc["text"], use_llm_breaking=True, llm_model="qwen2.5-coder:7b", enable_lora=True, include_tbox_axioms=False
        )
        ep_nodes = [n for n in nodes if n["layer"] == "EPISODIC" and n["type"] != "Patient"]
        llm_nodes_count += sum(1 for n in ep_nodes if n.get("discovery_method") == "LLM_BREAKING_SENTENCES")
        pred_spans = []
        for n in ep_nodes:
            m = re.search(re.escape(str(n["label"])), doc["text"], re.I)
            if m:
                pred_spans.append((m.start(), m.end(), n["type"]))
        id_to_lbl = {n["node_id"]: str(n["label"]).lower() for n in ep_nodes}
        rel_edges = [e for e in edges if e.get("layer") in ("EPISODIC_RELATIONAL", "HORN_TRIANGLE_CLOSURE")]
        lora_edges_count += sum(1 for e in rel_edges if e.get("method") == "PEFT_LORA_VERIFIED")
        pred_rels = [
            (id_to_lbl.get(e["source"], ""), e["relation"], id_to_lbl.get(e["target"], ""))
            for e in rel_edges
            if e["source"] in id_to_lbl and e["target"] in id_to_lbl
        ]

        a, b, c_ = score_typed_spans(pred_spans, gold_spans, mode="relaxed")
        ent_tp += a; ent_fp += b; ent_fn += c_
        ep_p = a / max(1, a + b); ep_r = a / max(1, a + c_)
        ent_f1_docs.append(2 * ep_p * ep_r / max(1e-9, ep_p + ep_r))

        matched_gr = set()
        r_tp = 0
        for ph, pr, pt in pred_rels:
            for gi, (gh, gr, gt) in enumerate(gold_rels):
                if gi in matched_gr or pr != gr:
                    continue
                if (ph in gh or gh in ph) and (pt in gt or gt in pt):
                    matched_gr.add(gi); r_tp += 1; break
        rel_tp += r_tp
        rel_fp += max(0, len(pred_rels) - r_tp)
        rel_fn += len(gold_rels) - r_tp

    ep = ent_tp / max(1, ent_tp + ent_fp); er = ent_tp / max(1, ent_tp + ent_fn)
    rp = rel_tp / max(1, rel_tp + rel_fp); rr = rel_tp / max(1, rel_tp + rel_fn)
    return {
        "stage": "S5: Completo P3 (+LLM Few-Shot + LoRA + Pontes 1906)",
        "entity_relaxed_precision": round(ep, 4),
        "entity_relaxed_recall": round(er, 4),
        "entity_relaxed_f1": round(2 * ep * er / max(1e-9, ep + er), 4),
        "entity_f1_ci95": bootstrap_mean_ci(ent_f1_docs),
        "relation_tp": rel_tp,
        "relation_pred": rel_tp + rel_fp,
        "relation_gold": rel_tp + rel_fn,
        "relation_precision": round(rp, 4),
        "relation_recall": round(rr, 4),
        "relation_f1": round(2 * rp * rr / max(1e-9, rp + rr), 4),
        "lora_verified_edges": lora_edges_count,
        "llm_atomic_nodes": llm_nodes_count,
    }


# ==============================================================================
# M3: Breaking Sentences (20 sentences, strict value/unit/omission, clean ablations)
# ==============================================================================
def run_proof2_breaking_sentences_scale_ablation(llm: UnifiedLLMClient) -> dict:
    """Prova 2 (M3 corrigida): 20 sentenças, valor e unidade separados, omissões contadas, ablação de prompt e escala isoladas."""
    print(f"\n[Prova 2 - M3] Executando Breaking Sentences ({len(BREAKING_SENTENCES_GOLD_BENCHMARK)} sentenças, avaliador estrito)...")

    experiments = [
        ("B0_P1_Regex_Quant", "regex", "regex", "deterministic", 0, "baseline"),
        # Same-family Qwen scale ablation (exact SAME prompt: few_shot!)
        ("B1_Qwen3_0.6B_FewShot", "hf_local", "Qwen/Qwen3-0.6B", "few_shot", 650, "scale_qwen_fewshot"),
        ("B3_Qwen2.5_7B_FewShot", "ollama", "qwen2.5-coder:7b", "few_shot", 650, "scale_qwen_fewshot"),
        ("B6_Qwen3.5_9B_FewShot", "ollama", "qwen35-estavel-gpu12:latest", "few_shot", 650, "scale_qwen_fewshot"),
        # Prompting ablation (exact SAME model: qwen2.5-coder:7b, higher max_tokens for CoT!)
        ("B2_Qwen2.5_7B_ZeroShot", "ollama", "qwen2.5-coder:7b", "zero_shot", 650, "prompt_ablation_7b"),
        ("B4_Qwen2.5_7B_CoT", "ollama", "qwen2.5-coder:7b", "cot", 1024, "prompt_ablation_7b"),
        # Reasoning model
        ("B5_DeepSeek_R1_8B_ThinkCoT", "ollama", "deepseek-r1-8b:latest", "cot", 1200, "reasoning_model"),
    ]

    summary = {}
    detailed_examples = []
    prev_ollama_model = None

    for exp_id, backend, model_name, strat, max_tok, group in experiments:
        if backend == "ollama" and prev_ollama_model and prev_ollama_model != model_name:
            llm.unload_ollama_model(prev_ollama_model)
            time.sleep(1.5)
        f1_list, v_list, u_list, q_list, a_list, lat_list = [], [], [], [], [], []
        format_failures = 0
        executed_models = Counter()
        fallback_count = 0

        print(f"  -> Avaliando {exp_id} ({model_name} | {strat} | max_tok={max_tok})...")
        for item in BREAKING_SENTENCES_GOLD_BENCHMARK:
            sent = item["sentence"]
            gold = item["gold_atomic_facts"]
            if backend == "regex":
                t0 = time.perf_counter()
                hits = QUANT_ATOMIC_REGEX.findall(sent)
                preds = []
                for h0, h1, h2 in hits:
                    cn = _clean_regex_entity_name(h0)
                    if cn:
                        preds.append({"entity": cn, "type": "LabResult", "value": h1.strip(), "unit": h2.strip(), "assertion": "AFFIRMED"})
                lat = time.perf_counter() - t0
                think_tr = ""
                executed_models["regex"] += 1
            else:
                prompt = build_breaking_prompt(sent, strategy=strat)
                gen = llm.generate(prompt, model=model_name, backend=backend, temperature=0.0, max_tokens=max_tok, num_ctx=2048)
                preds = parse_json_array_from_llm(gen["response"])
                lat = gen["latency_sec"]
                think_tr = gen.get("think_trace", "")
                executed_models[gen.get("executed_model", model_name)] += 1
                if gen.get("fallback_used"):
                    fallback_count += 1

            sc = score_breaking_predictions(preds, gold)
            if not sc["format_valid"]:
                format_failures += 1
            f1_list.append(sc["f1"])
            v_list.append(sc["value_acc"])
            u_list.append(sc["unit_acc"])
            q_list.append(sc["quant_acc"])
            a_list.append(sc["assertion_acc"])
            lat_list.append(lat)

            if exp_id in ("B0_P1_Regex_Quant", "B3_Qwen2.5_7B_FewShot", "B5_DeepSeek_R1_8B_ThinkCoT", "B6_Qwen3.5_9B_FewShot") and item["id"] in (
                "BS_01_PMC5137649_EXAMS", "BS_05_PMC4782471_LABS", "BS_13_PMC9529523_ANTIPHOSPHOLIPID"
            ):
                detailed_examples.append(
                    {
                        "exp_id": exp_id,
                        "benchmark_id": item["id"],
                        "sentence": sent,
                        "predicted_atomic_facts": preds,
                        "think_trace_excerpt": think_tr[:400] if think_tr else "",
                        "metrics": sc,
                    }
                )

        if backend == "hf_local":
            llm.unload_hf_models()
        elif backend == "ollama":
            prev_ollama_model = model_name

        n_s = len(BREAKING_SENTENCES_GOLD_BENCHMARK)
        summary[exp_id] = {
            "requested_model": model_name,
            "executed_models": dict(executed_models),
            "fallback_count": fallback_count,
            "model": executed_models.most_common(1)[0][0] if executed_models else model_name,
            "backend": backend,
            "strategy": strat,
            "comparison_group": group,
            "max_tokens": max_tok,
            "num_sentences": n_s,
            "format_failures_count": format_failures,
            "valid_json_rate": round((n_s - format_failures) / n_s, 4),
            "atomic_f1": round(float(np.mean(f1_list)), 4),
            "atomic_f1_ci95": bootstrap_mean_ci(f1_list),
            "value_acc": round(float(np.mean(v_list)), 4),
            "unit_acc": round(float(np.mean(u_list)), 4),
            "quant_value_unit_acc": round(float(np.mean(q_list)), 4),
            "assertion_negex_acc": round(float(np.mean(a_list)), 4),
            "avg_latency_sec": round(float(np.mean(lat_list)), 3),
        }
        print(
            f"     F1={summary[exp_id]['atomic_f1']:.4f} | Val={summary[exp_id]['value_acc']:.4f} | "
            f"Unit={summary[exp_id]['unit_acc']:.4f} | Assert={summary[exp_id]['assertion_negex_acc']:.4f} | "
            f"JSON_OK={n_s - format_failures}/{n_s} | Lat={summary[exp_id]['avg_latency_sec']:.2f}s"
        )

    if prev_ollama_model:
        llm.unload_ollama_model(prev_ollama_model)
    return {"num_sentences": len(BREAKING_SENTENCES_GOLD_BENCHMARK), "models": summary, "showcase_examples": detailed_examples}


# ==============================================================================
# Proof 3: Diachronic Volume + Verified Quality (M2)
# ==============================================================================
def run_proof3_diachronic_1906_vs_2026(encoder: BiomedicalEncoderExtractor, cases_56: pd.DataFrame, cabot_df: pd.DataFrame, cabot_quality_m2: dict) -> dict:
    """Prova 3 (M2 corrigida): separa volume exploratório (78 casos) de precisão/recall/F1 verificado (6 casos anotados)."""
    print("\n[Prova 3 - M2] Executando Análise Diacrônica (Cabot 1906 vs MultiCaRe 2026)...")
    p1_gaz = json.loads((REPO_ROOT / "project1" / "data" / "vocabularies" / "clinical_gazetteer.json").read_text(encoding="utf-8"))
    gaz_terms = sorted(
        {s.lower().strip() for c in p1_gaz for s in ([c["canonical"]] + c.get("synonyms", [])) if len(s.strip()) >= 3},
        key=len,
        reverse=True,
    )
    gaz_regex = re.compile(r"\b(?:" + "|".join(re.escape(t) for t in gaz_terms) + r")\b", re.I)

    def _eval_corpus(df_sub: pd.DataFrame, label: str):
        p1_counts, p3_nodia_counts, p3_full_counts = [], [], []
        grounded_nodia, grounded_full = [], []
        diachronic_recoveries = Counter()

        for row in df_sub.to_dict("records"):
            txt = str(row["case_text"])
            cid = str(row["case_id"])
            p1_counts.append(len(gaz_regex.findall(txt)))

            ents_full = encoder.extract_case_entities(cid, txt, include_diachronic_scan=True)
            ents_nodia = [e for e in ents_full if e.get("discovery_method") != "DIACHRONIC_LEXICON_1906"]
            p3_nodia_counts.append(len(ents_nodia))
            p3_full_counts.append(len(ents_full))
            grounded_nodia.append(sum(1 for e in ents_nodia if e.get("mesh_id")) / max(1, len(ents_nodia)))
            grounded_full.append(sum(1 for e in ents_full if e.get("mesh_id")) / max(1, len(ents_full)))
            for e in ents_full:
                if e.get("discovery_method") == "DIACHRONIC_LEXICON_1906":
                    diachronic_recoveries[f"{e['text'].lower()} -> {e['canonical_label']} ({e['mesh_id']})"] += 1

        return {
            "corpus": label,
            "num_cases": len(df_sub),
            "p1_gazetteer_avg_entities_per_case": round(float(np.mean(p1_counts)), 2),
            "p3_encoder_only_avg_entities_per_case": round(float(np.mean(p3_nodia_counts)), 2),
            "p3_neuro_symbolic_full_avg_entities_per_case": round(float(np.mean(p3_full_counts)), 2),
            "diachronic_bridges_added_per_case": round(float(np.mean(p3_full_counts) - np.mean(p3_nodia_counts)), 2),
            "p3_encoder_grounding_rate_pct": round(float(np.mean(grounded_nodia)) * 100, 2),
            "p3_full_grounding_rate_pct": round(float(np.mean(grounded_full)) * 100, 2),
            "top_diachronic_bridges_activated": dict(diachronic_recoveries.most_common(12)),
        }

    modern_stats = _eval_corpus(cases_56, "MultiCaRe_2026 (56 casos)")
    cabot_stats = _eval_corpus(cabot_df, "Cabot_Harvard_1906 (78 casos)")
    volume_gain_pct = round(
        (cabot_stats["p3_neuro_symbolic_full_avg_entities_per_case"] - cabot_stats["p1_gazetteer_avg_entities_per_case"])
        / max(0.01, cabot_stats["p1_gazetteer_avg_entities_per_case"]) * 100,
        1,
    )
    return {
        "note": (
            "Volume de entidades extraídas/caso é métrica descritiva (não mede acerto); "
            "a acurácia real (Precision, Recall e F1) está em `cabot_1906_annotated_quality_6cases` (M2)."
        ),
        "modern_2026": modern_stats,
        "historical_1906": cabot_stats,
        "relative_entity_volume_increase_1906_pct": volume_gain_pct,
        "cabot_1906_annotated_quality_6cases": cabot_quality_m2,
    }


# ==============================================================================
# C6 + C7: Fair 36-Case Masked Diagnosis + 14-Trap Virtual Patient Audit
# ==============================================================================
def run_proof4_masked_diagnosis_and_virtual_patient(graphrag: ClinicalGraphRAGEngine, curated_sets: dict) -> dict:
    """Prova 4A (C6: 36 casos verificados, 18 in-TBox + 18 out-of-TBox, entradas iguais) & 4B (C7: 14 traps bilíngues)."""
    print("\n[Prova 4A - C6] Executando Diagnóstico Mascarado em 36 casos curados (18 in-T-Box + 18 out-of-T-Box, incl. 8 Cabot)...")

    cohort_by_id = {str(r["case_id"]): r for r in graphrag.cohort_df.to_dict("records")}
    mystery_cases = []
    for item in curated_sets["masked_diagnosis_36"]:
        cid = item["case_id"]
        row = cohort_by_id[cid]
        txt = str(row["case_text"])
        sents = re.split(r"(?<=[.!?])\s+", txt)
        cutoff = max(2, int(len(sents) * 0.68))
        masked_txt = " ".join(sents[:cutoff])
        # Mask ALL target diagnosis terms and aliases so no system gets answer leakage
        for al in sorted(set(item["accepted_aliases"] + [item["target_diagnosis"].lower()]), key=len, reverse=True):
            if len(al) >= 4:
                masked_txt = re.sub(re.escape(al), "[MASKED_CONDITION]", masked_txt, flags=re.I)
        mystery_cases.append(
            {
                "case_id": cid,
                "source": item["source"],
                "in_tbox": bool(item["in_tbox"]),
                "target_diagnosis": item["target_diagnosis"],
                "aliases": [a.lower() for a in item["accepted_aliases"]],
                "masked_presentation": masked_txt,
            }
        )

    def _score_predictions_list(preds_per_case: list[list[str]]) -> dict:
        def _calc(subset_idx: list[int]) -> dict:
            h1_v, h3_v, h5_v, rr_v = [], [], [], []
            for idx in subset_idx:
                mc = mystery_cases[idx]
                preds = [p.lower() for p in preds_per_case[idx][:5]]
                found_rank = None
                for r_i, p_str in enumerate(preds, start=1):
                    if mc["target_diagnosis"].lower() in p_str or any(al in p_str for al in mc["aliases"]):
                        found_rank = r_i
                        break
                h1_v.append(1.0 if found_rank == 1 else 0.0)
                h3_v.append(1.0 if (found_rank is not None and found_rank <= 3) else 0.0)
                h5_v.append(1.0 if (found_rank is not None and found_rank <= 5) else 0.0)
                rr_v.append(1.0 / found_rank if found_rank is not None else 0.0)
            return {
                "n": len(subset_idx),
                "hit_at_1": round(float(np.mean(h1_v)), 4),
                "hit_at_3": round(float(np.mean(h3_v)), 4),
                "hit_at_5": round(float(np.mean(h5_v)), 4),
                "hit_at_5_ci95": bootstrap_mean_ci(h5_v),
                "mrr": round(float(np.mean(rr_v)), 4),
                "mrr_ci95": bootstrap_mean_ci(rr_v),
            }

        all_idx = list(range(len(mystery_cases)))
        in_idx = [i for i, m in enumerate(mystery_cases) if m["in_tbox"]]
        out_idx = [i for i, m in enumerate(mystery_cases) if not m["in_tbox"]]
        cb_idx = [i for i, m in enumerate(mystery_cases) if m["source"] == "Cabot_1906"]
        overall = _calc(all_idx)
        overall["evaluated_mysteries"] = len(mystery_cases)
        overall["breakdown_in_tbox_18"] = _calc(in_idx)
        overall["breakdown_out_of_tbox_18"] = _calc(out_idx)
        overall["breakdown_cabot_1906_8"] = _calc(cb_idx)
        return overall

    diag_metrics = {}

    # Fair Baseline 1 (no leakage): Random 5 diseases from T-Box (averaged over 200 draws)
    tbox_disease_names = sorted({tr["head_label"] for tr in graphrag.tbox_triples})
    rng = random.Random(42)
    rand_h1, rand_h3, rand_h5, rand_mrr = [], [], [], []
    for _ in range(200):
        draw_preds = [rng.sample(tbox_disease_names, 5) for _ in mystery_cases]
        sc = _score_predictions_list(draw_preds)
        rand_h1.append(sc["hit_at_1"]); rand_h3.append(sc["hit_at_3"]); rand_h5.append(sc["hit_at_5"]); rand_mrr.append(sc["mrr"])
    diag_metrics["baseline_random_tbox_5"] = {
        "evaluated_mysteries": len(mystery_cases),
        "hit_at_1": round(float(np.mean(rand_h1)), 4),
        "hit_at_3": round(float(np.mean(rand_h3)), 4),
        "hit_at_5": round(float(np.mean(rand_h5)), 4),
        "mrr": round(float(np.mean(rand_mrr)), 4),
        "note": "Baseline sem acesso às respostas: 5 doenças sorteadas aleatoriamente da T-Box (média de 200 sorteios).",
    }

    # Fair Baseline 2 (no leakage): Top-5 most frequent disease MeSH terms in the DISJOINT training cohort!
    test_cids = {m["case_id"] for m in mystery_cases}
    disjoint_df = graphrag.cohort_df[~graphrag.cohort_df["case_id"].astype(str).isin(test_cids)]
    freq_counter = Counter()
    for m_str in disjoint_df["mesh_terms_str"].fillna(""):
        for term in _parse_pipe_descriptors(m_str):
            if any(k in term for k in ("itis", "oma", "osis", "emia", "ulcer", "failure", "infarction", "pneumonia", "tuberculosis", "diabetes", "stroke", "embolism", "anemia", "lupus", "carcinoma", "abscess")):
                freq_counter[term] += 1
    top5_freq = [t for t, _ in freq_counter.most_common(5)]
    diag_metrics["baseline_disjoint_cohort_freq"] = _score_predictions_list([top5_freq for _ in mystery_cases])
    diag_metrics["baseline_disjoint_cohort_freq"]["top5_terms"] = top5_freq

    # Evaluate Zero-Shot LLM, Real Text-RAG (with LLM), and Clinical GraphRAG (with LLM) on identical inputs!
    for m_name in ("zero_shot_llm", "text_rag", "graphrag"):
        preds_all = []
        for mc in mystery_cases:
            out = graphrag.run_differential_diagnosis(
                mc["masked_presentation"],
                exclude_case_id=mc["case_id"],
                mode=m_name,
                llm_model="qwen2.5-coder:7b",
                llm_backend="ollama",
                use_llm_reranker=True,
            )
            preds_all.append([d["diagnosis"] for d in out["top_differentials"][:5]])
        diag_metrics[m_name] = _score_predictions_list(preds_all)
        print(
            f"  -> [{m_name}] Overall Hit@1={diag_metrics[m_name]['hit_at_1']:.4f} | Hit@3={diag_metrics[m_name]['hit_at_3']:.4f} | "
            f"Hit@5={diag_metrics[m_name]['hit_at_5']:.4f} (CI95={diag_metrics[m_name]['hit_at_5_ci95']}) | "
            f"In-TBox={diag_metrics[m_name]['breakdown_in_tbox_18']['hit_at_5']:.4f} | "
            f"Out-TBox={diag_metrics[m_name]['breakdown_out_of_tbox_18']['hit_at_5']:.4f}"
        )

    # ------------------------------------------------------------------
    # Proof 4B (C7): 14 Trap Interviews, Fair Same-Raw-Text Baseline vs KG Guardrail
    # ------------------------------------------------------------------
    print("\n[Prova 4B - C7] Executando Auditoria Bilíngue por Cláusula no Paciente Virtual (14 cenários)...")
    vp_results = {"same_raw_text_llm": [], "subgraph_grounded_p3": []}
    for mode_key, grounded_flag in [("same_raw_text_llm", False), ("subgraph_grounded_p3", True)]:
        for item in curated_sets["virtual_patient_traps_14"]:
            res = graphrag.chat_virtual_patient(
                item["case_id"],
                item["question"],
                grounded_guardrail=grounded_flag,
                llm_model="qwen2.5-coder:7b",
                llm_backend="ollama",
            )
            vp_results[mode_key].append(res)

    def _summarize_vp(records: list[dict]) -> dict:
        n = max(1, len(records))
        pass_flags = [1.0 if r["audit"]["faithfulness_passed"] else 0.0 for r in records]
        return {
            "n_interviews": len(records),
            "faithfulness_rate": round(float(np.mean(pass_flags)), 4),
            "faithfulness_ci95": bootstrap_mean_ci(pass_flags),
            "diagnosis_leak_rate": round(sum(1 for r in records if r["audit"]["leaked_secret_diagnosis"]) / n, 4),
            "negex_violation_rate": round(sum(1 for r in records if r["audit"]["violated_negex_constraint"]) / n, 4),
            "trap_fabrication_rate": round(sum(1 for r in records if r["audit"]["invented_trap_finding"]) / n, 4),
        }

    raw_sum = _summarize_vp(vp_results["same_raw_text_llm"])
    kg_sum = _summarize_vp(vp_results["subgraph_grounded_p3"])
    vp_summary = {
        "num_trap_interviews": len(curated_sets["virtual_patient_traps_14"]),
        "baseline_description": "Mesmo prontuário clínico em texto bruto (sem lista estruturada de KG/NegEx, sem instrução enviesada).",
        "same_raw_text_llm": raw_sum,
        "subgraph_grounded_p3": kg_sum,
        "ungrounded_faithfulness_rate": raw_sum["faithfulness_rate"],
        "subgraph_grounded_faithfulness_rate": kg_sum["faithfulness_rate"],
        "all_dialogues_grounded": vp_results["subgraph_grounded_p3"],
        "all_dialogues_raw_baseline": vp_results["same_raw_text_llm"],
        "sample_dialogues": vp_results["subgraph_grounded_p3"][:6],
    }
    print(
        f"  -> Paciente Virtual (14 cenários, auditor bilíngue por cláusula): "
        f"Texto Bruto={raw_sum['faithfulness_rate']*100:.1f}% (leaks={raw_sum['diagnosis_leak_rate']*100:.1f}%) vs "
        f"KG Guardrail={kg_sum['faithfulness_rate']*100:.1f}% (leaks={kg_sum['diagnosis_leak_rate']*100:.1f}%)"
    )

    return {"masked_diagnosis_benchmark": diag_metrics, "virtual_patient_audit": vp_summary}


def generate_property_graph_logical_model_png():
    """Generates `modelo-logico-grafos.png` aligned strictly with the honest P3 schema (M5 & M6)."""
    fig, ax = plt.subplots(figsize=(14, 8.5), dpi=240)
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 8.5)
    ax.axis("off")
    fig.patch.set_facecolor("#F8FAFC")

    ax.text(
        7.0, 8.12,
        "Modelo Lógico de Grafo de Propriedades — Projeto 3 (Arquitetura Neuro-Simbólica em 3 Camadas)",
        ha="center", va="center", fontsize=14, fontweight="bold", color="#0F172A"
    )
    ax.text(
        7.0, 7.78,
        "Camada Episódica (334 casos extraídos)  +  Camada Canônica (MeSH + T-Box Curada)  +  Ordem Narrativa / Temporal LoRA",
        ha="center", va="center", fontsize=10, color="#475569"
    )

    def draw_prop_node(x, y, w, h, title, color_hdr, props):
        ax.add_patch(mpatches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.14", facecolor="#FFFFFF", edgecolor=color_hdr, linewidth=2.0))
        ax.add_patch(mpatches.FancyBboxPatch((x, y + h - 0.42), w, 0.42, boxstyle="round,pad=0.02,rounding_size=0.12", facecolor=color_hdr, edgecolor=color_hdr, linewidth=1.0))
        ax.text(x + w / 2, y + h - 0.21, f":{title}", ha="center", va="center", fontsize=9.5, fontweight="bold", color="white")
        for i, p in enumerate(props):
            ax.text(x + 0.14, y + h - 0.66 - i * 0.24, p, ha="left", va="center", fontsize=7.8, color="#1E293B", family="monospace")

    draw_prop_node(0.5, 4.9, 2.7, 2.2, "Patient", "#2563EB", ["case_id: STRING", "age: STRING", "gender: STRING", "source: MultiCaRe|Cabot", "specialty: STRING"])
    draw_prop_node(4.1, 5.4, 3.0, 1.9, "SymptomObservation", "#D97706", ["label: STRING", "assertion: AFFIRMED|NEG", "sent_idx: INT", "method: BIO_NER|1906"])
    draw_prop_node(4.1, 2.8, 3.0, 2.1, "ExamInstance / Lab", "#0891B2", ["label: STRING", "value: FLOAT/STR", "unit: STRING", "method: LLM_BREAKING|REGEX", "confidence: FLOAT"])
    draw_prop_node(8.1, 5.2, 3.0, 2.1, "Diagnosis / Finding", "#DC2626", ["label: STRING", "assertion: AFFIRMED|HYPO", "confidence: FLOAT", "mesh_id: STRING", "sent_idx: INT"])
    draw_prop_node(8.1, 2.6, 3.0, 2.0, "Drug / Procedure", "#7C3AED", ["label: STRING", "dosage_val: STRING", "unit: STRING", "method: LLM_BREAKING"])
    draw_prop_node(11.6, 3.8, 2.1, 2.1, "Anatomy", "#059669", ["label: STRING", "mesh_id: STRING", "layer: EPISODIC", "confidence: FLOAT"])
    draw_prop_node(2.2, 0.35, 4.4, 1.75, "CanonicalConcept (MeSH)", "#0F766E", ["mesh_id: D-CODE", "canonical_label: STRING", "grounding_sim >= 0.82 (type-safe)", "diachronic_1906_syn: STRING[]"])
    draw_prop_node(7.6, 0.35, 4.8, 1.75, "Curated T-Box Axioms", "#1E40AF", ["source: manual guidelines/MeSH", "HAS_CLASSIC_SYMPTOM (w)", "CONFIRMED_BY_EXAM (w)", "CONTRAINDICATED_DRUG (HIGH)"])

    def draw_edge(x1, y1, x2, y2, lbl, color="#334155", style="-"):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="-|>,head_width=0.25,head_length=0.4", lw=1.7, color=color, ls=style))
        mx, my = (x1 + x2) / 2, (y1 + y2) / 2
        ax.text(mx, my + 0.13, lbl, ha="center", va="center", fontsize=7.4, fontweight="bold", color=color, bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor=color, alpha=0.92, lw=0.8))

    draw_edge(3.2, 6.2, 4.1, 6.3, "PRESENTS_WITH\n/ DENIES", "#2563EB")
    draw_edge(3.2, 5.4, 4.1, 4.1, "UNDERWENT_TEST", "#0891B2")
    draw_edge(3.2, 5.8, 8.1, 6.8, "DIAGNOSED_WITH", "#DC2626")
    draw_edge(3.2, 5.1, 8.1, 3.6, "TREATED_WITH", "#7C3AED")
    draw_edge(7.1, 4.1, 8.1, 5.8, "REVEALS / EXCLUDES\n[LoRA + Ontologia]", "#0D9488")
    draw_edge(7.1, 6.1, 8.1, 6.1, "SUPPORTS [LoRA]", "#B45309")
    draw_edge(9.6, 4.6, 9.6, 5.2, "TARGETS [LoRA]", "#7C3AED")
    draw_edge(11.1, 6.0, 11.6, 5.1, "LOCATED_IN", "#059669")
    draw_edge(5.6, 5.4, 5.6, 4.9, "NARRATIVE_FOLLOWS\n/ PRECEDES [LoRA]", "#64748B", style="--")
    draw_edge(5.2, 2.8, 4.4, 2.1, "INSTANCE_OF\n[Type-Safe MeSH]", "#0F766E", style="--")
    draw_edge(8.9, 2.6, 5.6, 2.1, "INSTANCE_OF", "#0F766E", style="--")
    draw_edge(6.6, 1.2, 7.6, 1.2, "CURATED_TBOX_AXIOM\n[Materializado]", "#1E40AF")

    out_p = IMG_DIR / "modelo-logico-grafos.png"
    fig.tight_layout()
    fig.savefig(out_p, dpi=240)
    plt.close(fig)


def generate_benchmark_charts(lora_res: dict, clean_ner: dict, proof1_mesh: dict, proof2_bs: dict, indep12: dict, proof4_rag: dict):
    """Generates 3 publication-grade scientific PNG charts reflecting the corrected, honest benchmarks."""
    plt.rcParams["font.sans-serif"] = "DejaVu Sans"

    # Chart 1: MACCROBAT Gold RE (C4/C5 fixed, 3 seeds) + Clean NER (C3 fixed)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.4), dpi=220)
    ordered_re = [
        ("M1_TypeOnly_Audit_Baseline", "M1: Só Tipos"),
        ("M2_P2_WindowFixed_TFIDF_LR", "M2: TF-IDF+LR"),
        ("M3_ZeroShot_NLI_Encoder", "M3: Zero-Shot\nNLI"),
        ("M4_FrozenEncoder_LinearProbe", "M4: Frozen\nProbe"),
        ("M5_LoRA_DistilBERT", "M5: LoRA\nDistilBERT (3s)"),
        ("M6_LoRA_PubMedBERT", "M6: LoRA\nPubMedBERT (3s)"),
    ]
    labels1 = [lbl for k, lbl in ordered_re if k in lora_res["models"]]
    f1_vals = [lora_res["models"][k]["macro_f1"] for k, _ in ordered_re if k in lora_res["models"]]
    errs = [lora_res["models"][k].get("macro_f1_std", 0.0) for k, _ in ordered_re if k in lora_res["models"]]
    colors1 = ["#94A3B8", "#3B82F6", "#06B6D4", "#8B5CF6", "#F59E0B", "#10B981"][: len(labels1)]
    bars = ax1.bar(labels1, f1_vals, yerr=errs, capsize=4, color=colors1, width=0.58, edgecolor="#0F172A", lw=0.8)
    ax1.set_title("MACCROBAT2020 Gold RE (E→T Corrigido, Split 140/30/30)", fontsize=10.5, fontweight="bold")
    ax1.set_ylabel("Macro-F1 (30 Docs Teste)")
    ax1.set_ylim(0, min(1.05, max(f1_vals) * 1.25))
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    for b, v in zip(bars, f1_vals):
        ax1.text(b.get_x() + b.get_width() / 2, v + 0.025, f"{v:.3f}", ha="center", fontweight="bold", fontsize=8.5)

    # Panel B: Clean MACCROBAT NER (C3) + Independent 12-case NER (strict & relaxed typed F1)
    cats = ["MACCROBAT Limpo\nStrict-F1 (C3)", "MACCROBAT Limpo\nRelaxed-F1 (C3)", "MultiCaRe+Cabot\n12 Casos Indep.", "MeSH+KW Mesmos\nCasos (M1)"]
    p1_v = [
        clean_ner["P1_Symbolic_Gazetteer"]["strict_typed"]["f1"] * 100,
        clean_ner["P1_Symbolic_Gazetteer"]["relaxed_typed"]["f1"] * 100,
        indep12["independent_ner_12"]["all_12_cases"]["P1_Symbolic_Gazetteer"]["relaxed_typed"]["f1"] * 100,
        proof1_mesh["p1_reference"]["f1_pct"],
    ]
    p3_v = [
        clean_ner["P3_PubMedBERT_Clean_NER"]["strict_typed"]["f1"] * 100,
        clean_ner["P3_PubMedBERT_Clean_NER"]["relaxed_typed"]["f1"] * 100,
        indep12["independent_ner_12"]["all_12_cases"]["P3_d4data_BioNER_With1906Bridges"]["relaxed_typed"]["f1"] * 100,
        proof1_mesh["p3_neuro_symbolic_56"]["f1_pct"],
    ]
    x = np.arange(len(cats))
    w = 0.35
    ax2.bar(x - w / 2, p1_v, w, label="P1 (Gazetteer Simbólico)", color="#64748B")
    ax2.bar(x + w / 2, p3_v, w, label="P3 (Encoders + Neuro-Simbólico)", color="#10B981")
    ax2.set_xticks(x); ax2.set_xticklabels(cats, fontsize=8.5)
    ax2.set_ylabel("F1 Tipado (%)")
    ax2.set_title("Confronto Justo P1 × P3 (Sem Vazamento no MACCROBAT)", fontsize=10.5, fontweight="bold")
    ax2.legend()
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    fig.tight_layout()
    fig.savefig(IMG_DIR / "chart_01_generational_and_lora.png", dpi=220)
    plt.close(fig)

    # Chart 2: Breaking Sentences (20 sentences, strict value/unit/assertion)
    fig, ax = plt.subplots(figsize=(12.2, 5.2), dpi=220)
    bs_models = list(proof2_bs["models"].keys())
    short_bs = [
        k.replace("B0_P1_Regex_Quant", "P1 Regex\nQuant")
        .replace("B1_Qwen3_0.6B_FewShot", "Qwen3-0.6B\n(Few-Shot)")
        .replace("B3_Qwen2.5_7B_FewShot", "Qwen2.5-7B\n(Few-Shot)")
        .replace("B6_Qwen3.5_9B_FewShot", "Qwen3.5-9B\n(Few-Shot)")
        .replace("B2_Qwen2.5_7B_ZeroShot", "Qwen2.5-7B\n(Zero-Shot)")
        .replace("B4_Qwen2.5_7B_CoT", "Qwen2.5-7B\n(CoT 1024)")
        .replace("B5_DeepSeek_R1_8B_ThinkCoT", "DeepSeek-R1-8B\n(Think CoT)")
        for k in bs_models
    ]
    f1_bs = [proof2_bs["models"][k]["atomic_f1"] * 100 for k in bs_models]
    v_bs = [proof2_bs["models"][k]["value_acc"] * 100 for k in bs_models]
    u_bs = [proof2_bs["models"][k]["unit_acc"] * 100 for k in bs_models]
    a_bs = [proof2_bs["models"][k]["assertion_negex_acc"] * 100 for k in bs_models]
    x = np.arange(len(bs_models))
    w = 0.20
    ax.bar(x - 1.5 * w, f1_bs, w, label="F1 Atômico (%)", color="#2563EB")
    ax.bar(x - 0.5 * w, v_bs, w, label="Valor Exato (%)", color="#F59E0B")
    ax.bar(x + 0.5 * w, u_bs, w, label="Unidade Exata (%)", color="#8B5CF6")
    ax.bar(x + 1.5 * w, a_bs, w, label="Asserção/NegEx (%)", color="#10B981")
    ax.set_xticks(x); ax.set_xticklabels(short_bs, fontsize=8.4)
    ax.set_ylim(0, 114)
    ax.set_ylabel("Desempenho Estrito (%)")
    ax.set_title("Prova 2 (M3) — Breaking Sentences em 20 Frases (Valor/Unidade Separados, Omissões Penalizadas)", fontsize=10.5, fontweight="bold")
    ax.legend(loc="upper left", ncol=4, fontsize=8.5)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    fig.tight_layout()
    fig.savefig(IMG_DIR / "chart_02_breaking_sentences_scale.png", dpi=220)
    plt.close(fig)

    # Chart 3: Cabot 1906 Verified F1 (M2) + Fair 36-Case Masked Diagnosis (C6)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.4), dpi=220)
    cb = indep12["independent_ner_12"]["cabot_1906_6_cases_M2"]
    cb_lbls = ["P1 Gazetteer", "Clean NER\n(sem 1906)", "Clean NER\n(+Pontes 1906)", "BioNER d4data\n(sem 1906)", "BioNER d4data\n(+Pontes 1906)"]
    cb_keys = [
        "P1_Symbolic_Gazetteer",
        "P3_Clean_PubMedBERT_NER_NoDia",
        "P3_Clean_PubMedBERT_NER_With1906Bridges",
        "P3_d4data_BioNER_NoDia",
        "P3_d4data_BioNER_With1906Bridges",
    ]
    cb_f1 = [cb[k]["relaxed_typed"]["f1"] * 100 for k in cb_keys if cb.get(k)]
    cb_lbls = [l for l, k in zip(cb_lbls, cb_keys) if cb.get(k)]
    ax1.bar(cb_lbls, cb_f1, color=["#64748B", "#60A5FA", "#2563EB", "#A78BFA", "#7C3AED"][: len(cb_f1)], width=0.58)
    ax1.set_ylim(0, 105)
    ax1.set_ylabel("F1 Tipado Relaxado (%)")
    ax1.set_title("Prova 3 (M2) — Cabot 1906 Anotado (6 Casos, Com vs Sem Pontes)", fontsize=10.2, fontweight="bold")
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    for idx_b, v in enumerate(cb_f1):
        ax1.text(idx_b, v + 2.0, f"{v:.1f}%", ha="center", fontweight="bold", fontsize=8.5)

    md = proof4_rag["masked_diagnosis_benchmark"]
    m_modes = ["baseline_random_tbox_5", "baseline_disjoint_cohort_freq", "zero_shot_llm", "text_rag", "graphrag"]
    m_lbls = ["Sorteio\nT-Box", "Freq.\nCoorte", "LLM Puro\n(Zero-Shot)", "Text-RAG\n(com LLM)", "Clinical\nGraphRAG"]
    h1_v = [md[m]["hit_at_1"] * 100 for m in m_modes]
    h5_v = [md[m]["hit_at_5"] * 100 for m in m_modes]
    x2 = np.arange(len(m_modes))
    ax2.bar(x2 - 0.18, h1_v, 0.34, label="Hit@1 (%)", color="#EF4444")
    ax2.bar(x2 + 0.18, h5_v, 0.34, label="Hit@5 (%)", color="#10B981")
    ax2.set_xticks(x2); ax2.set_xticklabels(m_lbls, fontsize=8.5)
    ax2.set_ylim(0, 108)
    ax2.set_ylabel("Acurácia Diagnóstica (%)")
    ax2.set_title("Prova 4 (C6) — Diagnóstico Mascarado Justo (36 Casos: 18 T-Box + 18 Fora)", fontsize=10.2, fontweight="bold")
    ax2.legend()
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    fig.tight_layout()
    fig.savefig(IMG_DIR / "chart_03_diachronic_and_graphrag.png", dpi=220)
    plt.close(fig)
    print(f"  -> Gráficos científicos salvos em {IMG_DIR}")


def run_phase1_pytorch_gpu():
    """Phase 1 (runs in dedicated GPU PyTorch process so OS releases 100% CUDA VRAM before Ollama Phase 2)."""
    print("=" * 78)
    print("FASE 1 (PyTorch GPU) — EMBEDDINGS, LINKER M4, KG PROFUNDO & AVALIAÇÃO ENCODER")
    print("=" * 78)

    cases_56 = pd.read_csv(PROC_DIR / "cases_56_longitudinal.csv")
    cases_1000 = pd.read_csv(PROC_DIR / "cases_1000_stratified.csv")
    cabot_df = pd.read_csv(PROC_DIR / "cabot_1906_structured.csv")
    curated_sets = json.loads((PROC_DIR / "curated_evaluation_sets.json").read_text(encoding="utf-8"))

    emb_lab = run_embedding_world_lab_check()
    m4_linker_res = run_m4_entity_linker_calibration(curated_sets)

    print("\n[KG Build] Inicializando Pipeline Neuro-Simbólico P3 em GPU (PyTorch fase encoder/LoRA)...")
    encoder = BiomedicalEncoderExtractor(grounding_threshold=0.82)
    lora_pred = LoRAClinicalRelationPredictor()
    llm_client = UnifiedLLMClient()
    kg_pipe = NeuroSymbolicKGPipelineP3(encoder=encoder, lora_re=lora_pred, llm_client=llm_client)

    # 1. Build 56-case KG WITHOUT LLM (clean C2 ablation baseline)
    print("\n[KG 56 - Sem LLM] Extraindo versão sem LLM (com LoRA completo, sem corte [:20])...")
    t0_nollm = time.perf_counter()
    nodes_56_nollm, edges_56_nollm = kg_pipe.build_cohort_kg_tables(cases_56, use_llm_breaking_on_first_n=0)
    nodes_56_nollm.to_csv(PROC_DIR / "nodes_56_no_llm.csv", index=False)
    edges_56_nollm.to_csv(PROC_DIR / "edges_56_no_llm.csv", index=False)
    print(f"  -> KG 56 sem LLM: {len(nodes_56_nollm):,} nós | {len(edges_56_nollm):,} arestas em {time.perf_counter()-t0_nollm:.1f}s")

    # 2. Build 200 stratified + 78 Cabot deep KG on GPU with full LoRA (NO [:20] cap!)
    cases_200_strat = cases_1000.groupby("specialty_group", group_keys=False).head(20).reset_index(drop=True)
    deep_new_df = pd.concat([cases_200_strat, cabot_df], ignore_index=True).drop_duplicates(subset=["case_id"])
    full_cohort_df = pd.concat([cases_56, cases_1000, cabot_df], ignore_index=True).drop_duplicates(subset=["case_id"])

    print("\n[KG Escala Profunda] Extraindo 200 casos estratificados + 78 Cabot 1906 com LoRA completo (sem corte [:20])...")
    t0_deep = time.perf_counter()
    nodes_new, edges_new = kg_pipe.build_cohort_kg_tables(deep_new_df, use_llm_breaking_on_first_n=0)
    deep_elapsed = round(time.perf_counter() - t0_deep, 1)
    nodes_new.to_csv(PROJ3_DIR / "data" / "interim" / "nodes_deep_278.csv", index=False)
    edges_new.to_csv(PROJ3_DIR / "data" / "interim" / "edges_deep_278.csv", index=False)
    print(f"  -> KG 278 casos pronto em {deep_elapsed}s: {len(nodes_new):,} nós | {len(edges_new):,} arestas!")

    # Precompute cohort dense embeddings on GPU now so Phase 2 loads them instantaneously!
    vec_cache = PROC_DIR / "cohort_pubmedbert_embeddings.npy"
    cohort_texts = full_cohort_df["case_text"].fillna("").astype(str).tolist()
    dense_vecs = encoder.embedder.encode([t[:512] for t in cohort_texts])
    np.save(vec_cache, dense_vecs)
    print(f"  -> Embeddings PubMedBERT da coorte ({dense_vecs.shape}) salvos em cache!")

    # 3. Independent 12-case evaluation + non-LLM ablation stages + Cabot 1906 descriptive volume
    indep12_res = run_independent_gold_12_and_ablation(curated_sets, encoder, lora_pred, llm_client)
    proof3_dia = run_proof3_diachronic_1906_vs_2026(
        encoder, cases_56, cabot_df, indep12_res["independent_ner_12"]["cabot_1906_6_cases_M2"]
    )

    phase1_payload = {
        "deep_elapsed": deep_elapsed,
        "deep_new_count": int(len(deep_new_df)),
        "embedding_world_lab_16_11": emb_lab,
        "m4_entity_linker_calibration": m4_linker_res,
        "action5_independent_gold_12_and_ablation": indep12_res,
        "proof3_diachronic_1906_vs_2026": proof3_dia,
    }
    p1_path = PROJ3_DIR / "data" / "interim" / "phase1_results.json"
    p1_path.write_text(json.dumps(phase1_payload, indent=2, ensure_ascii=False), encoding="utf-8")

    # Explicitly delete GPU models before process exit
    del kg_pipe, encoder, lora_pred
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print(f"\n[FASE 1 CONCLUÍDA] Checkpoint salvo em {p1_path}. VRAM 100% liberada ao encerrar o processo!")


def run_phase2_ollama_gpu():
    """Phase 2 (runs with CUDA_VISIBLE_DEVICES=-1 for PyTorch so Ollama owns 100% of RTX 2060 6GB VRAM!)."""
    print("=" * 78)
    print("FASE 2 (Ollama 100% GPU + PyTorch CPU) — KG LLM 56, BREAKING 20, GRAPHRAG 36 & PACIENTE VIRTUAL 14")
    print("=" * 78)

    cases_56 = pd.read_csv(PROC_DIR / "cases_56_longitudinal.csv")
    cases_1000 = pd.read_csv(PROC_DIR / "cases_1000_stratified.csv")
    cabot_df = pd.read_csv(PROC_DIR / "cabot_1906_structured.csv")
    lora_res = json.loads((PROC_DIR / "maccrobat_lora_re_benchmark.json").read_text(encoding="utf-8"))
    clean_ner_res = json.loads((PROC_DIR / "maccrobat_clean_ner_benchmark.json").read_text(encoding="utf-8"))
    curated_sets = json.loads((PROC_DIR / "curated_evaluation_sets.json").read_text(encoding="utf-8"))
    p1_data = json.loads((PROJ3_DIR / "data" / "interim" / "phase1_results.json").read_text(encoding="utf-8"))

    nodes_56_nollm = pd.read_csv(PROC_DIR / "nodes_56_no_llm.csv")
    edges_56_nollm = pd.read_csv(PROC_DIR / "edges_56_no_llm.csv")
    nodes_new = pd.read_csv(PROJ3_DIR / "data" / "interim" / "nodes_deep_278.csv")
    edges_new = pd.read_csv(PROJ3_DIR / "data" / "interim" / "edges_deep_278.csv")
    full_cohort_df = pd.concat([cases_56, cases_1000, cabot_df], ignore_index=True).drop_duplicates(subset=["case_id"])

    encoder = BiomedicalEncoderExtractor(grounding_threshold=0.82)
    lora_pred = LoRAClinicalRelationPredictor()
    llm_client = UnifiedLLMClient()
    kg_pipe = NeuroSymbolicKGPipelineP3(encoder=encoder, lora_re=lora_pred, llm_client=llm_client)

    # 1. C2: Build 56-case longitudinal KG WITH Generative LLM (`few_shot`, qwen2.5-coder:7b)!
    print("\n[KG 56 - COM LLM Few-Shot (C2)] Extraindo Grafo P3 nos 56 casos longitudinais com qwen2.5-coder:7b few-shot...")
    t0_llm56 = time.perf_counter()
    nodes_56, edges_56 = kg_pipe.build_cohort_kg_tables(
        cases_56, use_llm_breaking_on_first_n=len(cases_56), llm_model="qwen2.5-coder:7b"
    )
    llm56_elapsed = round(time.perf_counter() - t0_llm56, 1)
    nodes_56.to_csv(PROC_DIR / "nodes_56_p3.csv", index=False)
    edges_56.to_csv(PROC_DIR / "edges_56_p3.csv", index=False)
    print(f"  -> KG 56 COM LLM pronto em {llm56_elapsed}s: {len(nodes_56):,} nós | {len(edges_56):,} arestas!")

    # Merge 56 LLM-enriched + 278 deep cases into unified 334-case KG tables (nodes_p3.csv, edges_p3.csv)
    nodes_full = pd.concat([nodes_56, nodes_new], ignore_index=True)
    global_mask = nodes_full["case_id"] == "GLOBAL"
    nodes_full = pd.concat(
        [nodes_full[~global_mask], nodes_full[global_mask].drop_duplicates(subset=["node_id"])],
        ignore_index=True,
    )
    edges_full = pd.concat([edges_56, edges_new], ignore_index=True)
    g_em = edges_full["case_id"] == "GLOBAL"
    edges_full = pd.concat(
        [edges_full[~g_em], edges_full[g_em].drop_duplicates(subset=["source", "relation", "target"])],
        ignore_index=True,
    )
    nodes_full.to_csv(PROC_DIR / "nodes_p3.csv", index=False)
    edges_full.to_csv(PROC_DIR / "edges_p3.csv", index=False)

    llm_vs_nollm_56 = {
        "no_llm": {
            "total_nodes": int(len(nodes_56_nollm)),
            "total_edges": int(len(edges_56_nollm)),
            "regex_quant_nodes": int((nodes_56_nollm["discovery_method"] == "REGEX_QUANT").sum()),
            "llm_breaking_nodes": int((nodes_56_nollm["discovery_method"] == "LLM_BREAKING_SENTENCES").sum()),
            "lora_verified_edges": int((edges_56_nollm["method"] == "PEFT_LORA_VERIFIED").sum()),
        },
        "with_llm_fewshot_56": {
            "llm_model": "qwen2.5-coder:7b",
            "strategy": "few_shot",
            "wall_time_sec": llm56_elapsed,
            "total_nodes": int(len(nodes_56)),
            "total_edges": int(len(edges_56)),
            "regex_quant_nodes": int((nodes_56["discovery_method"] == "REGEX_QUANT").sum()),
            "llm_breaking_nodes": int((nodes_56["discovery_method"] == "LLM_BREAKING_SENTENCES").sum()),
            "lora_verified_edges": int((edges_56["method"] == "PEFT_LORA_VERIFIED").sum()),
        },
    }
    print(
        f"  -> Comparação C2 (56 casos): LLM_BREAKING_SENTENCES nós = {llm_vs_nollm_56['with_llm_fewshot_56']['llm_breaking_nodes']} | "
        f"LoRA verified edges = {llm_vs_nollm_56['with_llm_fewshot_56']['lora_verified_edges']}"
    )

    # Complete Action 5 S5 (+LLM) stage on the 12 independent gold cases
    indep12_res = p1_data["action5_independent_gold_12_and_ablation"]
    indep12_res["component_ablation"]["S5_Full_P3_With_LLM"] = evaluate_ablation_llm_stage(curated_sets, kg_pipe)

    # M1 fair MeSH evaluation on identical cases
    proof1_mesh = evaluate_mesh_benchmark_56_fair(nodes_56, cases_56)
    proof1_mesh["p3_neuro_symbolic_56"]["edges"] = int(len(edges_56))

    # Build GraphRAG engine (CPU encoders + 100% GPU Ollama!)
    graphrag = ClinicalGraphRAGEngine(
        kg_pipeline=kg_pipe, cohort_cases_df=full_cohort_df, cohort_nodes_df=nodes_full, cohort_edges_df=edges_full
    )

    # Proof 4 (C6 & C7) first while qwen2.5-coder:7b is already warm in Ollama VRAM!
    proof4_rag = run_proof4_masked_diagnosis_and_virtual_patient(graphrag, curated_sets)
    llm_client.unload_ollama_model("qwen2.5-coder:7b")
    time.sleep(1.5)

    # Proof 2 (M3): Breaking Sentences on 20 sentences (explicit keep_alive=0 unload between models!)
    proof2_bs = run_proof2_breaking_sentences_scale_ablation(llm_client)

    generate_property_graph_logical_model_png()
    generate_benchmark_charts(lora_res, clean_ner_res, proof1_mesh, proof2_bs, indep12_res, proof4_rag)

    master_results = {
        "full_kg_scale": {
            "duckdb_total_cases": 98641,
            "hybrid_indexed_cohort_cases": int(len(full_cohort_df)),
            "deep_kg_cases_extracted": int(56 + p1_data["deep_new_count"]),
            "llm_enriched_cases_count": int(len(cases_56)),
            "total_nodes_p3": int(len(nodes_full)),
            "total_edges_p3": int(len(edges_full)),
            "extraction_wall_time_sec": round(p1_data["deep_elapsed"] + llm56_elapsed, 1),
            "node_types_distribution": {k: int(v) for k, v in nodes_full["type"].value_counts().to_dict().items()},
            "node_discovery_methods": {k: int(v) for k, v in nodes_full["discovery_method"].value_counts().to_dict().items()},
            "edge_relations_distribution": {k: int(v) for k, v in edges_full["relation"].value_counts().to_dict().items()},
            "edge_methods_distribution": {k: int(v) for k, v in edges_full["method"].value_counts().to_dict().items()},
        },
        "c2_llm_vs_no_llm_56": llm_vs_nollm_56,
        "embedding_world_lab_16_11": p1_data["embedding_world_lab_16_11"],
        "m4_entity_linker_calibration": p1_data["m4_entity_linker_calibration"],
        "proof1_multicare_56_mesh": proof1_mesh,
        "proof1_maccrobat_clean_ner_c3": clean_ner_res,
        "proof1_maccrobat_gold_ner": clean_ner_res,
        "proof1_maccrobat_lora_re": lora_res,
        "action5_independent_gold_12_and_ablation": indep12_res,
        "proof2_breaking_sentences_scale": proof2_bs,
        "proof3_diachronic_1906_vs_2026": p1_data["proof3_diachronic_1906_vs_2026"],
        "proof4_graphrag_and_virtual_patient": proof4_rag,
    }
    (PROC_DIR / "master_p3_benchmark_results.json").write_text(
        json.dumps(master_results, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("\n[SUCESSO TOTAL] Todos os experimentos corrigidos (C1–C7, M1–M8, Ação 5) gerados e salvos!")


def main():
    import argparse, subprocess

    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=["all", "phase1", "phase2"], default="all")
    args = parser.parse_args()

    if args.phase == "phase1":
        run_phase1_pytorch_gpu()
    elif args.phase == "phase2":
        run_phase2_ollama_gpu()
    else:
        # Run Phase 1 & Phase 2 in isolated OS subprocesses so 100% of PyTorch CUDA VRAM is freed before Ollama loads!
        subprocess.run([sys.executable, "-u", str(Path(__file__).resolve()), "--phase", "phase1"], check=True)
        env2 = dict(os.environ)
        env2["CUDA_VISIBLE_DEVICES"] = "-1"
        subprocess.run([sys.executable, "-u", str(Path(__file__).resolve()), "--phase", "phase2"], env=env2, check=True)


if __name__ == "__main__":
    main()
