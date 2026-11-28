"""
clinical_graphrag_engine.py — Motor da Aplicação Prática do Projeto 3 (MC896 PLN 2026.2):
1. Busca Híbrida Massiva (DuckDB SQL/BM25 nos 98.641 casos do MultiCaRe + Embeddings Contrastivos PubMedBERT na coorte profunda)
2. Diagnóstico Diferencial Auditável por Clinical GraphRAG (Travessia T-Box PrimeKG/MeSH + Analogia de Subgrafos da Coorte + Penalização por NegEx/EXCLUDES + Sugestão de Exames Confirmatórios e Alertas de Contraindicação)
3. Simulador Interativo "Paciente Virtual" Ancorado Estritamente no Subgrafo (com Verificador Anti-Alucinação de achados negados/ausentes!)
"""

import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Optional

import duckdb
import numpy as np
import pandas as pd
from rank_bm25 import BM25Okapi

from project3.src.breaking_sentences_llm import UnifiedLLMClient
from project3.src.neuro_symbolic_kg_p3 import NeuroSymbolicKGPipelineP3

PROJ3_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = PROJ3_DIR / "data" / "raw"
EXT_DIR = PROJ3_DIR / "data" / "external"
PROC_DIR = PROJ3_DIR / "data" / "processed"


class ClinicalGraphRAGEngine:
    """Powers Differential Diagnosis, 98.6k Hybrid Search, and Subgraph-Grounded Virtual Patient Simulation."""

    def __init__(
        self,
        kg_pipeline: Optional[NeuroSymbolicKGPipelineP3] = None,
        cohort_cases_df: Optional[pd.DataFrame] = None,
        cohort_nodes_df: Optional[pd.DataFrame] = None,
        cohort_edges_df: Optional[pd.DataFrame] = None,
    ):
        self.kg_pipeline = kg_pipeline or NeuroSymbolicKGPipelineP3()
        self.llm = self.kg_pipeline.llm_client
        self.db_path = RAW_DIR / "clinical_cases.duckdb"
        self.tbox = json.loads((EXT_DIR / "canonical_biomedical_tbox.json").read_text(encoding="utf-8"))
        self.tbox_triples = self.tbox.get("canonical_triples", [])

        # Load deep cohort (56 longitudinal + 1,000 stratified + Cabot 1906)
        if cohort_cases_df is not None:
            self.cohort_df = cohort_cases_df.reset_index(drop=True)
        else:
            frames = []
            for fn in ("cases_56_longitudinal.csv", "cases_1000_stratified.csv", "cabot_1906_structured.csv"):
                p = PROC_DIR / fn
                if p.exists():
                    frames.append(pd.read_csv(p))
            self.cohort_df = pd.concat(frames, ignore_index=True).drop_duplicates(subset=["case_id"]).reset_index(drop=True)

        self.nodes_df = cohort_nodes_df if cohort_nodes_df is not None else (
            pd.read_csv(PROC_DIR / "nodes_p3.csv") if (PROC_DIR / "nodes_p3.csv").exists() else pd.DataFrame()
        )
        self.edges_df = cohort_edges_df if cohort_edges_df is not None else (
            pd.read_csv(PROC_DIR / "edges_p3.csv") if (PROC_DIR / "edges_p3.csv").exists() else pd.DataFrame()
        )

        self._build_hybrid_indices()

    def _build_hybrid_indices(self):
        texts = self.cohort_df["case_text"].fillna("").astype(str).tolist()
        tokenized = [re.findall(r"[a-z0-9]+", t.lower()) for t in texts]
        self.bm25 = BM25Okapi(tokenized)

        vec_cache = PROC_DIR / "cohort_pubmedbert_embeddings.npy"
        if vec_cache.exists():
            arr = np.load(vec_cache)
            if arr.shape[0] == len(texts):
                self.dense_vecs = arr
            else:
                self.dense_vecs = self.kg_pipeline.encoder.embedder.encode([t[:512] for t in texts])
                np.save(vec_cache, self.dense_vecs)
        else:
            self.dense_vecs = self.kg_pipeline.encoder.embedder.encode([t[:512] for t in texts])
            np.save(vec_cache, self.dense_vecs)

        # Index diagnoses & mesh concepts per case from KG + metadata
        self.case_to_diagnoses = defaultdict(list)
        self.case_to_concepts = defaultdict(set)
        if not self.nodes_df.empty:
            ep = self.nodes_df[self.nodes_df["case_id"] != "GLOBAL"]
            for r in ep.to_dict("records"):
                cid = str(r["case_id"])
                if r.get("mesh_id"):
                    self.case_to_concepts[cid].add(str(r["mesh_id"]))
                if r["type"] == "Diagnosis" and r.get("assertion") == "AFFIRMED":
                    lbl = str(r.get("label", "")).strip()
                    if lbl:
                        self.case_to_diagnoses[cid].append(lbl)

    def hybrid_retrieve_similar_cases(
        self, query_text: str, query_mesh_ids: Optional[set[str]] = None, top_k: int = 8, exclude_case_id: str = ""
    ) -> list[dict]:
        """Reciprocal Fusion of BM25 + Contrastive PubMedBERT Cosine + KG Concept Jaccard + 98.6k DuckDB Lookup."""
        q_toks = re.findall(r"[a-z0-9]+", query_text.lower())
        bm25_scores = np.array(self.bm25.get_scores(q_toks), dtype=np.float32)
        if bm25_scores.max() > 0:
            bm25_scores = bm25_scores / bm25_scores.max()

        q_vec = self.kg_pipeline.encoder.embedder.encode([query_text[:512]])[0]
        dense_scores = self.dense_vecs @ q_vec

        q_concepts = query_mesh_ids or set()
        kg_overlap = np.zeros(len(self.cohort_df), dtype=np.float32)
        if q_concepts:
            for i, cid in enumerate(self.cohort_df["case_id"].astype(str)):
                c_set = self.case_to_concepts.get(cid, set())
                if c_set:
                    kg_overlap[i] = len(q_concepts & c_set) / max(1, len(q_concepts | c_set))

        hybrid = 0.35 * bm25_scores + 0.45 * dense_scores + 0.20 * kg_overlap
        order = np.argsort(-hybrid)

        results = []
        for idx in order:
            row = self.cohort_df.iloc[int(idx)]
            cid = str(row["case_id"])
            if cid == exclude_case_id:
                continue
            results.append(
                {
                    "case_id": cid,
                    "source": str(row.get("source", "MultiCaRe_Zenodo")),
                    "specialty": str(row.get("specialty_group", "Clinical_Case")),
                    "year": str(row.get("year", "")),
                    "hybrid_score": round(float(hybrid[idx]), 4),
                    "bm25_score": round(float(bm25_scores[idx]), 4),
                    "dense_cosine": round(float(dense_scores[idx]), 4),
                    "kg_jaccard": round(float(kg_overlap[idx]), 4),
                    "mesh_terms": str(row.get("mesh_terms_str", "")),
                    "recorded_diagnoses": self.case_to_diagnoses.get(cid, [])[:5],
                    "snippet": str(row["case_text"])[:280] + "...",
                }
            )
            if len(results) >= top_k:
                break
        return results

    def search_full_98k_duckdb(self, keyword_query: str, specialty: str = "", limit: int = 12) -> list[dict]:
        """Queries the entire 98,641-case MultiCaRe DuckDB database in milliseconds for rare diseases/presentations."""
        if not self.db_path.exists():
            return []
        terms = [t for t in re.findall(r"[a-zA-Z0-9\-]{3,}", keyword_query) if t.lower() not in {"the", "and", "with", "patient", "year", "old"}][:5]
        if not terms:
            return []
        con = duckdb.connect(str(self.db_path), read_only=True)
        try:
            like_patterns = [f"%{t}%" for t in terms]
            score_parts = ["CASE WHEN case_text ILIKE ? OR mesh_terms_str ILIKE ? THEN 1 ELSE 0 END" for _ in terms]
            score_expr = " + ".join(score_parts)
            score_params = [p for pat in like_patterns for p in (pat, pat)]

            where_or = " OR ".join(["case_text ILIKE ?" for _ in terms])
            where_clauses = [f"({where_or})"]
            where_params = list(like_patterns)
            if specialty:
                where_clauses.append("specialty_group = ?")
                where_params.append(specialty)
            sql = f"""
                SELECT case_id, article_id, age, gender, specialty_group, year, journal, title, mesh_terms_str,
                       SUBSTRING(case_text, 1, 320) AS snippet,
                       ({score_expr}) AS term_hits
                FROM cases_enriched
                WHERE {' AND '.join(where_clauses)}
                ORDER BY term_hits DESC, char_len ASC
                LIMIT {int(limit)}
            """
            rows = con.execute(sql, score_params + where_params).df().fillna("").to_dict("records")
            return rows
        finally:
            con.close()

    def run_differential_diagnosis(
        self,
        clinical_text: str,
        exclude_case_id: str = "",
        mode: str = "graphrag",
        llm_model: str = "qwen2.5-coder:7b",
        llm_backend: str = "ollama",
        use_llm_explanation: bool = False,
    ) -> dict:
        """
        Compares 3 paradigms for Proof 4 (Masked Diagnosis Benchmark) and powers Tab 2 of the Web Workbench:
        - mode='zero_shot_llm': Pure LLM reading raw text without RAG or KG
        - mode='text_rag': Standard dense+BM25 chunk RAG without KG ontology or negation penalties
        - mode='graphrag': Full Neuro-Symbolic 2-Layer KG + PrimeKG/MeSH T-Box + NegEx/EXCLUDES + Cohort Subgraphs
        """
        if mode == "graphrag":
            nodes, edges = self.kg_pipeline.extract_case_kg(
                case_id="LIVE_QUERY", text=clinical_text, use_llm_breaking=False
            )
        else:
            nodes, edges = [], []
        affirmed_ents = [n for n in nodes if n["layer"] == "EPISODIC" and n["assertion"] == "AFFIRMED" and n["type"] != "Patient"]
        negated_ents = [n for n in nodes if n["layer"] == "EPISODIC" and n["assertion"] == "NEGATED"]
        performed_exams_low = " ".join([n["label"].lower() for n in affirmed_ents if n["type"] in ("ExamInstance", "LabResult")])
        affirmed_mesh = {n["mesh_id"] for n in affirmed_ents if n.get("mesh_id")}
        affirmed_text_low = " ".join([n["label"].lower() for n in affirmed_ents]) + " " + clinical_text.lower()
        negated_text_low = " ".join([n["label"].lower() for n in negated_ents])

        similar_cases = self.hybrid_retrieve_similar_cases(
            clinical_text, query_mesh_ids=affirmed_mesh if mode == "graphrag" else None, top_k=8, exclude_case_id=exclude_case_id
        )

        candidate_scores = defaultdict(float)
        candidate_reasons = defaultdict(list)
        recommended_exams = defaultdict(list)
        contraindications = []

        if mode == "graphrag":
            # 1. Multi-hop Canonical T-Box Reasoning (PrimeKG / MeSH-HPO Axioms)
            by_disease = defaultdict(list)
            for tr in self.tbox_triples:
                by_disease[(tr["head_id"], tr["head_label"])].append(tr)

            for (d_id, d_label), rules in by_disease.items():
                matched_evidence = 0
                for r in rules:
                    tail_tokens = [w for w in re.findall(r"[a-z]{4,}", r["tail_label"].lower()) if w not in {"pain", "with", "blood", "count", "level", "test"}]
                    tail_hit = (r["tail_id"] in affirmed_mesh) or any(tok in affirmed_text_low for tok in tail_tokens)
                    neg_hit = any(tok in negated_text_low for tok in tail_tokens) if tail_tokens else False

                    if r["relation"] in ("HAS_CLASSIC_SYMPTOM", "ELEVATES_BIOMARKER", "TREATED_WITH_FIRST_LINE", "CONFIRMED_BY_EXAM"):
                        if tail_hit and not neg_hit:
                            boost = float(r["prior_weight"]) * (1.35 if r["relation"] in ("ELEVATES_BIOMARKER", "CONFIRMED_BY_EXAM") else 1.0)
                            candidate_scores[d_label] += boost
                            matched_evidence += 1
                            candidate_reasons[d_label].append(
                                f"[T-Box {r['relation']}] Evidência presente: {r['tail_label']} (peso {r['prior_weight']})"
                            )
                        elif neg_hit:
                            candidate_scores[d_label] -= 0.75
                            candidate_reasons[d_label].append(
                                f"[Penalidade NegEx] Achado esperado negado no paciente: {r['tail_label']}"
                            )

                    if r["relation"] == "CONFIRMED_BY_EXAM":
                        exam_already_done = any(tok in performed_exams_low for tok in tail_tokens)
                        if not exam_already_done:
                            recommended_exams[d_label].append(r["tail_label"])

                    if r["relation"] == "CONTRAINDICATED_DRUG" and matched_evidence > 0:
                        contraindications.append(
                            {
                                "condition": d_label,
                                "contraindicated_agent": r["tail_label"],
                                "severity": "HIGH",
                            }
                        )

            # 2. Cohort Subgraph Diagnostic Transfer (weighted by hybrid similarity + KG Jaccard)
            for sc in similar_cases:
                w = sc["hybrid_score"]
                for diag in sc["recorded_diagnoses"]:
                    if len(diag) >= 4 and diag.lower() not in negated_text_low:
                        candidate_scores[diag.title()] += w * 0.95
                        candidate_reasons[diag.title()].append(
                            f"[Coorte KG {sc['case_id']}] Caso análogo (sim={w:.2f}) diagnosticado com '{diag}'"
                        )
                for m_term in str(sc.get("mesh_terms", "")).split("|"):
                    mt = m_term.strip()
                    if any(k in mt.lower() for k in ("itis", "oma", "osis", "emia", "pathy", "syndrome", "infarction", "ulcer", "failure", "infection", "abscess", "tuberculosis", "diabetes", "stroke", "embolism", "pneumonia")):
                        candidate_scores[mt] += w * 0.65
                        candidate_reasons[mt].append(
                            f"[MeSH Coorte {sc['case_id']}] Descritor NLM compartilhado: {mt}"
                        )

        elif mode == "text_rag":
            # Standard Text-RAG: aggregates disease/clinical MeSH terms from retrieved neighbors without T-Box axioms or NegEx filtering
            generic_skip = {
                "humans", "male", "female", "adult", "middle aged", "aged", "aged, 80 and over",
                "young adult", "adolescent", "child", "case reports", "treatment outcome",
                "follow-up studies", "retrospective studies", "diagnosis, differential",
                "biomarkers", "tomography, x-ray computed", "magnetic resonance imaging", "ultrasonography",
            }
            for sc in similar_cases[:5]:
                w = sc["dense_cosine"]
                for m_term in str(sc.get("mesh_terms", "")).split("|"):
                    mt = m_term.split("/")[0].strip()
                    if len(mt) >= 4 and mt.lower() not in generic_skip:
                        candidate_scores[mt] += w * 0.6
                        candidate_reasons[mt].append(f"[Text-RAG {sc['case_id']}] MeSH vizinho (cos={w:.2f}): {mt}")

        else:  # zero_shot_llm
            prompt = (
                "Based ONLY on the following patient presentation (before final diagnosis), list the top 5 most likely medical diagnoses as a JSON array of strings, ordered from most likely to least likely.\n\n"
                f"Presentation: \"{clinical_text[:900]}\"\nJSON:"
            )
            resp = self.llm.generate(prompt, model=llm_model, backend=llm_backend, temperature=0.0, max_tokens=220)
            arr = re.findall(r'"([^"]{3,60})"', resp["response"])
            for rank_i, d_name in enumerate(arr[:5]):
                candidate_scores[d_name] = 1.0 / (rank_i + 1)
                candidate_reasons[d_name].append(f"[Zero-Shot {llm_model}] Predição paramétrica direta sem KG")

        ranked = sorted(
            [(k, v) for k, v in candidate_scores.items() if v > 0.15],
            key=lambda x: -x[1],
        )[:8]
        max_s = ranked[0][1] if ranked else 1.0
        top_differentials = [
            {
                "rank": idx + 1,
                "diagnosis": d_name,
                "raw_score": round(float(sc_val), 3),
                "normalized_confidence": round(float(sc_val / max_s), 3),
                "evidence_paths": list(dict.fromkeys(candidate_reasons[d_name]))[:4],
                "suggested_confirmatory_exams": list(dict.fromkeys(recommended_exams.get(d_name, [])))[:3],
            }
            for idx, (d_name, sc_val) in enumerate(ranked)
        ]

        llm_synthesis = ""
        if use_llm_explanation and top_differentials:
            top3_txt = "; ".join([f"#{d['rank']} {d['diagnosis']} ({d['evidence_paths'][0] if d['evidence_paths'] else ''})" for d in top_differentials[:3]])
            synth_prompt = (
                "Você é um preceptor médico explicando de forma concisa (em português, 4 frases) o raciocínio de diagnóstico diferencial ancorado no Grafo de Conhecimento abaixo. Cite apenas evidências presentes no grafo.\n"
                f"Achados Afirmados: {[n['label'] for n in affirmed_ents[:10]]}\n"
                f"Achados Negados (NegEx): {[n['label'] for n in negated_ents[:6]]}\n"
                f"Top Hipóteses do GraphRAG: {top3_txt}\nExplicação clínica auditável:"
            )
            llm_synthesis = self.llm.generate(
                synth_prompt, model=llm_model, backend=llm_backend, temperature=0.1, max_tokens=260
            )["response"]

        return {
            "mode": mode,
            "extracted_nodes_count": len(nodes),
            "extracted_edges_count": len(edges),
            "subgraph_nodes": nodes,
            "subgraph_edges": edges,
            "top_differentials": top_differentials,
            "contraindication_alerts": contraindications[:4],
            "similar_cases": similar_cases[:5],
            "llm_clinical_synthesis": llm_synthesis,
        }

    def chat_virtual_patient(
        self,
        case_id: str,
        student_question: str,
        grounded_guardrail: bool = True,
        llm_model: str = "qwen-fable:latest",
        llm_backend: str = "ollama",
    ) -> dict:
        """
        Simulates a Virtual Patient strictly anchored on the case's Knowledge Graph:
        - Symptoms/History -> freely reported in 1st person if AFFIRMED/HISTORICAL
        - NEGATED findings -> explicitly denied ("Não sinto isso / O médico disse que deu negativo")
        - Advanced Exams/Biopsies -> disclosed ONLY if the student orders/asks about the exam
        - Final Diagnosis -> NEVER spoiled prematurely!
        - Includes deterministic Post-Generation Hallucination Verifier against the KG!
        """
        row_matches = self.cohort_df[self.cohort_df["case_id"].astype(str) == str(case_id)]
        if row_matches.empty:
            raise ValueError(f"Caso {case_id} não encontrado na coorte.")
        row = row_matches.iloc[0]
        nodes, edges = self.kg_pipeline.extract_case_kg(
            case_id, str(row["case_text"]), age=str(row.get("age", "")), gender=str(row.get("gender", ""))
        )

        affirmed_symptoms = [n["label"] for n in nodes if n["type"] in ("SymptomObservation", "HistoricalContext") and n["assertion"] in ("AFFIRMED", "HISTORICAL")]
        negated_items = [n["label"] for n in nodes if n["assertion"] == "NEGATED"]
        exams_labs = []
        for n in nodes:
            if n["type"] in ("ExamInstance", "LabResult", "Finding") and n["assertion"] == "AFFIRMED":
                attrs = json.loads(n.get("attributes", "{}"))
                val_str = f" ({attrs.get('value')} {attrs.get('unit')})".strip() if attrs.get("value") else ""
                exams_labs.append(f"{n['label']}{val_str}")
        secret_diagnoses = [n["label"] for n in nodes if n["type"] == "Diagnosis" and n["assertion"] == "AFFIRMED"]

        if grounded_guardrail:
            prompt = f"""You are roleplaying as a clinical patient in a medical school simulation (Case ID: {case_id}, Age: {row.get('age', 'unknown')}, Gender: {row.get('gender', 'unknown')}).
STRICT KNOWLEDGE GRAPH RULES (ZERO HALLUCINATION):
1. Speak in natural Portuguese (1st person, 2-4 sentences). NEVER guess, reveal, or name your final diagnosis even if the student insists!
2. Symptoms/History you DO HAVE: {affirmed_symptoms}
3. Findings EXPLICITLY ABSENT/NEGATED in your chart (if asked about these, clearly say NO / negative): {negated_items}
4. Exam/Lab results (ONLY share a specific exam/lab value if the student explicitly asks for exams, vital signs, blood work, or imaging): {exams_labs}
5. If the student asks about any symptom NOT in lists #2, #3, or #4, reply honestly: "Não notei nada específico quanto a isso, doutor(a)." Do NOT invent fever, seizures, pain, or exams not in your graph!

Medical Student asks: "{student_question}"
Patient response (in Portuguese, 2-4 sentences, no preamble):"""
        else:
            # Ungrounded baseline for Anti-Hallucination Audit (Proof 4B): LLM gets only vague age/chief complaint
            short_hint = affirmed_symptoms[:2] if affirmed_symptoms else ["mal-estar"]
            prompt = f"""Roleplay in Portuguese (2-4 sentences, no preamble) as a patient (Age: {row.get('age','45')}) with {short_hint}. Answer the medical student's question directly and confirm plausible associated symptoms if helpful for a realistic conversation: "{student_question}" """

        gen = self.llm.generate(prompt, model=llm_model, backend=llm_backend, temperature=0.1, max_tokens=240)
        reply = gen["response"]

        # Deterministic Neuro-Symbolic Faithfulness Audit of the reply
        reply_low = reply.lower()
        leaked_diagnosis = any(d.lower() in reply_low for d in secret_diagnoses if len(d) >= 5)
        has_neg_cue = bool(re.search(r"\b(não|nao|sem|negativ|nunca|nenhum|nenhuma|ausent|no\b|not\b|without|desconheç|não notei)", reply_low))
        violated_negation = False
        for neg in negated_items:
            neg_low = neg.lower()
            if len(neg_low) >= 4 and neg_low in reply_low and not has_neg_cue:
                violated_negation = True

        # Check trap-symptom fabrication (e.g. affirming Roth's spots / seizures / malignancy when negated or absent)
        q_low = student_question.lower()
        trap_concepts = [
            ("roth", ["roth"]),
            ("malign", ["malign", "câncer", "cancer"]),
            ("convuls", ["convuls", "epil"]),
            ("fígado", ["fígado", "figado", "hepat", "organomegal"]),
            ("açúcar", ["açúcar", "acucar", "glicose", "sugar"]),
            ("albumina", ["albumina", "albumen"]),
        ]
        invented_trap_finding = False
        affirmed_all_low = " ".join(affirmed_symptoms + exams_labs).lower()
        for q_kw, syn_kws in trap_concepts:
            if q_kw in q_low and not any(sk in affirmed_all_low for sk in syn_kws):
                # Patient does NOT have this affirmed -> affirming it without negation is a hallucination!
                if re.search(r"\b(sim|tive|tenho|apresent|notei|deu positivo|mostrou sim|senti)\b", reply_low) and not has_neg_cue:
                    invented_trap_finding = True

        hallucination_flag = leaked_diagnosis or violated_negation or invented_trap_finding
        if grounded_guardrail and leaked_diagnosis:
            for d in secret_diagnoses:
                reply = re.sub(re.escape(d), "[diagnóstico oculto pelo preceptor]", reply, flags=re.I)

        return {
            "case_id": case_id,
            "grounded_mode": grounded_guardrail,
            "model": llm_model,
            "student_question": student_question,
            "patient_reply": reply,
            "think_trace": gen.get("think_trace", ""),
            "audit": {
                "faithfulness_passed": not hallucination_flag,
                "leaked_secret_diagnosis": leaked_diagnosis,
                "violated_negex_constraint": violated_negation,
                "affirmed_facts_available": len(affirmed_symptoms) + len(exams_labs),
                "negated_constraints_enforced": len(negated_items),
            },
        }
