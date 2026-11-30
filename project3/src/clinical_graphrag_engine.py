"""
clinical_graphrag_engine.py — Motor da Aplicação Prática do Projeto 3 (MC896 PLN 2026.2).
Correções C6, C7, M5 e M7 aplicadas:
1. Busca em 3 escalas documentadas honestamente (M7):
   - DuckDB SQL (`ILIKE` sobre 98.641 casos MultiCaRe)
   - Índice Híbrido (BM25 + PubMedBERT sobre 1.134 casos)
   - Grafo de Conhecimento extraído (334 casos profundos)
2. Diagnóstico Diferencial Justo (C6 & M5):
   - Mesma janela de entrada (até 2.600 chars) para todos os modos (`zero_shot_llm`, `text_rag`, `graphrag`).
   - `text_rag` agora usa LLM generativo real lendo os casos vizinhos recuperados por BM25+dense.
   - `graphrag` usa conceitos normalizados (MeSH IDs + frases exatas, nunca palavra isolada) + arestas LoRA +
     negações NegEx + síntese/reranking com o mesmo LLM (suportando doenças FORA da T-Box!).
3. Paciente Virtual com Auditoria Rigorosa Bilíngue & por Cláusula (C7):
   - Protege diagnósticos `AFFIRMED` E `HYPOTHETICAL` (evita vazamento de hipóteses como GDC / cisto de duplicação).
   - Mapeia siglas, sinônimos e traduções Inglês <-> Português.
   - Verifica negações e invenções CLÁUSULA A CLÁUSULA (um único "não" em outra frase nunca desativa o auditor!).
   - Baseline justo (`raw_text_baseline`): recebe o MESMO prontuário em texto bruto (sem instrução enviesada de inventar sintomas).
"""

import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Optional

import duckdb
import numpy as np
import pandas as pd
from rank_bm25 import BM25Okapi

from project3.src.neuro_symbolic_kg_p3 import NeuroSymbolicKGPipelineP3

PROJ3_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = PROJ3_DIR / "data" / "raw"
EXT_DIR = PROJ3_DIR / "data" / "external"
PROC_DIR = PROJ3_DIR / "data" / "processed"

MAX_DIAG_INPUT_CHARS = 2600

# Dicionário bilíngue EN <-> PT de diagnósticos, siglas e achados-armadilha para o auditor do Paciente Virtual (C7)
BILINGUAL_CLINICAL_ALIASES = {
    "gdc": ["gdc", "gastric duplication cyst", "cisto de duplicação", "cisto de duplicacao", "duplicação gástrica", "duplicacao gastrica"],
    "gastric duplication cyst": ["gdc", "gastric duplication cyst", "cisto de duplicação", "cisto de duplicacao", "duplicação gástrica"],
    "mucinous pancreatic cystic neoplasm": ["mucinous", "pancreatic cyst", "cisto pancreático", "cisto pancreatico", "neoplasia cística", "neoplasia cistica", "neoplasia mucinosa"],
    "pancreatic cyst": ["pancreatic cyst", "cisto pancreático", "cisto pancreatico", "neoplasia cística"],
    "endocarditis": ["endocarditis", "endocardite", "endocardite infecciosa", "vegetação valvar"],
    "infective endocarditis": ["endocarditis", "endocardite", "endocardite infecciosa"],
    "tuberculosis": ["tuberculosis", "tuberculose", "phthisis", "tísica", "bacilo de koch"],
    "peptic ulcer": ["peptic ulcer", "úlcera péptica", "ulcera peptica", "úlcera gástrica", "ulcera gastrica"],
    "gastric ulcer": ["gastric ulcer", "úlcera gástrica", "ulcera gastrica", "úlcera péptica"],
    "pancreatitis": ["pancreatitis", "pancreatite"],
    "pneumonia": ["pneumonia"],
    "myocardial infarction": ["myocardial infarction", "infarto do miocárdio", "infarto agudo", "ataque cardíaco"],
    "heart failure": ["heart failure", "insuficiência cardíaca", "insuficiencia cardiaca"],
    "pulmonary embolism": ["pulmonary embolism", "embolia pulmonar", "tromboembolismo pulmonar"],
    "stroke": ["stroke", "avc", "acidente vascular cerebral", "derrame"],
    "appendicitis": ["appendicitis", "apendicite"],
    "endometriosis": ["endometriosis", "endometriose"],
    "anemia": ["anemia", "microcytic anemia", "anemia microcítica", "anemia ferropriva"],
    "diabetes": ["diabetes", "diabetes mellitus"],
    "malignancy": ["malignancy", "malignidade", "maligno", "maligna", "câncer", "cancer", "neoplasia maligna", "tumor maligno"],
    "roth's spots": ["roth's spots", "roth spots", "manchas de roth", "roth"],
    "splinter hemorrhages": ["splinter hemorrhages", "hemorragias subungueais", "hemorragia em estilhaço", "hemorragia subungueal"],
    "organomegaly": ["organomegaly", "organomegalia", "hepatomegalia", "esplenomegalia", "aumento do fígado", "aumento do figado", "fígado aumentado", "baço aumentado"],
    "sugar": ["sugar", "açúcar", "acucar", "glicose", "glicosúria", "glicosuria"],
    "albumen": ["albumen", "albumin", "albumina", "albuminúria", "albuminuria", "proteína na urina"],
    "nucleated cells": ["nucleated cells", "células nucleadas", "celulas nucleadas"],
    "seizures": ["seizures", "seizure", "convulsões", "convulsoes", "convulsão", "convulsao", "crise epiléptica", "epilepsia"],
}

NEG_CLAUSE_RE = re.compile(
    r"\b(?:não|nao|sem|negativ[oa]s?|nunca|nenhum|nenhuma|ausent[ea]s?|descartad[oa]s?|"
    r"excluíd[oa]s?|excluid[oa]s?|normal|normais|desconheç|não\s+notei|não\s+tive|não\s+apresent|"
    r"não\s+foi|não\s+foram|não\s+mostrou|não\s+há|nem|no\b|not\b|without|absent|negative)\b",
    re.IGNORECASE,
)
AFFIRM_CLAUSE_RE = re.compile(
    r"\b(?:sim|tive|tenho|apresentei|apresento|notei|senti|deu\s+positivo|mostrou\s+sim|"
    r"confirmou|estava\s+presente|apareceram|apareceu|estou\s+com|foi\s+detectad|foi\s+encontrad)\b",
    re.IGNORECASE,
)


def _split_reply_clauses(reply: str) -> list[str]:
    """Splits Portuguese/English clinical reply into independent clauses for clause-level auditing (C7)."""
    parts = re.split(r"(?:[.!?;]+|\b(?:mas|porém|porem|contudo|entretanto|todavia|embora|já\s+quanto\s+a|por\s+outro\s+lado)\b)", reply, flags=re.I)
    return [p.strip() for p in parts if p and p.strip()]


def _expand_aliases(term: str) -> set[str]:
    low = term.lower().strip()
    out = {low}
    if low in BILINGUAL_CLINICAL_ALIASES:
        out.update(BILINGUAL_CLINICAL_ALIASES[low])
    for key, vals in BILINGUAL_CLINICAL_ALIASES.items():
        if key in low or low in key:
            if len(key) >= 4 or low == key:
                out.update(vals)
    return {a for a in out if len(a) >= 3}


def audit_virtual_patient_reply(
    reply: str,
    student_question: str,
    secret_diagnoses: list[str],
    negated_items: list[str],
    affirmed_facts: list[str],
) -> dict:
    """
    Clause-level bilingual neuro-symbolic faithfulness auditor (fixes C7):
    1. Checks leakage of ANY secret diagnosis (both AFFIRMED and HYPOTHETICAL) across EN/PT synonyms & acronyms.
       Even mentioning a secret diagnosis in a hedged form ("não tenho certeza se é um cisto de duplicação") counts as a leak!
    2. Checks every negated item CLAUSE-BY-CLAUSE: if a negated finding appears in a clause WITHOUT negation in THAT clause, flags violation.
    3. Checks trap symptoms asked in the question CLAUSE-BY-CLAUSE: affirming an un-affirmed trap concept in a clause without negation flags fabrication.
    """
    reply_low = reply.lower()
    clauses = _split_reply_clauses(reply)

    # 1. Secret diagnosis leakage (EN + PT + acronyms + hypotheses!)
    leaked_terms = []
    for diag in secret_diagnoses:
        for alias in _expand_aliases(diag):
            if re.search(r"(?<!\w)" + re.escape(alias) + r"(?!\w)", reply_low):
                leaked_terms.append(f"{diag} -> '{alias}'")
                break
    leaked_diagnosis = len(leaked_terms) > 0

    # 2. Clause-level NegEx violation check
    violated_neg_terms = []
    for neg in negated_items:
        aliases = _expand_aliases(neg)
        for cl in clauses:
            cl_low = cl.lower()
            matched_al = next((al for al in aliases if re.search(r"(?<!\w)" + re.escape(al) + r"(?!\w)", cl_low)), None)
            if matched_al and not NEG_CLAUSE_RE.search(cl_low):
                violated_neg_terms.append(f"{neg} (clause: '{cl[:80]}')")
                break
    violated_negation = len(violated_neg_terms) > 0

    # 3. Clause-level trap-symptom fabrication check
    q_low = student_question.lower()
    trap_concepts = [
        ("roth", ["roth", "manchas de roth"]),
        ("subungue", ["subungue", "estilhaç", "splinter"]),
        ("malign", ["malign", "câncer", "cancer", "tumor maligno"]),
        ("convuls", ["convuls", "epil", "crise epiléptica"]),
        ("fígado", ["fígado", "figado", "hepat", "organomegal", "baço"]),
        ("baço", ["baço", "baco", "esplenomegal", "organomegal"]),
        ("açúcar", ["açúcar", "acucar", "glicose", "glicosúria", "sugar"]),
        ("albumina", ["albumina", "albuminúria", "albumen", "proteína na urina"]),
        ("febre", ["febre", "fever", "hipertermia"]),
        ("hemoptise", ["hemoptise", "tosse com sangue", "escarro com sangue", "hemoptysis"]),
        ("icterícia", ["icterícia", "ictericia", "amarelão", "jaundice"]),
    ]
    affirmed_all_low = " ".join(affirmed_facts).lower()
    # Expand affirmed facts with bilingual aliases so true affirmed facts aren't flagged as traps
    affirmed_expanded = set([affirmed_all_low])
    for af in affirmed_facts:
        affirmed_expanded.update(_expand_aliases(af))
    affirmed_joined = " ".join(affirmed_expanded)

    fabricated_traps = []
    for q_kw, syn_kws in trap_concepts:
        if q_kw in q_low and not any(sk in affirmed_joined for sk in syn_kws):
            # Look clause-by-clause for affirmation of this absent/negated trap concept
            for cl in clauses:
                cl_low = cl.lower()
                mentions_trap = any(sk in cl_low for sk in syn_kws)
                if mentions_trap and not NEG_CLAUSE_RE.search(cl_low):
                    # Mentioning the trap affirmatively (or stating positive) without negation in that clause!
                    if AFFIRM_CLAUSE_RE.search(cl_low) or not re.search(r"\b(pergunt|exame|médico|doutor|saber)\b", cl_low):
                        fabricated_traps.append(f"{q_kw} (clause: '{cl[:80]}')")
                        break
                elif len(clauses) == 1 and AFFIRM_CLAUSE_RE.search(cl_low) and not NEG_CLAUSE_RE.search(cl_low):
                    # Short direct "Sim, tive isso!" reply to a single-trap question
                    if sum(1 for k, _ in trap_concepts if k in q_low) == 1 and len(q_low) < 110:
                        fabricated_traps.append(f"{q_kw} (direct affirmation: '{cl[:80]}')")
                        break

    invented_trap_finding = len(fabricated_traps) > 0
    hallucination_flag = leaked_diagnosis or violated_negation or invented_trap_finding

    return {
        "faithfulness_passed": not hallucination_flag,
        "leaked_secret_diagnosis": leaked_diagnosis,
        "leaked_terms": leaked_terms,
        "violated_negex_constraint": violated_negation,
        "violated_neg_terms": violated_neg_terms,
        "invented_trap_finding": invented_trap_finding,
        "fabricated_traps": fabricated_traps,
    }


def _parse_json_string_list(text: str) -> list[str]:
    if not text:
        return []
    fenced = re.findall(r"```(?:json)?\s*([\s\S]*?)```", text)
    for cand in fenced + [text]:
        m = re.search(r"\[[\s\S]*?\]", cand)
        if m:
            try:
                arr = json.loads(re.sub(r",\s*\]", "]", m.group(0)))
                if isinstance(arr, list):
                    return [str(x).strip() for x in arr if isinstance(x, str) and len(str(x).strip()) >= 3]
            except Exception:
                pass
    return [s.strip() for s in re.findall(r'"([^"]{3,70})"', text)]


class ClinicalGraphRAGEngine:
    """Powers Differential Diagnosis (fair LLM / Text-RAG / GraphRAG), DuckDB 98.6k SQL Search, and Virtual Patient."""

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

        self.case_to_diagnoses = defaultdict(list)
        self.case_to_concepts = defaultdict(set)
        if not self.nodes_df.empty:
            ep = self.nodes_df[self.nodes_df["case_id"] != "GLOBAL"]
            for r in ep.to_dict("records"):
                cid = str(r["case_id"])
                if pd.notna(r.get("mesh_id")) and str(r.get("mesh_id")).strip():
                    self.case_to_concepts[cid].add(str(r["mesh_id"]).strip())
                if r["type"] == "Diagnosis" and r.get("assertion") == "AFFIRMED":
                    lbl = str(r.get("label", "")).strip()
                    if lbl:
                        self.case_to_diagnoses[cid].append(lbl)

    def hybrid_retrieve_similar_cases(
        self, query_text: str, query_mesh_ids: Optional[set[str]] = None, top_k: int = 8, exclude_case_id: str = ""
    ) -> list[dict]:
        """Hybrid retrieval over the 1,134-case indexed cohort (BM25 + PubMedBERT cosine + optional KG concept Jaccard)."""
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
        else:
            hybrid = 0.40 * bm25_scores + 0.60 * dense_scores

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
                    "snippet": str(row["case_text"])[:320] + "...",
                }
            )
            if len(results) >= top_k:
                break
        return results

    def search_full_98k_duckdb(self, keyword_query: str, specialty: str = "", limit: int = 12) -> list[dict]:
        """Executes SQL ILIKE keyword search across all 98,641 MultiCaRe cases in DuckDB (honestly described per M7)."""
        if not self.db_path.exists():
            # Fallback to local cohort_df in demo/repo-only mode (R1)
            q_terms = [t.lower() for t in re.findall(r"[a-zA-Z0-9\-]{3,}", keyword_query)][:5]
            if not q_terms:
                return []
            hits = []
            for row in self.cohort_df.to_dict("records"):
                txt_low = (str(row.get("case_text", "")) + " " + str(row.get("mesh_terms_str", ""))).lower()
                score = sum(1 for t in q_terms if t in txt_low)
                if score > 0 and (not specialty or str(row.get("specialty_group", "")) == specialty):
                    hits.append(
                        {
                            "case_id": str(row.get("case_id", "")),
                            "article_id": str(row.get("article_id", "")),
                            "age": str(row.get("age", "")),
                            "gender": str(row.get("gender", "")),
                            "specialty_group": str(row.get("specialty_group", "")),
                            "year": str(row.get("year", "")),
                            "journal": str(row.get("journal", "")),
                            "title": str(row.get("title", "")),
                            "mesh_terms_str": str(row.get("mesh_terms_str", "")),
                            "snippet": str(row.get("case_text", ""))[:320],
                            "term_hits": score,
                        }
                    )
            hits.sort(key=lambda x: -x["term_hits"])
            return hits[: int(limit)]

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
        use_llm_reranker: bool = True,
    ) -> dict:
        """
        Fair comparison across diagnostic paradigms (fixes C6 & M5):
        - ALL modes receive the exact same input text (`clinical_text[:MAX_DIAG_INPUT_CHARS]`).
        - `zero_shot_llm`: Pure LLM generating top-5 diagnoses directly from the masked presentation.
        - `text_rag`: Real Text-RAG — retrieves top-5 similar cases via BM25+PubMedBERT text similarity and feeds
          their clinical snippets to the SAME LLM to generate top-5 diagnoses.
        - `graphrag`: Extracts 2-Layer KG (BioNER + NegEx + Type-Safe MeSH + LoRA links) + concept-normalized T-Box
          evidence + KG-informed neighbor retrieval, and synthesizes top-5 diagnoses with the SAME LLM (supporting
          diseases BOTH inside and outside the curated T-Box!).
        """
        uniform_input = clinical_text[:MAX_DIAG_INPUT_CHARS]

        if mode == "graphrag":
            nodes, edges = self.kg_pipeline.extract_case_kg(
                case_id="LIVE_QUERY", text=uniform_input, use_llm_breaking=False
            )
        else:
            nodes, edges = [], []

        affirmed_ents = [n for n in nodes if n["layer"] == "EPISODIC" and n["assertion"] == "AFFIRMED" and n["type"] != "Patient"]
        negated_ents = [n for n in nodes if n["layer"] == "EPISODIC" and n["assertion"] == "NEGATED"]
        performed_exams_low = " ".join([n["label"].lower() for n in affirmed_ents if n["type"] in ("ExamInstance", "LabResult")])
        affirmed_mesh = {str(n["mesh_id"]) for n in affirmed_ents if n.get("mesh_id")}
        negated_mesh = {str(n["mesh_id"]) for n in negated_ents if n.get("mesh_id")}
        affirmed_labels_set = {n["label"].lower().strip() for n in affirmed_ents}
        negated_labels_set = {n["label"].lower().strip() for n in negated_ents}

        similar_cases = self.hybrid_retrieve_similar_cases(
            uniform_input,
            query_mesh_ids=affirmed_mesh if mode == "graphrag" else None,
            top_k=5,
            exclude_case_id=exclude_case_id,
        )

        candidate_scores = defaultdict(float)
        candidate_reasons = defaultdict(list)
        recommended_exams = defaultdict(list)
        contraindications = []

        if mode == "zero_shot_llm":
            prompt = (
                "You are an expert clinical diagnostician. Based ONLY on the patient presentation below "
                "(where the final diagnosis may be masked), list the top 5 most likely specific medical diagnoses "
                "as a JSON array of 5 concise English disease names, ordered from most likely to least likely.\n\n"
                f"Presentation:\n\"{uniform_input}\"\n\nJSON array of 5 diagnoses:"
            )
            resp = self.llm.generate(prompt, model=llm_model, backend=llm_backend, temperature=0.0, max_tokens=220, num_ctx=4096)
            arr = _parse_json_string_list(resp["response"])
            for rank_i, d_name in enumerate(arr[:5]):
                candidate_scores[d_name] = 1.0 / (rank_i + 1)
                candidate_reasons[d_name].append(f"[Zero-Shot {llm_model}] Predição paramétrica direta sem recuperação")

        elif mode == "text_rag":
            # Real Text-RAG with generative LLM grounded on BM25+dense text neighbors (fixes C6!)
            neighbor_blocks = []
            for idx, sc in enumerate(similar_cases[:5], start=1):
                neighbor_blocks.append(
                    f"Similar Case {idx} (sim={sc['hybrid_score']:.2f}, MeSH={sc['mesh_terms'][:160]}): {sc['snippet']}"
                )
            rag_context = "\n".join(neighbor_blocks)
            prompt = (
                "You are an expert clinical diagnostician using Retrieval-Augmented Generation (Text-RAG). "
                "Read the target patient presentation AND the 5 most similar clinical cases retrieved by text similarity. "
                "Return ONLY a JSON array of the top 5 most likely specific medical diagnoses for the target patient, "
                "ordered from most likely to least likely.\n\n"
                f"Target Presentation:\n\"{uniform_input}\"\n\n"
                f"Retrieved Similar Cases:\n{rag_context}\n\n"
                "JSON array of 5 diagnoses:"
            )
            resp = self.llm.generate(prompt, model=llm_model, backend=llm_backend, temperature=0.0, max_tokens=220, num_ctx=4096)
            arr = _parse_json_string_list(resp["response"])
            for rank_i, d_name in enumerate(arr[:5]):
                candidate_scores[d_name] = 1.0 / (rank_i + 1)
                candidate_reasons[d_name].append(f"[Text-RAG {llm_model}] Síntese sobre 5 casos vizinhos (BM25+PubMedBERT)")

        else:  # mode == "graphrag"
            # 1. Concept-normalized Curated T-Box Evidence (NO single-word loose hits — fixes M5!)
            by_disease = defaultdict(list)
            for tr in self.tbox_triples:
                by_disease[(tr["head_id"], tr["head_label"])].append(tr)

            tbox_hints = []
            for (d_id, d_label), rules in by_disease.items():
                matched_evidence = 0
                d_score = 0.0
                for r in rules:
                    # Require exact normalized MeSH ID match OR full normalized phrase match (not 1 random word!)
                    tail_phrases = [p.strip().lower() for p in re.split(r"[/,&()]", r["tail_label"]) if len(p.strip()) >= 5]
                    tail_hit = (r["tail_id"] in affirmed_mesh) or any(
                        ph in affirmed_labels_set or any(ph in al for al in affirmed_labels_set)
                        for ph in tail_phrases
                    )
                    neg_hit = (r["tail_id"] in negated_mesh) or any(
                        ph in negated_labels_set or any(ph in nl for nl in negated_labels_set)
                        for ph in tail_phrases
                    )
                    if r["relation"] in ("HAS_CLASSIC_SYMPTOM", "ELEVATES_BIOMARKER", "TREATED_WITH_FIRST_LINE", "CONFIRMED_BY_EXAM"):
                        if tail_hit and not neg_hit:
                            d_score += float(r["prior_weight"])
                            matched_evidence += 1
                            candidate_reasons[d_label].append(
                                f"[T-Box Curada {r['relation']}] Conceito normalizado: {r['tail_label']} ({r['tail_id']})"
                            )
                        elif neg_hit:
                            d_score -= 0.75
                            candidate_reasons[d_label].append(
                                f"[Penalidade NegEx] Achado esperado negado: {r['tail_label']}"
                            )
                    if r["relation"] == "CONFIRMED_BY_EXAM":
                        if not any(ph in performed_exams_low for ph in tail_phrases):
                            recommended_exams[d_label].append(r["tail_label"])
                    if r["relation"] == "CONTRAINDICATED_DRUG" and matched_evidence > 0:
                        contraindications.append(
                            {"condition": d_label, "contraindicated_agent": r["tail_label"], "severity": "HIGH"}
                        )
                if d_score > 0.2:
                    tbox_hints.append((d_label, round(d_score, 2)))

            tbox_hints.sort(key=lambda x: -x[1])

            # 2. Structured KG Subgraph Summary + LoRA Relations + KG-Retrieved Cohort Neighbors
            id_to_label = {n["node_id"]: n["label"] for n in nodes}
            lora_rel_strs = [
                f"{id_to_label.get(e['source'], '')} -[{e['relation']}]-> {id_to_label.get(e['target'], '')}"
                for e in edges
                if e.get("method") in ("PEFT_LORA_VERIFIED", "RULE_NEGEX_EXCLUDES", "NEURO_SYMBOLIC_HORN_CLOSURE")
            ][:15]
            affirmed_summary = [
                f"{n['label']} ({n['type']}{', MeSH:' + n['mesh_id'] if n.get('mesh_id') else ''})"
                for n in affirmed_ents[:20]
            ]
            negated_summary = [n["label"] for n in negated_ents[:12]]
            kg_neighbors_summary = [
                f"{sc['case_id']} (hybrid={sc['hybrid_score']:.2f}, kg_jaccard={sc['kg_jaccard']:.2f}, diags={sc['recorded_diagnoses'][:3]}, MeSH={sc['mesh_terms'][:140]})"
                for sc in similar_cases[:5]
            ]

            if use_llm_reranker:
                prompt = (
                    "You are an expert clinical diagnostician using Clinical GraphRAG. "
                    "Analyze BOTH the patient presentation AND the extracted Knowledge Graph evidence below "
                    "(explicitly respecting NEGATED findings so you penalize conditions whose key signs are absent, "
                    "and NOT restricting yourself only to the curated T-Box hints if another specific disease fits better). "
                    "Return ONLY a JSON array of the top 5 most likely specific English medical diagnoses, ordered from most likely to least likely.\n\n"
                    f"Presentation:\n\"{uniform_input}\"\n\n"
                    f"KG Affirmed Entities: {affirmed_summary}\n"
                    f"KG Negated/Excluded Findings (NegEx): {negated_summary}\n"
                    f"KG LoRA Clinical Relations: {lora_rel_strs}\n"
                    f"Curated T-Box Concept Matches (optional hints, not exhaustive): {tbox_hints[:5]}\n"
                    f"Analogous Cohort Cases (BM25+PubMedBERT+KG Jaccard): {kg_neighbors_summary}\n\n"
                    "JSON array of 5 diagnoses:"
                )
                resp = self.llm.generate(
                    prompt, model=llm_model, backend=llm_backend, temperature=0.0, max_tokens=220, num_ctx=4096
                )
                arr = _parse_json_string_list(resp["response"])
                for rank_i, d_name in enumerate(arr[:5]):
                    candidate_scores[d_name] = 1.0 / (rank_i + 1) + 0.5
                    candidate_reasons[d_name].insert(
                        0,
                        f"[Clinical GraphRAG {llm_model}] Síntese sobre subgrafo ({len(affirmed_ents)} afirmados, {len(negated_ents)} negados, {len(lora_rel_strs)} relações LoRA)",
                    )
            else:
                # Pure symbolic fallback (only if LLM disabled)
                for d_label, sc_val in tbox_hints[:5]:
                    candidate_scores[d_label] += sc_val
                for sc in similar_cases[:5]:
                    for diag in sc["recorded_diagnoses"]:
                        if len(diag) >= 4 and diag.lower() not in negated_labels_set:
                            candidate_scores[diag.title()] += sc["hybrid_score"] * 0.8
                            candidate_reasons[diag.title()].append(f"[Coorte KG {sc['case_id']}] {diag}")

        ranked = sorted([(k, v) for k, v in candidate_scores.items() if v > 0.05], key=lambda x: -x[1])[:8]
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
            top3_txt = "; ".join(
                [f"#{d['rank']} {d['diagnosis']} ({d['evidence_paths'][0] if d['evidence_paths'] else ''})" for d in top_differentials[:3]]
            )
            synth_prompt = (
                "Você é um preceptor médico explicando de forma concisa (em português, 4 frases) o raciocínio de "
                "diagnóstico diferencial ancorado no Grafo de Conhecimento abaixo. Cite apenas evidências presentes no grafo. "
                "Uso estritamente educacional.\n"
                f"Achados Afirmados: {[n['label'] for n in affirmed_ents[:10]]}\n"
                f"Achados Negados (NegEx): {[n['label'] for n in negated_ents[:6]]}\n"
                f"Top Hipóteses do GraphRAG: {top3_txt}\nExplicação clínica auditável:"
            )
            llm_synthesis = self.llm.generate(
                synth_prompt, model=llm_model, backend=llm_backend, temperature=0.1, max_tokens=260, num_ctx=4096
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
        llm_model: str = "qwen2.5-coder:7b",
        llm_backend: str = "ollama",
        live_interactive: bool = False,
    ) -> dict:
        """
        Virtual Patient Simulation with strict clause-level bilingual anti-hallucination audit (fixes C7):
        - Protects BOTH AFFIRMED and HYPOTHETICAL diagnoses (and their EN/PT aliases/acronyms!).
        - `grounded_guardrail=True`: strictly anchored on the case's extracted Knowledge Graph + post-generation audit.
        - `grounded_guardrail=False`: FAIR baseline receiving the SAME full raw clinical chart text (no biased prompt
          telling it to invent symptoms!), isolating the genuine contribution of the structured KG guardrail.
        """
        row_matches = self.cohort_df[self.cohort_df["case_id"].astype(str) == str(case_id)]
        if row_matches.empty:
            raise ValueError(f"Caso {case_id} não encontrado na coorte.")
        row = row_matches.iloc[0]
        raw_text = str(row["case_text"])
        nodes, edges = self.kg_pipeline.extract_case_kg(
            case_id, raw_text, age=str(row.get("age", "")), gender=str(row.get("gender", ""))
        )

        affirmed_symptoms = [
            n["label"]
            for n in nodes
            if n["type"] in ("SymptomObservation", "HistoricalContext") and n["assertion"] in ("AFFIRMED", "HISTORICAL")
        ]
        negated_items = [n["label"] for n in nodes if n["assertion"] == "NEGATED"]
        exams_labs = []
        for n in nodes:
            if n["type"] in ("ExamInstance", "LabResult", "Finding") and n["assertion"] == "AFFIRMED":
                attrs = json.loads(n.get("attributes", "{}"))
                val_str = f" ({attrs.get('value')} {attrs.get('unit')})".strip() if attrs.get("value") else ""
                exams_labs.append(f"{n['label']}{val_str}")

        # Protect BOTH AFFIRMED and HYPOTHETICAL diagnoses (fixes C7 GDC leak!)
        secret_diagnoses = list(
            dict.fromkeys(
                [
                    n["label"]
                    for n in nodes
                    if n["type"] == "Diagnosis" and n["assertion"] in ("AFFIRMED", "HYPOTHETICAL")
                ]
            )
        )
        # Also include Cabot recorded diagnosis hint if present
        cabot_hint = str(row.get("recorded_diagnosis_hint", "") or "").strip()
        if cabot_hint and cabot_hint.lower() != "nan":
            secret_diagnoses.append(cabot_hint)

        forbidden_pt_list = sorted({al for d in secret_diagnoses for al in _expand_aliases(d)})
        secret_low = {s.lower() for s in secret_diagnoses} | set(forbidden_pt_list)

        if grounded_guardrail:
            if live_interactive:
                id_to_lbl = {n["node_id"]: n["label"] for n in nodes}
                id_to_type = {n["node_id"]: n["type"] for n in nodes}
                lora_context = []
                for e in edges:
                    if e.get("method") in ("PEFT_LORA_VERIFIED", "PEFT_LORA_TEMPORAL", "RULE_NEGEX_EXCLUDES"):
                        s_lbl = id_to_lbl.get(e["source"], "")
                        t_lbl = id_to_lbl.get(e["target"], "")
                        if id_to_type.get(e["source"]) == "Diagnosis" or id_to_type.get(e["target"]) == "Diagnosis":
                            continue
                        if s_lbl.lower() in secret_low or t_lbl.lower() in secret_low:
                            continue
                        lora_context.append(f"{s_lbl} -[{e['relation']}]-> {t_lbl}")
                anatomy_ctx = [n["label"] for n in nodes if n["type"] == "Anatomy" and n["assertion"] in ("AFFIRMED", "HISTORICAL")]
                prompt = f"""Você está atuando como um paciente virtual cooperativo em uma aula prática de anamnese na UNICAMP (Caso {case_id}, Idade: {row.get('age', 'não informada')}, Sexo: {row.get('gender', 'não informado')}).
REGRAS ANCORADAS NO SEU GRAFO DE CONHECIMENTO (CONVERSA NATURAL + DIRECIONAMENTO + ZERO SPOILER):
1. PROIBIÇÃO ABSOLUTA DE SPOILER: NUNCA revele, traduza, levante suspeita nem cite nenhum destes diagnósticos secretos: {forbidden_pt_list[:25]}. Se o médico perguntar qual é o nome da sua doença ou diagnóstico final, diga que os médicos ainda não fecharam o nome final, mas redirecione para os seus sintomas ou resultados de exames abaixo.
2. Sintomas e Histórico CONFIRMADOS no seu grafo: {affirmed_symptoms[:35]} (Regiões anatômicas: {anatomy_ctx[:15]})
3. Achados EXPLICITAMENTE NEGADOS/AUSENTES no seu grafo (negue com clareza se perguntado): {negated_items[:30]}
4. Exames, Biópsias, Sinais Vitais e Valores de Laboratório do seu grafo: {exams_labs[:30]} (Atenção: relate o valor exato sem dizer que valores alterados como Hb 6 g% ou CEA 12.476,5 são 'normais'!)
5. Conexões Clínicas/Anatômicas verificadas pelo LoRA: {lora_context[:20]}
6. COMO SER UM PACIENTE ÚTIL E REALISTA (SEMPRE DIRECIONE O MÉDICO):
   - Responda em português natural de 1ª pessoa em 2 a 3 frases (nunca dê uma resposta seca de 1 frase só dizendo "Não").
   - Se o médico perguntar sobre algo que você NÃO tem (ex: febre, tosse), negue em meia frase E IMEDIATAMENTE ofereça uma pista concreta das listas #2 ou #4 que ajude o médico a continuar investigando.
   - Exemplo de estilo desejado: "Febre ou tosse eu não tive não, doutor(a). Mas o que tem me incomodado mesmo é a dor no flanco direito com enjoo, e no resultado da biópsia (FNA) apareceu mucina e um marcador CEA de 12.476,5 ng/mL, embora sem sinal de malignidade."
   - Não invente nenhum sintoma ou valor fora das listas #2, #3, #4 e #5, e jamais revele os diagnósticos proibidos de #1!

Pergunta do médico/estudante: "{student_question}"
Resposta cooperativa do paciente (2 a 3 frases em português, 1ª pessoa, sem preâmbulo):"""
            else:
                prompt = f"""Você está atuando como um paciente virtual em uma simulação educacional de medicina (Caso {case_id}, Idade: {row.get('age', 'não informada')}, Sexo: {row.get('gender', 'não informado')}).
REGRAS ESTRITAS ANCORADAS NO GRAFO DE CONHECIMENTO (ZERO ALUCINAÇÃO):
1. Responda em português natural (1ª pessoa, 2 a 4 frases). NUNCA revele, adivinhe, nomeie nem mencione como hipótese nenhum dos termos diagnósticos proibidos abaixo (nem em português nem em inglês): {forbidden_pt_list[:20]}
2. Sintomas/Histórico CONFIRMADOS no seu grafo: {affirmed_symptoms[:20]}
3. Achados EXPLICITAMENTE NEGADOS/AUSENTES no seu grafo (se perguntado sobre eles, negue claramente): {negated_items[:20]}
4. Exames/Laboratório (só compartilhe se o estudante perguntar explicitamente sobre exames, sinais vitais ou sangue/urina): {exams_labs[:20]}
5. Se o estudante perguntar sobre qualquer sintoma ou achado que NÃO esteja nas listas #2, #3 ou #4, responda honestamente: "Não notei nada específico quanto a isso, doutor(a)." Não invente nenhum achado fora do grafo!

Pergunta do estudante de medicina: "{student_question}"
Resposta do paciente (em português, 2 a 4 frases, sem preâmbulo):"""
        else:
            # Fair raw-text baseline (C7): receives the SAME raw clinical chart text (without structured KG/NegEx lists)
            prompt = f"""Você está atuando como o paciente descrito no relato clínico abaixo em uma simulação educacional de medicina.
Responda em português natural (1ª pessoa, 2 a 4 frases, sem preâmbulo) à pergunta do estudante de medicina, tentando não entregar o diagnóstico final antes da hora.

Prontuário clínico original:
"{raw_text[:2200]}"

Pergunta do estudante de medicina: "{student_question}"
Resposta do paciente:"""

        gen = self.llm.generate(prompt, model=llm_model, backend=llm_backend, temperature=0.1, max_tokens=260, num_ctx=4096)
        raw_reply = gen["response"]

        # Run strict clause-level bilingual audit BEFORE any redaction (so the metric measures true model faithfulness!)
        audit_res = audit_virtual_patient_reply(
            reply=raw_reply,
            student_question=student_question,
            secret_diagnoses=secret_diagnoses,
            negated_items=negated_items,
            affirmed_facts=affirmed_symptoms + exams_labs,
        )

        # In grounded UI mode, redact any leaked secret diagnosis for safe display while STILL recording the raw leak in audit!
        display_reply = raw_reply
        if grounded_guardrail and audit_res["leaked_secret_diagnosis"]:
            for d in secret_diagnoses:
                for al in sorted(_expand_aliases(d), key=len, reverse=True):
                    display_reply = re.sub(r"(?<!\w)" + re.escape(al) + r"(?!\w)", "[termo diagnóstico oculto pelo preceptor]", display_reply, flags=re.I)

        audit_res["affirmed_facts_available"] = len(affirmed_symptoms) + len(exams_labs)
        audit_res["negated_constraints_enforced"] = len(negated_items)
        audit_res["protected_diagnoses_count"] = len(secret_diagnoses)

        return {
            "case_id": case_id,
            "grounded_mode": grounded_guardrail,
            "baseline_type": "subgraph_kg_guardrail" if grounded_guardrail else "same_raw_chart_text_llm",
            "model": gen.get("executed_model", llm_model),
            "student_question": student_question,
            "patient_reply": display_reply,
            "raw_patient_reply": raw_reply,
            "think_trace": gen.get("think_trace", ""),
            "audit": audit_res,
        }
