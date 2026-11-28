"""
neuro_symbolic_kg_p3.py — Construtor do Grafo de Conhecimento Clínico de 3ª Geração (P1 + P2 + P3).
Integra:
1. Camada Encoder Biomédica (`d4data/biomedical-ner-all` + Asserção NegEx/Barreira + Grounding Contrastivo `PubMedBERT`)
2. Decomposição Atômica (`Breaking Sentences`: extração estruturada por LLM 7B/8B/9B ou parser atômico rápido em lote)
3. Predição Relacional Intra-Sentencial via nosso adaptador **PEFT / LoRA** treinado no MACCROBAT2020
4. Restrição de Plausibilidade Ontológica + Filtro de Fidelidade + Fechamento de Triângulos Clínicos (herdado e expandido do P2)
5. Arquitetura em 2 Camadas (Episódica A-Box + Canônica MeSH/PrimeKG T-Box + DAG Temporal `PRECEDES`)
"""

import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Optional

import pandas as pd

from project3.src.breaking_sentences_llm import (
    UnifiedLLMClient,
    build_breaking_prompt,
    parse_json_array_from_llm,
)
from project3.src.encoder_ner_linker import BiomedicalEncoderExtractor
from project3.src.lora_trainer_re import LoRAClinicalRelationPredictor

PROJ3_DIR = Path(__file__).resolve().parent.parent
TBOX_PATH = PROJ3_DIR / "data" / "external" / "canonical_biomedical_tbox.json"

# Tabela de plausibilidade ontológica inspirada no `to-kg` do Prof. Santanchè (evita arestas absurdas!)
PLAUSIBLE_RELATIONS_BY_PAIR = {
    ("ExamInstance", "Diagnosis"): {"REVEALS", "EXCLUDES", "SUPPORTS"},
    ("ExamInstance", "Finding"): {"REVEALS", "EXCLUDES", "SUPPORTS"},
    ("ExamInstance", "SymptomObservation"): {"REVEALS", "EXCLUDES", "SUPPORTS"},
    ("ExamInstance", "LabResult"): {"HAS_RESULT_OR_QUALIFIER", "REVEALS"},
    ("LabResult", "Diagnosis"): {"SUPPORTS", "REVEALS", "EXCLUDES"},
    ("SymptomObservation", "Diagnosis"): {"SUPPORTS"},
    ("Finding", "Diagnosis"): {"SUPPORTS", "REVEALS"},
    ("DrugAdministration", "Diagnosis"): {"TARGETS", "TREATED_WITH"},
    ("DrugAdministration", "SymptomObservation"): {"TARGETS", "TREATED_WITH"},
    ("ProcedureInstance", "Diagnosis"): {"TARGETS", "TREATED_WITH"},
    ("ProcedureInstance", "Finding"): {"TARGETS", "TREATED_WITH"},
    ("Diagnosis", "Anatomy"): {"LOCATED_IN"},
    ("SymptomObservation", "Anatomy"): {"LOCATED_IN"},
    ("Finding", "Anatomy"): {"LOCATED_IN"},
    ("ExamInstance", "Anatomy"): {"LOCATED_IN"},
    ("ProcedureInstance", "Anatomy"): {"LOCATED_IN"},
}

QUANT_ATOMIC_REGEX = re.compile(
    r"\b([A-Za-z][A-Za-z0-9\-\s\(\)/]{2,38}?)\s*(?:was|were|of|at|:|=)?\s*"
    r"(\d+(?:[.,]\d+)?(?:\s*(?:/|x|×)\s*\d+(?:[.,]\d+)?){0,2})\s*"
    r"(mg/dL|mg/dl|ng/ml|ng/mL|iu/ml|IU/mL|mm/h|mmHg|mm\s*Hg|/mm3|g%|%|mg/Kg|mg/kg|mg\s*OD|mg\s*BID|mg|cm|mm|bpm|/min|/m|C|°C)\b"
)


class NeuroSymbolicKGPipelineP3:
    """Builds the unified 2-Layer P3 Knowledge Graph with Encoder + LoRA + Breaking Sentences + T-Box."""

    def __init__(
        self,
        encoder: Optional[BiomedicalEncoderExtractor] = None,
        lora_re: Optional[LoRAClinicalRelationPredictor] = None,
        llm_client: Optional[UnifiedLLMClient] = None,
    ):
        self.encoder = encoder or BiomedicalEncoderExtractor()
        self.lora_re = lora_re or LoRAClinicalRelationPredictor()
        self.llm_client = llm_client or UnifiedLLMClient()
        self.tbox = json.loads(TBOX_PATH.read_text(encoding="utf-8"))
        self.tbox_triples = self.tbox.get("canonical_triples", [])

    def _atomic_decompose_dense_sentences(
        self,
        case_id: str,
        sentences: list[dict],
        use_llm_breaking: bool = False,
        llm_model: str = "qwen2.5-coder:7b",
        llm_backend: str = "ollama",
    ) -> list[dict]:
        """Applies Breaking Sentences (via LLM on complex multi-value sentences, or fast pattern fallback for 1,000-case batch)."""
        atomic_nodes = []
        for s in sentences:
            txt = s["text"].strip()
            # Trigger Breaking Sentences when >= 2 numeric units/dosages appear in one sentence
            unit_hits = QUANT_ATOMIC_REGEX.findall(txt)
            if len(unit_hits) < 2:
                continue

            items = []
            if use_llm_breaking:
                try:
                    prompt = build_breaking_prompt(txt, strategy="cot")
                    resp = self.llm_client.generate(
                        prompt, model=llm_model, backend=llm_backend, temperature=0.0, max_tokens=550
                    )
                    items = parse_json_array_from_llm(resp["response"])
                except Exception:
                    items = []

            if not items:
                for name_raw, val_raw, unit_raw in unit_hits:
                    clean_name = re.sub(
                        r"^(?:and|with|as well as|showed|revealed|an?|elevated|normal|the)\s+",
                        "",
                        name_raw.strip(),
                        flags=re.I,
                    ).strip(" ,;-")
                    if len(clean_name) < 2:
                        continue
                    ntype = (
                        "DrugAdministration"
                        if re.search(r"mg(?:\s*OD|\s*BID|/Kg|/kg)?$", unit_raw, re.I)
                        else "LabResult"
                    )
                    items.append(
                        {
                            "entity": clean_name,
                            "type": ntype,
                            "value": val_raw.strip(),
                            "unit": unit_raw.strip(),
                            "assertion": "AFFIRMED",
                        }
                    )

            for it in items:
                ent_name = str(it.get("entity", "")).strip()
                if not ent_name or len(ent_name) < 2:
                    continue
                atomic_nodes.append(
                    {
                        "case_id": case_id,
                        "sent_idx": s["sent_idx"],
                        "sentence": txt,
                        "start": s["start"],
                        "end": s["end"],
                        "rel_start": 0,
                        "rel_end": min(len(txt), len(ent_name)),
                        "text": ent_name,
                        "native_ner_label": "BreakingSentences_Atomic",
                        "type": it.get("type") if it.get("type") in (
                            "LabResult", "DrugAdministration", "Finding", "SymptomObservation", "Diagnosis", "ProcedureInstance"
                        ) else "LabResult",
                        "ner_confidence": 0.94,
                        "assertion": it.get("assertion", "AFFIRMED"),
                        "assertion_trigger": "",
                        "value": str(it.get("value", "")),
                        "unit": str(it.get("unit", "")),
                        "discovery_method": "LLM_BREAKING_SENTENCES" if use_llm_breaking else "HYBRID_BREAKING_SENTENCES",
                        "mesh_id": "",
                        "canonical_label": ent_name.title(),
                        "grounding_score": 0.85,
                        "grounding_method": "ATOMIC_QUANT",
                    }
                )
        return atomic_nodes

    def extract_case_kg(
        self,
        case_id: str,
        text: str,
        age: str = "",
        gender: str = "",
        use_llm_breaking: bool = False,
        llm_model: str = "qwen2.5-coder:7b",
        llm_backend: str = "ollama",
        lora_threshold: float = 0.42,
    ) -> tuple[list[dict], list[dict]]:
        """Extracts complete 2-Layer KG (nodes, edges) for a single clinical case."""
        sentences = self.encoder.split_sentences(text)
        enc_entities = self.encoder.extract_case_entities(case_id, text, include_diachronic_scan=True)
        atomic_entities = self._atomic_decompose_dense_sentences(
            case_id, sentences, use_llm_breaking=use_llm_breaking, llm_model=llm_model, llm_backend=llm_backend
        )

        # Deduplicate atomic vs encoder entities within the same sentence
        merged_ents = list(enc_entities)
        for at in atomic_entities:
            at_low = at["text"].lower()
            duplicate = False
            for ex in merged_ents:
                if ex["sent_idx"] == at["sent_idx"] and (
                    at_low in ex["text"].lower() or ex["text"].lower() in at_low
                ):
                    ex["value"] = at.get("value", "")
                    ex["unit"] = at.get("unit", "")
                    ex["discovery_method"] = at["discovery_method"]
                    duplicate = True
                    break
            if not duplicate:
                merged_ents.append(at)

        nodes = []
        edges = []
        canonical_seen = {}

        pat_id = f"{case_id}_PAT"
        nodes.append(
            {
                "node_id": pat_id,
                "case_id": case_id,
                "layer": "EPISODIC",
                "type": "Patient",
                "label": f"Patient ({case_id})",
                "assertion": "AFFIRMED",
                "sent_idx": 0,
                "discovery_method": "CASE_ROOT",
                "mesh_id": "",
                "confidence": 1.0,
                "attributes": json.dumps({"age": str(age), "gender": str(gender)}),
            }
        )

        # Assign unique episodic node IDs (excluding standalone qualifiers/anchors after attaching)
        sent_to_episodic = defaultdict(list)
        prev_event_node_id = None
        prev_sent_idx = -1

        for idx, ent in enumerate(merged_ents, start=1):
            if ent["type"] in ("Qualifier", "TemporalAnchor"):
                continue
            nid = f"{case_id}_N{idx:03d}"
            ent["node_id"] = nid
            nodes.append(
                {
                    "node_id": nid,
                    "case_id": case_id,
                    "layer": "EPISODIC",
                    "type": ent["type"],
                    "label": ent["text"],
                    "assertion": ent["assertion"],
                    "sent_idx": ent["sent_idx"],
                    "discovery_method": ent["discovery_method"],
                    "mesh_id": ent.get("mesh_id", ""),
                    "confidence": ent["ner_confidence"],
                    "attributes": json.dumps(
                        {
                            "sentence": ent["sentence"],
                            "value": ent.get("value", ""),
                            "unit": ent.get("unit", ""),
                            "assertion_trigger": ent.get("assertion_trigger", ""),
                            "canonical_label": ent.get("canonical_label", ""),
                            "grounding_score": ent.get("grounding_score", 0.0),
                            "grounding_method": ent.get("grounding_method", ""),
                        }
                    ),
                }
            )
            sent_to_episodic[ent["sent_idx"]].append(ent)

            # Patient -> Episodic Clinical Event Edge
            if ent["assertion"] == "NEGATED":
                p_rel = "DENIES_OR_ABSENT"
            elif ent["assertion"] == "HISTORICAL" or ent["type"] == "HistoricalContext":
                p_rel = "HAS_HISTORY"
            elif ent["type"] == "SymptomObservation":
                p_rel = "PRESENTS_WITH"
            elif ent["type"] in ("ExamInstance", "LabResult"):
                p_rel = "UNDERWENT_TEST"
            elif ent["type"] == "Diagnosis":
                p_rel = "DIAGNOSED_WITH"
            elif ent["type"] in ("DrugAdministration", "ProcedureInstance"):
                p_rel = "TREATED_WITH"
            else:
                p_rel = "ASSOCIATED_WITH"

            if ent["type"] != "Anatomy":
                edges.append(
                    {
                        "source": pat_id,
                        "target": nid,
                        "case_id": case_id,
                        "relation": p_rel,
                        "layer": "EPISODIC",
                        "confidence": ent["ner_confidence"],
                        "method": ent["discovery_method"],
                        "evidence": ent["sentence"][:200],
                    }
                )

                # Temporal DAG Edge (TimeML longitudinal progression across sentences)
                if prev_event_node_id is not None and ent["sent_idx"] > prev_sent_idx:
                    edges.append(
                        {
                            "source": prev_event_node_id,
                            "target": nid,
                            "case_id": case_id,
                            "relation": "PRECEDES",
                            "layer": "TEMPORAL_DAG",
                            "confidence": 0.95,
                            "method": "TIMEML_SENTENCE_DAG",
                            "evidence": f"S{prev_sent_idx} -> S{ent['sent_idx']}",
                        }
                    )
                if ent["sent_idx"] > prev_sent_idx:
                    prev_event_node_id = nid
                    prev_sent_idx = ent["sent_idx"]

            # Canonical T-Box Grounding Edge (INSTANCE_OF)
            mesh_id = ent.get("mesh_id", "")
            if mesh_id:
                c_nid = f"CONCEPT_MESH_{mesh_id}"
                if c_nid not in canonical_seen:
                    canonical_seen[c_nid] = {
                        "node_id": c_nid,
                        "case_id": "GLOBAL",
                        "layer": "CANONICAL_TBOX",
                        "type": "CanonicalConcept",
                        "label": ent.get("canonical_label") or ent["text"],
                        "assertion": "CANONICAL",
                        "sent_idx": -1,
                        "discovery_method": ent.get("grounding_method", "PUBMEDBERT_CONTRASTIVE"),
                        "mesh_id": mesh_id,
                        "confidence": ent.get("grounding_score", 1.0),
                        "attributes": json.dumps({"mesh_id": mesh_id}),
                    }
                edges.append(
                    {
                        "source": nid,
                        "target": c_nid,
                        "case_id": case_id,
                        "relation": "INSTANCE_OF",
                        "layer": "ONTOLOGICAL_BRIDGE",
                        "confidence": ent.get("grounding_score", 1.0),
                        "method": ent.get("grounding_method", "PUBMEDBERT_CONTRASTIVE"),
                        "evidence": ent["text"],
                    }
                )

        nodes.extend(canonical_seen.values())

        # Intra-Sentence Relation Candidate Generation + PEFT/LoRA Scoring + Ontological Plausibility Guardrail
        lora_candidates = []
        for s_idx, ents_in_s in sent_to_episodic.items():
            if len(ents_in_s) < 2:
                continue
            s_txt = ents_in_s[0]["sentence"]
            for i in range(len(ents_in_s)):
                for j in range(i + 1, len(ents_in_s)):
                    e1, e2 = ents_in_s[i], ents_in_s[j]
                    if e1["node_id"] == e2["node_id"]:
                        continue
                    # Check forward or reverse ontological plausibility
                    plaus_fwd = PLAUSIBLE_RELATIONS_BY_PAIR.get((e1["type"], e2["type"]))
                    plaus_rev = PLAUSIBLE_RELATIONS_BY_PAIR.get((e2["type"], e1["type"]))
                    if plaus_fwd:
                        src_e, dst_e, allowed = e1, e2, plaus_fwd
                    elif plaus_rev:
                        src_e, dst_e, allowed = e2, e1, plaus_rev
                    else:
                        continue

                    # Build exact sentence-bounded marked input (fixes P2 Slide 19!)
                    marked = s_txt
                    if src_e["text"] in marked and dst_e["text"] in marked and src_e["text"] != dst_e["text"]:
                        marked = marked.replace(src_e["text"], f"[E1] ({src_e['type']}) {src_e['text']} [/E1]", 1)
                        marked = marked.replace(dst_e["text"], f"[E2] ({dst_e['type']}) {dst_e['text']} [/E2]", 1)
                    else:
                        marked = f"[E1] ({src_e['type']}) {src_e['text']} [/E1] and [E2] ({dst_e['type']}) {dst_e['text']} [/E2] in: {s_txt}"

                    lora_candidates.append(
                        {
                            "src_id": src_e["node_id"],
                            "dst_id": dst_e["node_id"],
                            "dst_assertion": dst_e["assertion"],
                            "allowed": allowed,
                            "typed_marked_sentence": marked,
                            "sentence": s_txt,
                        }
                    )

        scored_pairs = self.lora_re.predict_pairs(lora_candidates[:20])
        existing_pairs = set()
        for sp in scored_pairs:
            probs = sp.get("prob_distribution", {})
            # Stage-1 Human-Trained Clinical Link Verifier (MACCROBAT LoRA)
            link_prob = (
                1.0 - float(probs.get("NONE", 0.0))
                if "NONE" in probs
                else float(sp["relation_confidence"])
            )
            is_neg_excl = sp["dst_assertion"] == "NEGATED" and "EXCLUDES" in sp["allowed"]
            if link_prob < lora_threshold and not is_neg_excl:
                continue

            # Stage-2 Ontological & Lexical-Assertion Typing over plausible schema relations
            allowed = sp["allowed"]
            sent_low = sp["sentence"].lower()
            if is_neg_excl:
                pred_rel = "EXCLUDES"
                conf = max(link_prob, 0.86)
            elif len(allowed) == 1:
                pred_rel = next(iter(allowed))
                conf = link_prob
            elif "REVEALS" in allowed and re.search(
                r"\b(?:reveal|show|demonstrat|detect|found|indicat|confirm|consistent|suggest)", sent_low
            ):
                pred_rel = "REVEALS"
                conf = link_prob
            elif "TREATED_WITH" in allowed and re.search(
                r"\b(?:treat|administ|given|started\s+on|prescrib|manag|receiv)", sent_low
            ):
                pred_rel = "TREATED_WITH"
                conf = link_prob
            elif "TARGETS" in allowed:
                pred_rel = "TARGETS"
                conf = link_prob
            elif "HAS_RESULT_OR_QUALIFIER" in allowed:
                pred_rel = "HAS_RESULT_OR_QUALIFIER"
                conf = link_prob
            elif "SUPPORTS" in allowed:
                pred_rel = "SUPPORTS"
                conf = link_prob
            else:
                pred_rel = sorted(allowed)[0]
                conf = link_prob

            if (sp["src_id"], sp["dst_id"]) not in existing_pairs:
                existing_pairs.add((sp["src_id"], sp["dst_id"]))
                edges.append(
                    {
                        "source": sp["src_id"],
                        "target": sp["dst_id"],
                        "case_id": case_id,
                        "relation": pred_rel,
                        "layer": "EPISODIC_RELATIONAL",
                        "confidence": round(float(conf), 4),
                        "method": "PEFT_LORA_LINK_PLUS_ONTOLOGY",
                        "evidence": sp["sentence"][:200],
                    }
                )

        # Collective Horn-Clause Triangle Closure (Neuro-Symbolic Reasoning inherited from P2!)
        out_by_src = defaultdict(list)
        for ed in list(edges):
            out_by_src[ed["source"]].append(ed)
        for mid_ed in list(edges):
            if mid_ed["relation"] == "REVEALS":
                for nxt_ed in out_by_src.get(mid_ed["target"], []):
                    if nxt_ed["relation"] == "SUPPORTS" and (mid_ed["source"], nxt_ed["target"]) not in existing_pairs:
                        existing_pairs.add((mid_ed["source"], nxt_ed["target"]))
                        edges.append(
                            {
                                "source": mid_ed["source"],
                                "target": nxt_ed["target"],
                                "case_id": case_id,
                                "relation": "CONFIRMS",
                                "layer": "HORN_TRIANGLE_CLOSURE",
                                "confidence": round(min(0.99, (mid_ed["confidence"] + nxt_ed["confidence"]) / 2 * 1.1), 4),
                                "method": "NEURO_SYMBOLIC_HORN_CLOSURE",
                                "evidence": "Horn Rule: Exam REVEALS Finding ∧ Finding SUPPORTS Diagnosis => Exam CONFIRMS Diagnosis",
                            }
                        )

        return nodes, edges

    def build_cohort_kg_tables(
        self, cases_df: pd.DataFrame, use_llm_breaking_on_first_n: int = 0, llm_model: str = "qwen2.5-coder:7b"
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        all_nodes = []
        all_edges = []
        seen_global_nodes = {}

        for idx, row in enumerate(cases_df.to_dict("records")):
            if idx > 0 and idx % 50 == 0:
                print(f"    ... extraídos {idx}/{len(cases_df)} casos ({len(all_nodes)} nós, {len(all_edges)} arestas)")
            cid = str(row["case_id"])
            txt = str(row["case_text"])
            use_llm = idx < use_llm_breaking_on_first_n
            c_nodes, c_edges = self.extract_case_kg(
                cid,
                txt,
                age=str(row.get("age", "")),
                gender=str(row.get("gender", "")),
                use_llm_breaking=use_llm,
                llm_model=llm_model,
            )
            for n in c_nodes:
                if n["case_id"] == "GLOBAL":
                    seen_global_nodes[n["node_id"]] = n
                else:
                    all_nodes.append(n)
            all_edges.extend(c_edges)

        all_nodes.extend(seen_global_nodes.values())
        return pd.DataFrame(all_nodes), pd.DataFrame(all_edges)
