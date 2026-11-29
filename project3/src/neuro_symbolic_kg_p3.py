"""
neuro_symbolic_kg_p3.py — Construtor do Grafo de Conhecimento Clínico de 3ª Geração (P1 + P2 + P3).
Correções C1, C2, M5 e M6 aplicadas:
1. C1 (LoRA completo e transparente):
   - Remove o corte `lora_candidates[:20]`: avalia TODOS os pares candidatos intra-sentenciais em lotes.
   - Registra separadamente `lora_link_prob`, `lora_brat_rel` e `typing_rule` em cada aresta.
   - Separa `method="PEFT_LORA_VERIFIED"` (arestas aprovadas pelo limiar do LoRA) de
     `method="RULE_NEGEX_EXCLUDES"` (arestas criadas apenas por regra NegEx abaixo do limiar).
2. C2 (LLM generativo few-shot de fato no grafo):
   - Usa estratégia `few_shot` (melhor no Qwen 7B) em vez de `cot`.
   - Verifica ancoragem textual de cada fato atômico extraído (descarta fatos alucinados).
   - Limpa o fallback determinístico e o nomeia honestamente como `REGEX_QUANT` (nunca `HYBRID_BREAKING_SENTENCES`).
3. M5 (Axiomas T-Box materializados como arestas no grafo com proveniência honesta):
   - Materializa os axiomas curados manualmente no grafo (`layer="CANONICAL_TBOX_AXIOM"`, `method="CURATED_TBOX_AXIOM"`).
4. M6 (Ordem narrativa vs. precedência temporal real):
   - Arestas de ordem das frases são nomeadas `NARRATIVE_FOLLOWS` (`method="NARRATIVE_SENTENCE_ORDER"`).
   - Arestas `PRECEDES` são reservadas a relações temporais reais (`BEFORE`/`AFTER`) preditas pelo LoRA.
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

PLAUSIBLE_RELATIONS_BY_PAIR = {
    ("ExamInstance", "Diagnosis"): {"REVEALS", "EXCLUDES", "SUPPORTS"},
    ("ExamInstance", "Finding"): {"REVEALS", "EXCLUDES", "SUPPORTS"},
    ("ExamInstance", "SymptomObservation"): {"REVEALS", "EXCLUDES", "SUPPORTS"},
    ("ExamInstance", "LabResult"): {"HAS_RESULT_OR_QUALIFIER", "REVEALS"},
    ("LabResult", "Diagnosis"): {"SUPPORTS", "EXCLUDES"},
    ("LabResult", "Finding"): {"SUPPORTS"},
    ("SymptomObservation", "Diagnosis"): {"SUPPORTS"},
    ("SymptomObservation", "Finding"): {"SUPPORTS"},
    ("Finding", "Diagnosis"): {"SUPPORTS"},
    ("Diagnosis", "Diagnosis"): {"SUPPORTS"},
    ("DrugAdministration", "Diagnosis"): {"TARGETS", "TREATED_WITH"},
    ("DrugAdministration", "SymptomObservation"): {"TARGETS", "TREATED_WITH"},
    ("DrugAdministration", "Finding"): {"TARGETS", "TREATED_WITH"},
    ("ProcedureInstance", "Diagnosis"): {"TARGETS", "TREATED_WITH"},
    ("ProcedureInstance", "Finding"): {"TARGETS", "TREATED_WITH"},
    ("ProcedureInstance", "SymptomObservation"): {"TARGETS", "TREATED_WITH"},
    ("Diagnosis", "Anatomy"): {"LOCATED_IN"},
    ("SymptomObservation", "Anatomy"): {"LOCATED_IN"},
    ("Finding", "Anatomy"): {"LOCATED_IN"},
    ("ExamInstance", "Anatomy"): {"LOCATED_IN"},
    ("ProcedureInstance", "Anatomy"): {"LOCATED_IN"},
}

QUANT_ATOMIC_REGEX = re.compile(
    r"\b([A-Za-z][A-Za-z0-9\-\(\)/]+(?:\s+[A-Za-z][A-Za-z0-9\-\(\)/]+){0,3})\s*(?:was|were|of|at|:|=)?\s*"
    r"(\d+(?:[.,]\d+)?(?:\s*(?:/|x|×)\s*\d+(?:[.,]\d+)?){0,2})\s*"
    r"(mg/dL|mg/dl|g/dL|g/dl|ng/ml|ng/mL|ng/L|iu/ml|IU/mL|mmol/L|mmol/l|mEq/L|mm/h|mmHg|mm\s*Hg|/mm3|g%|%|mg/Kg|mg/kg|mg/day|mg\s*OD|mg\s*BID|mg|cm|mm|bpm|/min|/m|°C|C)\b"
)

JUNK_REGEX_ENTITY_WORDS = {
    "from", "to", "at", "of", "in", "on", "by", "for", "with", "and", "or", "the", "a", "an",
    "was", "were", "is", "are", "been", "be", "this", "that", "these", "those", "it", "its",
    "reduced", "increased", "tapered", "started", "given", "changed", "maintained", "about",
    "approximately", "nearly", "over", "under", "between", "after", "before", "during", "total",
    "level", "levels", "dose", "doses", "rate", "count", "size", "diameter", "measuring",
}


def _clean_regex_entity_name(raw_name: str) -> str:
    tokens = re.findall(r"[A-Za-z0-9\-\(\)/]+", raw_name.strip())
    while tokens and tokens[0].lower() in JUNK_REGEX_ENTITY_WORDS:
        tokens.pop(0)
    while tokens and tokens[-1].lower() in JUNK_REGEX_ENTITY_WORDS:
        tokens.pop()
    if not tokens:
        return ""
    # Reject if all remaining tokens are stopwords or pure numbers
    content_toks = [t for t in tokens if t.lower() not in JUNK_REGEX_ENTITY_WORDS and not t.isdigit() and len(t) >= 2]
    if not content_toks:
        return ""
    return " ".join(tokens)


def is_fact_grounded_in_sentence(entity_name: str, value: str, sentence: str) -> bool:
    """Verifies that an LLM- or regex-extracted atomic fact actually appears in the source sentence (C2)."""
    sent_low = sentence.lower()
    ent_low = entity_name.lower().strip()
    if not ent_low or len(ent_low) < 2:
        return False
    if ent_low in sent_low:
        return True
    # Check meaningful content tokens (>= 3 chars) from entity name
    toks = [t for t in re.findall(r"[a-z0-9]+", ent_low) if len(t) >= 3 and t not in JUNK_REGEX_ENTITY_WORDS]
    if not toks:
        toks = [t for t in re.findall(r"[a-z0-9]+", ent_low) if len(t) >= 2]
    ent_hit = any(t in sent_low for t in toks)
    if not ent_hit:
        return False
    # If a numeric value is claimed, verify at least its primary numeric token appears in sentence
    val_nums = re.findall(r"\d+(?:\.\d+)?", str(value or "").replace(",", ""))
    if val_nums:
        sent_nocomma = sent_low.replace(",", "")
        if not any(n in sent_nocomma for n in val_nums):
            return False
    return True


class NeuroSymbolicKGPipelineP3:
    """Builds the unified 2-Layer P3 Knowledge Graph with Encoder + Full LoRA + Few-Shot LLM + Curated T-Box."""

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
        llm_strategy: str = "few_shot",
    ) -> list[dict]:
        """
        Applies Breaking Sentences on quantitatively dense clinical sentences (>= 2 numeric hits):
        - When `use_llm_breaking=True`: calls the generative LLM with `few_shot` strategy (C2) and verifies
          every extracted fact against the source sentence.
        - Fallback / non-LLM mode: runs cleaned deterministic regex labeled honestly as `REGEX_QUANT` (C2).
        """
        atomic_nodes = []
        for s in sentences:
            txt = s["text"].strip()
            unit_hits = QUANT_ATOMIC_REGEX.findall(txt)
            if len(unit_hits) < 2:
                continue

            items = []
            used_llm_for_sent = False
            if use_llm_breaking:
                try:
                    prompt = build_breaking_prompt(txt, strategy=llm_strategy)
                    resp = self.llm_client.generate(
                        prompt, model=llm_model, backend=llm_backend, temperature=0.0, max_tokens=650
                    )
                    raw_items = parse_json_array_from_llm(resp["response"])
                    # Keep ONLY facts verified as grounded in the source sentence (C2)
                    items = [
                        it
                        for it in raw_items
                        if is_fact_grounded_in_sentence(str(it.get("entity", "")), str(it.get("value", "")), txt)
                    ]
                    if items:
                        used_llm_for_sent = True
                except Exception:
                    items = []

            if not items:
                for name_raw, val_raw, unit_raw in unit_hits:
                    clean_name = _clean_regex_entity_name(name_raw)
                    if len(clean_name) < 2:
                        continue
                    if not is_fact_grounded_in_sentence(clean_name, val_raw, txt):
                        continue
                    ntype = (
                        "DrugAdministration"
                        if re.search(r"mg(?:\s*OD|\s*BID|/Kg|/kg|/day)?$", unit_raw, re.I)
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

            method_tag = "LLM_BREAKING_SENTENCES" if used_llm_for_sent else "REGEX_QUANT"
            for it in items:
                ent_name = str(it.get("entity", "")).strip()
                if not ent_name or len(ent_name) < 2:
                    continue
                schema_type = (
                    it.get("type")
                    if it.get("type")
                    in ("LabResult", "DrugAdministration", "Finding", "SymptomObservation", "Diagnosis", "ProcedureInstance")
                    else "LabResult"
                )
                link = self.encoder.link_mention_to_mesh(ent_name, schema_type)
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
                        "native_ner_label": "LLM_Breaking_Atomic" if used_llm_for_sent else "Regex_Quant_Atomic",
                        "type": schema_type,
                        "ner_confidence": 0.94 if used_llm_for_sent else 0.80,
                        "assertion": it.get("assertion", "AFFIRMED")
                        if it.get("assertion") in ("AFFIRMED", "NEGATED", "HYPOTHETICAL", "HISTORICAL")
                        else "AFFIRMED",
                        "assertion_trigger": "",
                        "value": str(it.get("value", "")),
                        "unit": str(it.get("unit", "")),
                        "discovery_method": method_tag,
                        "mesh_id": link["mesh_id"],
                        "canonical_label": link["canonical_label"],
                        "grounding_score": link["grounding_score"],
                        "grounding_method": link["grounding_method"],
                    }
                )
        return atomic_nodes

    def _build_tbox_axiom_nodes_and_edges(self, active_mesh_ids: set[str] | None = None) -> tuple[list[dict], list[dict]]:
        """Materializes curated T-Box clinical axioms as explicit KG nodes & edges (fixes M5)."""
        tbox_nodes = {}
        tbox_edges = []
        for tr in self.tbox_triples:
            h_id = str(tr["head_id"])
            t_id = str(tr["tail_id"])
            if active_mesh_ids is not None and h_id not in active_mesh_ids and t_id not in active_mesh_ids:
                continue
            h_nid = f"CONCEPT_MESH_{h_id}"
            t_nid = f"CONCEPT_MESH_{t_id}"
            for nid, mid, lbl in ((h_nid, h_id, tr["head_label"]), (t_nid, t_id, tr["tail_label"])):
                if nid not in tbox_nodes:
                    tbox_nodes[nid] = {
                        "node_id": nid,
                        "case_id": "GLOBAL",
                        "layer": "CANONICAL_TBOX",
                        "type": "CanonicalConcept",
                        "label": lbl,
                        "assertion": "CANONICAL",
                        "sent_idx": -1,
                        "discovery_method": "CURATED_TBOX_AXIOM",
                        "mesh_id": mid,
                        "confidence": 1.0,
                        "attributes": json.dumps({"mesh_id": mid, "source": tr.get("source", "curated_manual_clinical_guidelines")}),
                    }
            tbox_edges.append(
                {
                    "source": h_nid,
                    "target": t_nid,
                    "case_id": "GLOBAL",
                    "relation": tr["relation"],
                    "layer": "CANONICAL_TBOX_AXIOM",
                    "confidence": float(tr["prior_weight"]),
                    "method": "CURATED_TBOX_AXIOM",
                    "lora_link_prob": None,
                    "lora_brat_rel": "",
                    "typing_rule": "CURATED_MANUAL_AXIOM",
                    "evidence": f"Curated clinical axiom ({tr.get('source', 'manual')}): {tr['head_label']} -[{tr['relation']}]-> {tr['tail_label']}",
                }
            )
        return list(tbox_nodes.values()), tbox_edges

    def extract_case_kg(
        self,
        case_id: str,
        text: str,
        age: str = "",
        gender: str = "",
        use_llm_breaking: bool = False,
        llm_model: str = "qwen2.5-coder:7b",
        llm_backend: str = "ollama",
        lora_threshold: float = 0.50,
        include_tbox_axioms: bool = True,
        enable_lora: bool = True,
    ) -> tuple[list[dict], list[dict]]:
        """Extracts complete 2-Layer KG (nodes, edges) for a single clinical case without candidate truncation."""
        sentences = self.encoder.split_sentences(text)
        enc_entities = self.encoder.extract_case_entities(case_id, text, include_diachronic_scan=True)
        atomic_entities = self._atomic_decompose_dense_sentences(
            case_id,
            sentences,
            use_llm_breaking=use_llm_breaking,
            llm_model=llm_model,
            llm_backend=llm_backend,
            llm_strategy="few_shot",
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
                    if at["discovery_method"] == "LLM_BREAKING_SENTENCES":
                        ex["discovery_method"] = "LLM_BREAKING_SENTENCES"
                        ex["assertion"] = at["assertion"]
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
                        "lora_link_prob": None,
                        "lora_brat_rel": "",
                        "typing_rule": f"PATIENT_EVENT_{p_rel}",
                        "evidence": ent["sentence"][:200],
                    }
                )

                # Narrative order progression (honestly labeled per M6; distinct from real temporal PRECEDES!)
                if prev_event_node_id is not None and ent["sent_idx"] > prev_sent_idx:
                    edges.append(
                        {
                            "source": prev_event_node_id,
                            "target": nid,
                            "case_id": case_id,
                            "relation": "NARRATIVE_FOLLOWS",
                            "layer": "NARRATIVE_ORDER",
                            "confidence": 1.0,
                            "method": "NARRATIVE_SENTENCE_ORDER",
                            "lora_link_prob": None,
                            "lora_brat_rel": "",
                            "typing_rule": "SENTENCE_INDEX_ORDER",
                            "evidence": f"Narrative order: S{prev_sent_idx} -> S{ent['sent_idx']}",
                        }
                    )
                if ent["sent_idx"] > prev_sent_idx:
                    prev_event_node_id = nid
                    prev_sent_idx = ent["sent_idx"]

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
                        "discovery_method": ent.get("grounding_method", "CONTRASTIVE_PUBMEDBERT"),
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
                        "method": ent.get("grounding_method", "CONTRASTIVE_PUBMEDBERT"),
                        "lora_link_prob": None,
                        "lora_brat_rel": "",
                        "typing_rule": "MESH_ENTITY_GROUNDING",
                        "evidence": ent["text"],
                    }
                )

        # Intra-Sentence Relation Candidate Generation (ALL pairs evaluated — NO [:20] truncation! C1)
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
                    plaus_fwd = PLAUSIBLE_RELATIONS_BY_PAIR.get((e1["type"], e2["type"]))
                    plaus_rev = PLAUSIBLE_RELATIONS_BY_PAIR.get((e2["type"], e1["type"]))
                    if plaus_fwd:
                        src_e, dst_e, allowed = e1, e2, plaus_fwd
                    elif plaus_rev:
                        src_e, dst_e, allowed = e2, e1, plaus_rev
                    else:
                        continue

                    # Preserve left-to-right text order for [E1] and [E2] markers matching MACCROBAT training
                    left_e, right_e = (e1, e2) if e1["rel_start"] <= e2["rel_start"] else (e2, e1)
                    marked = s_txt
                    if left_e["text"] in marked and right_e["text"] in marked and left_e["text"] != right_e["text"]:
                        p1 = marked.find(left_e["text"])
                        p2 = marked.find(right_e["text"], p1 + len(left_e["text"]))
                        if p1 >= 0 and p2 >= 0:
                            marked = (
                                marked[:p1]
                                + f"[E1] ({left_e['type']}) {left_e['text']} [/E1]"
                                + marked[p1 + len(left_e["text"]) : p2]
                                + f"[E2] ({right_e['type']}) {right_e['text']} [/E2]"
                                + marked[p2 + len(right_e["text"]) :]
                            )
                        else:
                            marked = f"[E1] ({left_e['type']}) {left_e['text']} [/E1] and [E2] ({right_e['type']}) {right_e['text']} [/E2] in: {s_txt}"
                    else:
                        marked = f"[E1] ({left_e['type']}) {left_e['text']} [/E1] and [E2] ({right_e['type']}) {right_e['text']} [/E2] in: {s_txt}"

                    lora_candidates.append(
                        {
                            "src_id": src_e["node_id"],
                            "dst_id": dst_e["node_id"],
                            "left_id": left_e["node_id"],
                            "right_id": right_e["node_id"],
                            "dst_assertion": dst_e["assertion"],
                            "allowed": allowed,
                            "typed_marked_sentence": marked,
                            "sentence": s_txt,
                        }
                    )

        scored_pairs = self.lora_re.predict_pairs(lora_candidates, batch_size=64) if (enable_lora and lora_candidates) else []
        existing_pairs = set()
        for sp in scored_pairs:
            probs = sp.get("prob_distribution", {})
            link_prob = (
                1.0 - float(probs.get("NONE", 0.0))
                if "NONE" in probs
                else float(sp["relation_confidence"])
            )
            brat_rel = str(sp.get("predicted_relation", "NONE"))
            lora_passed = link_prob >= lora_threshold and brat_rel != "NONE"
            is_neg_excl = sp["dst_assertion"] == "NEGATED" and "EXCLUDES" in sp["allowed"]

            if not lora_passed and not is_neg_excl:
                continue

            # Genuine temporal edge predicted by LoRA (BEFORE / AFTER -> PRECEDES) (M6!)
            if lora_passed and brat_rel in ("BEFORE", "AFTER"):
                t_src, t_dst = (sp["left_id"], sp["right_id"]) if brat_rel == "BEFORE" else (sp["right_id"], sp["left_id"])
                if (t_src, t_dst) not in existing_pairs:
                    existing_pairs.add((t_src, t_dst))
                    edges.append(
                        {
                            "source": t_src,
                            "target": t_dst,
                            "case_id": case_id,
                            "relation": "PRECEDES",
                            "layer": "TEMPORAL_LORA",
                            "confidence": round(float(probs.get(brat_rel, link_prob)), 4),
                            "method": "PEFT_LORA_TEMPORAL",
                            "lora_link_prob": round(float(link_prob), 4),
                            "lora_brat_rel": brat_rel,
                            "typing_rule": f"LORA_TEMPORAL_{brat_rel}",
                            "evidence": sp["sentence"][:200],
                        }
                    )

            # Clinical schema relation typing (separating model probability from typing rule cleanly — C1!)
            allowed = sp["allowed"]
            sent_low = sp["sentence"].lower()
            if is_neg_excl:
                pred_rel = "EXCLUDES"
                typing_rule = "NEGEX_EXCLUDES_RULE"
                edge_method = "PEFT_LORA_VERIFIED" if lora_passed else "RULE_NEGEX_EXCLUDES"
                conf = round(float(link_prob), 4) if lora_passed else 0.85
            elif len(allowed) == 1:
                pred_rel = next(iter(allowed))
                typing_rule = f"ONTOLOGY_UNIQUE_{pred_rel}"
                edge_method = "PEFT_LORA_VERIFIED"
                conf = round(float(link_prob), 4)
            elif "REVEALS" in allowed and re.search(
                r"\b(?:reveal|show|demonstrat|detect|found|indicat|confirm|consistent|suggest|identif|evidenc)", sent_low
            ):
                pred_rel = "REVEALS"
                typing_rule = "ONTOLOGY_LEX_REVEALS"
                edge_method = "PEFT_LORA_VERIFIED"
                conf = round(float(link_prob), 4)
            elif "TREATED_WITH" in allowed and re.search(
                r"\b(?:treat|administ|given|started\s+on|prescrib|manag|receiv|undergo|underwent)", sent_low
            ):
                pred_rel = "TREATED_WITH"
                typing_rule = "ONTOLOGY_LEX_TREATED_WITH"
                edge_method = "PEFT_LORA_VERIFIED"
                conf = round(float(link_prob), 4)
            elif "TARGETS" in allowed:
                pred_rel = "TARGETS"
                typing_rule = "ONTOLOGY_DEFAULT_TARGETS"
                edge_method = "PEFT_LORA_VERIFIED"
                conf = round(float(link_prob), 4)
            elif "HAS_RESULT_OR_QUALIFIER" in allowed:
                pred_rel = "HAS_RESULT_OR_QUALIFIER"
                typing_rule = "ONTOLOGY_DEFAULT_QUALIFIER"
                edge_method = "PEFT_LORA_VERIFIED"
                conf = round(float(link_prob), 4)
            elif "SUPPORTS" in allowed:
                pred_rel = "SUPPORTS"
                typing_rule = "ONTOLOGY_DEFAULT_SUPPORTS"
                edge_method = "PEFT_LORA_VERIFIED"
                conf = round(float(link_prob), 4)
            else:
                pred_rel = sorted(allowed)[0]
                typing_rule = f"ONTOLOGY_FALLBACK_{pred_rel}"
                edge_method = "PEFT_LORA_VERIFIED"
                conf = round(float(link_prob), 4)

            if (sp["src_id"], sp["dst_id"]) not in existing_pairs:
                existing_pairs.add((sp["src_id"], sp["dst_id"]))
                edges.append(
                    {
                        "source": sp["src_id"],
                        "target": sp["dst_id"],
                        "case_id": case_id,
                        "relation": pred_rel,
                        "layer": "EPISODIC_RELATIONAL",
                        "confidence": conf,
                        "method": edge_method,
                        "lora_link_prob": round(float(link_prob), 4),
                        "lora_brat_rel": brat_rel,
                        "typing_rule": typing_rule,
                        "evidence": sp["sentence"][:200],
                    }
                )

        # Collective Horn-Clause Triangle Closure: Exam REVEALS Finding & Finding SUPPORTS Diagnosis => Exam CONFIRMS Diagnosis
        out_by_src = defaultdict(list)
        confirmed_pairs = set()
        for ed in list(edges):
            out_by_src[ed["source"]].append(ed)
        for mid_ed in list(edges):
            if mid_ed["relation"] == "REVEALS":
                for nxt_ed in out_by_src.get(mid_ed["target"], []):
                    if nxt_ed["relation"] == "SUPPORTS" and (mid_ed["source"], nxt_ed["target"]) not in confirmed_pairs:
                        confirmed_pairs.add((mid_ed["source"], nxt_ed["target"]))
                        edges.append(
                            {
                                "source": mid_ed["source"],
                                "target": nxt_ed["target"],
                                "case_id": case_id,
                                "relation": "CONFIRMS",
                                "layer": "HORN_TRIANGLE_CLOSURE",
                                "confidence": round(min(0.99, (mid_ed["confidence"] + nxt_ed["confidence"]) / 2 * 1.05), 4),
                                "method": "NEURO_SYMBOLIC_HORN_CLOSURE",
                                "lora_link_prob": None,
                                "lora_brat_rel": "",
                                "typing_rule": "HORN_REVEALS_AND_SUPPORTS_IMPLIES_CONFIRMS",
                                "evidence": "Horn Rule: Exam REVEALS Finding ∧ Finding SUPPORTS Diagnosis => Exam CONFIRMS Diagnosis",
                            }
                        )

        # Materialize connected curated T-Box axioms into the KG (M5)
        if include_tbox_axioms:
            active_mesh = {n["mesh_id"] for n in canonical_seen.values() if n.get("mesh_id")}
            ax_nodes, ax_edges = self._build_tbox_axiom_nodes_and_edges(active_mesh_ids=active_mesh)
            for an in ax_nodes:
                if an["node_id"] not in canonical_seen:
                    canonical_seen[an["node_id"]] = an
            edges.extend(ax_edges)

        nodes.extend(canonical_seen.values())
        return nodes, edges

    def build_cohort_kg_tables(
        self,
        cases_df: pd.DataFrame,
        use_llm_breaking_on_first_n: int = 0,
        llm_model: str = "qwen2.5-coder:7b",
        lora_threshold: float = 0.50,
        enable_lora: bool = True,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        all_nodes = []
        all_edges = []
        seen_global_nodes = {}
        seen_global_edges = set()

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
                lora_threshold=lora_threshold,
                include_tbox_axioms=True,
                enable_lora=enable_lora,
            )
            for n in c_nodes:
                if n["case_id"] == "GLOBAL":
                    seen_global_nodes[n["node_id"]] = n
                else:
                    all_nodes.append(n)
            for e in c_edges:
                if e["case_id"] == "GLOBAL":
                    ek = (e["source"], e["relation"], e["target"])
                    if ek not in seen_global_edges:
                        seen_global_edges.add(ek)
                        all_edges.append(e)
                else:
                    all_edges.append(e)

        all_nodes.extend(seen_global_nodes.values())
        return pd.DataFrame(all_nodes), pd.DataFrame(all_edges)
