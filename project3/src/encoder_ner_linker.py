"""
encoder_ner_linker.py — Estágio Encoder Biomédico & Grounding Contrastivo do Projeto 3 (MC896 PLN 2026.2).
Correções C3 e M4 aplicadas:
- Suporta tanto o NER limpo treinado exclusivamente no split de treino do MACCROBAT (`models/clean_pubmedbert_ner`,
  sem vazamento) quanto `d4data/biomedical-ner-all` (usado na produção sobre MultiCaRe/Cabot, nunca para avaliação no MACCROBAT).
- Asserção Híbrida: NegEx com barreira de conjunções adversativas + gatilhos de histórico/hipótese.
- Grounding Semântico MeSH (M4 corrigido):
  * Exige compatibilidade estrita de tipo semântico entre menção NER e conceito alvo (impede ligar Anatomy -> Pain ou Diagnosis -> Radiography).
  * Limiar calibrado em 0.82 (permite 'UNGROUNDED_EPISODIC' sem forçar falso vizinho).
  * Bloqueia casamento difuso (cosine) para siglas curtas (<=3 chars como 'AIH') — só aceita correspondência exata.
  * Suporta comparação direta entre `NeuML/pubmedbert-base-embeddings` e `cambridgeltl/SapBERT-from-PubMedBERT-fulltext`.
"""

import json
import re
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer, pipeline

PROJ3_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = PROJ3_DIR.parent
TBOX_PATH = PROJ3_DIR / "data" / "external" / "canonical_biomedical_tbox.json"

# Mapeamento dos rótulos nativos do d4data/biomedical-ner-all e do clean_pubmedbert_ner para nosso Esquema
HF_NER_TO_SCHEMA = {
    "Disease_disorder": "Diagnosis",
    "Sign_symptom": "SymptomObservation",
    "Medication": "DrugAdministration",
    "Diagnostic_procedure": "ExamInstance",
    "Lab_value": "LabResult",
    "Therapeutic_procedure": "ProcedureInstance",
    "Biological_structure": "Anatomy",
    "Dosage": "Qualifier",
    "Severity": "Qualifier",
    "Detailed_description": "Qualifier",
    "Clinical_event": "Finding",
    "History": "HistoricalContext",
    "Duration": "TemporalAnchor",
    "Date": "TemporalAnchor",
    "Time": "TemporalAnchor",
    "Frequency": "Qualifier",
    # Identity mapping for clean_pubmedbert_ner canonical tags
    "Diagnosis": "Diagnosis",
    "SymptomObservation": "SymptomObservation",
    "DrugAdministration": "DrugAdministration",
    "ExamInstance": "ExamInstance",
    "LabResult": "LabResult",
    "ProcedureInstance": "ProcedureInstance",
    "Anatomy": "Anatomy",
    "Finding": "Finding",
}

# Compatibilidade estrita de tipos para MeSH Entity Linking (corrige M4: impede aspirin->Acetaminophen ou epigastrium->Pain)
COMPATIBLE_CONCEPT_TYPES = {
    "Diagnosis": {"Diagnosis", "Finding"},
    "SymptomObservation": {"Symptom", "SymptomObservation", "Finding"},
    "DrugAdministration": {"DrugAdministration", "Treatment"},
    "ProcedureInstance": {"Treatment", "ProcedureInstance", "Exam"},
    "ExamInstance": {"Exam", "ExamInstance", "LabResult"},
    "LabResult": {"LabResult", "Exam", "ExamInstance"},
    "Anatomy": {"Anatomy"},
    "Finding": {"Finding", "Diagnosis", "Symptom", "SymptomObservation"},
    "HistoricalContext": {"Diagnosis", "ProcedureInstance", "Treatment"},
}

NEG_TRIGGERS = re.compile(
    r"\b(?:no\s+evidence\s+of|negative\s+for|ruled\s+out|excluded|denies|denied|without|absent|free\s+of|no\s+sign\s+of|unremarkable\s+for|neither|nor|normal|no)\b",
    re.IGNORECASE,
)
HIST_TRIGGERS = re.compile(
    r"\b(?:history\s+of|past\s+medical\s+history|prior|previously|former|childhood|family\s+history\s+of|father\s+died\s+of|mother\s+died\s+of)\b",
    re.IGNORECASE,
)
HYPO_TRIGGERS = re.compile(
    r"\b(?:possible|possibly|suspected|suspicious\s+for|suggesting|suggestive\s+of|consistent\s+with|differential\s+includes|to\s+rule\s+out|probable)\b",
    re.IGNORECASE,
)
ADVERSATIVE_BARRIERS = re.compile(
    r"\b(?:but|however|although|except|yet|whereas|did\s+show|demonstrated|revealed)\b",
    re.IGNORECASE,
)


def classify_assertion_in_sentence(sentence: str, rel_start: int, rel_end: int) -> tuple[str, str]:
    """Determines clinical assertion status within sentence respecting adversative conjunction barriers."""
    left_ctx = sentence[max(0, rel_start - 95) : rel_start]
    barriers = list(ADVERSATIVE_BARRIERS.finditer(left_ctx))
    if barriers:
        left_ctx = left_ctx[barriers[-1].end() :]

    right_ctx = sentence[rel_end : min(len(sentence), rel_end + 40)]

    m_neg = list(NEG_TRIGGERS.finditer(left_ctx))
    if m_neg:
        trig = m_neg[-1].group(0)
        if trig.lower() != "normal":
            return "NEGATED", trig
    if re.search(r"^\s*(?:was|were)?\s*(?:absent|negative|excluded|ruled\s+out)\b", right_ctx, re.I):
        return "NEGATED", right_ctx.strip()[:20]

    m_hist = list(HIST_TRIGGERS.finditer(left_ctx))
    if m_hist:
        return "HISTORICAL", m_hist[-1].group(0)

    m_hypo = list(HYPO_TRIGGERS.finditer(left_ctx))
    if m_hypo:
        return "HYPOTHETICAL", m_hypo[-1].group(0)

    return "AFFIRMED", ""


class ContrastiveBiomedicalEmbedder:
    """
    Implements the contrastive pooling comparison from Prof. Santanchè's 16/11 Embedding World lab:
    - 'NeuML/pubmedbert-base-embeddings' -> mean pooling (domain + contrastive fine-tuning)
    - 'cambridgeltl/SapBERT-from-PubMedBERT-fulltext' -> cls pooling (UMLS synonym contrastive)
    - 'BAAI/bge-small-en-v1.5' -> cls pooling (general contrastive)
    - 'distilbert-base-uncased' -> cls pooling (MLM only, anisotropic!)
    """

    def __init__(
        self,
        model_name: str = "NeuML/pubmedbert-base-embeddings",
        pooling: str = "mean",
        device: Optional[str] = None,
    ):
        self.model_name = model_name
        self.pooling = pooling
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        if self.device == "cuda":
            torch.backends.cuda.enable_flash_sdp(False)
            torch.backends.cuda.enable_mem_efficient_sdp(False)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name, attn_implementation="eager").to(self.device)
        self.model.eval()

    @torch.no_grad()
    def encode(self, texts: list[str], batch_size: int = 64) -> np.ndarray:
        if not texts:
            return np.zeros((0, 768), dtype=np.float32)
        all_vecs = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            enc = self.tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=256,
                return_tensors="pt",
            ).to(self.device)
            out = self.model(**enc)
            hidden = out.last_hidden_state
            if self.pooling == "cls":
                pooled = hidden[:, 0, :]
            else:
                mask = enc["attention_mask"].unsqueeze(-1).float()
                pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
            normed = torch.nn.functional.normalize(pooled, p=2, dim=1)
            all_vecs.append(normed.cpu().numpy().astype(np.float32))
        return np.vstack(all_vecs)


class BiomedicalEncoderExtractor:
    """Full Stage 1-4 Encoder Pipeline: Sentence Splitting + Transformer NER + Assertion + Type-Safe MeSH/1906 Grounding."""

    def __init__(
        self,
        ner_model_name: str = "d4data/biomedical-ner-all",
        embed_model_name: str = "NeuML/pubmedbert-base-embeddings",
        embed_pooling: str = "mean",
        grounding_threshold: float = 0.82,
    ):
        self.ner_model_name = ner_model_name
        self.embed_model_name = embed_model_name
        self.device_id = 0 if torch.cuda.is_available() else -1
        ner_tok = AutoTokenizer.from_pretrained(ner_model_name, model_max_length=512)
        self.ner_pipe = pipeline(
            "token-classification",
            model=ner_model_name,
            tokenizer=ner_tok,
            aggregation_strategy="simple",
            device=self.device_id,
        )
        self.embedder = ContrastiveBiomedicalEmbedder(
            model_name=embed_model_name, pooling=embed_pooling
        )
        self.grounding_threshold = grounding_threshold
        self._load_canonical_index()

    def _load_canonical_index(self):
        tbox = json.loads(TBOX_PATH.read_text(encoding="utf-8"))
        self.diachronic_map = tbox.get("diachronic_1906_to_2026", {})
        self.catalog_entries = []
        surface_strings = []
        self.exact_lookup = {}

        for c in tbox.get("concepts", []):
            cid = c["id"]
            canon = c["canonical"]
            ctype = c["type"]
            syns = [canon] + list(c.get("synonyms", []))
            for s in dict.fromkeys(syns):
                s_clean = s.strip()
                if not s_clean:
                    continue
                entry = {"mesh_id": cid, "canonical": canon, "concept_type": ctype, "synonym": s_clean}
                self.catalog_entries.append(entry)
                surface_strings.append(s_clean)
                self.exact_lookup[s_clean.lower()] = entry

        for hist_term, info in self.diachronic_map.items():
            entry = {
                "mesh_id": info["mesh_id"],
                "canonical": info["canonical"],
                "concept_type": info["type"],
                "synonym": hist_term,
                "is_diachronic_1906": True,
            }
            self.catalog_entries.append(entry)
            surface_strings.append(hist_term)
            self.exact_lookup[hist_term.lower()] = entry

        self.catalog_embeddings = self.embedder.encode(surface_strings)
        self.catalog_types = [e["concept_type"] for e in self.catalog_entries]

    def link_mention_to_mesh(self, mention_text: str, mention_type: str, sim_row: Optional[np.ndarray] = None) -> dict:
        """
        Type-safe MeSH entity linker (fixes M4):
        1. Exact synonym/diachronic match (checking type compatibility when available) -> score 1.0
        2. Short acronyms (<=3 chars) are NEVER fuzzy-linked (prevents AIH -> Radiography, Thoracic).
        3. Cosine similarity ONLY over type-compatible catalog concepts >= grounding_threshold (0.82).
        4. Otherwise returns UNGROUNDED_EPISODIC ('sem correspondência').
        """
        low = mention_text.lower().strip()
        allowed_types = COMPATIBLE_CONCEPT_TYPES.get(mention_type, set())

        if low in self.exact_lookup:
            cat = self.exact_lookup[low]
            if not allowed_types or cat["concept_type"] in allowed_types or cat.get("is_diachronic_1906"):
                return {
                    "mesh_id": cat["mesh_id"],
                    "canonical_label": cat["canonical"],
                    "grounding_score": 1.0,
                    "grounding_method": "EXACT_OR_DIACHRONIC",
                }

        # Block noisy fuzzy matching for short tokens/acronyms (e.g. "AIH", "CT", "IV") or qualifiers
        if (
            mention_type in ("Qualifier", "TemporalAnchor")
            or not allowed_types
            or len(low) <= 3
            or (mention_text.isupper() and len(mention_text) <= 4)
        ):
            return {
                "mesh_id": "",
                "canonical_label": mention_text.title(),
                "grounding_score": 0.0,
                "grounding_method": "UNGROUNDED_EPISODIC",
            }

        if sim_row is None:
            vec = self.embedder.encode([mention_text])[0]
            sim_row = self.catalog_embeddings @ vec

        # Mask incompatible concept types before selecting argmax!
        best_idx = -1
        best_sim = -1.0
        for idx, ctype in enumerate(self.catalog_types):
            if ctype in allowed_types:
                s_val = float(sim_row[idx])
                if s_val > best_sim:
                    best_sim = s_val
                    best_idx = idx

        # Extra safety for DrugAdministration: require very high similarity (0.90) for fuzzy drug linking so aspirin != acetaminophen
        effective_thr = 0.90 if mention_type == "DrugAdministration" else self.grounding_threshold

        if best_idx >= 0 and best_sim >= effective_thr:
            cat = self.catalog_entries[best_idx]
            return {
                "mesh_id": cat["mesh_id"],
                "canonical_label": cat["canonical"],
                "grounding_score": round(best_sim, 4),
                "grounding_method": f"CONTRASTIVE_{self.embed_model_name.split('/')[-1].upper()[:16]}",
            }

        return {
            "mesh_id": "",
            "canonical_label": mention_text.title(),
            "grounding_score": round(max(0.0, best_sim), 4),
            "grounding_method": "UNGROUNDED_EPISODIC",
        }

    @staticmethod
    def split_sentences(text: str) -> list[dict]:
        pattern = re.compile(r"[^.!?\n]+(?:[.!?]+|\n+|$)")
        spans = []
        idx = 0
        for m in pattern.finditer(text):
            raw = m.group(0)
            if not raw.strip():
                continue
            s_start, s_end = m.start(), m.end()
            if spans and (
                re.search(r"\b(?:Dr|Mr|Mrs|Ms|Fig|Figs|vs|et al|No|sp|gr)\.$", spans[-1]["text"].strip())
                or (raw.lstrip()[:1].isdigit() and spans[-1]["text"].rstrip().endswith("."))
            ):
                spans[-1]["end"] = s_end
                spans[-1]["text"] = text[spans[-1]["start"] : s_end]
            else:
                spans.append({"sent_idx": idx, "start": s_start, "end": s_end, "text": raw})
                idx += 1
        return spans

    @staticmethod
    def _stitch_subword_fragments(raw_ents: list[dict], sent_text: str) -> list[dict]:
        """Merges adjacent subword fragments split by WordPiece."""
        if not raw_ents:
            return []
        raw_ents = sorted(raw_ents, key=lambda x: x["start"])
        merged = []
        for ent in raw_ents:
            s, e = int(ent["start"]), int(ent["end"])
            while s > 0 and sent_text[s - 1].isalnum():
                s -= 1
            while e < len(sent_text) and sent_text[e].isalnum():
                e += 1
            label = ent["entity_group"]
            score = float(ent["score"])
            if merged and s <= merged[-1]["end"] + 1 and merged[-1]["entity_group"] == label:
                merged[-1]["end"] = max(merged[-1]["end"], e)
                merged[-1]["score"] = max(merged[-1]["score"], score)
                merged[-1]["word"] = sent_text[merged[-1]["start"] : merged[-1]["end"]].strip()
            elif merged and s < merged[-1]["end"]:
                if score > merged[-1]["score"]:
                    merged[-1] = {"start": s, "end": e, "entity_group": label, "score": score, "word": sent_text[s:e].strip()}
            else:
                merged.append({"start": s, "end": e, "entity_group": label, "score": score, "word": sent_text[s:e].strip()})
        return [m for m in merged if len(m["word"]) >= 2 and not m["word"].isdigit()]

    def extract_case_entities(self, case_id: str, text: str, include_diachronic_scan: bool = True) -> list[dict]:
        sentences = self.split_sentences(text)
        if not sentences:
            return []

        sent_texts = [s["text"][:1600] for s in sentences]
        batch_preds = self.ner_pipe(sent_texts, batch_size=16)
        if sentences and isinstance(batch_preds, list) and batch_preds and isinstance(batch_preds[0], dict):
            batch_preds = [batch_preds]

        extracted = []
        mention_texts_for_embed = []

        for s_obj, preds in zip(sentences, batch_preds):
            stitched = self._stitch_subword_fragments(preds, s_obj["text"])
            occupied = [(m["start"], m["end"]) for m in stitched]

            if include_diachronic_scan:
                s_low = s_obj["text"].lower()
                for h_term, h_info in self.diachronic_map.items():
                    for m_h in re.finditer(r"\b" + re.escape(h_term) + r"\b", s_low):
                        hs, he = m_h.span()
                        if not any(max(hs, os_) < min(he, oe_) for os_, oe_ in occupied):
                            stitched.append(
                                {
                                    "start": hs,
                                    "end": he,
                                    "entity_group": "Diachronic_1906",
                                    "score": 0.92,
                                    "word": s_obj["text"][hs:he],
                                    "forced_schema_type": h_info["type"],
                                }
                            )
                            occupied.append((hs, he))

            stitched.sort(key=lambda x: x["start"])
            for m in stitched:
                schema_type = m.get("forced_schema_type") or HF_NER_TO_SCHEMA.get(m["entity_group"])
                if not schema_type:
                    continue
                assertion, trigger = classify_assertion_in_sentence(s_obj["text"], m["start"], m["end"])
                ent_record = {
                    "case_id": case_id,
                    "sent_idx": s_obj["sent_idx"],
                    "sentence": s_obj["text"].strip(),
                    "start": s_obj["start"] + m["start"],
                    "end": s_obj["start"] + m["end"],
                    "rel_start": m["start"],
                    "rel_end": m["end"],
                    "text": m["word"],
                    "native_ner_label": m["entity_group"],
                    "type": schema_type,
                    "ner_confidence": round(float(m["score"]), 4),
                    "assertion": assertion,
                    "assertion_trigger": trigger,
                    "discovery_method": "DIACHRONIC_LEXICON_1906" if m["entity_group"] == "Diachronic_1906" else "TRANSFORMER_BIO_NER",
                }
                extracted.append(ent_record)
                mention_texts_for_embed.append(m["word"])

        if extracted:
            mention_vecs = self.embedder.encode(mention_texts_for_embed)
            sim_matrix = mention_vecs @ self.catalog_embeddings.T

            for ent, sim_row in zip(extracted, sim_matrix):
                link = self.link_mention_to_mesh(ent["text"], ent["type"], sim_row=sim_row)
                ent.update(link)

        return extracted
