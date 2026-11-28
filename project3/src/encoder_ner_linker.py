"""
encoder_ner_linker.py — Estágio Encoder Biomédico & Grounding Contrastivo do Projeto 3 (MC896 PLN 2026.2).
Conecta diretamente as Aulas de 09–11/11 (Transformers para NER) e 16/11 (Embedding World):
- NER Clínico: d4data/biomedical-ner-all (DistilBERT ajustado no MACCROBAT, 84 rótulos BIO)
- Asserção Híbrida: NegEx com barreira de conjunções adversativas + gatilhos de histórico/hipótese
- Grounding Semântico & Diacrônico (1906->2026): NeuML/pubmedbert-base-embeddings (mean pooling) vs BAAI/bge-small-en-v1.5 (cls pooling) vs BiomedBERT [CLS] bruto (ablação da Aula 16/11!)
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

# Mapeamento dos rótulos nativos do d4data/biomedical-ner-all para nosso Esquema de 2 Camadas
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
}

NEG_TRIGGERS = re.compile(
    r"\b(?:no\s+evidence\s+of|negative\s+for|ruled\s+out|excluded|denies|denied|without|absent|free\s+of|no\s+sign\s+of|unremarkable\s+for|normal|no)\b",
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
    # Cut left context at the last adversative conjunction barrier ("no malignancy, BUT did show mucin")
    barriers = list(ADVERSATIVE_BARRIERS.finditer(left_ctx))
    if barriers:
        left_ctx = left_ctx[barriers[-1].end() :]

    right_ctx = sentence[rel_end : min(len(sentence), rel_end + 40)]

    m_neg = list(NEG_TRIGGERS.finditer(left_ctx))
    if m_neg:
        trig = m_neg[-1].group(0)
        # Ensure "normal" only negates pathology, not "normal saline"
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
    Implements the exact contrastive pooling comparison from Prof. Santanchè's 16/11 Embedding World lab:
    - 'NeuML/pubmedbert-base-embeddings' -> mean pooling (domain + contrastive fine-tuning)
    - 'BAAI/bge-small-en-v1.5' -> cls pooling (general contrastive)
    - 'microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext' -> cls/mean (MLM only, anisotropic!)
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
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(self.device)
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
    """Full Stage 1-4 Encoder Pipeline: Sentence Splitting + Transformer NER + Assertion + MeSH/1906 Grounding."""

    def __init__(
        self,
        ner_model_name: str = "d4data/biomedical-ner-all",
        embed_model_name: str = "NeuML/pubmedbert-base-embeddings",
        grounding_threshold: float = 0.62,
    ):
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
            model_name=embed_model_name, pooling="mean"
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
        """Merges adjacent subword fragments split by WordPiece (e.g. 'pancrea' + '##titis' or hyphenated spans)."""
        if not raw_ents:
            return []
        raw_ents = sorted(raw_ents, key=lambda x: x["start"])
        merged = []
        for ent in raw_ents:
            s, e = int(ent["start"]), int(ent["end"])
            # Expand to full word boundaries in sent_text so we never emit partial subwords like 'pancre'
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
                # Keep higher confidence span on overlap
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

            # Supplement with diachronic 1906 clinical lexicon scan when archaic terms aren't in modern MACCROBAT vocab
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

        # Batched Contrastive Grounding to Canonical MeSH T-Box
        if extracted:
            mention_vecs = self.embedder.encode(mention_texts_for_embed)
            sim_matrix = mention_vecs @ self.catalog_embeddings.T
            best_idxs = np.argmax(sim_matrix, axis=1)
            best_sims = sim_matrix[np.arange(len(extracted)), best_idxs]

            for ent, b_idx, b_sim in zip(extracted, best_idxs, best_sims):
                low = ent["text"].lower().strip()
                if low in self.exact_lookup:
                    cat = self.exact_lookup[low]
                    ent["mesh_id"] = cat["mesh_id"]
                    ent["canonical_label"] = cat["canonical"]
                    ent["grounding_score"] = 1.0
                    ent["grounding_method"] = "EXACT_OR_DIACHRONIC"
                elif float(b_sim) >= self.grounding_threshold and ent["type"] not in ("Qualifier", "TemporalAnchor"):
                    cat = self.catalog_entries[int(b_idx)]
                    ent["mesh_id"] = cat["mesh_id"]
                    ent["canonical_label"] = cat["canonical"]
                    ent["grounding_score"] = round(float(b_sim), 4)
                    ent["grounding_method"] = "CONTRASTIVE_PUBMEDBERT"
                else:
                    ent["mesh_id"] = ""
                    ent["canonical_label"] = ent["text"].title()
                    ent["grounding_score"] = round(float(b_sim), 4)
                    ent["grounding_method"] = "UNGROUNDED_EPISODIC"

        return extracted
