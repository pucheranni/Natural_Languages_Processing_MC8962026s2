"""
ner_trainer_clean.py — Treinamento e Avaliação Independente de NER Biomédico sem Vazamento no MACCROBAT2020 (Correção C3).

Por que este módulo existe:
- O modelo pré-treinado `d4data/biomedical-ner-all` foi ajustado originalmente sobre o corpus MACCROBAT,
  invalidando a avaliação desse modelo no split de teste do próprio MACCROBAT (vazamento de treino/teste).
- Aqui treinamos um NER BIO do zero a partir do encoder MLM `microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext`
  (que NUNCA foi ajustado no MACCROBAT) usando EXCLUSIVAMENTE os 140 documentos de treino, selecionando época nos
  30 documentos de validação e avaliando nos 30 documentos de teste disjuntos.
- Reportamos F1 estrito (span exato + tipo da entidade) E F1 relaxado (sobreposição + tipo da entidade), com IC 95%
  via bootstrap por documento, comparando P1 Gazetteer (com tipos) vs PubMedBERT NER limpo.
"""

import gc
import json
import random
import re
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForTokenClassification, AutoTokenizer, get_cosine_schedule_with_warmup

PROJ3_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = PROJ3_DIR.parent
PROC_DIR = PROJ3_DIR / "data" / "processed"
CLEAN_NER_DIR = PROJ3_DIR / "models" / "clean_pubmedbert_ner"
CLEAN_NER_DIR.mkdir(parents=True, exist_ok=True)

TARGET_NER_TYPES = [
    "Diagnosis",
    "SymptomObservation",
    "DrugAdministration",
    "ExamInstance",
    "LabResult",
    "ProcedureInstance",
    "Anatomy",
    "Finding",
]

BIO_LABELS = ["O"] + [f"{pref}-{t}" for t in TARGET_NER_TYPES for pref in ("B", "I")]
LABEL2ID = {l: i for i, l in enumerate(BIO_LABELS)}
ID2LABEL = {i: l for i, l in enumerate(BIO_LABELS)}

# Mapeamento dos tipos do gazetteer do P1 para o esquema canônico do MACCROBAT
P1_GAZ_TYPE_MAP = {
    "Disease": "Diagnosis",
    "Diagnosis": "Diagnosis",
    "Symptom": "SymptomObservation",
    "SymptomObservation": "SymptomObservation",
    "Medication": "DrugAdministration",
    "Drug": "DrugAdministration",
    "DrugAdministration": "DrugAdministration",
    "Exam": "ExamInstance",
    "ExamInstance": "ExamInstance",
    "Lab": "LabResult",
    "LabResult": "LabResult",
    "Procedure": "ProcedureInstance",
    "ProcedureInstance": "ProcedureInstance",
    "Anatomy": "Anatomy",
    "Finding": "Finding",
}


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _align_sentence_to_bio(sentence: str, entities: list[dict], tokenizer, max_len: int = 192) -> dict:
    enc = tokenizer(
        sentence,
        truncation=True,
        max_length=max_len,
        return_offsets_mapping=True,
        padding="max_length",
    )
    offsets = enc["offset_mapping"]
    # Filter to target types and resolve overlapping spans (keep longer)
    ents = sorted(
        [e for e in entities if e["type"] in TARGET_NER_TYPES],
        key=lambda x: (x["rel_start"], -(x["rel_end"] - x["rel_start"])),
    )
    labels = []
    for tok_idx, (ts, te) in enumerate(offsets):
        if ts == 0 and te == 0:
            labels.append(-100)
            continue
        assigned = "O"
        for e in ents:
            es, ee, etype = int(e["rel_start"]), int(e["rel_end"]), e["type"]
            if max(ts, es) < min(te, ee):
                # First token overlapping this entity gets B-, subsequent tokens get I-
                if ts <= es or (labels and labels[-1] not in (LABEL2ID[f"B-{etype}"], LABEL2ID[f"I-{etype}"])):
                    assigned = f"B-{etype}"
                else:
                    assigned = f"I-{etype}"
                break
        labels.append(LABEL2ID[assigned])

    return {
        "input_ids": enc["input_ids"],
        "attention_mask": enc["attention_mask"],
        "labels": labels,
        "offset_mapping": offsets,
    }


def decode_bio_spans(sentence: str, pred_ids: list[int], offsets: list[tuple[int, int]]) -> list[tuple[int, int, str]]:
    """Decodes BIO token tag predictions back into character-level (start, end, entity_type) spans."""
    spans = []
    cur_type = None
    cur_start = None
    cur_end = None

    for pid, (ts, te) in zip(pred_ids, offsets):
        if ts == 0 and te == 0:
            if cur_type is not None:
                spans.append((cur_start, cur_end, cur_type))
                cur_type = None
            continue
        tag = ID2LABEL.get(int(pid), "O")
        if tag == "O":
            if cur_type is not None:
                spans.append((cur_start, cur_end, cur_type))
                cur_type = None
        elif tag.startswith("B-"):
            if cur_type is not None:
                spans.append((cur_start, cur_end, cur_type))
            cur_type = tag[2:]
            cur_start = ts
            cur_end = te
        elif tag.startswith("I-"):
            itype = tag[2:]
            if cur_type == itype:
                cur_end = te
            else:
                if cur_type is not None:
                    spans.append((cur_start, cur_end, cur_type))
                cur_type = itype
                cur_start = ts
                cur_end = te

    if cur_type is not None:
        spans.append((cur_start, cur_end, cur_type))

    # Expand to word boundaries cleanly
    cleaned = []
    for s, e, t in spans:
        while s > 0 and sentence[s - 1].isalnum():
            s -= 1
        while e < len(sentence) and sentence[e].isalnum():
            e += 1
        if e - s >= 2:
            cleaned.append((s, e, t))
    return cleaned


def score_typed_spans(
    pred_spans: list[tuple[int, int, str]],
    gold_spans: list[tuple[int, int, str]],
    mode: str = "strict",
) -> tuple[int, int, int]:
    """
    Computes (tp, fp, fn) requiring EXACT entity type match:
    - mode="strict": exact (start, end, type) match (allowing ±1 punctuation trim)
    - mode="relaxed": overlapping span (max(s1,s2) < min(e1,e2)) AND exact entity type match
    """
    matched_g = set()
    tp = 0
    for ps, pe, pt in pred_spans:
        hit = None
        for gi, (gs, ge, gt) in enumerate(gold_spans):
            if gi in matched_g or pt != gt:
                continue
            if mode == "strict":
                if abs(ps - gs) <= 1 and abs(pe - ge) <= 1:
                    hit = gi
                    break
            else:
                if max(ps, gs) < min(pe, ge):
                    hit = gi
                    break
        if hit is not None:
            matched_g.add(hit)
            tp += 1
    fp = len(pred_spans) - tp
    fn = len(gold_spans) - tp
    return tp, fp, fn


def _aggregate_doc_bootstrap(doc_counts: dict[str, tuple[int, int, int]], n_boot: int = 1000, seed: int = 42) -> dict:
    docs = sorted(doc_counts.keys())
    tot_tp = sum(doc_counts[d][0] for d in docs)
    tot_fp = sum(doc_counts[d][1] for d in docs)
    tot_fn = sum(doc_counts[d][2] for d in docs)
    p = tot_tp / max(1, tot_tp + tot_fp)
    r = tot_tp / max(1, tot_tp + tot_fn)
    f1 = 2 * p * r / max(1e-9, p + r)

    rng = np.random.default_rng(seed)
    f1_samples = []
    for _ in range(n_boot):
        samp = rng.choice(docs, size=len(docs), replace=True)
        stp = sum(doc_counts[d][0] for d in samp)
        sfp = sum(doc_counts[d][1] for d in samp)
        sfn = sum(doc_counts[d][2] for d in samp)
        sp = stp / max(1, stp + sfp)
        sr = stp / max(1, stp + sfn)
        f1_samples.append(2 * sp * sr / max(1e-9, sp + sr))

    return {
        "tp": int(tot_tp),
        "fp": int(tot_fp),
        "fn": int(tot_fn),
        "precision": round(float(p), 4),
        "recall": round(float(r), 4),
        "f1": round(float(f1), 4),
        "f1_ci95": [round(float(np.percentile(f1_samples, 2.5)), 4), round(float(np.percentile(f1_samples, 97.5)), 4)],
    }


class BioNERDataset(Dataset):
    def __init__(self, records: list[dict], tokenizer, max_len: int = 192):
        self.items = [_align_sentence_to_bio(r["sentence"], r["entities"], tokenizer, max_len=max_len) for r in records]
        self.records = records

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        it = self.items[idx]
        return {
            "input_ids": torch.tensor(it["input_ids"], dtype=torch.long),
            "attention_mask": torch.tensor(it["attention_mask"], dtype=torch.long),
            "labels": torch.tensor(it["labels"], dtype=torch.long),
        }


def train_and_evaluate_clean_ner(
    backbone: str = "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext",
    epochs: int = 6,
    lr: float = 5e-5,
    batch_size: int = 16,
    seed: int = 42,
) -> dict:
    """Trains a leakage-free PubMedBERT BIO NER on MACCROBAT train (140 docs), selects on val (30), tests on test (30)."""
    print("\n" + "=" * 78)
    print("TREINO & AVALIAÇÃO NER LIMPO SEM VAZAMENTO NO MACCROBAT2020 (CORREÇÃO C3)")
    print("=" * 78)
    set_seed(seed)
    t0 = time.perf_counter()

    ner_lines = (PROC_DIR / "maccrobat_gold_ner.jsonl").read_text(encoding="utf-8").splitlines()
    recs = [json.loads(l) for l in ner_lines if l.strip()]
    train_recs = [r for r in recs if r["split"] == "train"]
    val_recs = [r for r in recs if r["split"] == "val"]
    test_recs = [r for r in recs if r["split"] == "test"]

    assert len({r["doc_id"] for r in train_recs} & {r["doc_id"] for r in val_recs}) == 0
    assert len({r["doc_id"] for r in train_recs} & {r["doc_id"] for r in test_recs}) == 0
    assert len({r["doc_id"] for r in val_recs} & {r["doc_id"] for r in test_recs}) == 0

    print(
        f"  -> Sentenças MACCROBAT: Treino={len(train_recs)} ({len({r['doc_id'] for r in train_recs})} docs) | "
        f"Val={len(val_recs)} ({len({r['doc_id'] for r in val_recs})} docs) | "
        f"Teste={len(test_recs)} ({len({r['doc_id'] for r in test_recs})} docs)"
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
    tokenizer = AutoTokenizer.from_pretrained(backbone)
    train_ds = BioNERDataset(train_recs, tokenizer, max_len=192)
    val_ds = BioNERDataset(val_recs, tokenizer, max_len=192)
    test_ds = BioNERDataset(test_recs, tokenizer, max_len=192)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=32, shuffle=False)

    model = AutoModelForTokenClassification.from_pretrained(
        backbone, num_labels=len(BIO_LABELS), id2label=ID2LABEL, label2id=LABEL2ID, attn_implementation="eager"
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    total_steps = len(train_loader) * epochs
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=max(1, int(0.1 * total_steps)), num_training_steps=total_steps
    )
    use_amp = False
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    def _eval_split(ds: BioNERDataset, loader: DataLoader):
        model.eval()
        all_preds = []
        with torch.no_grad():
            for batch in loader:
                inp = {"input_ids": batch["input_ids"].to(device), "attention_mask": batch["attention_mask"].to(device)}
                with torch.amp.autocast("cuda", enabled=use_amp):
                    logits = model(**inp).logits
                all_preds.extend(torch.argmax(logits, dim=-1).cpu().tolist())

        strict_by_doc = defaultdict(lambda: [0, 0, 0])
        relaxed_by_doc = defaultdict(lambda: [0, 0, 0])
        per_type_strict = defaultdict(lambda: [0, 0, 0])

        for rec, item, pred_ids in zip(ds.records, ds.items, all_preds):
            gold_spans = [
                (int(e["rel_start"]), int(e["rel_end"]), e["type"])
                for e in rec["entities"]
                if e["type"] in TARGET_NER_TYPES
            ]
            pred_spans = decode_bio_spans(rec["sentence"], pred_ids, item["offset_mapping"])
            doc_id = rec["doc_id"]

            tp_s, fp_s, fn_s = score_typed_spans(pred_spans, gold_spans, mode="strict")
            strict_by_doc[doc_id][0] += tp_s
            strict_by_doc[doc_id][1] += fp_s
            strict_by_doc[doc_id][2] += fn_s

            tp_r, fp_r, fn_r = score_typed_spans(pred_spans, gold_spans, mode="relaxed")
            relaxed_by_doc[doc_id][0] += tp_r
            relaxed_by_doc[doc_id][1] += fp_r
            relaxed_by_doc[doc_id][2] += fn_r

            for t in TARGET_NER_TYPES:
                g_t = [x for x in gold_spans if x[2] == t]
                p_t = [x for x in pred_spans if x[2] == t]
                tp_t, fp_t, fn_t = score_typed_spans(p_t, g_t, mode="strict")
                per_type_strict[t][0] += tp_t
                per_type_strict[t][1] += fp_t
                per_type_strict[t][2] += fn_t

        strict_res = _aggregate_doc_bootstrap({k: tuple(v) for k, v in strict_by_doc.items()})
        relaxed_res = _aggregate_doc_bootstrap({k: tuple(v) for k, v in relaxed_by_doc.items()})
        per_type_f1 = {}
        for t, (tp, fp, fn) in per_type_strict.items():
            pp = tp / max(1, tp + fp)
            rr = tp / max(1, tp + fn)
            per_type_f1[t] = round(2 * pp * rr / max(1e-9, pp + rr), 4)
        return strict_res, relaxed_res, per_type_f1

    best_val_f1 = -1.0
    best_epoch = 0
    best_state = None
    history = []

    for ep in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        for batch in train_loader:
            optimizer.zero_grad(set_to_none=True)
            inp = {
                "input_ids": batch["input_ids"].to(device),
                "attention_mask": batch["attention_mask"].to(device),
                "labels": batch["labels"].to(device),
            }
            with torch.amp.autocast("cuda", enabled=use_amp):
                loss = model(**inp).loss
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            running_loss += float(loss.item())

        val_strict, val_relaxed, _ = _eval_split(val_ds, val_loader)
        history.append(
            {
                "epoch": ep,
                "train_loss": round(running_loss / max(1, len(train_loader)), 4),
                "val_strict_f1": val_strict["f1"],
                "val_relaxed_f1": val_relaxed["f1"],
            }
        )
        print(
            f"    -> Época {ep}/{epochs}: Loss={running_loss/max(1,len(train_loader)):.4f} | "
            f"Val Strict-F1={val_strict['f1']:.4f} | Val Relaxed-F1={val_relaxed['f1']:.4f}"
        )
        if val_strict["f1"] > best_val_f1:
            best_val_f1 = val_strict["f1"]
            best_epoch = ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    model.save_pretrained(str(CLEAN_NER_DIR))
    tokenizer.save_pretrained(str(CLEAN_NER_DIR))

    test_strict, test_relaxed, per_type_strict = _eval_split(test_ds, test_loader)

    # Evaluate P1 Symbolic Gazetteer WITH entity type matching on the exact same 30 test docs!
    p1_gaz = json.loads((REPO_ROOT / "project1" / "data" / "vocabularies" / "clinical_gazetteer.json").read_text(encoding="utf-8"))
    term_to_type = {}
    for c in p1_gaz:
        mapped_t = P1_GAZ_TYPE_MAP.get(str(c.get("type", "")), "Finding")
        for s in [c["canonical"]] + list(c.get("synonyms", [])):
            s_low = s.strip().lower()
            if len(s_low) >= 3:
                term_to_type[s_low] = mapped_t
    sorted_terms = sorted(term_to_type.keys(), key=len, reverse=True)
    gaz_regex = re.compile(r"\b(?:" + "|".join(re.escape(t) for t in sorted_terms) + r")\b", re.I)

    p1_strict_doc = defaultdict(lambda: [0, 0, 0])
    p1_relaxed_doc = defaultdict(lambda: [0, 0, 0])
    for rec in test_recs:
        gold_spans = [
            (int(e["rel_start"]), int(e["rel_end"]), e["type"])
            for e in rec["entities"]
            if e["type"] in TARGET_NER_TYPES
        ]
        p1_spans = [(m.start(), m.end(), term_to_type[m.group(0).lower()]) for m in gaz_regex.finditer(rec["sentence"])]
        doc_id = rec["doc_id"]
        tp_s, fp_s, fn_s = score_typed_spans(p1_spans, gold_spans, mode="strict")
        p1_strict_doc[doc_id][0] += tp_s
        p1_strict_doc[doc_id][1] += fp_s
        p1_strict_doc[doc_id][2] += fn_s
        tp_r, fp_r, fn_r = score_typed_spans(p1_spans, gold_spans, mode="relaxed")
        p1_relaxed_doc[doc_id][0] += tp_r
        p1_relaxed_doc[doc_id][1] += fp_r
        p1_relaxed_doc[doc_id][2] += fn_r

    p1_strict_res = _aggregate_doc_bootstrap({k: tuple(v) for k, v in p1_strict_doc.items()})
    p1_relaxed_res = _aggregate_doc_bootstrap({k: tuple(v) for k, v in p1_relaxed_doc.items()})

    del model, best_state
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    res = {
        "leakage_free_protocol": True,
        "note": (
            "PubMedBERT MLM pré-treinado (sem ajuste prévio no MACCROBAT) treinado estritamente nos 140 docs de treino, "
            "selecionado em 30 docs de validação e avaliado em 30 docs de teste. Métricas exigem correspondência de tipo da entidade. "
            "O modelo d4data/biomedical-ner-all NÃO é usado neste benchmark por ter sido treinado originalmente no MACCROBAT (C3)."
        ),
        "backbone": backbone,
        "evaluated_test_docs": len({r["doc_id"] for r in test_recs}),
        "evaluated_sentences": len(test_recs),
        "best_epoch": best_epoch,
        "best_val_strict_f1": round(float(best_val_f1), 4),
        "epoch_history": history,
        "training_wall_sec": round(time.perf_counter() - t0, 2),
        "P1_Symbolic_Gazetteer": {
            "strict_typed": p1_strict_res,
            "relaxed_typed": p1_relaxed_res,
            "precision": p1_relaxed_res["precision"],
            "recall": p1_relaxed_res["recall"],
            "f1": p1_relaxed_res["f1"],
        },
        "P3_PubMedBERT_Clean_NER": {
            "strict_typed": test_strict,
            "relaxed_typed": test_relaxed,
            "per_type_strict_f1": per_type_strict,
            "precision": test_relaxed["precision"],
            "recall": test_relaxed["recall"],
            "f1": test_relaxed["f1"],
        },
    }
    (PROC_DIR / "maccrobat_clean_ner_benchmark.json").write_text(
        json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(
        f"  -> [C3 Clean NER Test] P1 Gazetteer Strict-F1={p1_strict_res['f1']:.4f} (Relaxed={p1_relaxed_res['f1']:.4f}) | "
        f"PubMedBERT Clean Strict-F1={test_strict['f1']:.4f} (Relaxed={test_relaxed['f1']:.4f})!"
    )
    return res


if __name__ == "__main__":
    train_and_evaluate_clean_ner()
