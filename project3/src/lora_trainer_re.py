"""
lora_trainer_re.py — Pós-Treinamento com PEFT / LoRA & Auditoria de Extração de Relações no MACCROBAT2020 (MC896 PLN 2026.2).
Correções C4 e C5 aplicadas:
- Utiliza o gabarito MACCROBAT2020 com resolução completa E->T (T->T, T->E, E->T, E->E) e zero falsos NONE.
- Divisão estrita por documento em 3 conjuntos disjuntos: Treino (140 docs) / Validação (30 docs) / Teste (30 docs).
- Seleção de época/hiperparâmetros feita EXCLUSIVAMENTE na validação (Macro-F1), nunca no teste.
- Múltiplas seeds (42, 137, 2026) com média ± desvio-padrão e intervalo de confiança 95% via bootstrap por documento.
- Confronto justo entre 6 modelos:
  (M1) Baseline Só-Tipos Ontológicos
  (M2) TF-IDF (1-3 ngrams) + Regressão Logística (C ajustado na validação)
  (M3) Zero-Shot NLI Encoder (`typeform/distilbert-base-uncased-mnli`)
  (M4) Encoder Congelado + Linear Probe (com regularização, clipping e seleção na validação)
  (M5) PEFT / LoRA em `distilbert-base-uncased` (3 seeds)
  (M6) PEFT / LoRA em `microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext` (PubMedBERT, 3 seeds)
"""

import gc
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from peft import LoraConfig, TaskType, get_peft_model
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score, precision_score, recall_score
from sklearn.preprocessing import OneHotEncoder
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_cosine_schedule_with_warmup, pipeline

PROJ3_DIR = Path(__file__).resolve().parent.parent
PROC_DIR = PROJ3_DIR / "data" / "processed"
LORA_OUT_DIR = PROJ3_DIR / "models" / "lora_clinical_re"
LORA_OUT_DIR.mkdir(parents=True, exist_ok=True)

SPECIAL_TOKENS = ["[E1]", "[/E1]", "[E2]", "[/E2]"]
DEFAULT_SEEDS = [42, 137, 2026]


def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class MarkedRelationDataset(Dataset):
    """Stores tokenized sequences unpadded; dynamic per-batch padding speeds up GPU training ~3x with identical math."""

    def __init__(self, texts: list[str], labels: list[int], tokenizer, max_len: int = 160):
        enc = tokenizer(
            texts,
            truncation=True,
            padding=False,
            max_length=max_len,
        )
        self.input_ids = enc["input_ids"]
        self.attention_mask = enc["attention_mask"]
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return {
            "input_ids": self.input_ids[idx],
            "attention_mask": self.attention_mask[idx],
            "labels": self.labels[idx],
        }


def _make_dynamic_collator(pad_token_id: int):
    def _collate(batch: list[dict]) -> dict:
        max_l = max(len(x["input_ids"]) for x in batch)
        input_ids = []
        attn_mask = []
        labels = []
        for x in batch:
            pad_n = max_l - len(x["input_ids"])
            input_ids.append(x["input_ids"] + [pad_token_id] * pad_n)
            attn_mask.append(x["attention_mask"] + [0] * pad_n)
            labels.append(x["labels"])
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attn_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }

    return _collate


def bootstrap_ci_by_doc(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    doc_ids: np.ndarray,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict:
    """Computes 95% bootstrap confidence intervals resampling at the document (patient) level."""
    rng = np.random.default_rng(seed)
    unique_docs = np.unique(doc_ids)
    doc_to_idx = {d: np.where(doc_ids == d)[0] for d in unique_docs}
    macro_samples = []
    weighted_samples = []
    for _ in range(n_boot):
        sampled_docs = rng.choice(unique_docs, size=len(unique_docs), replace=True)
        idx = np.concatenate([doc_to_idx[d] for d in sampled_docs])
        yt, yp = y_true[idx], y_pred[idx]
        macro_samples.append(f1_score(yt, yp, average="macro", zero_division=0))
        weighted_samples.append(f1_score(yt, yp, average="weighted", zero_division=0))
    return {
        "macro_f1_ci95": [round(float(np.percentile(macro_samples, 2.5)), 4), round(float(np.percentile(macro_samples, 97.5)), 4)],
        "weighted_f1_ci95": [round(float(np.percentile(weighted_samples, 2.5)), 4), round(float(np.percentile(weighted_samples, 97.5)), 4)],
    }


def _metrics_dict(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    labels_list: list[str],
    doc_ids: np.ndarray,
    elapsed: float,
    extra: dict | None = None,
) -> dict:
    pos_indices = [i for i, lbl in enumerate(labels_list) if lbl != "NONE"]
    rep = classification_report(
        y_true, y_pred, labels=list(range(len(labels_list))), target_names=labels_list, output_dict=True, zero_division=0
    )
    cis = bootstrap_ci_by_doc(y_true, y_pred, doc_ids, n_boot=600, seed=42)
    res = {
        "macro_precision": round(float(precision_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "macro_recall": round(float(recall_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "macro_f1_ci95": cis["macro_f1_ci95"],
        "weighted_f1": round(float(f1_score(y_true, y_pred, average="weighted", zero_division=0)), 4),
        "weighted_f1_ci95": cis["weighted_f1_ci95"],
        "positive_f1_no_none": round(
            float(f1_score(y_true, y_pred, labels=pos_indices, average="macro", zero_division=0)), 4
        ),
        "per_class_f1": {lbl: round(float(rep[lbl]["f1-score"]), 4) for lbl in labels_list},
        "per_class_support": {lbl: int(rep[lbl]["support"]) for lbl in labels_list},
        "latency_sec": round(elapsed, 2),
    }
    if extra:
        res.update(extra)
    return res


def _detect_lora_targets(model) -> tuple[list[str], list[str]]:
    mod_names = [n for n, _ in model.named_modules()]
    if any("q_lin" in n for n in mod_names):
        return ["q_lin", "k_lin", "v_lin", "out_lin"], ["classifier", "pre_classifier"]
    # Standard Hu et al. (2022) attention-only LoRA for BERT/PubMedBERT (avoids 3072-dim FFN dense cuBLAS pressure on 6GB VRAM)
    return ["query", "key", "value"], ["classifier"]


def _eval_saved_lora_checkpoint(
    adapter_dir: Path,
    val_texts: list[str],
    y_val: np.ndarray,
    test_texts: list[str],
    y_test: np.ndarray,
    valid_labels: list[str],
    device: str,
    seed: int,
) -> dict:
    from peft import PeftConfig, PeftModel

    t0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(str(adapter_dir))
    peft_cfg = PeftConfig.from_pretrained(str(adapter_dir))
    base = AutoModelForSequenceClassification.from_pretrained(
        peft_cfg.base_model_name_or_path, num_labels=len(valid_labels), attn_implementation="eager"
    )
    base.resize_token_embeddings(len(tok))
    peft_model = PeftModel.from_pretrained(base, str(adapter_dir)).to(device)
    peft_model.eval()

    total_params = sum(p.numel() for p in peft_model.parameters())
    trainable_params = sum(p.numel() for n, p in peft_model.named_parameters() if "lora_" in n or "classifier" in n)
    trainable_pct = round(trainable_params / total_params * 100, 3)

    collate_fn = _make_dynamic_collator(tok.pad_token_id or 0)
    val_ld = DataLoader(MarkedRelationDataset(val_texts, y_val.tolist(), tok, max_len=160), batch_size=64, shuffle=False, collate_fn=collate_fn)
    test_ld = DataLoader(MarkedRelationDataset(test_texts, y_test.tolist(), tok, max_len=160), batch_size=64, shuffle=False, collate_fn=collate_fn)

    val_preds, test_preds = [], []
    with torch.no_grad():
        for batch in val_ld:
            inp = {k: v.to(device) for k, v in batch.items() if k != "labels"}
            val_preds.extend(torch.argmax(peft_model(**inp).logits, dim=-1).cpu().tolist())
        for batch in test_ld:
            inp = {k: v.to(device) for k, v in batch.items() if k != "labels"}
            test_preds.extend(torch.argmax(peft_model(**inp).logits, dim=-1).cpu().tolist())
    val_f1 = float(f1_score(y_val, val_preds, average="macro", zero_division=0))

    del peft_model, base
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "seed": seed,
        "best_epoch": -1,
        "best_val_macro_f1": round(val_f1, 4),
        "test_preds": np.array(test_preds),
        "total_params": total_params,
        "trainable_params": trainable_params,
        "trainable_pct": trainable_pct,
        "epoch_history": [],
        "elapsed": time.perf_counter() - t0,
    }


def _train_single_lora_run(
    backbone_model: str,
    train_texts: list[str],
    y_train: np.ndarray,
    val_texts: list[str],
    y_val: np.ndarray,
    test_texts: list[str],
    y_test: np.ndarray,
    valid_labels: list[str],
    label2id: dict,
    id2label: dict,
    cls_weights_t: torch.Tensor,
    device: str,
    seed: int,
    epochs: int = 5,
    lora_r: int = 16,
    lora_alpha: int = 32,
    lr: float = 3e-4,
    batch_size: int = 32,
    save_dir: Path | None = None,
) -> dict:
    set_all_seeds(seed)
    t0 = time.perf_counter()

    tokenizer = AutoTokenizer.from_pretrained(backbone_model)
    tokenizer.add_special_tokens({"additional_special_tokens": SPECIAL_TOKENS})

    train_ds = MarkedRelationDataset(train_texts, y_train.tolist(), tokenizer, max_len=160)
    val_ds = MarkedRelationDataset(val_texts, y_val.tolist(), tokenizer, max_len=160)
    test_ds = MarkedRelationDataset(test_texts, y_test.tolist(), tokenizer, max_len=160)

    gen = torch.Generator().manual_seed(seed)
    collate_fn = _make_dynamic_collator(tokenizer.pad_token_id or 0)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, generator=gen, collate_fn=collate_fn)
    val_loader = DataLoader(val_ds, batch_size=64, shuffle=False, collate_fn=collate_fn)
    test_loader = DataLoader(test_ds, batch_size=64, shuffle=False, collate_fn=collate_fn)

    base = AutoModelForSequenceClassification.from_pretrained(
        backbone_model, num_labels=len(valid_labels), id2label=id2label, label2id=label2id, attn_implementation="eager"
    )
    base.resize_token_embeddings(len(tokenizer))
    target_mods, modules_to_save = _detect_lora_targets(base)
    lora_cfg = LoraConfig(
        task_type=TaskType.SEQ_CLS,
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=0.1,
        target_modules=target_mods,
        modules_to_save=modules_to_save,
    )
    peft_model = get_peft_model(base, lora_cfg).to(device)

    total_params = sum(p.numel() for p in peft_model.parameters())
    trainable_params = sum(p.numel() for p in peft_model.parameters() if p.requires_grad)
    trainable_pct = round(trainable_params / total_params * 100, 3)

    loss_fn = nn.CrossEntropyLoss(weight=cls_weights_t)
    optimizer = torch.optim.AdamW(peft_model.parameters(), lr=lr, weight_decay=0.01)
    total_steps = len(train_loader) * epochs
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=max(1, int(0.1 * total_steps)), num_training_steps=total_steps
    )
    use_amp = False
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_val_f1 = -1.0
    best_epoch = 0
    best_state = None
    epoch_history = []

    for ep in range(1, epochs + 1):
        peft_model.train()
        running_loss = 0.0
        for batch in train_loader:
            optimizer.zero_grad(set_to_none=True)
            inp = {k: v.to(device) for k, v in batch.items() if k != "labels"}
            lbls = batch["labels"].to(device)
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = peft_model(**inp).logits
                loss = loss_fn(logits, lbls)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(peft_model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            running_loss += float(loss.item())

        peft_model.eval()
        val_preds = []
        with torch.no_grad():
            for batch in val_loader:
                inp = {k: v.to(device) for k, v in batch.items() if k != "labels"}
                with torch.amp.autocast("cuda", enabled=use_amp):
                    val_preds.extend(torch.argmax(peft_model(**inp).logits, dim=-1).cpu().tolist())
        val_f1 = float(f1_score(y_val, val_preds, average="macro", zero_division=0))
        epoch_history.append(
            {
                "epoch": ep,
                "train_loss": round(running_loss / max(1, len(train_loader)), 4),
                "val_macro_f1": round(val_f1, 4),
            }
        )
        print(
            f"    [{backbone_model.split('/')[-1]} | seed={seed}] Época {ep}/{epochs}: "
            f"Loss={running_loss/max(1,len(train_loader)):.4f} | Val Macro-F1={val_f1:.4f}"
        )
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_epoch = ep
            best_state = {k: v.detach().cpu().clone() for k, v in peft_model.state_dict().items()}

    # Restore best-on-validation weights BEFORE evaluating on held-out test set
    if best_state is not None:
        peft_model.load_state_dict(best_state)
    peft_model.eval()
    test_preds = []
    with torch.no_grad():
        for batch in test_loader:
            inp = {k: v.to(device) for k, v in batch.items() if k != "labels"}
            with torch.amp.autocast("cuda", enabled=use_amp):
                test_preds.extend(torch.argmax(peft_model(**inp).logits, dim=-1).cpu().tolist())

    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)
        peft_model.save_pretrained(str(save_dir))
        tokenizer.save_pretrained(str(save_dir))

    elapsed = time.perf_counter() - t0
    del peft_model, base, optimizer, scheduler, best_state
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "seed": seed,
        "best_epoch": best_epoch,
        "best_val_macro_f1": round(best_val_f1, 4),
        "test_preds": np.array(test_preds),
        "total_params": total_params,
        "trainable_params": trainable_params,
        "trainable_pct": trainable_pct,
        "epoch_history": epoch_history,
        "elapsed": elapsed,
    }


def run_maccrobat_re_tournament_and_train_lora(
    seeds: list[int] | None = None,
    epochs_lora: int = 5,
    lora_r: int = 16,
    lora_alpha: int = 32,
) -> dict:
    seeds = seeds or DEFAULT_SEEDS
    print("\n" + "=" * 78)
    print("TORNEIO MACCROBAT2020 GOLD RE (C4/C5 CORRIGIDOS) — TRAIN / VAL / TEST + MULTI-SEED")
    print("=" * 78)

    df = pd.read_csv(PROC_DIR / "maccrobat_gold_re.csv")
    df["gold_label"] = df["brat_rel"].astype(str)
    counts = df["gold_label"].value_counts()
    valid_labels = sorted(counts[counts >= 20].index.tolist())
    df = df[df["gold_label"].isin(valid_labels)].copy()

    label2id = {lbl: i for i, lbl in enumerate(valid_labels)}
    id2label = {i: lbl for lbl, i in label2id.items()}
    df["y"] = df["gold_label"].map(label2id)

    df["typed_marked_sentence"] = df.apply(
        lambda r: str(r["marked_sentence"])
        .replace("[E1]", f"[E1] ({r['e1_type']})")
        .replace("[E2]", f"[E2] ({r['e2_type']})"),
        axis=1,
    )

    train_df = df[df["split"] == "train"].reset_index(drop=True)
    val_df = df[df["split"] == "val"].reset_index(drop=True)
    test_df = df[df["split"] == "test"].reset_index(drop=True)

    assert len(set(train_df["doc_id"]) & set(val_df["doc_id"])) == 0
    assert len(set(train_df["doc_id"]) & set(test_df["doc_id"])) == 0
    assert len(set(val_df["doc_id"]) & set(test_df["doc_id"])) == 0

    y_train = train_df["y"].to_numpy()
    y_val = val_df["y"].to_numpy()
    y_test = test_df["y"].to_numpy()
    test_docs = test_df["doc_id"].astype(str).to_numpy()

    print(
        f"  -> Instâncias Gold: Treino={len(train_df)} ({train_df['doc_id'].nunique()} docs) | "
        f"Val={len(val_df)} ({val_df['doc_id'].nunique()} docs) | "
        f"Teste={len(test_df)} ({test_df['doc_id'].nunique()} docs)"
    )
    print(f"  -> Classes avaliadas ({len(valid_labels)}): {valid_labels}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
    results = {}

    # ------------------------------------------------------------------
    # M1. Baseline Só-Tipos Ontológicos
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    ohe = OneHotEncoder(handle_unknown="ignore")
    X_tr_types = ohe.fit_transform(train_df[["e1_type", "e2_type"]])
    X_va_types = ohe.transform(val_df[["e1_type", "e2_type"]])
    X_te_types = ohe.transform(test_df[["e1_type", "e2_type"]])
    best_m1, best_m1_val = None, -1.0
    for c_val in (0.5, 1.0, 2.0):
        clf = LogisticRegression(max_iter=600, class_weight="balanced", C=c_val, random_state=42)
        clf.fit(X_tr_types, y_train)
        vf1 = f1_score(y_val, clf.predict(X_va_types), average="macro", zero_division=0)
        if vf1 > best_m1_val:
            best_m1_val = vf1
            best_m1 = clf
    pred_types = best_m1.predict(X_te_types)
    results["M1_TypeOnly_Audit_Baseline"] = _metrics_dict(
        y_test,
        pred_types,
        valid_labels,
        test_docs,
        time.perf_counter() - t0,
        {
            "description": "Auditoria Slide 18: apenas par de tipos (e1_type, e2_type), zero texto",
            "val_macro_f1": round(float(best_m1_val), 4),
        },
    )
    print(f"  [M1 Só-Tipos] Val Macro-F1={best_m1_val:.4f} | Test Macro-F1={results['M1_TypeOnly_Audit_Baseline']['macro_f1']:.4f}")

    # ------------------------------------------------------------------
    # M2. TF-IDF N-Grams (1,3) da janela real + Tipos (C ajustado em val)
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    tfidf = TfidfVectorizer(ngram_range=(1, 3), max_features=12000, sublinear_tf=True)

    def _make_tfidf_str(sub_df: pd.DataFrame) -> pd.Series:
        return (
            "SIG_"
            + sub_df["e1_type"].astype(str)
            + "_TO_"
            + sub_df["e2_type"].astype(str)
            + " DIST_"
            + pd.cut(sub_df["char_distance"], bins=[-1, 5, 20, 60, 150, 9999], labels=["TINY", "SHORT", "MED", "LONG", "FAR"]).astype(str)
            + " "
            + sub_df["between_text"].fillna("").astype(str)
            + " "
            + sub_df["raw_sentence"].fillna("").astype(str)
        )

    X_tr_tfidf = tfidf.fit_transform(_make_tfidf_str(train_df))
    X_va_tfidf = tfidf.transform(_make_tfidf_str(val_df))
    X_te_tfidf = tfidf.transform(_make_tfidf_str(test_df))

    best_lr, best_lr_val, best_c = None, -1.0, 1.0
    for c_val in (0.5, 1.0, 2.0, 4.0):
        clf = LogisticRegression(max_iter=1000, class_weight="balanced", C=c_val, random_state=42)
        clf.fit(X_tr_tfidf, y_train)
        vf1 = f1_score(y_val, clf.predict(X_va_tfidf), average="macro", zero_division=0)
        if vf1 > best_lr_val:
            best_lr_val = vf1
            best_lr = clf
            best_c = c_val
    pred_lr = best_lr.predict(X_te_tfidf)
    results["M2_P2_WindowFixed_TFIDF_LR"] = _metrics_dict(
        y_test,
        pred_lr,
        valid_labels,
        test_docs,
        time.perf_counter() - t0,
        {
            "description": f"TF-IDF (1-3 ngrams) + Assinatura de Tipo + Distância + LR (C={best_c} selecionado em val)",
            "val_macro_f1": round(float(best_lr_val), 4),
            "selected_C": best_c,
        },
    )
    print(f"  [M2 TF-IDF+LR] Val Macro-F1={best_lr_val:.4f} | Test Macro-F1={results['M2_P2_WindowFixed_TFIDF_LR']['macro_f1']:.4f}")

    # ------------------------------------------------------------------
    # M3. Zero-Shot NLI Encoder (threshold calibrado na validação!)
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    nli_pipe = pipeline(
        "zero-shot-classification",
        model="typeform/distilbert-base-uncased-mnli",
        device=0 if device == "cuda" else -1,
    )
    phrase_to_lbl = {
        "one entity modifies or describes the other": "MODIFY",
        "the first event happens before the second": "BEFORE",
        "the first event happens after the second": "AFTER",
        "both mentions refer to the same thing": "IDENTICAL",
        "one procedure is part of the other": "SUB_PROCEDURE",
        "the first event causes the second": "CAUSE",
        "the two events happen at the same time": "OVERLAP",
    }
    active_phrases = [p for p, l in phrase_to_lbl.items() if l in label2id]

    # Sample up to 600 val rows to tune the NONE threshold without overfitting test
    val_sub = val_df.head(600)
    val_premises = [
        f"In '{r['raw_sentence']}', the relation between '{r['e1_text']}' ({r['e1_type']}) and '{r['e2_text']}' ({r['e2_type']})."
        for _, r in val_sub.iterrows()
    ]
    nli_val_outs = nli_pipe(val_premises, candidate_labels=active_phrases, batch_size=32)
    best_thr, best_nli_val = 0.25, -1.0
    for thr in (0.18, 0.25, 0.32, 0.40, 0.50):
        vp = []
        for o in nli_val_outs:
            if float(o["scores"][0]) < thr and "NONE" in label2id:
                vp.append(label2id["NONE"])
            else:
                vp.append(label2id[phrase_to_lbl[o["labels"][0]]])
        vf1 = f1_score(val_sub["y"].to_numpy(), vp, average="macro", zero_division=0)
        if vf1 > best_nli_val:
            best_nli_val = vf1
            best_thr = thr

    test_premises = [
        f"In '{r['raw_sentence']}', the relation between '{r['e1_text']}' ({r['e1_type']}) and '{r['e2_text']}' ({r['e2_type']})."
        for _, r in test_df.iterrows()
    ]
    nli_test_outs = nli_pipe(test_premises, candidate_labels=active_phrases, batch_size=32)
    pred_nli = [
        label2id["NONE"] if (float(o["scores"][0]) < best_thr and "NONE" in label2id) else label2id[phrase_to_lbl[o["labels"][0]]]
        for o in nli_test_outs
    ]
    del nli_pipe
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    results["M3_ZeroShot_NLI_Encoder"] = _metrics_dict(
        y_test,
        np.array(pred_nli),
        valid_labels,
        test_docs,
        time.perf_counter() - t0,
        {
            "description": f"Zero-Shot NLI Encoder (distilbert-mnli, limiar NONE={best_thr} calibrado em val)",
            "val_macro_f1_subset": round(float(best_nli_val), 4),
            "selected_threshold": best_thr,
        },
    )
    print(f"  [M3 Zero-Shot NLI] Test Macro-F1={results['M3_ZeroShot_NLI_Encoder']['macro_f1']:.4f}")

    # Class weights (smoothed sqrt inverse frequency to avoid rare-class collapse)
    cls_counts = np.bincount(y_train, minlength=len(valid_labels)).astype(np.float32)
    cls_weights = (len(y_train) / (len(valid_labels) * np.maximum(cls_counts, 1.0))) ** 0.35
    cls_weights_t = torch.tensor(cls_weights, dtype=torch.float32).to(device)

    train_texts = train_df["typed_marked_sentence"].tolist()
    val_texts = val_df["typed_marked_sentence"].tolist()
    test_texts = test_df["typed_marked_sentence"].tolist()

    # ------------------------------------------------------------------
    # M4. Frozen DistilBERT + Linear Probe (corrigido: lr=5e-4, clipping, val selection)
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    set_all_seeds(42)
    probe_tok = AutoTokenizer.from_pretrained("distilbert-base-uncased")
    probe_tok.add_special_tokens({"additional_special_tokens": SPECIAL_TOKENS})
    tr_ds_p = MarkedRelationDataset(train_texts, y_train.tolist(), probe_tok, max_len=160)
    va_ds_p = MarkedRelationDataset(val_texts, y_val.tolist(), probe_tok, max_len=160)
    te_ds_p = MarkedRelationDataset(test_texts, y_test.tolist(), probe_tok, max_len=160)
    collate_p = _make_dynamic_collator(probe_tok.pad_token_id or 0)
    tr_ld_p = DataLoader(tr_ds_p, batch_size=32, shuffle=True, collate_fn=collate_p)
    va_ld_p = DataLoader(va_ds_p, batch_size=64, shuffle=False, collate_fn=collate_p)
    te_ld_p = DataLoader(te_ds_p, batch_size=64, shuffle=False, collate_fn=collate_p)

    probe_model = AutoModelForSequenceClassification.from_pretrained(
        "distilbert-base-uncased", num_labels=len(valid_labels), id2label=id2label, label2id=label2id, attn_implementation="eager"
    )
    probe_model.resize_token_embeddings(len(probe_tok))
    for name, param in probe_model.named_parameters():
        if "classifier" not in name and "pre_classifier" not in name:
            param.requires_grad = False
    probe_model.to(device)
    opt_probe = torch.optim.AdamW([p for p in probe_model.parameters() if p.requires_grad], lr=5e-4, weight_decay=0.01)
    loss_fn_p = nn.CrossEntropyLoss(weight=cls_weights_t)

    best_probe_val = -1.0
    best_probe_state = None
    for ep in range(1, 6):
        probe_model.train()
        for batch in tr_ld_p:
            opt_probe.zero_grad(set_to_none=True)
            inp = {k: v.to(device) for k, v in batch.items() if k != "labels"}
            loss = loss_fn_p(probe_model(**inp).logits, batch["labels"].to(device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(probe_model.parameters(), 1.0)
            opt_probe.step()
        probe_model.eval()
        vp = []
        with torch.no_grad():
            for batch in va_ld_p:
                inp = {k: v.to(device) for k, v in batch.items() if k != "labels"}
                vp.extend(torch.argmax(probe_model(**inp).logits, dim=-1).cpu().tolist())
        vf1 = float(f1_score(y_val, vp, average="macro", zero_division=0))
        if vf1 > best_probe_val:
            best_probe_val = vf1
            best_probe_state = {k: v.detach().cpu().clone() for k, v in probe_model.state_dict().items()}

    if best_probe_state is not None:
        probe_model.load_state_dict(best_probe_state)
    probe_model.eval()
    preds_probe = []
    with torch.no_grad():
        for batch in te_ld_p:
            inp = {k: v.to(device) for k, v in batch.items() if k != "labels"}
            preds_probe.extend(torch.argmax(probe_model(**inp).logits, dim=-1).cpu().tolist())

    del probe_model, best_probe_state
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    results["M4_FrozenEncoder_LinearProbe"] = _metrics_dict(
        y_test,
        np.array(preds_probe),
        valid_labels,
        test_docs,
        time.perf_counter() - t0,
        {
            "description": "DistilBERT congelado + Linear Probe (lr=5e-4, clipping, melhor época em val)",
            "val_macro_f1": round(float(best_probe_val), 4),
            "predicted_class_distribution": {
                id2label[int(k)]: int(v) for k, v in zip(*np.unique(preds_probe, return_counts=True))
            },
        },
    )
    print(
        f"  [M4 Frozen Probe] Val Macro-F1={best_probe_val:.4f} | "
        f"Test Macro-F1={results['M4_FrozenEncoder_LinearProbe']['macro_f1']:.4f}"
    )

    # ------------------------------------------------------------------
    # M5 & M6. PEFT / LoRA Multi-Seed: DistilBERT vs PubMedBERT
    # ------------------------------------------------------------------
    lora_specs = [
        ("M5_LoRA_DistilBERT", "distilbert-base-uncased", 3e-4, 24, 5),
        ("M6_LoRA_PubMedBERT", "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext", 3e-4, 16, 4),
    ]

    overall_best_val = -1.0
    overall_best_key = ""
    overall_best_backbone = ""
    overall_best_dir = LORA_OUT_DIR

    for model_key, backbone_name, lr_val, bs_val, ep_count in lora_specs:
        print(f"\n  [{model_key}] Treinando {backbone_name} com LoRA (r={lora_r}, alpha={lora_alpha}) em {len(seeds)} seeds: {seeds}...")
        seed_runs = []
        best_seed_val = -1.0
        best_seed_run = None
        cand_dir = PROJ3_DIR / "models" / f"lora_{model_key.lower()}"

        for sd in seeds:
            tmp_dir = cand_dir / f"seed_{sd}"
            if (tmp_dir / "adapter_config.json").exists():
                print(f"    -> [{model_key} seed={sd}] Reaproveitando checkpoint salvo em {tmp_dir}...")
                run_out = _eval_saved_lora_checkpoint(
                    tmp_dir, val_texts, y_val, test_texts, y_test, valid_labels, device, sd
                )
            else:
                run_out = _train_single_lora_run(
                    backbone_model=backbone_name,
                    train_texts=train_texts,
                    y_train=y_train,
                    val_texts=val_texts,
                    y_val=y_val,
                    test_texts=test_texts,
                    y_test=y_test,
                    valid_labels=valid_labels,
                    label2id=label2id,
                    id2label=id2label,
                    cls_weights_t=cls_weights_t,
                    device=device,
                    seed=sd,
                    epochs=ep_count,
                    lora_r=lora_r,
                    lora_alpha=lora_alpha,
                    lr=lr_val,
                    batch_size=bs_val,
                    save_dir=tmp_dir,
                )
            seed_m = _metrics_dict(y_test, run_out["test_preds"], valid_labels, test_docs, run_out["elapsed"])
            seed_runs.append(
                {
                    "seed": sd,
                    "best_epoch": run_out["best_epoch"],
                    "val_macro_f1": run_out["best_val_macro_f1"],
                    "test_macro_f1": seed_m["macro_f1"],
                    "test_weighted_f1": seed_m["weighted_f1"],
                    "positive_f1_no_none": seed_m["positive_f1_no_none"],
                    "per_class_f1": seed_m["per_class_f1"],
                    "epoch_history": run_out["epoch_history"],
                    "latency_sec": round(run_out["elapsed"], 2),
                }
            )
            print(
                f"    -> [{model_key} seed={sd}] Best Ep={run_out['best_epoch']} | "
                f"Val Macro-F1={run_out['best_val_macro_f1']:.4f} | Test Macro-F1={seed_m['macro_f1']:.4f} | "
                f"Weighted-F1={seed_m['weighted_f1']:.4f}"
            )
            if run_out["best_val_macro_f1"] > best_seed_val:
                best_seed_val = run_out["best_val_macro_f1"]
                best_seed_run = (run_out, seed_m, tmp_dir)

        macro_f1s = [r["test_macro_f1"] for r in seed_runs]
        weighted_f1s = [r["test_weighted_f1"] for r in seed_runs]
        pos_f1s = [r["positive_f1_no_none"] for r in seed_runs]
        best_run_obj, best_seed_metrics, best_tmp_dir = best_seed_run

        agg_entry = dict(best_seed_metrics)
        agg_entry.update(
            {
                "description": f"PEFT/LoRA ({backbone_name}, r={lora_r}, alpha={lora_alpha}) em {len(seeds)} seeds, selecionado em val",
                "backbone": backbone_name,
                "seeds": seeds,
                "macro_f1": round(float(np.mean(macro_f1s)), 4),
                "macro_f1_std": round(float(np.std(macro_f1s, ddof=0)), 4),
                "weighted_f1": round(float(np.mean(weighted_f1s)), 4),
                "weighted_f1_std": round(float(np.std(weighted_f1s, ddof=0)), 4),
                "positive_f1_no_none": round(float(np.mean(pos_f1s)), 4),
                "best_seed": best_run_obj["seed"],
                "best_val_macro_f1": best_run_obj["best_val_macro_f1"],
                "best_seed_test_macro_f1": best_seed_metrics["macro_f1"],
                "total_params": best_run_obj["total_params"],
                "trainable_params": best_run_obj["trainable_params"],
                "trainable_pct": best_run_obj["trainable_pct"],
                "epoch_history": best_run_obj["epoch_history"],
                "seed_runs": seed_runs,
            }
        )
        results[model_key] = agg_entry
        print(
            f"  [{model_key} AGG {len(seeds)} seeds] Test Macro-F1 = {agg_entry['macro_f1']:.4f} ± {agg_entry['macro_f1_std']:.4f} | "
            f"Weighted-F1 = {agg_entry['weighted_f1']:.4f} ± {agg_entry['weighted_f1_std']:.4f}"
        )

        if best_seed_val > overall_best_val:
            overall_best_val = best_seed_val
            overall_best_key = model_key
            overall_best_backbone = backbone_name
            # Copy best checkpoint to canonical LORA_OUT_DIR
            import shutil

            if LORA_OUT_DIR.exists():
                for f in LORA_OUT_DIR.iterdir():
                    if f.is_file():
                        f.unlink()
            for f in best_tmp_dir.iterdir():
                if f.is_file():
                    shutil.copy2(f, LORA_OUT_DIR / f.name)

    # Keep canonical alias for downstream compatibility pointing to the winning LoRA model
    results["M5_PEFT_LoRA_EntityMarkers"] = dict(results[overall_best_key])
    results["M5_PEFT_LoRA_EntityMarkers"]["selected_winner"] = overall_best_key

    payload = {
        "selected_lora_model": overall_best_key,
        "backbone": overall_best_backbone,
        "device": device,
        "seeds": seeds,
        "split_protocol": "document_disjoint_70_15_15_val_model_selection",
        "train_docs": int(train_df["doc_id"].nunique()),
        "val_docs": int(val_df["doc_id"].nunique()),
        "test_docs": int(test_df["doc_id"].nunique()),
        "train_size": len(train_df),
        "val_size": len(val_df),
        "test_size": len(test_df),
        "labels": valid_labels,
        "models": results,
    }
    (PROC_DIR / "maccrobat_lora_re_benchmark.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (LORA_OUT_DIR / "label_map.json").write_text(
        json.dumps(
            {
                "label2id": label2id,
                "id2label": {str(k): v for k, v in id2label.items()},
                "selected_model_key": overall_best_key,
                "backbone": overall_best_backbone,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\n  -> [OK] Melhor adaptador PEFT/LoRA ({overall_best_key}, val={overall_best_val:.4f}) salvo em {LORA_OUT_DIR}!")
    return payload


class LoRAClinicalRelationPredictor:
    """Loads our trained PEFT/LoRA adapter to score ALL intra-sentence clinical entity pairs in batches."""

    def __init__(self, adapter_dir: Path = LORA_OUT_DIR):
        from peft import PeftConfig, PeftModel
        from transformers.utils import logging as hf_logging

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        if self.device == "cuda":
            torch.backends.cuda.enable_flash_sdp(False)
            torch.backends.cuda.enable_mem_efficient_sdp(False)
        maps = json.loads((adapter_dir / "label_map.json").read_text(encoding="utf-8"))
        self.id2label = {int(k): v for k, v in maps["id2label"].items()}
        self.backbone = maps.get("backbone", "")
        prev_verbosity = hf_logging.get_verbosity()
        hf_logging.set_verbosity_error()
        hf_logging.disable_progress_bar()
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(str(adapter_dir))
            peft_cfg = PeftConfig.from_pretrained(str(adapter_dir))
            # Base checkpoint is an MLM (`distilbert-base-uncased`); PeftModel.from_pretrained
            # immediately loads our trained `classifier`, `pre_classifier`, `word_embeddings`
            # (with [E1]/[E2]) and LoRA A/B weights from `adapter_model.safetensors`.
            base = AutoModelForSequenceClassification.from_pretrained(
                peft_cfg.base_model_name_or_path, num_labels=len(self.id2label), attn_implementation="eager"
            )
            base.resize_token_embeddings(len(self.tokenizer), mean_resizing=False)
            self.model = PeftModel.from_pretrained(base, str(adapter_dir)).to(self.device)
        finally:
            hf_logging.set_verbosity(prev_verbosity)
        self.model.eval()

    @torch.no_grad()
    def predict_pairs(self, candidates: list[dict], batch_size: int = 64) -> list[dict]:
        if not candidates:
            return []
        prompts = [c["typed_marked_sentence"] for c in candidates]
        out = []
        use_amp = False
        for i in range(0, len(prompts), batch_size):
            batch_p = prompts[i : i + batch_size]
            enc = self.tokenizer(
                batch_p, truncation=True, padding=True, max_length=160, return_tensors="pt"
            ).to(self.device)
            with torch.amp.autocast("cuda", enabled=use_amp):
                probs = torch.softmax(self.model(**enc).logits, dim=-1).float().cpu().numpy()
            for c_obj, pr in zip(candidates[i : i + batch_size], probs):
                best_i = int(np.argmax(pr))
                lbl = self.id2label[best_i]
                conf = float(pr[best_i])
                c_copy = dict(c_obj)
                c_copy["predicted_relation"] = lbl
                c_copy["relation_confidence"] = round(conf, 4)
                c_copy["prob_distribution"] = {self.id2label[k]: round(float(pr[k]), 4) for k in range(len(pr))}
                out.append(c_copy)
        return out


if __name__ == "__main__":
    run_maccrobat_re_tournament_and_train_lora()
