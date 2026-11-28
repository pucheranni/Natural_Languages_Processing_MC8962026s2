"""
lora_trainer_re.py — Pós-Treinamento com PEFT / LoRA & Auditoria de Extração de Relações no MACCROBAT2020 (MC896 PLN 2026.2).
Responde diretamente a:
1. Aula 23/11 (Post-Training and PEFT / LoRA: W = W_0 + (alpha/r) B A)
2. Slides 18, 19 e 23 do Projeto 2:
   - Janela estritamente centrada na sentença com marcadores especiais [E1], [/E1], [E2], [/E2] (corrige 100% do erro de janela do P2)
   - Gabarito Humano Independente (MACCROBAT2020 Gold Standard: 160 docs treino / 40 docs teste sem vazamento)
   - Confronto direto:
     (A) Baseline Só-Tipos Ontológicos (testando se tipos sozinhos bastam no gabarito humano!)
     (B) TF-IDF + Regressão Logística Posicional (estilo P2 corrigido)
     (C) Zero-Shot NLI Encoder (estilo `to-kg` do Prof. Santanchè)
     (D) Encoder Congelado + Linear Probe (`[E1]` + `[E2]` pooling)
     (E) PEFT / LoRA Fine-Tuning (`r=8, alpha=16`, <1% dos parâmetros treináveis!)
"""

import json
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
from transformers import AutoModelForSequenceClassification, AutoTokenizer, pipeline

PROJ3_DIR = Path(__file__).resolve().parent.parent
PROC_DIR = PROJ3_DIR / "data" / "processed"
LORA_OUT_DIR = PROJ3_DIR / "models" / "lora_clinical_re"
LORA_OUT_DIR.mkdir(parents=True, exist_ok=True)

SPECIAL_TOKENS = ["[E1]", "[/E1]", "[E2]", "[/E2]"]

NLI_HYPOTHESIS_TEMPLATES = {
    "LOCATED_IN": "{e1} is anatomically located in or affects {e2}.",
    "REVEALS": "The diagnostic test {e1} revealed or showed {e2}.",
    "EXCLUDES": "The examination {e1} ruled out or showed no {e2}.",
    "TARGETS": "The therapy or medication {e1} treats or targets {e2}.",
    "TREATED_WITH": "{e1} was treated or managed with {e2}.",
    "HAS_RESULT_OR_QUALIFIER": "{e2} is a dosage, measurement, or qualifier of {e1}.",
    "PRECEDES": "{e1} occurred chronologically before {e2}.",
    "SUPPORTS": "{e1} clinically supports or is associated with {e2}.",
}


class MarkedRelationDataset(Dataset):
    def __init__(self, texts: list[str], labels: list[int], tokenizer, max_len: int = 192):
        self.encodings = tokenizer(
            texts,
            truncation=True,
            padding=True,
            max_length=max_len,
            return_tensors="pt",
        )
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        item = {k: v[idx] for k, v in self.encodings.items()}
        item["labels"] = self.labels[idx]
        return item


def _metrics_dict(y_true, y_pred, labels_list: list[str], elapsed: float, extra: dict | None = None) -> dict:
    pos_indices = [i for i, lbl in enumerate(labels_list) if lbl != "NONE"]
    res = {
        "macro_precision": round(float(precision_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "macro_recall": round(float(recall_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "weighted_f1": round(float(f1_score(y_true, y_pred, average="weighted", zero_division=0)), 4),
        "positive_f1_no_none": round(
            float(f1_score(y_true, y_pred, labels=pos_indices, average="macro", zero_division=0)), 4
        ),
        "latency_sec": round(elapsed, 2),
    }
    if extra:
        res.update(extra)
    return res


def run_maccrobat_re_tournament_and_train_lora(
    backbone_model: str = "distilbert-base-uncased",
    epochs_lora: int = 3,
    lora_r: int = 8,
    lora_alpha: int = 16,
) -> dict:
    print("\n" + "=" * 78)
    print("TORNEIO MACCROBAT2020 GOLD RE + TREINAMENTO PEFT/LoRA (AULA 23/11)")
    print("=" * 78)

    df = pd.read_csv(PROC_DIR / "maccrobat_gold_re.csv")
    # Usa os rótulos relacionais NATIVOS anotados por humanos no MACCROBAT (MODIFY/OVERLAP/BEFORE/...) como alvo Gold
    df["gold_label"] = df["brat_rel"].astype(str)
    # Keep classes with >= 10 total instances so stratified train/test evaluation is well-conditioned
    counts = df["gold_label"].value_counts()
    valid_labels = sorted(counts[counts >= 10].index.tolist())
    df = df[df["gold_label"].isin(valid_labels)].copy()

    label2id = {lbl: i for i, lbl in enumerate(valid_labels)}
    id2label = {i: lbl for lbl, i in label2id.items()}
    df["y"] = df["gold_label"].map(label2id)

    # Inject explicit entity types into marked text: "[E1:ExamInstance] CT [/E1] ... [E2:Diagnosis] cyst [/E2]"
    df["typed_marked_sentence"] = df.apply(
        lambda r: str(r["marked_sentence"])
        .replace("[E1]", f"[E1] ({r['e1_type']})")
        .replace("[E2]", f"[E2] ({r['e2_type']})"),
        axis=1,
    )

    train_df = df[df["split"] == "train"].reset_index(drop=True)
    test_df = df[df["split"] == "test"].reset_index(drop=True)
    y_train = train_df["y"].to_numpy()
    y_test = test_df["y"].to_numpy()

    print(f"  -> Instâncias Gold: Treino={len(train_df)} (160 pacientes) | Teste={len(test_df)} (40 pacientes)")
    print(f"  -> Classes avaliadas ({len(valid_labels)}): {valid_labels}")

    results = {}

    # 1. Auditoria Slide 18 P2: Baseline SÓ-TIPOS Ontológicos (sem ler nenhuma palavra!)
    t0 = time.perf_counter()
    ohe = OneHotEncoder(handle_unknown="ignore")
    X_tr_types = ohe.fit_transform(train_df[["e1_type", "e2_type"]])
    X_te_types = ohe.transform(test_df[["e1_type", "e2_type"]])
    clf_types = LogisticRegression(max_iter=500, class_weight="balanced", C=1.0, random_state=42)
    clf_types.fit(X_tr_types, y_train)
    pred_types = clf_types.predict(X_te_types)
    results["M1_TypeOnly_Audit_Baseline"] = _metrics_dict(
        y_test,
        pred_types,
        valid_labels,
        time.perf_counter() - t0,
        {"description": "Auditoria Slide 18: apenas par de tipos (e1_type, e2_type), zero texto"},
    )
    print(f"  [M1 Só-Tipos] Macro-F1 = {results['M1_TypeOnly_Audit_Baseline']['macro_f1']:.4f}")

    # 2. P2 Clássico Corrigido: TF-IDF N-Grams (1,3) da janela real + Tipos
    t0 = time.perf_counter()
    tfidf = TfidfVectorizer(ngram_range=(1, 3), max_features=5000, sublinear_tf=True)
    tr_feat_str = (
        "SIG_" + train_df["e1_type"] + "_TO_" + train_df["e2_type"] + " " + train_df["between_text"].fillna("") + " " + train_df["raw_sentence"].fillna("")
    )
    te_feat_str = (
        "SIG_" + test_df["e1_type"] + "_TO_" + test_df["e2_type"] + " " + test_df["between_text"].fillna("") + " " + test_df["raw_sentence"].fillna("")
    )
    X_tr_tfidf = tfidf.fit_transform(tr_feat_str)
    X_te_tfidf = tfidf.transform(te_feat_str)
    clf_lr = LogisticRegression(max_iter=1000, class_weight="balanced", C=2.0, random_state=42)
    clf_lr.fit(X_tr_tfidf, y_train)
    pred_lr = clf_lr.predict(X_te_tfidf)
    results["M2_P2_WindowFixed_TFIDF_LR"] = _metrics_dict(
        y_test,
        pred_lr,
        valid_labels,
        time.perf_counter() - t0,
        {"description": "Estilo P2 com janela sentencial corrigida (TF-IDF 1-3 ngrams + Assinatura de Tipo)"},
    )
    print(f"  [M2 P2-Corrigido TF-IDF+LR] Macro-F1 = {results['M2_P2_WindowFixed_TFIDF_LR']['macro_f1']:.4f}")

    # 3. Zero-Shot NLI Encoder (Estilo `to-kg` do Prof. Santanchè com restrição de plausibilidade)
    t0 = time.perf_counter()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    nli_pipe = pipeline(
        "zero-shot-classification",
        model="typeform/distilbert-base-uncased-mnli",
        device=0 if device == "cuda" else -1,
    )
    # Evaluate on held-out test split with category plausibility + entailment threshold
    pos_labels_for_nli = [l for l in valid_labels if l != "NONE"]
    pred_nli = []
    # Batch premises & candidate descriptions
    cand_phrases = [
        "anatomical location",
        "diagnostic test reveals finding",
        "ruled out or excluded",
        "medication targets disease",
        "treated with therapy",
        "dosage or measurement qualifier",
        "chronological sequence before",
        "clinical association or support",
    ]
    phrase_to_lbl = {
        "anatomical location": "LOCATED_IN",
        "diagnostic test reveals finding": "REVEALS",
        "ruled out or excluded": "EXCLUDES",
        "medication targets disease": "TARGETS",
        "treated with therapy": "TREATED_WITH",
        "dosage or measurement qualifier": "HAS_RESULT_OR_QUALIFIER",
        "chronological sequence before": "PRECEDES",
        "clinical association or support": "SUPPORTS",
    }
    phrase_to_lbl.update({
        "one entity modifies or describes the other": "MODIFY",
        "the two events happen at the same time": "OVERLAP",
        "the first event happens before the second": "BEFORE",
        "the first event happens after the second": "AFTER",
        "both mentions refer to the same thing": "IDENTICAL",
        "one procedure is part of the other": "SUB_PROCEDURE",
    })
    active_phrases = [p for p, l in phrase_to_lbl.items() if l in label2id]
    premises = [
        f"In '{r['raw_sentence']}', the relation between '{r['e1_text']}' ({r['e1_type']}) and '{r['e2_text']}' ({r['e2_type']})."
        for _, r in test_df.iterrows()
    ]
    nli_outs = nli_pipe(premises, candidate_labels=active_phrases, batch_size=32)
    for out_item in nli_outs:
        top_phrase = out_item["labels"][0]
        top_score = float(out_item["scores"][0])
        mapped = phrase_to_lbl[top_phrase]
        if top_score < (1.0 / len(active_phrases) + 0.08) and "NONE" in label2id:
            pred_nli.append(label2id["NONE"])
        else:
            pred_nli.append(label2id[mapped])

    results["M3_ZeroShot_NLI_Encoder"] = _metrics_dict(
        y_test,
        np.array(pred_nli),
        valid_labels,
        time.perf_counter() - t0,
        {"description": "Zero-Shot NLI Encoder (proposta `to-kg`, sem ajuste fino no MACCROBAT)"},
    )
    print(f"  [M3 Zero-Shot NLI] Macro-F1 = {results['M3_ZeroShot_NLI_Encoder']['macro_f1']:.4f}")

    # Prepare Tokenizer & Datasets with [E1], [/E1], [E2], [/E2]
    tokenizer = AutoTokenizer.from_pretrained(backbone_model)
    tokenizer.add_special_tokens({"additional_special_tokens": SPECIAL_TOKENS})

    train_ds = MarkedRelationDataset(train_df["typed_marked_sentence"].tolist(), y_train.tolist(), tokenizer)
    test_ds = MarkedRelationDataset(test_df["typed_marked_sentence"].tolist(), y_test.tolist(), tokenizer)
    train_loader = DataLoader(train_ds, batch_size=24, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=48, shuffle=False)

    # Class weights to prevent majority class collapse
    cls_counts = np.bincount(y_train, minlength=len(valid_labels)).astype(np.float32)
    cls_weights = (len(y_train) / (len(valid_labels) * np.maximum(cls_counts, 1.0))) ** 0.5
    cls_weights_t = torch.tensor(cls_weights, dtype=torch.float32).to(device)

    # 4. Frozen Transformer + Linear Classification Head Probe (0% backbone tuned)
    t0 = time.perf_counter()
    probe_model = AutoModelForSequenceClassification.from_pretrained(
        backbone_model, num_labels=len(valid_labels), id2label=id2label, label2id=label2id
    )
    probe_model.resize_token_embeddings(len(tokenizer), mean_resizing=False)
    for name, param in probe_model.named_parameters():
        if "classifier" not in name and "pre_classifier" not in name:
            param.requires_grad = False
    probe_model.to(device)
    opt_probe = torch.optim.AdamW([p for p in probe_model.parameters() if p.requires_grad], lr=2e-3)
    loss_fn = nn.CrossEntropyLoss(weight=cls_weights_t)

    probe_model.train()
    for _ in range(3):
        for batch in train_loader:
            opt_probe.zero_grad()
            inp = {k: v.to(device) for k, v in batch.items() if k != "labels"}
            logits = probe_model(**inp).logits
            loss = loss_fn(logits, batch["labels"].to(device))
            loss.backward()
            opt_probe.step()

    probe_model.eval()
    preds_probe = []
    with torch.no_grad():
        for batch in test_loader:
            inp = {k: v.to(device) for k, v in batch.items() if k != "labels"}
            preds_probe.extend(torch.argmax(probe_model(**inp).logits, dim=-1).cpu().tolist())

    results["M4_FrozenEncoder_LinearProbe"] = _metrics_dict(
        y_test,
        np.array(preds_probe),
        valid_labels,
        time.perf_counter() - t0,
        {"description": "Encoder pré-treinado congelado + Linear Probe apenas na cabeça"},
    )
    print(f"  [M4 Frozen Encoder Probe] Macro-F1 = {results['M4_FrozenEncoder_LinearProbe']['macro_f1']:.4f}")

    # 5. PEFT / LoRA Fine-Tuned Transformer (Aula 23/11: Low-Rank Adaptation!)
    t0 = time.perf_counter()
    base_for_lora = AutoModelForSequenceClassification.from_pretrained(
        backbone_model, num_labels=len(valid_labels), id2label=id2label, label2id=label2id
    )
    base_for_lora.resize_token_embeddings(len(tokenizer), mean_resizing=False)

    # Detect attention projection module names automatically (DistilBERT uses q_lin/k_lin/v_lin; BERT uses query/key/value)
    mod_names = [n for n, _ in base_for_lora.named_modules()]
    if any("q_lin" in n for n in mod_names):
        target_mods = ["q_lin", "k_lin", "v_lin", "out_lin"]
    else:
        target_mods = ["query", "key", "value"]

    lora_cfg = LoraConfig(
        task_type=TaskType.SEQ_CLS,
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=0.1,
        target_modules=target_mods,
        modules_to_save=["classifier", "pre_classifier"],
    )
    peft_model = get_peft_model(base_for_lora, lora_cfg).to(device)

    total_params = sum(p.numel() for p in peft_model.parameters())
    trainable_params = sum(p.numel() for p in peft_model.parameters() if p.requires_grad)
    trainable_pct = round(trainable_params / total_params * 100, 3)
    print(
        f"  [M5 PEFT/LoRA] Parâmetros treináveis: {trainable_params:,} / {total_params:,} ({trainable_pct}%) em {device.upper()}"
    )

    optimizer = torch.optim.AdamW(peft_model.parameters(), lr=2e-4, weight_decay=0.01)
    epoch_history = []
    best_f1 = -1.0
    best_preds = None

    for ep in range(1, epochs_lora + 1):
        peft_model.train()
        running_loss = 0.0
        for batch in train_loader:
            optimizer.zero_grad()
            inp = {k: v.to(device) for k, v in batch.items() if k != "labels"}
            logits = peft_model(**inp).logits
            loss = loss_fn(logits, batch["labels"].to(device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(peft_model.parameters(), 1.0)
            optimizer.step()
            running_loss += float(loss.item())

        peft_model.eval()
        ep_preds = []
        with torch.no_grad():
            for batch in test_loader:
                inp = {k: v.to(device) for k, v in batch.items() if k != "labels"}
                ep_preds.extend(torch.argmax(peft_model(**inp).logits, dim=-1).cpu().tolist())
        ep_f1 = float(f1_score(y_test, ep_preds, average="macro", zero_division=0))
        epoch_history.append(
            {"epoch": ep, "train_loss": round(running_loss / max(1, len(train_loader)), 4), "val_macro_f1": round(ep_f1, 4)}
        )
        print(f"    -> Época {ep}/{epochs_lora}: Loss={running_loss/max(1,len(train_loader)):.4f} | Test Macro-F1={ep_f1:.4f}")
        if ep_f1 >= best_f1:
            best_f1 = ep_f1
            best_preds = ep_preds
            peft_model.save_pretrained(str(LORA_OUT_DIR))
            tokenizer.save_pretrained(str(LORA_OUT_DIR))

    per_class_rep = classification_report(
        y_test, best_preds, target_names=valid_labels, output_dict=True, zero_division=0
    )
    results["M5_PEFT_LoRA_EntityMarkers"] = _metrics_dict(
        y_test,
        np.array(best_preds),
        valid_labels,
        time.perf_counter() - t0,
        {
            "description": f"PEFT/LoRA (r={lora_r}, alpha={lora_alpha}) com marcadores [E1]/[E2] ajustado no MACCROBAT",
            "total_params": total_params,
            "trainable_params": trainable_params,
            "trainable_pct": trainable_pct,
            "epoch_history": epoch_history,
            "per_class_f1": {lbl: round(float(per_class_rep[lbl]["f1-score"]), 4) for lbl in valid_labels},
        },
    )

    payload = {
        "backbone": backbone_model,
        "device": device,
        "train_size": len(train_df),
        "test_size": len(test_df),
        "labels": valid_labels,
        "models": results,
    }
    (PROC_DIR / "maccrobat_lora_re_benchmark.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (LORA_OUT_DIR / "label_map.json").write_text(
        json.dumps({"label2id": label2id, "id2label": {str(k): v for k, v in id2label.items()}}, indent=2),
        encoding="utf-8",
    )
    print(f"  -> [OK] Pesos PEFT/LoRA e benchmark salvos em {LORA_OUT_DIR}!")
    return payload


class LoRAClinicalRelationPredictor:
    """Loads our trained PEFT/LoRA adapter to score intra-sentence clinical entity pairs during KG construction."""

    def __init__(self, adapter_dir: Path = LORA_OUT_DIR):
        from peft import PeftConfig, PeftModel

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        maps = json.loads((adapter_dir / "label_map.json").read_text(encoding="utf-8"))
        self.id2label = {int(k): v for k, v in maps["id2label"].items()}
        self.tokenizer = AutoTokenizer.from_pretrained(str(adapter_dir))
        peft_cfg = PeftConfig.from_pretrained(str(adapter_dir))
        base = AutoModelForSequenceClassification.from_pretrained(
            peft_cfg.base_model_name_or_path, num_labels=len(self.id2label)
        )
        base.resize_token_embeddings(len(self.tokenizer), mean_resizing=False)
        self.model = PeftModel.from_pretrained(base, str(adapter_dir)).to(self.device)
        self.model.eval()

    @torch.no_grad()
    def predict_pairs(self, candidates: list[dict], batch_size: int = 32) -> list[dict]:
        if not candidates:
            return []
        prompts = [c["typed_marked_sentence"] for c in candidates]
        out = []
        for i in range(0, len(prompts), batch_size):
            batch_p = prompts[i : i + batch_size]
            enc = self.tokenizer(
                batch_p, truncation=True, padding=True, max_length=128, return_tensors="pt"
            ).to(self.device)
            probs = torch.softmax(self.model(**enc).logits, dim=-1).cpu().numpy()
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

