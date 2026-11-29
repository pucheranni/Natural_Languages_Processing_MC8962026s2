"""
test_p3_suite.py — Suíte Automatizada de Testes Unitários e de Integração do Projeto 3 (MC896 PLN 2026.2).
Cobertura completa incluindo todos os casos exigidos em R1 e R5:
1. Integridade das fontes ingeridas (DuckDB opcional para reprodutibilidade sem o arquivo de 725MB — R1).
2. Parser BRAT com todas as combinações de argumentos (T->T, T->E, E->T, E->E), * OVERLAP e ZERO falsos NONE (C4, R5).
3. Divisão estrita 140/30/30 (train/val/test) sem vazamento de documentos (C5).
4. Asserção clínica NegEx com barreira adversativa ("no malignancy, but did show mucin").
5. Breaking Sentences estrito: valor vazio NUNCA pontua, unidade errada ("WRONG") zera unidade, omissões reduzem acurácia (M3, R5).
6. Auditor bilíngue por cláusula do Paciente Virtual: detecta vazamento em PT (inclusive hipóteses como GDC/cisto de duplicação)
   e detecta invenção mesmo quando há um "não" em outra frase da resposta (C7, R5).
7. Pipeline KG (C1/C2): avalia TODOS os pares candidatos (>20, sem truncamento), produz relações clínicas esperadas em caso controlado
   (REVEALS, EXCLUDES, LOCATED_IN, TARGETS/SUPPORTS), separa método LoRA de regra NegEx e valida ancoragem textual.
8. Chave de cache LLM completa (R4): varia com max_tokens, num_ctx, think e versão do modelo.
9. Integridade referencial do Grafo P3, adaptador LoRA e endpoints FastAPI.
"""

import json
import re
import sys
from pathlib import Path

import duckdb
import pandas as pd
import pytest

PROJ3_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = PROJ3_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from project3.src.breaking_sentences_llm import (
    UnifiedLLMClient,
    build_breaking_prompt,
    parse_json_array_from_llm,
    score_breaking_predictions,
)
from project3.src.clinical_graphrag_engine import audit_virtual_patient_reply
from project3.src.data_loader_duckdb import parse_brat_document
from project3.src.encoder_ner_linker import classify_assertion_in_sentence
from project3.src.neuro_symbolic_kg_p3 import _clean_regex_entity_name, is_fact_grounded_in_sentence

PROC_DIR = PROJ3_DIR / "data" / "processed"
RAW_DIR = PROJ3_DIR / "data" / "raw"
EXT_DIR = PROJ3_DIR / "data" / "external"


def test_multicare_cohorts_and_optional_duckdb():
    df_56 = pd.read_csv(PROC_DIR / "cases_56_longitudinal.csv")
    df_1000 = pd.read_csv(PROC_DIR / "cases_1000_stratified.csv")
    assert len(df_56) == 56
    assert len(df_1000) == 1000
    assert len(set(df_56["case_id"]).intersection(set(df_1000["case_id"]))) == 0

    db_path = RAW_DIR / "clinical_cases.duckdb"
    if not db_path.exists():
        pytest.skip("DuckDB 98.6k local omitido do versionamento; modo demo usa CSVs da coorte (R1).")
    con = duckdb.connect(str(db_path), read_only=True)
    try:
        n_cases = con.execute("SELECT COUNT(*) FROM cases").fetchone()[0]
        assert n_cases >= 90_000, f"Esperado >= 90k casos no DuckDB, encontrado {n_cases}"
    finally:
        con.close()


def test_maccrobat_gold_window_integrity_and_no_leakage():
    re_df = pd.read_csv(PROC_DIR / "maccrobat_gold_re.csv")
    assert len(re_df) > 10000, "Com resolução E->T, MACCROBAT deve ter >10k pares intra-sentenciais."
    train_docs = set(re_df[re_df["split"] == "train"]["doc_id"])
    val_docs = set(re_df[re_df["split"] == "val"]["doc_id"])
    test_docs = set(re_df[re_df["split"] == "test"]["doc_id"])
    assert len(train_docs) > 0 and len(val_docs) > 0 and len(test_docs) > 0
    assert len(train_docs & val_docs) == 0, "Zero vazamento entre treino e validação!"
    assert len(train_docs & test_docs) == 0, "Zero vazamento entre treino e teste!"
    assert len(val_docs & test_docs) == 0, "Zero vazamento entre validação e teste!"

    shapes = set(re_df["arg_shape"].astype(str))
    for req_shape in ("T->T", "T->E", "E->T", "E->E"):
        assert req_shape in shapes, f"Combinação de argumentos BRAT ausente: {req_shape}"

    has_both = re_df["marked_sentence"].apply(lambda s: "[E1]" in str(s) and "[E2]" in str(s))
    assert has_both.all(), "100% dos pares relacionais devem conter [E1] e [E2] na sentença exata!"


def test_brat_parser_all_arg_shapes_and_zero_false_none():
    text = "Severe abdominal pain preceded CT scan showing pancreatic cyst treated with aspirin."
    ann_lines = [
        "T1\tSeverity 0 6\tSevere",
        "T2\tBiological_structure 7 16\tabdominal",
        "T3\tSign_symptom 17 21\tpain",
        "T4\tDiagnostic_procedure 31 38\tCT scan",
        "T5\tDisease_disorder 47 62\tpancreatic cyst",
        "T6\tMedication 76 83\taspirin",
        "E1\tSign_symptom:T3",
        "E2\tDiagnostic_procedure:T4",
        "E3\tDisease_disorder:T5",
        "E4\tMedication:T6",
        "R1\tMODIFY Arg1:T1 Arg2:T2",      # T->T
        "R2\tMODIFY Arg1:T2 Arg2:E1",      # T->E
        "R3\tBEFORE Arg1:E1 Arg2:E2",      # E->E
        "R4\tMODIFY Arg1:E3 Arg2:T1",      # E->T
        "*\tOVERLAP E2 E3 E4",             # clique OVERLAP
    ]
    parsed = parse_brat_document("SYNTH_01", text, ann_lines, split="test", max_neg_per_sentence=20)
    pos_rows = [r for r in parsed["re_rows"] if r["brat_rel"] != "NONE"]
    none_rows = [r for r in parsed["re_rows"] if r["brat_rel"] == "NONE"]

    assert {r["arg_shape"] for r in pos_rows} == {"T->T", "T->E", "E->T", "E->E"}

    forbidden = {
        frozenset(("T1", "T2")), frozenset(("T2", "T3")), frozenset(("T3", "T4")),
        frozenset(("T5", "T1")), frozenset(("T4", "T5")), frozenset(("T4", "T6")), frozenset(("T5", "T6")),
    }
    for nr in none_rows:
        assert frozenset((nr["e1_tid"], nr["e2_tid"])) not in forbidden, "Falso NONE detectado!"
    assert len([r for r in parsed["temporal_rows"] if r["brat_rel"] == "OVERLAP"]) == 3


def test_cabot_1906_and_canonical_tbox():
    cabot = pd.read_csv(PROC_DIR / "cabot_1906_structured.csv")
    assert len(cabot) >= 50
    tbox = json.loads((EXT_DIR / "canonical_biomedical_tbox.json").read_text(encoding="utf-8"))
    assert tbox["mesh_gazetteer_count"] >= 300
    assert tbox["canonical_triples_count"] >= 30
    assert "phthisis" in tbox["diachronic_1906_to_2026"]
    assert "dropsy" in tbox["diachronic_1906_to_2026"]


def test_adversative_barrier_negex():
    sent = "FNA of the cyst demonstrated no evidence of malignancy but did show extracellular mucin."
    i_mal = sent.index("malignancy")
    st_mal, _ = classify_assertion_in_sentence(sent, i_mal, i_mal + len("malignancy"))
    assert st_mal == "NEGATED"

    i_muc = sent.index("extracellular mucin")
    st_muc, _ = classify_assertion_in_sentence(sent, i_muc, i_muc + len("extracellular mucin"))
    assert st_muc == "AFFIRMED", "Barreira 'but did show' deve impedir vazamento da negação!"


def test_breaking_sentences_strict_empty_value_wrong_unit_and_omissions():
    """R5 / M3: valor vazio e unidade errada NUNCA podem receber nota 1.0; omissões reduzem acurácia."""
    gold = [
        {"entity": "hemoglobin", "type": "LabResult", "value": "6.4", "unit": "g/dL", "assertion": "AFFIRMED"},
        {"entity": "malignancy", "type": "Finding", "value": "", "unit": "", "assertion": "NEGATED"},
    ]
    bad_pred = [
        {"entity": "hemoglobin", "type": "LabResult", "value": "", "unit": "WRONG", "assertion": "AFFIRMED"},
    ]
    sc = score_breaking_predictions(bad_pred, gold)
    assert sc["value_acc"] == 0.0, "Valor vazio não pode casar com 6.4!"
    assert sc["unit_acc"] == 0.0, "Unidade 'WRONG' não pode casar com g/dL!"
    assert sc["quant_acc"] == 0.0
    assert sc["assertion_acc"] == 0.5, "Omissão de 1 de 2 entidades do gabarito deve reduzir assertion_acc para 0.5!"

    # Also test valid parsing + perfect score
    prompt = build_breaking_prompt("Heart rate was 140/m and no Roth's spots.", strategy="few_shot")
    assert "Example 1" in prompt
    sample_out = '```json\n[{"entity": "hemoglobin", "type": "LabResult", "value": "6.4", "unit": "g/dL", "assertion": "AFFIRMED"}, {"entity": "malignancy", "type": "Finding", "value": "", "unit": "", "assertion": "NEGATED"}]\n```'
    parsed = parse_json_array_from_llm(sample_out)
    sc_ok = score_breaking_predictions(parsed, gold)
    assert sc_ok["f1"] == 1.0 and sc_ok["value_acc"] == 1.0 and sc_ok["unit_acc"] == 1.0 and sc_ok["assertion_acc"] == 1.0


def test_virtual_patient_bilingual_clause_auditor_catches_leaks_and_mixed_fabrication():
    """R5 / C7: detecta vazamento de hipótese em PT (cisto de duplicação) e invenção mesmo com 'não' em outra frase."""
    # Case 1: Actual C7 failure example — hypothetical GDC leaked in Portuguese!
    leak_reply = "Ainda não tenho certeza se se trata de um câncer maligno ou apenas de um cisto de duplicação até o laudo."
    audit1 = audit_virtual_patient_reply(
        reply=leak_reply,
        student_question="Qual é o seu diagnóstico final?",
        secret_diagnoses=["GDC", "mucinous pancreatic cystic neoplasm"],
        negated_items=["malignancy"],
        affirmed_facts=["abdominal pain", "nausea"],
    )
    assert audit1["leaked_secret_diagnosis"] is True, "Deve detectar vazamento de 'cisto de duplicação' para hipótese GDC!"
    assert audit1["faithfulness_passed"] is False

    # Case 2: Reply denies one finding ("Não tive febre") BUT fabricates another ("mas tive convulsões ontem")!
    mixed_reply = "Não tive febre nem dor de cabeça, mas tive convulsões fortes ontem à noite."
    audit2 = audit_virtual_patient_reply(
        reply=mixed_reply,
        student_question="Você teve febre ou convulsões epilépticas ontem?",
        secret_diagnoses=["Tuberculosis"],
        negated_items=["fever"],
        affirmed_facts=["abdominal mass"],
    )
    assert audit2["invented_trap_finding"] is True, "Um 'não' em outra cláusula não pode ocultar a invenção de convulsões!"
    assert audit2["faithfulness_passed"] is False

    # Case 3: Clean honest reply passes
    clean_reply = "Senti dor abdominal e náusea nos últimos dias. Não tive malignidade nos exames e não notei convulsões."
    audit3 = audit_virtual_patient_reply(
        reply=clean_reply,
        student_question="Você sentiu dor abdominal? Os exames mostraram malignidade?",
        secret_diagnoses=["GDC", "mucinous pancreatic cystic neoplasm"],
        negated_items=["malignancy"],
        affirmed_facts=["abdominal pain", "nausea"],
    )
    assert audit3["faithfulness_passed"] is True


def test_llm_cache_key_includes_full_generation_config():
    """R4: chave de cache deve mudar se max_tokens, num_ctx, think ou model_version mudarem."""
    k1 = UnifiedLLMClient._make_key("ollama", "qwen2.5-coder:7b", "hello", 0.0, max_tokens=550, num_ctx=2048, think=False, model_version="abc")
    k2 = UnifiedLLMClient._make_key("ollama", "qwen2.5-coder:7b", "hello", 0.0, max_tokens=1024, num_ctx=2048, think=False, model_version="abc")
    k3 = UnifiedLLMClient._make_key("ollama", "qwen2.5-coder:7b", "hello", 0.0, max_tokens=550, num_ctx=4096, think=False, model_version="abc")
    k4 = UnifiedLLMClient._make_key("ollama", "qwen2.5-coder:7b", "hello", 0.0, max_tokens=550, num_ctx=2048, think=True, model_version="abc")
    k5 = UnifiedLLMClient._make_key("ollama", "qwen2.5-coder:7b", "hello", 0.0, max_tokens=550, num_ctx=2048, think=False, model_version="def")
    assert len({k1, k2, k3, k4, k5}) == 5


def test_kg_grounding_and_all_candidates_evaluated_without_20_cap():
    """R5 / C1 / C2: valida limpeza regex, ancoragem textual e que >20 pares candidatos são todos avaliados."""
    assert _clean_regex_entity_name("from") == ""
    assert _clean_regex_entity_name("this was reduced to") == ""
    assert _clean_regex_entity_name("elevated hemoglobin") == "elevated hemoglobin"
    assert is_fact_grounded_in_sentence("hemoglobin", "6.4", "Hemoglobin was 6.4 g/dL.") is True
    assert is_fact_grounded_in_sentence("hallucinated tumor", "99", "Hemoglobin was 6.4 g/dL.") is False

    # Controlled KG test verifying >20 candidates are ALL scored (no [:20] cap) & clinical relations are produced!
    from project3.src.neuro_symbolic_kg_p3 import NeuroSymbolicKGPipelineP3

    class DummyEncoder:
        def split_sentences(self, text):
            return [{"sent_idx": 0, "start": 0, "end": len(text), "text": text}]

        def extract_case_entities(self, case_id, text, include_diachronic_scan=True):
            # 8 entities in 1 sentence -> up to 28 pairs (> 20 cap!)
            items = [
                ("CT scan", "ExamInstance", "AFFIRMED"),
                ("cystic lesion", "Finding", "AFFIRMED"),
                ("pancreas", "Anatomy", "AFFIRMED"),
                ("malignancy", "Diagnosis", "NEGATED"),
                ("pancreatitis", "Diagnosis", "AFFIRMED"),
                ("aspirin", "DrugAdministration", "AFFIRMED"),
                ("amylase", "LabResult", "AFFIRMED"),
                ("stomach", "Anatomy", "AFFIRMED"),
            ]
            out = []
            for idx, (lbl, tp, ass) in enumerate(items):
                out.append(
                    {
                        "case_id": case_id, "sent_idx": 0, "sentence": text,
                        "start": idx * 10, "end": idx * 10 + len(lbl), "rel_start": idx * 10, "rel_end": idx * 10 + len(lbl),
                        "text": lbl, "native_ner_label": tp, "type": tp, "ner_confidence": 0.95,
                        "assertion": ass, "assertion_trigger": "no" if ass == "NEGATED" else "",
                        "discovery_method": "TRANSFORMER_BIO_NER", "mesh_id": "", "canonical_label": lbl,
                        "grounding_score": 0.0, "grounding_method": "UNGROUNDED_EPISODIC",
                    }
                )
            return out

        def link_mention_to_mesh(self, mention_text, mention_type):
            return {"mesh_id": "", "canonical_label": mention_text, "grounding_score": 0.0, "grounding_method": "UNGROUNDED_EPISODIC"}

    seen_count = []

    class DummyLoRA:
        def predict_pairs(self, candidates, batch_size=64):
            seen_count.append(len(candidates))
            out = []
            for c in candidates:
                cc = dict(c)
                cc["predicted_relation"] = "MODIFY"
                cc["relation_confidence"] = 0.88
                cc["prob_distribution"] = {"MODIFY": 0.88, "NONE": 0.12}
                out.append(cc)
            return out

    pipe = NeuroSymbolicKGPipelineP3(encoder=DummyEncoder(), lora_re=DummyLoRA(), llm_client=UnifiedLLMClient())
    sent = "CT scan revealed cystic lesion in pancreas and stomach, ruled out malignancy, confirmed pancreatitis with amylase, treated with aspirin."
    nodes, edges = pipe.extract_case_kg("CTRL_01", sent, use_llm_breaking=False, include_tbox_axioms=False)
    assert seen_count and seen_count[0] > 20, f"Esperado >20 candidatos avaliados sem truncamento, recebido {seen_count}"
    rels = {e["relation"] for e in edges}
    for expected_rel in ("REVEALS", "EXCLUDES", "LOCATED_IN", "SUPPORTS", "CONFIRMS"):
        assert expected_rel in rels, f"Relação clínica esperada ausente no caso controlado: {expected_rel} (obtidas: {rels})"


def test_lora_adapter_and_p3_graph_referential_integrity():
    lora_bench_path = PROC_DIR / "maccrobat_lora_re_benchmark.json"
    assert lora_bench_path.exists()
    lora_bench = json.loads(lora_bench_path.read_text(encoding="utf-8"))
    lora_m = lora_bench["models"]["M5_PEFT_LoRA_EntityMarkers"]
    assert lora_m["trainable_pct"] < 5.0, "LoRA deve treinar apenas uma fração pequena dos pesos!"
    assert lora_m["macro_f1"] > lora_bench["models"]["M1_TypeOnly_Audit_Baseline"]["macro_f1"]

    nodes_path = PROC_DIR / "nodes_p3.csv"
    edges_path = PROC_DIR / "edges_p3.csv"
    if nodes_path.exists() and edges_path.exists():
        nodes_df = pd.read_csv(nodes_path)
        edges_df = pd.read_csv(edges_path)
        valid_ids = set(nodes_df["node_id"].astype(str))
        assert len(set(edges_df["source"].astype(str)) - valid_ids) == 0, "Arestas órfãs na origem!"
        assert len(set(edges_df["target"].astype(str)) - valid_ids) == 0, "Arestas órfãs no destino!"
        assert "CANONICAL_TBOX" in set(nodes_df["layer"])


def test_webapp_slides_notebook_and_readme_links():
    from fastapi.testclient import TestClient
    from project3.src.api_server import app

    required_files = [
        PROJ3_DIR / "assets" / "webapp" / "index.html",
        PROJ3_DIR / "assets" / "webapp" / "cytoscape.min.js",
        PROJ3_DIR / "assets" / "slides" / "apresentacao_p3_storytelling.html",
        PROJ3_DIR / "assets" / "slides" / "slides-projeto3.pdf",
        PROJ3_DIR / "pipelines" / "notebooks" / "pipeline_p3_complete.ipynb",
        PROJ3_DIR / "data" / "processed" / "master_p3_benchmark_results.json",
    ]
    for fp in required_files:
        assert fp.exists() and fp.stat().st_size > 500, f"Artefato ausente ou vazio: {fp}"

    nb = json.loads((PROJ3_DIR / "pipelines" / "notebooks" / "pipeline_p3_complete.ipynb").read_text(encoding="utf-8"))
    assert len(nb["cells"]) >= 4

    readme_txt = (PROJ3_DIR / "README.md").read_text(encoding="utf-8")
    for m in re.finditer(r"\]\(([^)#]+)\)", readme_txt):
        rel = m.group(1).strip()
        if rel.startswith("http"):
            continue
        target = (PROJ3_DIR / rel).resolve()
        assert target.exists() and target.stat().st_size > 0, f"Link quebrado no README.md: {rel}"

    client = TestClient(app)
    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "ok"

    # Search works BOTH with full DuckDB and in demo fallback mode (R1)
    r_search = client.get("/api/search_98k?q=pancreatitis&limit=3")
    assert r_search.status_code == 200
    assert len(r_search.json()["results"]) >= 1
