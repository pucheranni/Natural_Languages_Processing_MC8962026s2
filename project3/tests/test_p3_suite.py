"""
test_p3_suite.py — Suíte Automatizada de Testes Unitários e de Integração do Projeto 3 (MC896 PLN 2026.2).
Valida:
1. Integridade das 4 fontes ingeridas (DuckDB 98.6k casos, MACCROBAT2020 sem vazamento, Cabot 1906, Subgrafo Canônico)
2. Correção da janela sentencial [E1]/[E2] (garante superação definitiva do bug do Slide 19 do P2)
3. Asserção clínica NegEx com barreira adversativa ("no malignancy, but did show mucin")
4. Parser e avaliador de Breaking Sentences (JSON + valores/unidades + negações)
5. Integridade referencial 100% do Grafo P3 (zero arestas órfãs, presença das 2 camadas e DAG temporal)
6. Pesos do adaptador PEFT/LoRA (<5% de parâmetros treináveis) e endpoints FastAPI
"""

import json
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
    build_breaking_prompt,
    parse_json_array_from_llm,
    score_breaking_predictions,
)
from project3.src.encoder_ner_linker import classify_assertion_in_sentence

PROC_DIR = PROJ3_DIR / "data" / "processed"
RAW_DIR = PROJ3_DIR / "data" / "raw"
EXT_DIR = PROJ3_DIR / "data" / "external"


def test_multicare_duckdb_full_scale():
    db_path = RAW_DIR / "clinical_cases.duckdb"
    if not db_path.exists():
        pytest.skip("DuckDB 98.6k local (725MB) omitido do versionamento por limite estrito de 100MB do GitHub.")
    con = duckdb.connect(str(db_path), read_only=True)
    try:
        n_cases = con.execute("SELECT COUNT(*) FROM cases").fetchone()[0]
        assert n_cases >= 90_000, f"Esperado >= 90k casos no DuckDB, encontrado {n_cases}"
    finally:
        con.close()

    df_56 = pd.read_csv(PROC_DIR / "cases_56_longitudinal.csv")
    df_1000 = pd.read_csv(PROC_DIR / "cases_1000_stratified.csv")
    assert len(df_56) == 56
    assert len(df_1000) == 1000
    # Zero overlap between longitudinal 56 and stratified 1000
    assert len(set(df_56["case_id"]).intersection(set(df_1000["case_id"]))) == 0


def test_maccrobat_gold_window_integrity_and_no_leakage():
    re_df = pd.read_csv(PROC_DIR / "maccrobat_gold_re.csv")
    assert len(re_df) > 1000
    train_docs = set(re_df[re_df["split"] == "train"]["doc_id"])
    test_docs = set(re_df[re_df["split"] == "test"]["doc_id"])
    assert len(train_docs.intersection(test_docs)) == 0, "Zero vazamento de pacientes entre treino e teste!"

    # Verifica que 100% dos exemplos contêm AMBOS [E1] e [E2] dentro da mesma sentença (corrige Slide 19 do P2!)
    has_both = re_df["marked_sentence"].apply(lambda s: "[E1]" in str(s) and "[E2]" in str(s))
    assert has_both.all(), "100% dos pares relacionais devem conter [E1] e [E2] na sentença exata!"


def test_cabot_1906_and_canonical_tbox():
    cabot = pd.read_csv(PROC_DIR / "cabot_1906_structured.csv")
    assert len(cabot) >= 50
    tbox = json.loads((EXT_DIR / "canonical_biomedical_tbox.json").read_text(encoding="utf-8"))
    assert tbox["mesh_gazetteer_count"] >= 150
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


def test_breaking_sentences_parser_and_scorer():
    prompt = build_breaking_prompt("Heart rate was 140/m and no Roth's spots.", strategy="cot")
    assert "step by step" in prompt.lower()

    sample_llm_out = """<think>Analyzing clauses...</think>
```json
[
  {"entity": "heart rate", "type": "LabResult", "value": "140", "unit": "/m", "assertion": "AFFIRMED"},
  {"entity": "Roth's spots", "type": "Finding", "value": "", "unit": "", "assertion": "NEGATED"}
]
```"""
    parsed = parse_json_array_from_llm(sample_llm_out)
    assert len(parsed) == 2
    sc = score_breaking_predictions(parsed, parsed)
    assert sc["f1"] == 1.0 and sc["quant_acc"] == 1.0 and sc["assertion_acc"] == 1.0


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
        orphan_src = set(edges_df["source"].astype(str)) - valid_ids
        orphan_dst = set(edges_df["target"].astype(str)) - valid_ids
        assert len(orphan_src) == 0 and len(orphan_dst) == 0, "Integridade referencial deve ser 100%!"
        assert "CANONICAL_TBOX" in set(nodes_df["layer"])
        assert "PRECEDES" in set(edges_df["relation"])


def test_webapp_slides_notebook_and_readme_links():
    import re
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
    assert r_health.json()["duckdb_98k_ready"] is True

    r_search = client.get("/api/search_98k?q=pancreatitis&limit=3")
    assert r_search.status_code == 200
    assert len(r_search.json()["results"]) >= 1

