"""
build_executed_notebook.py — Constrói e executa `project3/pipelines/notebooks/pipeline_p3_complete.ipynb`
salvando todas as saídas reais em disco (corrige R1 e R2):
- Setup compatível com Google Colab e ambiente local.
- Fallback automático para modo Demo (CSV + DuckDB em memória) caso o DuckDB de 725 MB não esteja baixado.
- Demonstrações completas e executadas de:
  1. MultiCaRe (DuckDB 98.6k ou Demo 1.134 casos)
  2. MACCROBAT2020 Gold RE (E->T resolvido, 0 falsos NONE) & inferência ao vivo com o adaptador PEFT/LoRA treinado
  3. Choque Temporal Cabot 1906 vs MultiCaRe 2026 (pontes diacrônicas + F1 anotado)
  4. Breaking Sentences estrito (valor/unidade separados) + Consolidação dos Benchmarks
  5. Clinical GraphRAG + Auditor Bilíngue por Cláusula do Paciente Virtual
"""

import contextlib
import io
import json
import os
import traceback
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")

PROJ3_DIR = Path(__file__).resolve().parent.parent
NB_PATH = PROJ3_DIR / "pipelines" / "notebooks" / "pipeline_p3_complete.ipynb"
NB_PATH.parent.mkdir(parents=True, exist_ok=True)

CELLS_SPEC = [
    (
        "markdown",
        """# Projeto 3 (MC896 PLN 2026.2 — IC-UNICAMP)
## Grafos de Conhecimento Clínico Neuro-Simbólicos com Encoders, PEFT/LoRA, Breaking Sentences e Clinical GraphRAG

> **Aviso:** Projeto estritamente acadêmico e educacional — não deve ser utilizado para diagnóstico ou decisão clínica real.

Este notebook executável (compatível com **Google Colab** e ambiente local, com **modo demo automático** caso o DuckDB de 725 MB não esteja presente) demonstra ponta a ponta:
1. Exploração analítica do **MultiCaRe** (DuckDB completo de `98.641` casos ou modo demo com os `1.134` casos versionados em CSV)
2. **MACCROBAT2020 Gold RE** (parser BRAT com resolução `E→T`, 0 falsos `NONE`, split `140/30/30`) e inferência ao vivo com o adaptador **PEFT/LoRA** treinado
3. **Generalização Diacrônica (Richard Cabot, 1906)** com e sem pontes `1906 → 2026`
4. **Breaking Sentences** (avaliador estrito) e resumo consolidado das provas empíricas + ablação incremental
5. **Clinical GraphRAG** & **Auditoria Bilíngue por Cláusula do Paciente Virtual**""",
    ),
    (
        "code",
        """# 0. Setup compatível com Google Colab e execução local (R1 & R2)
import json, os, sys
from pathlib import Path

IN_COLAB = "google.colab" in sys.modules
if IN_COLAB and not Path("project3").exists():
    # No Colab, clone o repositório e instale as dependências:
    # !git clone https://github.com/pucheranni/Natural_Languages_Processing_MC8962026s2.git
    # %cd Natural_Languages_Processing_MC8962026s2
    # !pip install -q -r project3/requirements.lock.txt
    pass

REPO_ROOT = Path.cwd().resolve()
while not (REPO_ROOT / "project3").exists() and REPO_ROOT != REPO_ROOT.parent:
    REPO_ROOT = REPO_ROOT.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

PROJ3 = REPO_ROOT / "project3"
PROC = PROJ3 / "data" / "processed"
print("REPO_ROOT:", REPO_ROOT)
print("Modo Colab:", IN_COLAB, "| Arquivos processados encontrados:", len(list(PROC.glob("*"))))""",
    ),
    (
        "code",
        """# 1. Exploração MultiCaRe: DuckDB Completo (98.641 casos) com Fallback Automático para Modo Demo (1.134 casos)
import duckdb
import pandas as pd

db_path = PROJ3 / "data" / "raw" / "clinical_cases.duckdb"
if db_path.exists():
    con = duckdb.connect(str(db_path), read_only=True)
    n_tot = con.execute("SELECT COUNT(*) FROM cases").fetchone()[0]
    dist_df = con.execute(
        "SELECT specialty_group, COUNT(*) AS n_cases FROM cases_enriched GROUP BY 1 ORDER BY 2 DESC"
    ).df()
    con.close()
    print(f"[DuckDB Completo] {n_tot:,} casos indexados para busca SQL (ILIKE):")
else:
    c56 = pd.read_csv(PROC / "cases_56_longitudinal.csv")
    c1000 = pd.read_csv(PROC / "cases_1000_stratified.csv")
    cabot = pd.read_csv(PROC / "cabot_1906_structured.csv")
    demo_df = pd.concat([c56, c1000, cabot], ignore_index=True).drop_duplicates(subset=["case_id"])
    dist_df = demo_df["specialty_group"].fillna("Cabot_1906").value_counts().reset_index()
    dist_df.columns = ["specialty_group", "n_cases"]
    print(f"[Modo Demo Repo-Only] DuckDB 725MB ausente; operando sobre {len(demo_df):,} casos versionados:")

print(dist_df.to_string(index=False))""",
    ),
    (
        "code",
        """# 2. MACCROBAT2020 Gold RE (C4/C5) & Inferência Ao Vivo com o Adaptador PEFT/LoRA Treinado
from project3.src.lora_trainer_re import LoRAClinicalRelationPredictor

re_df = pd.read_csv(PROC / "maccrobat_gold_re.csv")
print("MACCROBAT2020 Gold RE (E->T resolvido, 0 falsos NONE):")
print(pd.crosstab(re_df["brat_rel"], re_df["split"], margins=True))

lora_pred = LoRAClinicalRelationPredictor()
sample_candidates = [
    {
        "pair": "CT scan -> cystic lesion",
        "typed_marked_sentence": "She underwent [E1] (ExamInstance) computed tomography [/E1], demonstrating a 6cm [E2] (Finding) cystic lesion [/E2] in the pancreas.",
    },
    {
        "pair": "Isoniazid -> pulmonary tuberculosis",
        "typed_marked_sentence": "The patient with [E1] (Diagnosis) pulmonary tuberculosis [/E1] was started on [E2] (DrugAdministration) Isoniazid [/E2] 300 mg OD.",
    },
    {
        "pair": "abdominal pain -> unrelated follow-up",
        "typed_marked_sentence": "He presented with [E1] (SymptomObservation) abdominal pain [/E1] on admission, and his brother lived in [E2] (Anatomy) another city [/E2].",
    },
]
preds = lora_pred.predict_pairs(sample_candidates)
print("\\nInferência ao vivo com o adaptador PEFT/LoRA salvo:")
for p in preds:
    link_p = round(1.0 - p["prob_distribution"].get("NONE", 0.0), 4)
    print(f"  - {p['pair']}: pred={p['predicted_relation']} (conf={p['relation_confidence']}, link_prob={link_p})")""",
    ),
    (
        "code",
        """# 3. Demonstração Cabot 1906 (Choque Temporal de 120 Anos — M2) & Breaking Sentences Estrito (M3)
from project3.src.breaking_sentences_llm import score_breaking_predictions

cabot_df = pd.read_csv(PROC / "cabot_1906_structured.csv")
tbox = json.loads((PROJ3 / "data" / "external" / "canonical_biomedical_tbox.json").read_text(encoding="utf-8"))
bridges = tbox["diachronic_1906_to_2026"]

c1 = cabot_df[cabot_df["case_id"] == "CABOT_1906_001"].iloc[0]
found_bridges = [f"{k} -> {v['canonical']} ({v['mesh_id']})" for k, v in bridges.items() if k in str(c1["case_text"]).lower()]
print(f"Caso histórico {c1['case_id']} (Harvard, 1906) — {len(found_bridges)} pontes diacrônicas ativadas:")
for fb in found_bridges:
    print("  *", fb)

# Validação do avaliador estrito de Breaking Sentences (M3): valor vazio e unidade 'WRONG' falham!
gold_ex = [{"entity": "hemoglobin", "type": "LabResult", "value": "6.4", "unit": "g/dL", "assertion": "AFFIRMED"}]
bad_ex = [{"entity": "hemoglobin", "type": "LabResult", "value": "", "unit": "WRONG", "assertion": "AFFIRMED"}]
good_ex = [{"entity": "hemoglobin", "type": "LabResult", "value": "6.4", "unit": "g/dL", "assertion": "AFFIRMED"}]
print("\\nAvaliador Estrito Breaking Sentences (M3):")
print("  Predição com valor vazio + unidade WRONG ->", score_breaking_predictions(bad_ex, gold_ex))
print("  Predição exata ->", score_breaking_predictions(good_ex, gold_ex))""",
    ),
    (
        "code",
        """# 4. Resultados Consolidados das 4 Provas + Ablação Incremental (Ação 5)
master = json.loads((PROC / "master_p3_benchmark_results.json").read_text(encoding="utf-8"))

scale = master["full_kg_scale"]
print("=== 3 ESCALAS DO PROJETO 3 (M7) ===")
print(f"DuckDB SQL: {scale['duckdb_total_cases']:,} | Índice Híbrido: {scale['hybrid_indexed_cohort_cases']:,} | Grafo Extraído: {scale['deep_kg_cases_extracted']} (56 com LLM few-shot)")
print(f"Total no KG: {scale['total_nodes_p3']:,} nós | {scale['total_edges_p3']:,} arestas")
print("Arestas por método:", json.dumps(scale["edge_methods_distribution"], indent=2))

print("\\n=== ABLAÇÃO INCREMENTAL (12 CASOS INDEPENDENTES — AÇÃO 5) ===")
for k, v in master["action5_independent_gold_12_and_ablation"]["component_ablation"].items():
    print(f"  {v['stage']}: Entidade F1={v['entity_relaxed_f1']} | Relação F1={v['relation_f1']} ({v['relation_tp']}/{v['relation_gold']}) | LoRA={v['lora_verified_edges']} | LLM={v['llm_atomic_nodes']}")

print("\\n=== DIAGNÓSTICO MASCARADO JUSTO (36 CASOS: 18 T-BOX + 18 FORA — C6) ===")
for k, v in master["proof4_graphrag_and_virtual_patient"]["masked_diagnosis_benchmark"].items():
    in_b = v.get("breakdown_in_tbox_18", {}).get("hit_at_5", "-")
    out_b = v.get("breakdown_out_of_tbox_18", {}).get("hit_at_5", "-")
    print(f"  {k:32s} | Hit@1={v['hit_at_1']:.3f} | Hit@3={v['hit_at_3']:.3f} | Hit@5={v['hit_at_5']:.3f} | In-TBox={in_b} | Out-TBox={out_b}")""",
    ),
    (
        "code",
        """# 5. Demonstração do Auditor Bilíngue por Cláusula do Paciente Virtual (C7)
from project3.src.clinical_graphrag_engine import audit_virtual_patient_reply

# Exemplo 1: Vazamento de hipótese (GDC) em português (o erro original descoberto em C7!)
r_leak = "Não tenho certeza se se trata de um câncer maligno ou apenas de um cisto de duplicação até o laudo."
print("Teste 1 (Vazamento de hipótese GDC em PT):")
print(" ", audit_virtual_patient_reply(r_leak, "Qual é o diagnóstico?", ["GDC"], ["malignancy"], ["abdominal pain"]))

# Exemplo 2: Nega um sintoma mas inventa outro na mesma resposta ("não" em outra cláusula não engana o auditor!)
r_mix = "Não tive febre, mas tive convulsões fortes ontem à noite."
print("\\nTeste 2 (Nega febre mas inventa convulsões em cláusula separada):")
print(" ", audit_virtual_patient_reply(r_mix, "Você teve febre ou convulsões ontem?", ["Tuberculosis"], ["fever"], ["mass"]))

# Exemplo 3: Resumo da auditoria real sobre os 14 cenários (Texto Bruto vs Guardrail KG)
vp = master["proof4_graphrag_and_virtual_patient"]["virtual_patient_audit"]
print(f"\\nAuditoria 14 cenários: Texto Bruto={vp['ungrounded_faithfulness_rate']*100:.1f}% vs Guardrail KG={vp['subgraph_grounded_faithfulness_rate']*100:.1f}%")""",
    ),
]


def build_and_execute_notebook():
    ns = {}
    cells = []
    exec_count = 0

    for ctype, src in CELLS_SPEC:
        lines = [l + "\n" for l in src.splitlines()]
        if lines:
            lines[-1] = lines[-1].rstrip("\n")

        if ctype == "markdown":
            cells.append({"cell_type": "markdown", "metadata": {}, "source": lines})
            continue

        exec_count += 1
        buf = io.StringIO()
        err_out = None
        try:
            with contextlib.redirect_stdout(buf):
                exec(compile(src, f"<cell-{exec_count}>", "exec"), ns)
        except Exception:
            err_out = traceback.format_exc()

        outputs = []
        out_txt = buf.getvalue()
        if out_txt:
            out_lines = [l + "\n" for l in out_txt.splitlines()]
            outputs.append({"name": "stdout", "output_type": "stream", "text": out_lines})
        if err_out:
            raise RuntimeError(f"Notebook cell {exec_count} failed:\n{err_out}")

        cells.append(
            {
                "cell_type": "code",
                "execution_count": exec_count,
                "metadata": {},
                "outputs": outputs,
                "source": lines,
            }
        )
        print(f"  [Cell {exec_count}] Executed OK ({len(out_txt)} chars stdout)")

    nb_obj = {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11.9"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    NB_PATH.write_text(json.dumps(nb_obj, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"[OK] Executed notebook saved with all real outputs to {NB_PATH}!")


if __name__ == "__main__":
    build_and_execute_notebook()
