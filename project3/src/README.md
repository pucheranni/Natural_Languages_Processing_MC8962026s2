# Instruções de Instalação e Execução (`project3/src`)

Este diretório contém toda a engenharia modular do **Projeto 3 (MC896 — PLN 2026.2)**: extração neuro-simbólica de Grafos de Conhecimento Clínico com Modelos de Linguagem (Encoders Biomédicos + PEFT/LoRA + *Breaking Sentences* Multi-Modelo `0.6B` a `9B`), busca SQL (`ILIKE`) em `98.641` casos no DuckDB, índice híbrido (`BM25 + PubMedBERT`) em `1.134` casos, grafo profundo extraído em `334` casos (sendo os `56` longitudinais enriquecidos com LLM generativo *few-shot*) e a aplicação educacional **Clinical GraphRAG + Paciente Virtual**.

> **Aviso:** Projeto estritamente acadêmico e educacional — não deve ser utilizado para decisão clínica real.

## 1. Requisitos e Instalação (Reprodutibilidade — R1 & R3)

```powershell
# Instalação com versões fixadas (lockfile reproduzível):
python -m pip install -r project3/requirements.lock.txt
# Ou instalação em modo editável:
python -m pip install -e project3/
```

Para utilizar os modelos locais de `7B`, `8B` e `9B` via **Ollama** (proveniência, quantização `Q4_K_M` e Modelfiles documentados em [`../models/ollama_models_provenance.json`](../models/ollama_models_provenance.json)):

```powershell
ollama serve
# Modelos usados nos experimentos:
# - qwen2.5-coder:7b (7.6B, Q4_K_M)
# - deepseek-r1-8b:latest (DeepSeek-R1-Distill-Llama-8B, Q4_K_M)
# - qwen35-estavel-gpu12:latest (Qwen3.5-9B, Q4_K_M, num_gpu=12)
```

## 2. Modo Demo (sem DuckDB de 725 MB — R1) vs. Reprodução Completa

O repositório já inclui as coortes em CSV (`cases_56_longitudinal.csv`, `cases_1000_stratified.csv`, `cabot_1906_structured.csv`), os conjuntos curados (`curated_evaluation_sets.json`) e o grafo extraído (`nodes_p3.csv`, `edges_p3.csv`). Assim, os testes, o notebook e o servidor FastAPI funcionam mesmo sem baixar o arquivo DuckDB completo (`clinical_cases.duckdb`), ativando automaticamente o fallback sobre os `1.134` casos em CSV.

Para reproduzir do zero (incluindo download do MultiCaRe completo no Zenodo):

```powershell
# 1. Ingestão das 4 fontes (MultiCaRe 98.6k + MACCROBAT2020 E->T 140/30/30 + Cabot 1906 + T-Box curada)
python project3/src/data_loader_duckdb.py

# 2. Conjuntos de avaliação curados manualmente (36 diagnósticos, 12 casos indep., 14 traps, 30 linker)
python project3/src/curated_gold_builder.py

# 3. NER limpo sem vazamento no MACCROBAT (PubMedBERT MLM treinado só nos 140 docs de treino)
python project3/src/ner_trainer_clean.py

# 4. Torneio RE MACCROBAT (M1–M6) + PEFT/LoRA DistilBERT & PubMedBERT em 3 seeds (42, 137, 2026)
python project3/src/lora_trainer_re.py

# 5. Extração do Grafo P3 (334 casos com LoRA completo; 56 longitudinais com LLM few-shot) & Benchmarks + Gráficos
python project3/src/benchmark_suite_p3.py

# 6. Geração do Workbench Web (Standalone + Full-Stack) e dos Slides Interativos HTML + PDF
python project3/src/build_webapp_and_slides.py
```

## 3. Executando a Aplicação Web Interativa

- **Modo Full-Stack Ao Vivo (FastAPI + DuckDB 98.6k ou Demo CSV + Ollama):**
  ```powershell
  python project3/start_demo.py
  # ou diretamente:
  python -m uvicorn project3.src.api_server:app --host 127.0.0.1 --port 8000
  ```
  Acesse `http://127.0.0.1:8000/` (Workbench 4 Abas) ou `http://127.0.0.1:8000/slides/apresentacao_p3_storytelling.html`.

- **Modo Demonstração Offline (sem servidor):**
  Abra `project3/assets/webapp/index.html` no navegador. Banners explícitos informam que os diagnósticos são pré-calculados e o chat offline usa simulação determinística por regras.

## 4. Testes Automatizados

```powershell
python -m pytest project3/tests/ -v
```
