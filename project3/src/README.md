# Instruções de Instalação e Execução (`project3/src`)

Este diretório contém toda a engenharia modular do **Projeto 3 (MC896 — PLN 2026.2)**: extração neuro-simbólica de Grafos de Conhecimento Clínico com Modelos de Linguagem (Encoders Biomédicos + PEFT/LoRA + *Breaking Sentences* Multi-Modelo `0.6B` a `9B`), busca híbrida sobre `98.641` casos no DuckDB e a aplicação **Clinical GraphRAG + Diagnóstico Diferencial Auditável + Simulador Paciente Virtual**.

## 1. Requisitos e Instalação

```powershell
# Na raiz do repositório ou dentro de project3/
python -m pip install -e project3/
# (Recomendado em máquinas com GPU NVIDIA):
python -m pip install --force-reinstall --no-deps torch --index-url https://download.pytorch.org/whl/cu126
```

Para utilizar os modelos locais de `7B`, `8B-CoT` e `9B` acelerados em GPU (sem necessidade de chaves de API externas), inicie o servidor local **Ollama**:

```powershell
ollama serve
# Modelos utilizados nos experimentos:
# - qwen2.5-coder:7b
# - deepseek-r1-8b:latest
# - qwen-fable:latest / qwen35-9b-uncensored-long:latest
```

## 2. Reprodução Completa dos Dados, Treinamento LoRA e Benchmarks

```powershell
# 1. Ingestão das 4 fontes (MultiCaRe 98.6k Zenodo/DuckDB + MACCROBAT2020 + Cabot 1906 + Subgrafo Canônico)
python project3/src/data_loader_duckdb.py

# 2. Auditoria de Extração de Relações e Treinamento PEFT/LoRA em GPU sobre MACCROBAT2020
python project3/src/lora_trainer_re.py

# 3. Construção do Grafo P3 (1.134 casos) e Execução das 4 Provas Empíricas + Gráficos
python project3/src/benchmark_suite_p3.py

# 4. Geração do Workbench Web (Standalone + Full-Stack) e dos Slides Interativos HTML + PDF
python project3/src/build_webapp_and_slides.py
```

## 3. Executando a Aplicação Web Interativa

- **Modo Full-Stack Ao Vivo (com DuckDB 98.6k + GPU Encoders/LoRA + Ollama 7B/8B/9B + API Opcional):**
  ```powershell
  python -m uvicorn project3.src.api_server:app --host 127.0.0.1 --port 8000
  ```
  Acesse em seguida: `http://127.0.0.1:8000/` (Workbench 4 Abas) ou `http://127.0.0.1:8000/slides/apresentacao_p3_storytelling.html` (Keynote Interativo).

- **Modo 100% Standalone Offline (GitHub Pages / Duplo-Clique sem Servidor):**
  Abra diretamente `project3/assets/webapp/index.html` no navegador. A interface detecta automaticamente a ausência do servidor FastAPI e opera sobre os casos, subgrafos, diagnósticos diferenciais e diálogos pré-computados embutidos!

## 4. Testes Automatizados

```powershell
python -m pytest project3/tests/ -v
```
