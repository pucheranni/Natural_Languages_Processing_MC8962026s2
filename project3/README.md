# Projeto Extrator-clínico-inator 3.0: Grafos de Conhecimento Neuro-Simbólicos com Modelos de Linguagem, PEFT/LoRA e Clinical GraphRAG
# Project Clinicalextractorinator 3.0: Neuro-Symbolic Knowledge Graphs with Language Models, PEFT/LoRA and Clinical GraphRAG

> **Aviso de Escopo (Uso Estritamente Educacional):** Este projeto é um protótipo acadêmico desenvolvido para a disciplina **MC896 — Processamento de Linguagem Natural (IC-UNICAMP, 2026.2)**. Os módulos de extração, diagnóstico diferencial (*GraphRAG*) e simulação de paciente virtual **não foram validados clinicamente** e não devem ser usados para diagnóstico, triagem ou decisão médica real.

A [apresentação geral do projeto](../README.md) está localizada na raiz do repositório.

## Slides

* **Apresentação em PDF (12 Passos Lineares Widescreen):** [`assets/slides/slides-projeto3.pdf`](assets/slides/slides-projeto3.pdf)
* **Palco Único Interativo de 10 Minutos em HTML (Slides + Demo GraphRAG & Paciente Virtual embutidos, cronômetro e Roteiro `N`):** [`assets/slides/apresentacao_p3_storytelling.html`](assets/slides/apresentacao_p3_storytelling.html)
* **Inicializador 1-Clique para Sala de Aula (sobe Ollama + aquece GPU + abre o palco linear):** [`INICIAR_APRESENTACAO_AULA.bat`](INICIAR_APRESENTACAO_AULA.bat)

## Demonstração Executável

* **Workbench Web Híbrido (4 Abas em Cytoscape.js — funciona em modo offline/GitHub Pages com banner explícito ou conectado ao backend FastAPI):** [`assets/webapp/index.html`](assets/webapp/index.html)
* **Execução Full-Stack Ao Vivo (FastAPI + Encoders/LoRA + Ollama; funciona com `clinical_cases.duckdb` ou automaticamente em modo demonstração com `demo_cases_sample.json`):**
  ~~~powershell
  python -m uvicorn project3.src.api_server:app --host 127.0.0.1 --port 8000
  ~~~
* **Notebook Interativo Executado com Saídas Salvas (Jupyter / Google Colab):** [`pipelines/notebooks/pipeline_p3_complete.ipynb`](pipelines/notebooks/pipeline_p3_complete.ipynb)
* **Documentação Técnica do Código & Reprodutibilidade:** [`src/README.md`](src/README.md) · [`requirements.lock.txt`](requirements.lock.txt) · [`models/ollama_models_provenance.json`](models/ollama_models_provenance.json)

---

## Metodologia

No Projeto 1 construímos um extrator determinístico (Aho-Corasick + NegEx + Hearst) e no Projeto 2 investigamos aprendizado estatístico clássico e neural sem Transformers pré-treinados (*Macro-F1 = 0,6173* em supervisão fraca, sujeito a corte de janela textual). No **Projeto 3**, investigamos como **Modelos de Linguagem (Encoders Biomédicos, Embeddings Contrastivos, PEFT/LoRA e Decoders Generativos locais)** se integram a restrições simbólicas e ontológicas para construir um Grafo de Conhecimento Clínico auditável em **três escalas distintas**:

1. **Busca SQL (`98.641` casos):** consulta lexical `ILIKE` sobre o banco completo MultiCaRe no DuckDB (`clinical_cases.duckdb`; quando ausente, o backend entra em modo demo com `demo_cases_sample.json`).
2. **Índice HybridRAG (`1.134` casos):** busca híbrida BM25 + embeddings densos (`NeuML/pubmedbert-base-embeddings`) sobre a coorte estratificada (`56` longitudinais + `1.000` estratificados + `78` Cabot 1906).
3. **Grafo de Conhecimento Profundo (`334` casos):** extração completa de nós, arestas LoRA (sem truncamento de candidatos) e fechamento simbólico (`19.705` nós e `33.983` arestas), dos quais os **56 casos longitudinais** recebem decomposição generativa *Breaking Sentences* via LLM (`qwen2.5-coder:7b` *few-shot*).

```mermaid
flowchart TD
    subgraph Fontes ["1. Ecossistema de 4 Fontes de Dados"]
        F1["MultiCaRe Zenodo + DuckDB<br/>98.641 casos SQL · 1.134 HybridRAG<br/>256 casos KG profundo (56 + 200 estrat.)"]
        F2["MACCROBAT2020 (BRAT Corrigido)<br/>200 relatos · Split 140/30/30<br/>22.576 pares limpos · 7 classes · 0 falsos NONE"]
        F3["T-Box Canônica (Curadoria Manual)<br/>319 MeSH · 36 axiomas clínicos<br/>23 pontes diacrônicas 1906→2026"]
        F4["Richard Cabot (Harvard, 1906)<br/>78 casos históricos (nlp2learn)<br/>+ 6 casos com anotação ouro"]
    end

    subgraph Extracao ["2. Pipeline Neuro-Simbólico (Encoder + PEFT/LoRA + Decoder)"]
        E1["NER Biomédico<br/>Clean PubMedBERT (benchmark C3)<br/>d4data/biomedical-ner-all (KG produção)"]
        E2["NegEx com Barreira Adversativa<br/>AFFIRMED · NEGATED · HISTORICAL · HYPO"]
        E3["Entity Linker Contrastivo<br/>PubMedBERT Mean (limiar 0,82 + tipo + NIL)"]
        E4["Breaking Sentences Generativo<br/>Qwen2.5-7B Few-Shot (56 casos KG)<br/>+ Verificação de Ancoragem no Texto"]
        E5["PEFT / LoRA (3 Seeds · 100% dos pares)<br/>DistilBERT r=16 (2,615% pesos) +<br/>Plausibilidade Ontológica & Fechamento Horn"]
    end

    subgraph App ["3. Grafo em 3 Camadas & Aplicações Educacionais"]
        G1["Grafo Unificado P3 (334 casos)<br/>19.705 nós · 33.983 arestas<br/>7.898 LoRA · 1.356 PRECEDES · 107 CONFIRMS"]
        A1["Diagnóstico Diferencial (36 casos)<br/>GraphRAG Hit@5=63,9% (In-TBox 83,3% / Fora 44,4%)"]
        A2["Simulador Paciente Virtual (14 cenários)<br/>Guardrail KG: 0% vazamentos (com trade-off de recusa)"]
    end

    F1 & F2 & F3 & F4 --> E1
    E1 --> E2 --> E3 --> E5 --> G1
    E4 --> G1
    G1 --> A1 & A2
```

### Destaques de Implementação & Correções Metodológicas

**1. Correção do Parser BRAT (`E→T`) e PEFT/LoRA Completo no Grafo ([`src/data_loader_duckdb.py`](src/data_loader_duckdb.py), [`src/lora_trainer_re.py`](src/lora_trainer_re.py), [`src/neuro_symbolic_kg_p3.py`](src/neuro_symbolic_kg_p3.py)):**
Em uma auditoria rigorosa da primeira versão do P3, observamos que o classificador TF-IDF (`0,694`) superava o LoRA (`0,622`) e que o grafo tinha apenas `117` arestas atribuídas ao LoRA (`114` criadas por regra fixa de negação). A investigação revelou três causas raiz, todas corrigidas:
* **Parser BRAT:** o formato MACCROBAT usa eventos (`E1:Type:T5`), gerando quatro combinações de argumentos (`T→E`: `8.207`, `E→E`: `3.286`, `T→T`: `534`, `E→T`: `50`) e cliques `* OVERLAP` (`10.210` pares). Resolver `E→T` e excluir todos os pares anotados da amostragem de `NONE` eliminou **1.713 falsos `NONE`** (reduzindo a **0 falsos `NONE`** em `10.499` negativos auditados) e gerou **22.576 pares limpos em 7 classes** (`AFTER`, `BEFORE`, `CAUSE`, `IDENTICAL`, `MODIFY`, `NONE`, `SUB_PROCEDURE`), particionados por documento em **140 treino / 30 validação / 30 teste**.
* **Avaliação de 100% dos pares candidatos no KG:** removemos o truncamento `lora_candidates[:20]`, passando a classificar todos os pares intra-sentenciais em lotes (`7.898` arestas `PEFT_LORA_VERIFIED` e `1.356` arestas temporais `PEFT_LORA_TEMPORAL`/`PRECEDES`).
* **Transparência entre modelo e regra:** o LoRA prediz a relação sintático-semântica do MACCROBAT (`MODIFY`, `IDENTICAL`, `CAUSE`, `BEFORE`, `AFTER`, `SUB_PROCEDURE`, `NONE`) e a tabela de plausibilidade ontológica projeta o tipo clínico (`REVEALS`, `SUPPORTS`, `TARGETS`, `LOCATED_IN`, `HAS_RESULT_OR_QUALIFIER`). Cada aresta grava separadamente `lora_label`, `lora_prob` e `rule_applied`; arestas puramente simbólicas usam métodos distintos (`RULE_NEGEX_EXCLUDES`, `NEURO_SYMBOLIC_HORN_CLOSURE`, `CURATED_TBOX_AXIOM`, `NARRATIVE_SENTENCE_ORDER`).

~~~python
# Separação explícita entre inferência LoRA, regra ontológica e fechamento simbólico
lora_cfg = LoraConfig(
    task_type=TaskType.SEQ_CLS, r=16, lora_alpha=32,
    target_modules=["q_lin", "k_lin", "v_lin", "out_lin"],
    modules_to_save=["classifier", "pre_classifier"],
)
# Projeção tipada no KG (src/neuro_symbolic_kg_p3.py) — sem limite de 20 pares
# Cada aresta salva: method="PEFT_LORA_VERIFIED", lora_label=..., lora_prob=..., rule_applied=...
# Fechamento Horn: ExamInstance --REVEALS--> Finding --SUPPORTS--> Diagnosis => CONFIRMS (107 arestas)
~~~

**2. *Breaking Sentences* Integrado ao Grafo com Ancoragem Verificada ([`src/breaking_sentences_llm.py`](src/breaking_sentences_llm.py)):**
Sentenças densas com medidas laboratoriais e negações múltiplas nos 56 casos longitudinais são decompostas pelo `qwen2.5-coder:7b` em modo *few-shot*, com cache indexado por configuração completa (`backend|model|version|temp|max_tokens|num_ctx|think|prompt`, [`llm_response_cache_v2.jsonl`](data/interim/llm_response_cache_v2.jsonl)) e filtro `is_fact_grounded_in_sentence` para impedir inserção de fatos não presentes no texto original.

### Confronto com Trabalhos Anteriores (P1 × P2 × P3)

| Dimensão Científica / Engenharia | Projeto 1 (Simbólico) | Projeto 2 (Estatístico / DistMult) | Projeto 3 (Neuro-Simbólico + LMs + PEFT/LoRA) |
| :--- | :--- | :--- | :--- |
| **Escala do Corpus** | 56 casos (CSV) | 56 casos (CSV) | **98.641 SQL (DuckDB)** · **1.134 HybridRAG** · **334 KG profundo (56 com LLM)** |
| **NER no MACCROBAT (Sem Vazamento)** | Gazetteer Aho-Corasick (`Strict 0,1138` / `Relax 0,1730`) | Gazetteer P1 + 45 nós OOV | **PubMedBERT Limpo (140/30/30):** `Strict 0,7237` / `Relax 0,8343` (+61,0 pp strict) |
| **NER Independente (12 Casos MultiCaRe+Cabot)** | `Relax F1 = 0,3444` (`[0,2107, 0,4275]`) | Não avaliado | **Clean PubMedBERT:** `0,4581` · **d4data + Pontes 1906:** `0,4231` |
| **Extração de Relações (MACCROBAT 7 Classes)** | Regras Hearst sem gabarito humano | Ensemble *silver* (`CV 0,6173`, bug de janela) | **LoRA DistilBERT (3 seeds):** `Macro-F1 = 0,7779 ± 0,0148` (vs. TF-IDF `0,6642`) |
| **Contribuição Real ao Grafo (334 Casos)** | Apenas regras (`1.607` nós / `3.757` arestas em 56 casos) | Apenas regras + ML *silver* | **`7.898` arestas LoRA** + `1.356` `PRECEDES` + `107` `CONFIRMS` + **`174` nós LLM** |
| ***Breaking Sentences* (20 Frases, Métrica Estrita)** | Regex quantitativo (`F1 = 0,4164`, `Val = 0,4258`) | Não suportado | **Qwen2.5-7B CoT (1024 tok):** `0,9101` · **Qwen3.5-9B Few-Shot:** `0,9027` · **Qwen2.5-7B Few-Shot (KG):** `0,8536` |
| **Cabot 1906 (6 Casos Anotados)** | `Relax F1 = 0,3333` (`[0,2133, 0,4435]`) | Não avaliado | **d4data BioNER + Pontes 1906:** `0,6087` (+13,25 pp vs. sem pontes `0,4762`) |
| **Diagnóstico Mascarado (36 Casos Justos)** | Não suportado | Não suportado | **GraphRAG:** `Hit@5 = 63,9%` (`In-TBox 83,3%`, `Fora 44,4%`, `MRR = 0,5579`) vs. `Text-RAG` `63,9%` (`MRR 0,5551`) |
| **Paciente Virtual (14 Cenários Bilíngues)** | Não suportado | Não suportado | **Guardrail KG:** `0%` vazamentos (vs. `21,4%` texto bruto), com *over-refusal* documentado |

---

## Trabalhos Estudados

Mais do que citar referências conceituais, contrastamos diretamente as escolhas metodológicas e os resultados empíricos da literatura com o que observamos nos nossos experimentos:

1. **Hu et al. (2022) — *LoRA: Low-Rank Adaptation of Large Language Models* (ICLR):** Os autores mostram que adaptar matrizes de atenção (`query/key/value`) com baixa dimensionalidade alcança desempenho competitivo treinando menos de 1–3% dos parâmetros. No nosso torneio em 3 seeds sobre o MACCROBAT corrigido (22.576 pares), confirmamos a tese: `DistilBERT + LoRA` (`r=16`, `2,615%` treináveis) alcançou **Macro-F1 `0,7779 ± 0,0148`**, superando tanto o *Linear Probe* congelado (`0,3404`) quanto `TF-IDF + LR` (`0,6642`). Já `PubMedBERT + LoRA` adaptado apenas em atenção (`0,806%` treináveis, evitando *OOM/CUBLAS* das camadas FFN em 6 GB de VRAM) atingiu maior **Weighted-F1 (`0,9199`)** e melhor `IDENTICAL` (`0,9313`), porém menor Macro-F1 (`0,7482`) nas classes raras `AFTER`/`CAUSE`.
2. **Caufield et al. (2019) — *MACCROBAT2018/2020*:** O corpus apresenta anotações ricas de eventos (`E→T`) e cliques temporais (`* OVERLAP`). Em contraste com pipelines simplificados que leem apenas anotações `T` ou avaliam modelos pré-treinados sobre o próprio MACCROBAT (`d4data/biomedical-ner-all`, o que gera vazamento de dados), nosso estudo evidenciou empiricamente o impacto das duas falhas: o parser ingênuo introduziu `1.713` falsos `NONE` e impediu o LoRA de vencer o TF-IDF, enquanto um `PubMedBERT` limpo treinado do zero sobre o split `140/30/30` atingiu `Strict F1 = 0,7237` sem vazamento.
3. **Deka et al. / NeuML (`pubmedbert-base-embeddings`) & Liu et al. (2021, *SapBERT*):** Na literatura de *biomedical entity linking*, encoders contrastivos com *mean pooling* ou alinhamento UMLS reduzem a anisotropia do token `[CLS]` de modelos MLM puros. Nosso experimento em 16 sentenças de 4 especialidades reproduziu esse efeito (`spread` `0,0026` no DistilBERT `[CLS]` → `0,1526` no PubMedBERT `[Mean]`), e a calibração de 30 menções (incluindo 10 NIL) mostrou que ambos `PubMedBERT` e `SapBERT` empatam em `90,0%` de acurácia global e `90,0%` de rejeição NIL apenas quando o limiar sobe de `0,62` para `≥ 0,75` com restrição de compatibilidade de tipo.
4. **Lewis et al. (2020) — *RAG* & Edge et al. (2024) — *GraphRAG*:** Diferente da expectativa otimista de que um grafo supere o *Text-RAG* em qualquer cenário, nossa avaliação justa em 36 casos mascarados (18 dentro e 18 fora da T-Box) revelou um *trade-off* claro: o *Clinical GraphRAG* venceu nas doenças cobertas pelos 36 axiomas curados (`Hit@5 = 83,3%` vs. `77,8%` do Text-RAG e `72,2%` do Zero-Shot), mas ficou atrás fora da T-Box (`44,4%` vs. `50,0%`) e em relatos históricos de 1906 (`12,5%` vs. `50,0%`), evidenciando que a cobertura da ontologia é o gargalo decisivo do GraphRAG.
5. **Jurafsky & Martin (2026) — *Speech and Language Processing (3rd ed.)* & Santanchè (2026) — *MC896 / `nlp2learn`*:** Fundamentaram o desenho do pipeline neuro-simbólico em 3 camadas, o experimento de *Breaking Sentences* e o simulador de Paciente Virtual. Em *Breaking Sentences*, descobrimos que a aparente derrota do *Chain-of-Thought* (`0,533`) devia-se a truncamento em `550` tokens: ao elevar o orçamento para `1024` tokens, o CoT saltou para `0,9101`, mostrando que comparações entre estratégias de prompt exigem controle rigoroso do orçamento de saída.

---

## Fonte de Dados Adicionais

Além dos 56 casos base dos Projetos 1 e 2, o Projeto 3 integra **4 fontes complementares** (ingeridas via [`src/data_loader_duckdb.py`](src/data_loader_duckdb.py)):

1. **MultiCaRe Completo via Zenodo + DuckDB ([DOI 10.5281/zenodo.10079369](https://doi.org/10.5281/zenodo.10079369)):** Ingestão de `cases.parquet`, `metadata.parquet` e `data_dictionary.csv` em `clinical_cases.duckdb` com **98.641 casos clínicos**, dos quais extraímos a coorte estratificada de **1.000 casos** (índice HybridRAG) e **200 casos estratificados + 56 longitudinais** para o grafo profundo.
2. **MACCROBAT2020 ([Figshare 9764942](https://figshare.com/articles/dataset/MACCROBAT2018/9764942)):** 200 relatos clínicos em formato BRAT com resolução completa de `E→T` e `* OVERLAP`, resultando em **22.576 pares relacionais** em 7 classes (`10.499` negativos auditados com `0` falsos `NONE`), particionados por paciente em **140 treino / 30 validação / 30 teste**.
3. **Subgrafo Biomédico Canônico de Curadoria Manual ([`data/external/canonical_biomedical_tbox.json`](data/external/canonical_biomedical_tbox.json)):** Camada T-Box com **319 conceitos MeSH**, **36 axiomas clínicos de curadoria manual** (doença–sintoma, biomarcador, exame confirmatório e contraindicação medicamentosa — não um dump automático do PrimeKG) e **23 pontes diacrônicas `1906 → 2026`**.
4. **Richard Cabot — *Case Teaching in Medicine* (Harvard, 1906, via `nlp2learn`):** **78 casos clínicos históricos** (`case-teaching-cabot.csv`), complementados por **6 casos anotados manualmente** em [`data/processed/curated_evaluation_sets.json`](data/processed/curated_evaluation_sets.json) para medir precisão, revocação e F1 reais (e não apenas volume de menções).

---

## Modelo Lógico

O grafo segue o padrão de **Grafo de Propriedades** em **3 Camadas Semânticas**: Camada Episódica por paciente (`A-Box`), Camada Canônica (`T-Box` MeSH + axiomas curados materializados no grafo) e Camada Temporal/Narrativa (separando explicitamente `PRECEDES`, inferido pelo LoRA, de `NARRATIVE_FOLLOWS`, derivado apenas da ordem de sentenças).

![Modelo Lógico de Grafos de Propriedades](assets/images/modelo-logico-grafos.png)

* **Nós Episódicos (`19.705` nós totais):** `ExamInstance` (`4.692`), `SymptomObservation` (`3.599`), `Anatomy` (`3.546`), `LabResult` (`2.564`), `DrugAdministration` (`1.394`), `Diagnosis` (`1.204`), `ProcedureInstance` (`1.035`), `Finding` (`689`), `HistoricalContext` (`456`), `Patient` (`334`) e `CanonicalConcept` (`192`). Cada nó preserva `assertion` (`AFFIRMED`, `NEGATED`, `HISTORICAL`, `HYPOTHETICAL`), `value`, `unit`, `sent_idx`, `confidence` e `discovery_method` (`TRANSFORMER_BIO_NER`, `LLM_BREAKING_SENTENCES`, `REGEX_QUANT`, `DIACHRONIC_LEXICON_1906`, `CURATED_TBOX_AXIOM`).
* **Arestas Tipadas com Proveniência Auditável (`33.983` arestas totais):** `UNDERWENT_TEST` (`6.972`), `NARRATIVE_FOLLOWS` (`5.354`), `INSTANCE_OF` (`3.360`), `PRESENTS_WITH` (`3.149`), `LOCATED_IN` (`2.759`), `TREATED_WITH` (`2.505`), `REVEALS` (`1.894`), `HAS_RESULT_OR_QUALIFIER` (`1.621`), `PRECEDES` (`1.356`), `DIAGNOSED_WITH` (`1.087`), `SUPPORTS` (`999`), `DENIES_OR_ABSENT` (`842`), `ASSOCIATED_WITH` (`636`), `HAS_HISTORY` (`631`), `TARGETS` (`346`), `EXCLUDES` (`335`), `CONFIRMS` (`107`) e `30` axiomas da T-Box (`HAS_CLASSIC_SYMPTOM`, `CONFIRMED_BY_EXAM`, `ELEVATES_BIOMARKER`, `TREATED_BY_PROCEDURE`, `TREATED_WITH_FIRST_LINE`, `CONTRAINDICATED_DRUG`).

---

## Análises que podem ser realizadas

1. **Auditoria de Proveniência Modelo vs. Regra:** filtrar no grafo quais arestas vieram de inferência neural (`PEFT_LORA_VERIFIED`, `PEFT_LORA_TEMPORAL`, `LLM_BREAKING_SENTENCES`), quais vieram de regras (`RULE_NEGEX_EXCLUDES`, `NARRATIVE_SENTENCE_ORDER`) e quais resultam de fechamento neuro-simbólico (`NEURO_SYMBOLIC_HORN_CLOSURE` / `CONFIRMS`).
2. **Busca Híbrida de Coortes em 98.641 Casos:** localizar casos raros combinando SQL no DuckDB, BM25 e embeddings contrastivos `PubMedBERT`, extraindo subgrafos *on-the-fly*.
3. **Avaliação Diacrônica (1906 vs. 2026):** medir tanto a cobertura de vocabulário quanto o ganho real em F1 tipado ao ativar as 23 pontes terminológicas sobre os relatos de Cabot (1906).
4. **Diagnóstico Diferencial e Entrevista Educacional:** comparar `Zero-Shot LLM`, `Text-RAG` e `Clinical GraphRAG` em casos mascarados (dentro e fora da T-Box) e auditar violações de negação/vazamento no simulador de Paciente Virtual.

---

## Ferramentas

| Ferramenta / Modelo | Papel no Projeto 3 |
| :--- | :--- |
| **DuckDB + Parquet (Zenodo)** | Ingestão e consulta SQL sobre `98.641` casos MultiCaRe (com fallback automático para modo demo). |
| **PyTorch + Transformers + PEFT (LoRA)** | `BiomedBERT` (NER limpo sem vazamento), `d4data/biomedical-ner-all` (KG produção), `NeuML/pubmedbert-base-embeddings`, `SapBERT` e adaptadores LoRA (`DistilBERT` e `PubMedBERT`). |
| **Ollama + HF Local (`0.6B` a `9B`)** | Execução local de `Qwen/Qwen3-0.6B`, `qwen2.5-coder:7b`, `deepseek-r1-8b` (`<think>`) e `qwen35-estavel-gpu12` (`9B`), com cache reprodutível v2. |
| **FastAPI + Uvicorn + Rank-BM25** | Backend REST que serve o HybridRAG, a extração *on-the-fly* e o simulador de Paciente Virtual. |
| **Cytoscape.js + HTML/JS Standalone** | Workbench em 4 abas com resumo visual seguro para grafos grandes, filtros por tipo e sanitização DOM (`textContent`). |
| **Matplotlib + Playwright + Pytest** | Gráficos científicos, geração dos 16 slides HTML→PDF e suíte automatizada de testes unitários e de integração. |

---

## Resultados

Todos os números abaixo foram gerados e salvos em [`data/processed/master_p3_benchmark_results.json`](data/processed/master_p3_benchmark_results.json), [`data/processed/maccrobat_clean_ner_benchmark.json`](data/processed/maccrobat_clean_ner_benchmark.json) e [`data/processed/maccrobat_lora_re_benchmark.json`](data/processed/maccrobat_lora_re_benchmark.json), com intervalos de confiança de 95% via *bootstrap* por documento/caso.

### 1. Escala do Grafo P3, Participação Real de LoRA & LLM (C1/C2) e Embedding World (M8)

* **Distribuição de Arestas por Método no Grafo Completo (334 casos · `19.705` nós · `33.983` arestas):**
  `TRANSFORMER_BIO_NER` (`15.383`), **`PEFT_LORA_VERIFIED` (`7.898`)**, `NARRATIVE_SENTENCE_ORDER` (`5.354`), `EXACT_OR_DIACHRONIC` (`2.810`), **`PEFT_LORA_TEMPORAL` (`1.356`)**, `CONTRASTIVE_PUBMEDBERT` (`550`), `RULE_NEGEX_EXCLUDES` (`245`), **`LLM_BREAKING_SENTENCES` (`167` arestas / `174` nós)**, **`NEURO_SYMBOLIC_HORN_CLOSURE` (`107` `CONFIRMS`)**, `DIACHRONIC_LEXICON_1906` (`52`), `REGEX_QUANT` (`31`) e `CURATED_TBOX_AXIOM` (`30`).
* **Impacto Direto do LLM Generativo na Construção do Grafo (56 casos longitudinais · C2):**
  * **Sem LLM:** `4.656` nós, `8.054` arestas, `20` nós `REGEX_QUANT`, `0` nós LLM, `1.962` arestas LoRA.
  * **Com `qwen2.5-coder:7b` *few-shot* (`712,7 s`):** `4.661` nós, `8.051` arestas, **`174` nós `LLM_BREAKING_SENTENCES`** ancorados no texto, `0` fallbacks regex necessários, `1.958` arestas LoRA.
* **Experimento Embedding World (16 sentenças · 4 especialidades · métrica consistente `intra_mean − inter_mean` · M8):**

| Modelo & Pooling | Objetivo de Treino | Média Intra-Especialidade | Média Inter-Especialidade | Spread Discriminativo (`intra − inter`) |
| :--- | :--- | :---: | :---: | :---: |
| `distilbert-base-uncased` `[CLS]` | Masked LM (Anisotrópico) | `0,9478` | `0,9453` | `0,0026` |
| `BAAI/bge-small-en-v1.5` `[CLS]` | Contrastivo Geral | `0,6849` | `0,6281` | `0,0567` |
| **`NeuML/pubmedbert-base-embeddings` `[Mean]`** | **Contrastivo Biomédico** | **`0,3338`** | **`0,1812`** | **`0,1526` (`58,7×` maior)** |

* **Calibração do Entity Linker com Rejeição NIL (`30` menções: `20` mapeadas + `10` fora do catálogo · M4):**

| Modelo | Limiar `0,62` (Global / NIL) | Limiar `0,75` (Global / NIL) | Limiar `0,82` (Global / NIL — produção) | Limiar `0,88` (Global / NIL) |
| :--- | :---: | :---: | :---: | :---: |
| **`NeuML/pubmedbert-base-embeddings`** | `0,8333` / `0,7000` | `0,9000` / `0,9000` | **`0,9000` / `0,9000`** | `0,9000` / `0,9000` |
| `SapBERT-from-PubMedBERT-fulltext` | `0,8667` / `0,8000` | `0,9000` / `0,9000` | **`0,9000` / `0,9000`** | `0,9000` / `0,9000` |

> Elevar o limiar de `0,62` para `0,82` com restrição de compatibilidade de tipo e bloqueio de casamento *fuzzy* em siglas curtas (`≤ 3` chars) eliminou erros críticos como `AIH → Asthma` e `splinter hemorrhages → Hemorrhage`.

### 2. Prova 1 — NER Sem Vazamento (C3), Torneio RE em 3 Seeds (C4/C5), MeSH Justo (M1) e Ablação (Ação 5)

* **NER Tipado Sem Vazamento no MACCROBAT2020 (`30` documentos de teste · `626` sentenças · C3):**
  * `P1_Symbolic_Gazetteer`: **Strict F1 = `0,1138`** (IC95 `[0,0945, 0,1331]`) | **Relaxed F1 = `0,1730`** (`[0,1466, 0,2017]`).
  * **`P3_PubMedBERT_Clean_NER` (BiomedBERT MLM treinado do zero nos 140 docs, melhor época 5 em val `0,7077`):** **Strict F1 = `0,7237`** (IC95 `[0,6952, 0,7495]`, +61,0 pp) | **Relaxed F1 = `0,8343`** (`[0,8101, 0,8534]`). Por classe (strict): `DrugAdministration 0,815`, `Finding 0,785`, `ExamInstance 0,767`, `LabResult 0,741`, `SymptomObservation 0,716`, `Anatomy 0,702`, `ProcedureInstance 0,617`, `Diagnosis 0,607`.

* **Torneio de Extração de Relações no MACCROBAT2020 Corrigido (`22.576` pares · 7 classes · split `140/30/30` · 3 seeds · C4/C5):**

| Modelo | Params Treináveis | Macro-F1 Teste (IC95 ou ±DP) | Weighted-F1 | `MODIFY` | `IDENTICAL` | `SUB_PROC` | `NONE` | `BEFORE` | `AFTER` | `CAUSE` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `M1_TypeOnly_Audit_Baseline` | — | `0,4177` `[0,376, 0,459]` | `0,6266` | `0,690` | `0,000` | `0,675` | `0,609` | `0,340` | `0,308` | `0,303` |
| `M2_P2_WindowFixed_TFIDF_LR` (`C=4`) | — | `0,6642` `[0,595, 0,723]` | `0,8086` | `0,830` | `0,803` | `0,816` | `0,809` | `0,443` | `0,524` | `0,424` |
| `M3_ZeroShot_NLI_Encoder` | `0%` | `0,1296` `[0,116, 0,139]` | `0,3374` | `0,559` | `0,045` | `0,112` | `0,192` | `0,000` | `0,000` | `0,000` |
| `M4_FrozenEncoder_LinearProbe` | cabeça | `0,3404` `[0,316, 0,355]` | `0,6075` | `0,647` | `0,328` | `0,649` | `0,610` | `0,149` | `0,000` | `0,000` |
| **`M5_LoRA_DistilBERT` (3 seeds, `r=16`)** | **`2,615%`** | **`0,7779 ± 0,0148`** | `0,9022` | `0,907` | `0,878` | `0,917` | `0,901` | **`0,557`** | **`0,595`** | **`0,563`** |
| **`M6_LoRA_PubMedBERT` (3 seeds, `r=16`)** | **`0,806%`** | `0,7482 ± 0,0285` | **`0,9199`** | **`0,928`** | **`0,931`** | **`0,955`** | **`0,925`** | `0,515` | `0,313` | `0,410` |

> O modelo selecionado estritamente no conjunto de validação (`val Macro-F1 = 0,7461`) foi `M5_LoRA_DistilBERT`, superando o baseline `TF-IDF + LR` em **+11,37 pontos percentuais** de Macro-F1 e recuperando a classe `IDENTICAL` de `0,000` para **`0,878`** (`0,931` no `PubMedBERT`).

* **Avaliação Justa MeSH + Keywords nos Mesmos 41 Casos do MultiCaRe (separador `|`, sem quebrar vírgulas · M1):**
  * **MeSH + Keywords (`41` casos idênticos):** P1 obteve `Recall = 40,98%`, `Precision = 22,21%`, **`F1 = 23,50%`** (`[18,89, 28,03]`) vs. P3 `Recall = 54,34%` (**+13,36 pp**), `Precision = 6,15%`, `F1 = 10,47%` (`[7,96, 13,21]`).
  * **MeSH-Only (`7` casos):** P1 `Recall = 41,46%`, `F1 = 24,95%` vs. P3 `Recall = 38,61%`, `F1 = 6,63%`.
  * *Interpretação honesta:* o catálogo de indexação do PubMed lista poucos descritores amplos por artigo, enquanto o P3 extrai ~80 menções granulares (exames, valores laboratoriais, anatomia e achados negativos), aumentando a cobertura clínica (`Recall`) às custas de baixa precisão contra descritores macro de artigo.

* **Ablação Incremental por Componente em 12 Casos Independentes (`6` MultiCaRe + `6` Cabot 1906 · `118` entidades, `22` relações · Ação 5):**

| Estágio da Ablação | Entidades Relax F1 (IC95) | Relações TP / Pred / Gold | Relações F1 | Arestas LoRA | Nós LLM |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `S0_Rules_P1_Gazetteer` | `0,3444` `[0,211, 0,428]` | `0 / 0 / 22` | `0,0000` | `0` | `0` |
| `S1_Plus_CleanNER_NoLoRA` | **`0,4516`** `[0,390, 0,659]` | `0 / 0 / 22` | `0,0000` | `0` | `0` |
| `S2_Plus_BioNER_NoLoRA` | `0,3543` `[0,281, 0,517]` | `0 / 0 / 22` | `0,0000` | `0` | `0` |
| `S3_Plus_LoRA_NoLLM` | `0,3543` `[0,281, 0,517]` | `7 / 59 / 22` | `0,1728` | `55` | `0` |
| `S4_Plus_1906Bridges_NoLLM` | `0,4106` `[0,347, 0,598]` | `7 / 60 / 22` | `0,1707` | `55` | `0` |
| **`S5_Full_P3_With_LLM`** | `0,4226` `[0,367, 0,596]` | **`7 / 55 / 22`** | **`0,1818`** | `50` | **`31`** |

![Prova 1 — Evolução Geracional e PEFT/LoRA](assets/images/chart_01_generational_and_lora.png)

### 3. Prova 2 — *Breaking Sentences* (20 Sentenças Reais, Métrica Estrita · M3)

A métrica foi endurecida para penalizar omissões no denominador e exigir valor e unidade não-vazios separadamente (corrigindo o falso acerto de valor vazio no código anterior):

| Configuração | Orçamento (`max_tok`) | Atomic F1 (IC95) | Precisão Valor | Precisão Unidade | Fidelidade Asserção | JSON Válido | Latência Média |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `B0_P1_Regex_Quant` | — | `0,4164` `[0,251, 0,601]` | `0,4258` | `0,5000` | `0,3175` | `70%` | `0,0 s` |
| `B1_Qwen3_0.6B_FewShot` | `650` | `0,8853` `[0,831, 0,936]` | `0,8967` | `0,8158` | `0,7721` | `100%` | `26,5 s` |
| `B2_Qwen2.5_7B_ZeroShot` | `650` | `0,8736` `[0,800, 0,939]` | `0,9233` | `0,8050` | `0,8846` | `100%` | `12,2 s` |
| **`B3_Qwen2.5_7B_FewShot` (no KG)** | `650` | `0,8536` `[0,756, 0,932]` | `0,8967` | `0,8583` | `0,9396` | **`100%`** | **`10,0 s`** |
| **`B4_Qwen2.5_7B_CoT`** | **`1024`** | **`0,9101`** `[0,850, 0,966]` | `0,9667` | `0,8375` | `0,9488` | **`100%`** | `20,1 s` |
| `B5_DeepSeek_R1_8B_ThinkCoT` | `1200` | `0,6175` `[0,450, 0,770]` | `0,5500` | `0,3408` | `0,3175` | `85%` | `38,3 s` |
| **`B6_Qwen3.5_9B_FewShot`** | `650` | `0,9027` `[0,836, 0,958]` | **`0,9833`** | **`0,9500`** | **`0,9521`** | **`100%`** | `39,2 s` |

> **Descoberta experimental (M3):** Na versão anterior com `max_tokens = 550`, `B4_Qwen2.5_7B_CoT` truncava o JSON e obtinha apenas `0,533`. Ao elevar para `1024` tokens, passou a liderar em Atomic F1 (`0,9101`), enquanto `B6_Qwen3.5_9B_FewShot` liderou em precisão de valores (`98,3%`), unidades (`95,0%`) e asserções (`95,2%`), e `B3_Qwen2.5_7B_FewShot` entregou o melhor custo-benefício para enriquecer os 56 casos do KG (`10,0 s/sentença`, `100%` JSON válido).

![Prova 2 — Breaking Sentences e Lei de Escala](assets/images/chart_02_breaking_sentences_scale.png)

### 4. Provas 3 & 4 — Generalização Diacrônica (M2), Diagnóstico Mascarado Justo (C6) & Paciente Virtual (C7)

* **Prova 3 — Cabot 1906: Qualidade Anotada (`6` casos) Separada do Volume Descritivo (`78` casos) (M2):**
  * **Qualidade real nos 6 casos anotados (Cabot 1906):**
    * `P1_Symbolic_Gazetteer`: Strict `0,2333` (`[0,137, 0,316]`) · Relaxed **`0,3333`** (`[0,213, 0,444]`).
    * `P3_d4data_BioNER` (sem pontes → com 23 pontes 1906): Strict `0,4286 → 0,5652` (+13,66 pp) · Relaxed **`0,4762 → 0,6087`** (**+13,25 pp**).
    * `P3_Clean_PubMedBERT_NER` (sem pontes → com 23 pontes 1906): Strict `0,4696 → 0,4957` · Relaxed **`0,5913 → 0,6154`**.
  * **Volume descritivo nos 78 casos históricos:** `7,97` ents/caso (P1) vs. `49,32` (apenas BioNER) e `49,88` ents/caso (+`0,56`/caso diretamente pelas pontes: `albumen → Albuminuria` 27×, `phthisis → Tuberculosis` 5×, `morphia → Morphine` 4×, `leucocytes → WBC` 3×).

* **Prova 4A — Diagnóstico Mascarado Justo (`36` casos curados: `18` In-T-Box + `18` Out-of-T-Box, incl. `8` Cabot 1906 · mesma entrada `2.600` chars · C6):**

| Sistema / Baseline | Hit@1 | Hit@3 | Hit@5 (IC95) | MRR (IC95) | Hit@5 In-TBox (`18`) | Hit@5 Fora T-Box (`18`) | Hit@5 Cabot 1906 (`8`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Baseline Aleatório (T-Box, 200×)` | `4,2%` | `12,1%` | `19,4%` | `0,0912` | — | — | — |
| `Baseline Frequência Coorte Disjunta` | `5,6%` | `11,1%` | `16,7%` `[5,6, 30,6]` | `0,0972` | `27,8%` | `5,6%` | `0,0%` |
| `Zero-Shot LLM (qwen2.5-coder:7b)` | `50,0%` | `58,3%` | `61,1%` `[44,4, 75,0]` | `0,5333` | `72,2%` | **`50,0%`** | `12,5%` |
| `Text-RAG (BM25 + Dense + LLM)` | **`52,8%`** | `55,6%` | **`63,9%`** `[47,2, 80,6]` | `0,5551` | `77,8%` | **`50,0%`** | **`50,0%`** |
| **`Clinical GraphRAG (KG + T-Box + LLM)`** | `50,0%` | **`61,1%`** | **`63,9%`** `[50,0, 77,9]` | **`0,5579`** | **`83,3%`** | `44,4%` | `12,5%` |

> **Leitura crítica (C6):** Corrigida a comparação (antes injusta por truncamento de texto e `Text-RAG` sem LLM), `Clinical GraphRAG` e `Text-RAG` empatam em `Hit@5` (`63,9%`, com leve vantagem do GraphRAG em `Hit@3` e `MRR`). O GraphRAG ganha nitidamente nos casos cobertos pela T-Box (**`83,3%`** vs. `77,8%` e `72,2%`), mas sofre queda nos casos fora da T-Box (`44,4%`) e nos relatos históricos de 1906 (`12,5%` vs. `50,0%` do Text-RAG), onde os 36 axiomas puxam o raciocínio para doenças modernas catalogadas.

* **Prova 4B — Simulador Paciente Virtual (`14` cenários bilíngues · auditoria por cláusula + inspeção humana · C7):**
  * **Auditoria automática (EN↔PT, protegendo `AFFIRMED` e `HYPOTHETICAL`):**
    * **Mesmo prontuário bruto (LLM livre):** Fidelidade = `71,4%` (IC95 `[50,0, 92,9]`), Vazamento de diagnóstico = `21,4%`, Violação NegEx = `14,3%`, Fabricação = `0,0%`.
    * **Guardrail no Subgrafo KG (`qwen2.5-coder:7b`):** Fidelidade = **`100,0%`** (IC95 `[100,0, 100,0]`), Vazamento = `0,0%`, Violação NegEx = `0,0%`, Fabricação = `0,0%`.
  * **Análise qualitativa humana dos 14 diálogos (limitação crítica):** A inspeção manual revelou que o guardrail eliminou vazamentos reais vistos no baseline bruto (ex.: `[01]`/`[02]` vazando *"neoplasia mucinosa"*, `[07]` alucinando *"abscesso tuberculoso do fígado"* em vez de baço, `[10]` vazando *"phlegmonous appendicitis... endometriose"*), **porém** produziu **recusa excessiva (*over-refusal*)** em `11/14` turnos (*"Não notei nada específico quanto a isso, doutor(a)."*), inclusive em turnos com achados reais no subgrafo (`[08]` massa abdominal/torácica e `[12]` hematêmese/melena), além de um **erro de interpretação clínica** no turno `[05]` (*"A hemoglobina estava normal, com 6 g%"*, quando `6 g%` indica anemia grave). No baseline bruto, o turno `[11]` teve 1 falso positivo do auditor automático ao negar corretamente endocardite ausente. Isso confirma que métricas automáticas de vazamento precisam ser acompanhadas de revisão qualitativa de utilidade clínica.

![Provas 3 e 4 — Choque Temporal 1906 e Clinical GraphRAG](assets/images/chart_03_diachronic_and_graphrag.png)

---

## Aplicação

O **Workbench Web Híbrido** ([`assets/webapp/index.html`](assets/webapp/index.html)) oferece 4 abas integradas com banner explícito em modo offline, modo resumo automático + filtros por tipo de nó/relação para manter grafos grandes legíveis e renderização segura via `textContent` (sem `innerHTML` em mensagens de chat):

1. **Aba 1 — Extrator Ao Vivo & *Breaking Sentences*:** busca nos `98.641` casos (ou no subconjunto demo), grafo interativo Cytoscape.js com holofote para arestas LoRA/LLM e comparador atômico.
   ![Aba 1 — Extrator Ao Vivo e Grafo P3](assets/images/webapp_tab1_extractor.png)
2. **Aba 2 — Diagnóstico Diferencial (Clinical GraphRAG):** comparação educacional entre `Zero-Shot LLM`, `Text-RAG` e `Clinical GraphRAG` com trilhas de evidência e alertas de contraindicação.
   ![Aba 2 — Diagnóstico Diferencial GraphRAG](assets/images/webapp_tab2_graphrag.png)
3. **Aba 3 — Simulador "Paciente Virtual" (3 Estágios):** anamnese guiada em português, botões de perguntas-armadilha NegEx e auditoria bilíngue por cláusula em tempo real.
   ![Aba 3 — Simulador Paciente Virtual](assets/images/webapp_tab3_virtual_patient.png)
4. **Aba 4 — Painel Científico `P1 × P2 × P3`:** consolida todas as métricas auditadas, intervalos de confiança e gráficos de alta resolução.
   ![Aba 4 — Painel Científico](assets/images/webapp_tab4_benchmarks.png)

---

## Limitações & Notas de Reprodutibilidade

1. **Escopo da Anotação Humana:** Os conjuntos curados ([`data/processed/curated_evaluation_sets.json`](data/processed/curated_evaluation_sets.json) — `36` alvos de diagnóstico mascarado, `12` trechos independentes, `14` armadilhas do Paciente Virtual e `30` menções do *Entity Linker*) foram revisados por **um único anotador humano** (`human_audit_protocol`), sem cálculo de concordância inter-anotador ($\kappa$ de Cohen); amostras maiores com múltiplos revisores aumentariam o poder estatístico (refletido nos intervalos de confiança amplos).
2. **T-Box de Curadoria Manual & Cobertura de LLM:** Os `36` axiomas da T-Box são de curadoria manual e explicam a queda do GraphRAG fora da T-Box (`44,4%`). O enriquecimento generativo *Breaking Sentences* foi aplicado aos `56` casos longitudinais (~`12 min` em GPU local), enquanto os `278` casos restantes do KG profundo usam o pipeline neural Encoder + LoRA sem chamada LLM.
3. **Over-Refusal no Paciente Virtual:** Conforme detalhado na Seção 4B, o guardrail rígido priorizou `0%` de vazamento à custa de recusa excessiva em perguntas legítimas; trabalhos futuros devem combinar recuperação direcionada por pergunta ao subgrafo com validação semântica de faixas laboratoriais.
4. **Nota de Hardware e Reprodutibilidade (GPU Turing `sm_75` + VRAM de 6 GB):** Todos os treinos e inferências foram executados localmente em uma **NVIDIA GeForce RTX 2060 (6 GB VRAM, arquitetura Turing `sm_75`)** com `PyTorch 2.14.1+cu126` e `Ollama`. Identificamos e documentamos dois requisitos críticos para reprodução exata:
   * Os kernels SDPA otimizados (`flash`/`mem_efficient`) e FP16 AMP no `PyTorch 2.14+cu126` disparam `cudaErrorIllegalInstruction` em GPUs Turing `sm_75`; mitigamos explicitamente usando `attn_implementation="eager"` em **FP32** nos treinos/inferências Transformer (`ner_trainer_clean.py`, `lora_trainer_re.py`, `encoder_ner_linker.py`).
   * Na transição de modelos PyTorch → Ollama em 6 GB de VRAM, a Fase 1 (PyTorch GPU) e a Fase 2 (Ollama 7B/8B/9B) são executadas em **subprocessos OS isolados** (`--phase phase1` / `--phase phase2`), com `keep_alive: 0` entre modelos Ollama para evitar *spill* de camadas para RAM.
   * Dependências exatas e hashes dos modelos locais estão travados em [`requirements.lock.txt`](requirements.lock.txt) e [`models/ollama_models_provenance.json`](models/ollama_models_provenance.json).

---

## Como Modelos de Linguagem foram Usados

* **Uso Científico Integrado ao Pipeline (Objeto de Estudo do Projeto 3):**
  1. **Encoders Biomédicos:** `microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext` (NER limpo sem vazamento no MACCROBAT), `d4data/biomedical-ner-all` (NER clínico de produção), `NeuML/pubmedbert-base-embeddings`, `cambridgeltl/SapBERT-from-PubMedBERT-fulltext` e `BAAI/bge-small-en-v1.5`.
  2. **Pós-Treinamento PEFT/LoRA:** `distilbert-base-uncased` (`r=16`, `2,615%`) e `BiomedBERT` (`r=16`, `0,806%`) treinados em 3 seeds sobre o MACCROBAT2020 corrigido.
  3. **Decoders Generativos Locais (`0.6B` a `9B`):** `Qwen/Qwen3-0.6B`, `qwen2.5-coder:7b`, `deepseek-r1-8b` e `qwen35-estavel-gpu12` avaliados em *Breaking Sentences* (integrado aos 56 casos do KG), Diagnóstico Mascarado e Paciente Virtual.
* **Uso como Apoio de Desenvolvimento:** Modelos de linguagem no ambiente de desenvolvimento auxiliaram na refatoração do parser BRAT, na automação da suíte de benchmarks/testes e na revisão deste relatório e dos slides. Todas as decisões experimentais, revisões dos conjuntos de avaliação e auditorias finais foram verificadas pelos autores.

---

## Referências Bibliográficas

1. **Cabot, R. C.** (1906). *Case Teaching in Medicine: A Series of Graduated Exercises in the Differential Diagnosis, Prognosis and Treatment of Actual Cases of Disease*. D. C. Heath & Co. (Corpus estruturado via `santanche/nlp2learn`).
2. **Caufield, J. H. et al.** (2019). *MACCROBAT2018/2020: Medical Case Report Corpus Annotated for Biomedical Entities and Relations*. Figshare (`doi:10.6084/m9.figshare.9764942.v2`).
3. **Edge, D. et al.** (2024). *From Local to Global: A Graph RAG Approach to Query-Focused Summarization*. Microsoft Research (`arXiv:2404.16130`).
4. **Hu, E. J. et al.** (2022). *LoRA: Low-Rank Adaptation of Large Language Models*. ICLR 2022.
5. **Jurafsky, D., & Martin, J. H.** (2026). *Speech and Language Processing* (3rd ed.).
6. **Lewis, P. et al.** (2020). *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks*. NeurIPS 2020.
7. **Liu, F. et al.** (2021). *Self-Alignment Pretraining for Biomedical Entity Representations (SapBERT)*. NAACL 2021.
8. **Nievas Offidani, M. et al.** (2025/2026). *An Open-Source Clinical Case Dataset for Medical Image Classification and Multimodal AI Applications (MultiCaRe)*. Data 10(8), 123 (`doi:10.5281/zenodo.10079369`).
9. **Santanchè, A.** (2026). *Notas de Aula e Laboratórios de MC896 PLN 2026.2 (`nlp2learn`)*. Instituto de Computação, UNICAMP.
