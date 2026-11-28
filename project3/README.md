# Projeto Extrator-clínico-inator 3.0: Grafos de Conhecimento Neuro-Simbólicos com Modelos de Linguagem, PEFT/LoRA e Clinical GraphRAG
# Project Clinicalextractorinator 3.0: Neuro-Symbolic Knowledge Graphs with Language Models, PEFT/LoRA and Clinical GraphRAG

A [apresentação geral do projeto](../README.md) está localizada na raiz do repositório.

## Slides

* **Apresentação em PDF (15 Slides Widescreen):** [`assets/slides/slides-projeto3.pdf`](assets/slides/slides-projeto3.pdf)
* **Keynote Interativo em HTML (com navegação `←/→` e Roteiro do Apresentador):** [`assets/slides/apresentacao_p3_storytelling.html`](assets/slides/apresentacao_p3_storytelling.html)

## Demonstração Executável

* **Workbench Web Híbrido (4 Abas em Cytoscape.js — funciona 100% offline/GitHub Pages ou conectado ao backend FastAPI):** [`assets/webapp/index.html`](assets/webapp/index.html)
* **Execução Full-Stack Ao Vivo (DuckDB 98.641 casos + GPU/CPU Encoders/LoRA + Ollama 7B/8B/9B):**
  ~~~powershell
  python -m uvicorn project3.src.api_server:app --host 127.0.0.1 --port 8000
  ~~~
* **Notebook Interativo Executável (Jupyter / Colab):** [`pipelines/notebooks/pipeline_p3_complete.ipynb`](pipelines/notebooks/pipeline_p3_complete.ipynb)

---

## Metodologia

No Projeto 1 construímos um extrator puramente determinístico (Aho-Corasick + NegEx + Hearst) e no Projeto 2 investigamos aprendizado estatístico clássico e neural sem Transformers pré-treinados (*Macro-F1 = 0,6173* em supervisão fraca). No **Projeto 3**, investigamos como **Modelos de Linguagem (Encoders Biomédicos, Embeddings Contrastivos, Decoders Generativos e PEFT/LoRA)** integram-se às estruturas simbólicas para superar os limites auditados do P2, escalar a extração para além da amostra inicial e alimentar uma aplicação prática em saúde (**Clinical GraphRAG + Simulador Paciente Virtual**).

```mermaid
flowchart TD
    subgraph Fontes ["1. Ecossistema de 4 Fontes de Dados"]
        F1["MultiCaRe Zenodo + DuckDB<br/>98.641 casos indexados · 1.134 HybridRAG<br/>256 casos KG profundo (56 + 200 estrat.)"]
        F2["MACCROBAT2020 (Gold Standard)<br/>200 relatos BRAT (21.934 ents · 3.891 pares)"]
        F3["Subgrafo Canônico T-Box<br/>266 MeSH · 36 axiomas · 23 pontes 1906"]
        F4["Richard Cabot (Harvard, 1906)<br/>78 casos históricos (nlp2learn)"]
    end

    subgraph Extracao ["2. Pipeline Híbrido Encoder + Decoder + PEFT/LoRA"]
        E1["Transformer BioNER<br/>d4data/biomedical-ner-all + Stitch BIO"]
        E2["NegEx com Barreira Adversativa<br/>AFFIRMED · NEGATED · HISTORICAL · HYPO"]
        E3["Entity Grounding Contrastivo<br/>PubMedBERT Mean Pooling (spread 0.539)"]
        E4["Breaking Sentences Multi-Modelo<br/>0.6B → 7B → 8B-CoT → 9B (Zero/Few/CoT)"]
        E5["PEFT / LoRA (r=8, α=16)<br/>1,309% params · [E1]/[E2] + Plausibilidade"]
    end

    subgraph App ["3. Grafo em 3 Camadas & Aplicação Prática"]
        G1["Grafo Unificado P3 (334 casos)<br/>19.768 nós · 26.850 arestas · 100% integridade"]
        A1["Diagnóstico Diferencial Clinical GraphRAG<br/>Hit@5 = 62,5% + Exames + Contraindicações"]
        A2["Simulador Paciente Virtual Anti-Alucinação<br/>100% Fidelidade ao Subgrafo (vs 66,7% livre)"]
    end

    F1 & F2 & F3 & F4 --> E1
    E1 --> E2 --> E3 --> E5 --> G1
    E4 --> G1
    G1 --> A1 & A2
```

### Destaques de Implementação

**1. Correção da Janela Sentencial com Marcadores `[E1]`/`[E2]` + Adaptação PEFT/LoRA (`src/lora_trainer_re.py`):**
Na auditoria do Projeto 2 (Slide 19), descobrimos que ler apenas os primeiros caracteres do texto fazia com que somente `10/1.529` pares contivessem ambas as entidades. No Projeto 3, cada par candidato é ancorado na sua sentença exata e o adaptador LoRA ($W = W_0 + \frac{\alpha}{r}BA$, com apenas **1,309%** dos pesos treináveis) atua como verificador relacional combinado à tabela de plausibilidade ontológica:

~~~python
lora_cfg = LoraConfig(
    task_type=TaskType.SEQ_CLS, r=8, lora_alpha=16,
    target_modules=["q_lin", "k_lin", "v_lin", "out_lin"],
    modules_to_save=["classifier", "pre_classifier"],
)
# Estágio 1 (LoRA Link) + Estágio 2 (Plausibilidade Ontológica & NegEx)
link_prob = 1.0 - float(probs.get("NONE", 0.0))
if is_neg_excl:
    pred_rel, conf = "EXCLUDES", max(link_prob, 0.86)
~~~

**2. *Breaking Sentences* Seletivo e Despacho Híbrido Local (`src/breaking_sentences_llm.py`):**
Sentenças com múltiplos achados quantitativos ou posologias coordenadas são decompostas em fatos atômicos estruturados comparando modelos locais de `0.6B` a `9B`:

~~~python
prompt = build_breaking_prompt(sentence, strategy="few_shot")
gen = llm.generate(prompt, model="qwen2.5-coder:7b", backend="ollama", temperature=0.0)
atomic_facts = parse_json_array_from_llm(gen["response"])
~~~

### Confronto com Trabalho Anterior

| Dimensão Científica / Engenharia | Projeto 1 (Simbólico) | Projeto 2 (Estatístico / DistMult) | Projeto 3 (LMs + PEFT/LoRA + GraphRAG) |
| :--- | :--- | :--- | :--- |
| **Escala do Corpus** | 56 casos (amostra CSV) | 56 casos (amostra CSV) | **98.641 casos (DuckDB)** · **1.134 HybridRAG** · **334 grafos profundos** |
| **Reconhecimento de Entidades (NER)** | Gazetteer MeSH via Aho-Corasick (`F1 = 0,2790` no MACCROBAT) | Gazetteer P1 + 45 nós OOV via PMI | **BioNER Transformer (`F1 = 0,8159` no MACCROBAT, +53,7 pp)** |
| **Gabarito de Avaliação Relacional** | Regras de Hearst sem gabarito humano | Rótulos *Silver* do P1 (auditoria apontou `83,7%` só-tipos e bug de janela) | **MACCROBAT2020 Human Gold** (40 pacientes inéditos, janela `[E1]/[E2]` 100%) |
| **Extração de Relações** | Regex determinístico | Ensemble ML (`Macro-F1 = 0,6173` em CV *silver*) | **PEFT/LoRA** (`Weighted-F1 = 0,9609`, `MODIFY F1 = 0,875`) + Ontologia |
| **Decomposição *Breaking Sentences*** | Regex quantitativo (`F1 = 0,3750`) | Não suportado | **Qwen2.5-7B Few-Shot (`F1 = 0,8498`, NegEx `97,5%`)** e escala `0.6B–9B` |
| **Robustez Temporal (1906 vs 2026)** | `7,97` ents/caso em Cabot 1906 | Não avaliado | **`49,88` ents/caso em Cabot 1906 (+525,8%)** via BioNER + pontes diacrônicas |
| **Aplicação Prática em Saúde** | Visualizador estático Cytoscape | Visualizador + Sandbox contrafactual | **Clinical GraphRAG (`Hit@5 = 62,5%`)** + **Paciente Virtual (100% fidelidade)** |

---

## Trabalhos Estudados

1. **Jurafsky & Martin (2026) — *Speech and Language Processing (3rd ed.)*, Caps. 9–13:** Base teórica para arquiteturas Transformer Encoder/Decoder, decodificação autoregressiva, *Instruction Tuning*, alinhamento pós-treinamento e *Retrieval-Augmented Generation (RAG)*.
2. **Hu et al. (2022) — *LoRA: Low-Rank Adaptation of Large Language Models*:** Fundamentou nosso módulo PEFT/LoRA de adaptação eficiente em matrizes de atenção (`r=8, alpha=16`, apenas `1,309%` de parâmetros treináveis).
3. **Caufield et al. (2019) — *MACCROBAT2018/2020*:** Corpus de 200 relatos clínicos anotados por humanos em formato BRAT; serviu simultaneamente como segunda fonte de dados, treino do adaptador LoRA e padrão-ouro independente de NER e RE.
4. **Deka et al. / NeuML (`pubmedbert-base-embeddings`) & Santanchè (`to-kg`):** Fundamentaram a escolha do *mean pooling* contrastivo biomédico (superando a anisotropia do `[CLS]` de MLMs puros) e a tabela de plausibilidade ontológica na geração de candidatos.
5. **Santanchè (2026) — *Programação Neuro-Simbólica, Paciente Semântico & Breaking Sentences*:** Guiaram a integração entre extração neural por LMs, verificação lógica por grafo de conhecimento e decomposição atômica de sentenças clínicas densas.

---

## Fonte de Dados Adicionais

Além dos 56 casos base dos Projetos 1 e 2, o Projeto 3 integra **4 fontes complementares** (ingeridas automaticamente por [`src/data_loader_duckdb.py`](src/data_loader_duckdb.py)):

1. **MultiCaRe Completo via Zenodo + DuckDB ([DOI 10.5281/zenodo.10079369](https://doi.org/10.5281/zenodo.10079369)):** Seguindo o notebook oficial `multicare_data_preparation.ipynb`, baixamos `cases.parquet` (`168,1 MB`), `metadata.parquet` (`20,4 MB`) e `data_dictionary.csv`, construindo `clinical_cases.duckdb` com **98.641 casos clínicos** (`+5,1%` acima dos `93.816` reportados no artigo de Nievas Offidani et al., 2026). Desse banco, extraímos uma coorte estratificada de **1.000 casos** (100 por grupo de especialidade) para o índice HybridRAG e **200 casos estratificados + 56 longitudinais** para extração profunda de grafos.
2. **MACCROBAT2020 ([Figshare 9764942](https://figshare.com/articles/dataset/MACCROBAT2018/9764942)):** 200 relatos clínicos em formato BRAT totalizando **21.934 entidades** e **3.891 pares relacionais sentenciais**, particionados por documento em 160 casos de treino e 40 casos de teste sem vazamento.
3. **Subgrafo Biomédico Canônico (`canonical_biomedical_tbox.json`):** Camada T-Box unindo **266 conceitos MeSH**, **36 axiomas clínicos** (relações doença–sintoma, biomarcador, exame confirmatório e contraindicações medicamentosas) e **23 pontes diacrônicas `1906 → 2026`**.
4. **Richard Cabot — *Case Teaching in Medicine* (Harvard, 1906, via `nlp2learn`):** **78 casos clínicos históricos** estruturados (`case-teaching-cabot.csv`) para o experimento de Choque Temporal de 120 Anos e para desafiar o Paciente Virtual com casos clássicos.

---

## Modelo Lógico

O grafo segue o padrão de **Grafo de Propriedades** em **3 Camadas Semânticas** (Camada Episódica por paciente `A-Box`, Camada Canônica global `T-Box` MeSH/PrimeKG e DAG Temporal longitudinal `PRECEDES`):

![Modelo Lógico de Grafos de Propriedades](assets/images/modelo-logico-grafos.png)

* **Nós Episódicos (`:Patient`, `:SymptomObservation`, `:ExamInstance`, `:LabResult`, `:Diagnosis`, `:DrugAdministration`, `:ProcedureInstance`, `:Anatomy`, `:Finding`):** carregam `assertion` (`AFFIRMED`, `NEGATED`, `HISTORICAL`, `HYPOTHETICAL`), `value`, `unit`, `sent_idx`, `confidence` e `discovery_method` (`TRANSFORMER_BIO_NER`, `HYBRID_BREAKING_SENTENCES`, `DIACHRONIC_LEXICON_1906`).
* **Nós Canônicos (`:CanonicalConcept`, `:PrimeKG AxiomNode`):** unificam sinônimos entre séculos e especialidades via arestas `INSTANCE_OF` ponderadas por similaridade cosseno do `PubMedBERT`.

---

## Análises que podem ser realizadas

1. **Auditoria de Asserção e Contraindicações Clínicas:** cruzar diagnósticos afirmados com arestas `CONTRAINDICATED_DRUG` da T-Box e achados `NEGATED`/`EXCLUDES` para bloquear hipóteses incompatíveis.
2. **Busca Híbrida de Coortes em 98.641 Casos:** localizar em milissegundos casos raros no DuckDB combinando filtro SQL, BM25, similaridade densa `PubMedBERT` e sobreposição Jaccard de conceitos no KG, extraindo o subgrafo *on-the-fly* para qualquer caso clicado.
3. **Comparação Diacrônica de Terminologia Médica (1906 vs. 2026):** medir como vocabulários históricos (*phthisis*, *dropsy*, *albumen*) alinham-se a conceitos MeSH modernos (*Tuberculosis*, *Edema*, *Albuminuria*).
4. **Raciocínio Diagnóstico Auditável (Clinical GraphRAG):** ranquear diagnósticos diferenciais com trilha explícita de evidências e recomendação automática de exames confirmatórios ainda não realizados pelo paciente.

---

## Ferramentas

| Ferramenta / Modelo | Papel no Projeto 3 |
| :--- | :--- |
| **DuckDB + Parquet (Zenodo)** | Ingestão e consulta SQL analítica sobre todos os **98.641** casos do MultiCaRe. |
| **PyTorch + Transformers + PEFT (LoRA)** | BioNER (`d4data/biomedical-ner-all`), Embeddings Contrastivos (`NeuML/pubmedbert-base-embeddings`, `BAAI/bge-small-en-v1.5`) e ajuste fino LoRA. |
| **Ollama + HF Local (`0.6B` a `9B`)** | Execução local de `Qwen/Qwen3-0.6B`, `qwen2.5-coder:7b`, `deepseek-r1-8b` (`<think>`) e `qwen35-estavel-gpu12` (`9B`). |
| **FastAPI + Uvicorn + Rank-BM25** | Backend REST que serve o motor HybridRAG, extração *on-the-fly* e o chat do Paciente Virtual. |
| **Cytoscape.js + HTML/JS Standalone** | Visualização interativa 100% offline/GitHub Pages com modo Dual (Live API ou `EMBEDDED_DATA`). |
| **Matplotlib + Playwright + Pytest** | Gráficos científicos, exportação HTML→PDF dos slides e suíte de testes automatizados. |

---

## Resultados

### 1. Escala do Grafo Unificado P3 & Lab Embedding World (Aula 16/11)

* **Grafo Profundo Extraído (334 casos: 56 MultiCaRe + 200 Estratificados + 78 Cabot 1906):** **19.768 nós** e **26.850 arestas** (100% de integridade referencial), incluindo `6.990` `UNDERWENT_TEST`, `5.725` `INSTANCE_OF`, `5.354` `PRECEDES` (DAG temporal), `3.153` `PRESENTS_WITH`, `2.335` `TREATED_WITH`, `1.086` `DIAGNOSED_WITH`, `828` `DENIES_OR_ABSENT` e `114` `EXCLUDES`.
* **Experimento Embedding World (Aula 16/11):**

| Modelo & Pooling | Objetivo de Treino | Sim(Pancreatite 1×2) | Média Não-Relacionados | Spread Discriminativo |
| :--- | :--- | :---: | :---: | :---: |
| `distilbert-base-uncased` `[CLS]` | Masked LM (Anisotrópico) | `0,9539` | `0,9282` | `0,0459` |
| `BAAI/bge-small-en-v1.5` `[CLS]` | Contrastivo Geral | `0,7472` | `0,6006` | `0,1754` |
| **`NeuML/pubmedbert-base-embeddings` `[Mean]`** | **Contrastivo Biomédico** | **`0,6622`** | **`0,1505`** | **`0,5389` (11,7× maior)** |

### 2. Prova 1 — Evolução Geracional (`P1 × P3`) & Gabarito Humano MACCROBAT2020

* **NER Gold no MACCROBAT2020 (40 casos, 836 sentenças):** P1 Gazetteer obteve `Precision = 0,8326`, `Recall = 0,1675`, **`F1 = 0,2790`**; o BioNER Transformer do P3 saltou para `Precision = 0,8490`, `Recall = 0,7853`, **`F1 = 0,8159` (+53,69 pp)**.
* **Extração de Relações Gold no MACCROBAT2020 (744 pares com `[E1]/[E2]`, treino/teste por paciente):**
  * `M1_TypeOnly_Audit_Baseline`: `Macro-F1 = 0,6067` | `Weighted-F1 = 0,9181`
  * `M2_P2_WindowFixed_TFIDF_LR`: **`Macro-F1 = 0,6941`** | `Weighted-F1 = 0,9244`
  * `M3_ZeroShot_NLI_Encoder`: `Macro-F1 = 0,1365` | `Weighted-F1 = 0,1619`
  * `M4_FrozenEncoder_LinearProbe`: `Macro-F1 = 0,0097` | `Weighted-F1 = 0,0004`
  * **`M5_PEFT_LoRA_EntityMarkers` (1,309% pesos = 887k/67,8M):** `Macro-F1 = 0,6216` | **`Weighted-F1 = 0,9609`** (`MODIFY F1 = 0,8750`, `NONE F1 = 0,9899`, `IDENTICAL = 0,0000` devido a apenas 39 exemplos no corpus completo).
* **MultiCaRe 56 Casos vs. MeSH NLM (7 casos com descritores clínicos não-genéricos no snapshot 3.0.1):** P3 alcançou **Recall = 49,38%** (vs. `40,25%` do P1), com `Precision = 6,59%` (`F1 = 11,14%`), refletindo a granularidade muito maior de entidades clínicas/exames extraídas pelo BioNER que não constam como descritores macro de indexação do artigo no PubMed.

![Prova 1 — Evolução Geracional e PEFT/LoRA](assets/images/chart_01_generational_and_lora.png)

### 3. Prova 2 — *Breaking Sentences* & Lei de Escala Local (`0.6B → 9B`)

| Configuração | Estratégia | Atomic F1 | Precisão Valor+Unidade | Fidelidade NegEx | Latência Média |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `B0_P1_Regex_Quant` | Regex Determinístico | `0,3750` | `0,7500` | `0,5000` | `0,00s` |
| `B1_Qwen3_0.6B_FewShot` | SLM Local CPU (`0.6B`) | `0,8069` | **`0,8750`** | `0,7115` | `60,84s` |
| `B2_Qwen2.5_7B_ZeroShot` | Ollama GPU (`7B`) | `0,8296` | `0,8333` | **`0,9750`** | `14,50s` |
| **`B3_Qwen2.5_7B_FewShot`** | **Ollama GPU (`7B`)** | **`0,8498`** | **`0,8750`** | **`0,9750`** | **`10,44s`** |
| `B4_Qwen2.5_7B_CoT` | Ollama GPU (`7B`) | `0,5333` | `0,7500` | `0,6250` | `20,96s` |
| `B5_DeepSeek_R1_8B_ThinkCoT` | Ollama `<think>` (`8B`) | `0,7535` | **`0,8750`** | `0,8229` | `43,88s` |
| `B6_Qwen3.5_9B_FewShot` | Ollama (`9B`, `think=false`) | `0,7970` | `0,7083` | `0,8750` | `60,35s` |

![Prova 2 — Breaking Sentences e Lei de Escala](assets/images/chart_02_breaking_sentences_scale.png)

### 4. Provas 3 & 4 — Choque Temporal de 120 Anos, Diagnóstico Mascarado & Paciente Virtual

* **Prova 3 (Cabot 1906 vs. MultiCaRe 2026):** Nos 78 casos de 1906, o gazetteer rígido do P1 extraiu em média `7,97` entidades/caso, enquanto o pipeline P3 (BioNER + `PubMedBERT` + 23 pontes diacrônicas) alcançou **`49,88` entidades/caso (+525,8%)**, resgatando automaticamente termos como `albumen → Albuminuria` (27×), `phthisis → Tuberculosis` (5×), `morphia → Morphine` (4×) e `leucocytes → WBC` (3×).
* **Prova 4A (Desafio do Diagnóstico Mascarado — 24 casos-mistério):**
  * `Zero-Shot LLM (qwen2.5-coder:7b)`: `Hit@1 = 25,0%` · `Hit@3 = 29,2%` · `Hit@5 = 33,3%` · `MRR = 0,2812`
  * `Text-RAG Padrão (Embeddings + BM25)`: `Hit@1 = 4,2%` · `Hit@3 = 8,3%` · `Hit@5 = 12,5%` · `MRR = 0,0660`
  * **`Clinical GraphRAG P3 (KG + T-Box + NegEx)`**: `Hit@1 = 20,8%` · **`Hit@3 = 41,7%`** · **`Hit@5 = 62,5%`** · **`MRR = 0,3438`**
* **Prova 4B (Auditoria Anti-Alucinação no Simulador Paciente Virtual — 6 entrevistas-armadilha):** Sem o grafo, o LLM livre teve **`66,7%`** de fidelidade; com o **Guardrail Neuro-Simbólico no Subgrafo (`Qwen3.5-9B`)**, a fidelidade subiu para **`100,0%`** (zero vazamento de diagnóstico e 100% de respeito às negações NegEx).

![Provas 3 e 4 — Choque Temporal 1906 e Clinical GraphRAG](assets/images/chart_03_diachronic_and_graphrag.png)

---

## Aplicação

O **Workbench Web Híbrido** ([`assets/webapp/index.html`](assets/webapp/index.html)) oferece 4 abas integradas (operando tanto ao vivo com FastAPI + DuckDB 98.6k + Ollama quanto de forma 100% estática/offline):

1. **Aba 1 — Extrator Ao Vivo & *Breaking Sentences*:** busca instantânea nos `98.641` casos do MultiCaRe, visualização interativa Cytoscape.js em 2 camadas + DAG temporal e comparador atômico.
   ![Aba 1 — Extrator Ao Vivo e Grafo P3](assets/images/webapp_tab1_extractor.png)
2. **Aba 2 — Diagnóstico Diferencial (Clinical GraphRAG):** entrada de caso mascarado com alternância entre `Zero-Shot LLM`, `Text-RAG` e `Clinical GraphRAG`, trilhas de evidência, exames confirmatórios sugeridos e alertas de contraindicação.
   ![Aba 2 — Diagnóstico Diferencial GraphRAG](assets/images/webapp_tab2_graphrag.png)
3. **Aba 3 — Simulador "Paciente Virtual" (Anti-Alucinação):** entrevista clínica em português com botão de perguntas-armadilha NegEx, seletor de modelos locais e painel de auditoria de fidelidade em tempo real.
   ![Aba 3 — Simulador Paciente Virtual](assets/images/webapp_tab3_virtual_patient.png)
4. **Aba 4 — Painel Científico `P1 × P2 × P3`:** consolida todas as métricas empíricas das 4 provas e os gráficos de alta resolução.
   ![Aba 4 — Painel Científico](assets/images/webapp_tab4_benchmarks.png)

---

## Como Modelos de Linguagem foram Usados

* **Uso Científico Integrado ao Pipeline (Objeto de Estudo do Projeto 3):**
  1. **Encoders Biomédicos:** `d4data/biomedical-ner-all` (NER clínico BIO) e `NeuML/pubmedbert-base-embeddings` / `BAAI/bge-small-en-v1.5` (Entity Grounding e busca densa contrastiva).
  2. **Pós-Treinamento PEFT/LoRA:** `distilbert-base-uncased` adaptado com LoRA (`r=8, alpha=16`) sobre o corpus MACCROBAT2020.
  3. **Decoders Generativos Locais (`0.6B` a `9B`):** `Qwen/Qwen3-0.6B`, `qwen2.5-coder:7b`, `deepseek-r1-8b` e `qwen35-estavel-gpu12` avaliados nas tarefas de *Breaking Sentences*, Diagnóstico Zero-Shot e Simulação do Paciente Virtual.
* **Uso como Apoio de Desenvolvimento:** Modelos de linguagem do ambiente de desenvolvimento foram utilizados para auxiliar na refatoração modular da arquitetura FastAPI/Cytoscape.js, automação de scripts de ingestão DuckDB e revisão textual deste relatório e dos slides.

---

## Referências Bibliográficas

1. **Cabot, R. C.** (1906). *Case Teaching in Medicine: A Series of Graduated Exercises in the Differential Diagnosis, Prognosis and Treatment of Actual Cases of Disease*. D. C. Heath & Co. (Corpus estruturado via `santanche/nlp2learn`).
2. **Caufield, J. H. et al.** (2019). *MACCROBAT2018/2020: Medical Case Report Corpus Annotated for Biomedical Entities and Relations*. Figshare (`doi:10.6084/m9.figshare.9764942.v2`).
3. **Hu, E. J. et al.** (2022). *LoRA: Low-Rank Adaptation of Large Language Models*. In Proceedings of ICLR 2022.
4. **Jurafsky, D., & Martin, J. H.** (2026). *Speech and Language Processing: An Introduction to Natural Language Processing, Computational Linguistics, and Speech Recognition with Language Models* (3rd ed.).
5. **Lewis, P. et al.** (2020). *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks*. NeurIPS 2020.
6. **Nievas Offidani, M. et al.** (2025/2026). *An Open-Source Clinical Case Dataset for Medical Image Classification and Multimodal AI Applications (MultiCaRe)*. Data 10(8), 123 (`doi:10.5281/zenodo.10079369`).
7. **Raschka, S.** (2024). *Build a Large Language Model (From Scratch)*. Manning Publications.
8. **Santanchè, A.** (2026). *Notas de Aula e Laboratórios de MC896 PLN 2026.2 (`nlp2learn`: Transformers NER, Embedding World, Decoder Generative, Prompting & Post-Training, to-kg e Programação Neuro-Simbólica)*. Instituto de Computação, UNICAMP.
