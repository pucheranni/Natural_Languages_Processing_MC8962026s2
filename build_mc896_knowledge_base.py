import os
import re
import json
import glob
import zipfile
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

BASE_DIR = Path(r"C:\Users\gusta\Desktop\Instituto de Computação\MC896 - NLP")
KB_DIR = BASE_DIR / "knowledge_base"
SLIDES_MD_DIR = KB_DIR / "01_slides_extraidos_md"
AULAS_MD_DIR = KB_DIR / "02_aulas_classroom_e_conceitos"
YT_MD_DIR = KB_DIR / "03_youtube_aulas_e_transcricoes"
PROJETOS_MD_DIR = KB_DIR / "04_projetos_kg_e_aplicacoes"

for d in [KB_DIR, SLIDES_MD_DIR, AULAS_MD_DIR, YT_MD_DIR, PROJETOS_MD_DIR]:
    d.mkdir(parents=True, exist_ok=True)


def extract_pptx_to_markdown(pptx_path: Path) -> str:
    """Extracts all slides and speaker notes from a .pptx file into structured Markdown."""
    lines = [f"# Slides Extraídos: `{pptx_path.name}`\n"]
    try:
        with zipfile.ZipFile(pptx_path, "r") as zf:
            slide_files = sorted(
                [f for f in zf.namelist() if re.match(r"^ppt/slides/slide\d+\.xml$", f)],
                key=lambda x: int(re.search(r"slide(\d+)\.xml", x).group(1)),
            )
            lines.append(f"- **Total de Slides:** {len(slide_files)}\n---\n")

            for idx, slide_xml_name in enumerate(slide_files, start=1):
                xml_bytes = zf.read(slide_xml_name)
                root = ET.fromstring(xml_bytes)
                paragraphs = []
                for p in root.iter("{http://schemas.openxmlformats.org/drawingml/2006/main}p"):
                    texts = [
                        t.text
                        for t in p.iter("{http://schemas.openxmlformats.org/drawingml/2006/main}t")
                        if t.text
                    ]
                    joined = "".join(texts).strip()
                    if joined:
                        paragraphs.append(joined)

                if not paragraphs:
                    continue

                title = paragraphs[0]
                lines.append(f"## Slide {idx}: {title}\n")
                for bullet in paragraphs[1:]:
                    lines.append(f"- {bullet}")
                lines.append("")
    except Exception as e:
        lines.append(f"\n> Erro ao extrair `{pptx_path.name}`: {e}\n")
    return "\n".join(lines)


def fetch_url_text(url: str) -> str:
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
            "Accept-Language": "pt-BR,pt;q=0.9,en-US;q=0.8",
        },
    )
    with urllib.request.urlopen(req, timeout=20) as resp:
        return resp.read().decode("utf-8", errors="replace")


def fetch_youtube_caption_text(video_id: str) -> str:
    """Attempts to extract official/auto captions from YouTube watch page captionTracks."""
    try:
        html = fetch_url_text(f"https://www.youtube.com/watch?v={video_id}")
        match = re.search(r'"captionTracks":(\[.*?\])', html)
        if not match:
            return "_Legenda automática não exposta diretamente na página inicial (use yt-dlp --write-auto-sub para baixar o arquivo .vtt local)._"
        tracks = json.loads(match.group(1))
        if not tracks:
            return "_Sem faixas de legenda disponíveis._"
        # Prefer pt, then en, then first available
        chosen = tracks[0]
        for t in tracks:
            if t.get("languageCode", "").startswith("pt"):
                chosen = t
                break
        base_url = chosen.get("baseUrl")
        if not base_url:
            return "_URL de legenda ausente._"
        xml_text = fetch_url_text(base_url)
        root = ET.fromstring(xml_text)
        segments = []
        for elem in root.iter():
            if elem.text and elem.text.strip():
                start = elem.attrib.get("start", "0")
                clean = elem.text.replace("\n", " ").strip()
                segments.append(f"- `[{float(start):.1f}s]` {clean}")
        return "\n".join(segments[:400]) if segments else "_Legenda vazia._"
    except Exception as e:
        return f"_Não foi possível extrair legenda inline ({e})._"


def discover_and_save_youtube_lectures():
    """Finds Prof. André Santanchè's YouTube channel & NLP videos and writes .md files."""
    seed_video_id = "ssHTV73Jg1M"  # Official course overview embedded on ~santanche/teaching/nlp/2026-2/
    index_lines = [
        "# Vídeos e Transcrições do YouTube — MC896 PLN 2026.2 (Prof. André Santanchè)\n",
        f"- **Canal Oficial:** [YouTube @santanche](https://www.youtube.com/@santanche)",
        f"- **Página Oficial da Disciplina:** [IC-UNICAMP MC896 2026.2](https://www.ic.unicamp.br/~santanch/teaching/nlp/2026-2/)",
        f"- **Vídeo de Visão Geral da Disciplina:** https://www.youtube.com/watch?v={seed_video_id}\n---\n",
    ]

    videos_found = [
        {
            "video_id": seed_video_id,
            "title": "Visão Geral da Disciplina MC896 - Processamento de Línguas Naturais",
            "published": "2026-08-10",
            "description": "Apresentação dos 3 blocos da disciplina: (1) Recuperação de Informação, (2) Fundamentos Estatísticos de PLN e Espaços Vetoriais, (3) Redes Neurais, Transformers e LLMs.",
        }
    ]

    try:
        html = fetch_url_text(f"https://www.youtube.com/watch?v={seed_video_id}")
        ch_match = re.search(r'"channelId":"(UC[^"]+)"', html)
        if ch_match:
            channel_id = ch_match.group(1)
            index_lines.append(f"- **Channel ID Detectado:** `{channel_id}`\n")
            rss_xml = fetch_url_text(
                f"https://www.youtube.com/feeds/videos.xml?channel_id={channel_id}"
            )
            entries = re.findall(r"<entry>([\s\S]*?)</entry>", rss_xml)
            for entry in entries:
                vid = re.search(r"<yt:videoId>(.*?)</yt:videoId>", entry)
                title = re.search(r"<title>([\s\S]*?)</title>", entry)
                pub = re.search(r"<published>(.*?)</published>", entry)
                desc = re.search(r"<media:description>([\s\S]*?)</media:description>", entry)
                if vid and title:
                    v_id = vid.group(1).strip()
                    if v_id != seed_video_id:
                        videos_found.append(
                            {
                                "video_id": v_id,
                                "title": title.group(1).strip(),
                                "published": pub.group(1).strip()[:10] if pub else "",
                                "description": desc.group(1).strip() if desc else "",
                            }
                        )
    except Exception as e:
        index_lines.append(f"> Aviso ao consultar RSS do canal: {e}\n")

    for idx, v in enumerate(videos_found, start=1):
        v_id = v["video_id"]
        safe_name = re.sub(r"[^a-zA-Z0-9_-]+", "_", v["title"])[:55].strip("_")
        md_filename = f"{idx:02d}_{v['published']}_{safe_name}_{v_id}.md"
        md_path = YT_MD_DIR / md_filename

        caption_md = fetch_youtube_caption_text(v_id)
        content = f"""# {v['title']}

- **YouTube URL:** https://www.youtube.com/watch?v={v_id}
- **Video ID:** `{v_id}`
- **Data de Publicação:** `{v['published']}`
- **Comando para baixar vídeo/áudio/legenda local via `yt-dlp`:**
  ```powershell
  yt-dlp --write-auto-sub --sub-lang pt,en --convert-subs srt -o "{YT_MD_DIR.as_posix()}/%(title)s.%(ext)s" https://www.youtube.com/watch?v={v_id}
  ```

---

## Descrição Oficial e Links dos Slides/Notebooks

```text
{v['description'] or 'Sem descrição adicional no feed.'}
```

---

## Transcrição / Legendas Extraídas

{caption_md}
"""
        md_path.write_text(content, encoding="utf-8")
        index_lines.append(
            f"{idx}. **[{v['title']}](03_youtube_aulas_e_transcricoes/{md_filename})** (`{v['published']}`) — [Assistir no YouTube](https://www.youtube.com/watch?v={v_id})"
        )

    (YT_MD_DIR / "00_INDICE_VIDEOS_YOUTUBE.md").write_text(
        "\n".join(index_lines), encoding="utf-8"
    )
    return len(videos_found)


CLASSROOM_LESSONS = [
    (
        "01_10-08_Apresentacao_do_Curso",
        "10/08 — Apresentação do Curso e Espectro de Estruturação",
        "Bloco 1: Recuperação de Informação & Fundamentos",
        [
            "Ciência de dados e o espectro de estruturação: de dados não-estruturados (texto livre, transcrições de lives) a dados estruturados (tabelas, Grafos de Conhecimento / RDF / Property Graphs).",
            "Visão dos 3 blocos de MC896: (1) Recuperação de Informação (RI), (2) Modelos Estatísticos de Linguagem & Espaços Vetoriais, (3) Deep Learning, Transformers e LLMs.",
            "Aplicação direta no GTAVI Cuts: Transformar transcrições brutas de lives de 4h em objetos estruturados de decisão (Score Fanatee, Entidades de Brand Safety e Grafos de Tópicos Virais).",
        ],
    ),
    (
        "02_17-08_Boolean_and_Ranked_Retrieval",
        "17/08 — Boolean and Ranked Retrieval (Índice Invertido)",
        "Bloco 1: Recuperação de Informação",
        [
            "Recuperação Booleana (`AND`, `OR`, `NOT`) e construção de **Índice Invertido** (dicionário de termos -> *postings lists* com `doc_id`, frequência e posições).",
            "Transição para Recuperação Ranqueada: por que consultas booleanas puras falham (ou retornam 0 documentos ou milhares sem ordem de relevância).",
            "Aplicação direta no GTAVI Cuts: Indexação invertida instantânea das legendas de vídeos longos para localizar em milissegundos onde o streamer mencionou termos-chave (`bug`, `polícia`, `voando`, `missão`) e filtro booleano estrito `NOT` para palavras proibidas pelo patrocinador (`conta.vc`).",
        ],
    ),
    (
        "03_19-08_Words_and_Tokens",
        "19/08 — Words and Tokens (Tokenização, Normalização, Lei de Zipf)",
        "Bloco 1: Recuperação de Informação & Morfologia",
        [
            "Segmentação de texto em tokens (*word tokenization*, subwords/BPE), normalização (remoção de acentos, *case folding*), *stemming* vs. *lemmatization* e remoção de *stopwords*.",
            "Lei de Zipf ($f \\propto 1/r$): poucas palavras funcionais dominam a frequência bruta, enquanto os termos de cauda média carregam o poder discriminativo.",
            "Aplicação direta no GTAVI Cuts: Normalização morfológica PT-BR e ponderação sublinear de frequência para que bordões repetitivos do streamer ('mano', 'tipo', 'cara') não inflem artificialmente a similaridade entre dois cortes diferentes.",
        ],
    ),
    (
        "04_24-08_Trabalhando_de_Forma_Critica_com_LLM",
        "24/08 — Trabalhando de Forma Crítica com um LLM",
        "Bloco Transversal: Engenharia & Auditoria de LLMs",
        [
            "Alucinações, viés de confirmação, fragilidade a prompts mal especificados e necessidade de **validação determinística externa (Guardrails & Verificadores)**.",
            "Como avaliar criticamente saídas geradas por modelos generativos em tarefas de extração e sumarização.",
            "Aplicação direta no GTAVI Cuts: Não confiar cegamente no `virality_score` ou no título gerado pela IA da Real Oficial (ex: o caso real `'O crédito é uma merda'` que a IA pontuou com 81/100 mas violava o patrocinador `conta.vc`, além dos 4 clipes de preenchimento `'Corte automático para completar a cobertura'`).",
        ],
    ),
    (
        "05_26-08_Extracao_de_Informacao_e_Grafos_de_Conhecimento",
        "26/08 — Extração de Informação (IE) e Grafos de Conhecimento (KG)",
        "Bloco 1: Information Extraction & Knowledge Graphs (Base do Projeto 1)",
        [
            "Pipeline clássico de Extração de Informação: Reconhecimento de Entidades Nomeadas (NER), Extração de Relações `(Sujeito, Predicado, Objeto)` e construção de **Knowledge Graphs (KG)**.",
            "Padrões léxico-sintáticos (Hearst patterns), expressões regulares estruturadas, dicionários controlados e resolução de correferência/negação (Assertion Status: *presente*, *ausente/negado*, *condicional*).",
            "Aplicação direta no GTAVI Cuts: Extrair triplas de evento de cada corte `(Streamer/NPC, Ação/Reação, Objeto/Cenário)` — ex: `(Cokinha, Reagiu_Com_Grito, Bug_Moto_Voando)` vs `(NPC_Inglês, Falou_Cutscene, Diálogo_Missão)` — para separar gameplay/reação autêntica de cutscenes passivas.",
        ],
    ),
    (
        "06_31-08_Information_Extraction",
        "31/08 — Information Extraction (Métricas Precision, Recall, F1)",
        "Bloco 1: Avaliação de Extração de Informação",
        [
            "Avaliação rigorosa de extratores: Matriz de confusão, **Precision** ($P = TP / (TP + FP)$), **Recall** ($R = TP / (TP + FN)$) e **F1-Score** ($2PR / (P + R)$).",
            "Trade-off Precision vs. Recall: quando a capacidade de publicação é limitada (3 cortes/dia no TikTok), **Precision@K** é muito mais crítica que Recall.",
            "Aplicação direta no GTAVI Cuts: Calibrar nossos filtros para maximizar `Precision@3` (garantir que os 3 clipes postados no dia sejam 100% livres de filler, livres de conflito com patrocinador e com gancho PT-BR nos primeiros 3s).",
        ],
    ),
    (
        "07_02-09_Vector_Space",
        "02/09 — Vector Space Model (TF-IDF e BM25)",
        "Bloco 2: Espaços Vetoriais & Recuperação Algébrica (`nlp-060-vector-space-v2026.pptx`)",
        [
            "Representação de documentos e consultas como vetores em $\\mathbb{R}^{|V|}$: Term Frequency ($tf_{t,d}$), Inverse Document Frequency ($idf_t = \\log(N / df_t)$) e peso **TF-IDF**.",
            "Evolução para **Okapi BM25**: saturação não-linear de frequência de termos ($k_1$) e normalização pelo comprimento do documento ($b$, penalizando clipes longos de 60s cheios de enrolação em favor de clipes densos de 30s).",
            "Similaridade por Cosseno: $\\cos(\\theta) = \\frac{q \\cdot d}{\\|q\\|_2 \\|d\\|_2}$.",
            "Aplicação direta no GTAVI Cuts: Implementação do **BM25 Viral Query Scorer** + **TF-IDF IDF-Weighted Cosine Deduplicator** no `src/nlp/santanche-nlp-engine.ts`!",
        ],
    ),
    (
        "08_14-09_Semantics_and_Vector_Space",
        "14/09 — Semantics and Vector Space (Matrizes Termo-Documento e Termo-Contexto)",
        "Bloco 2: Semântica Distribucional",
        [
            "Hipótese Distribucional de Firth (*'You shall know a word by the company it keeps'*).",
            "Matrizes Termo-Documento vs. Matrizes de Coocorrência Termo-Termo (janelas deslizantes de contexto) e **PPMI (Positive Pointwise Mutual Information)**.",
            "Redução de dimensionalidade via **SVD Truncado (LSA - Latent Semantic Analysis)** — conexão direta com a Aula 5 de Álgebra Linear!",
        ],
    ),
    (
        "09_16-09_Language_Models",
        "16/09 — Statistical Language Models (N-Grams, Markov, Perplexidade e Suavização)",
        "Bloco 2: Modelos Estatísticos de Linguagem",
        [
            "Probabilidade de sequências de palavras via Regra da Cadeia e Suposição de Markov de ordem $n-1$: $P(w_1, \\dots, w_m) \\approx \\prod_i P(w_i \\mid w_{i-n+1}^{i-1})$.",
            "Suavização (*Laplace / Add-$k$*, *Good-Turing*, *Kneser-Ney* / *Interpolation*) para lidar com n-gramas não vistos (zeros de probabilidade).",
            "Avaliação intrínseca via **Entropia Cruzada e Perplexidade ($PP = 2^{H(W)}$)**.",
            "Aplicação direta no GTAVI Cuts: Medir a **Entropia de Shannon / Diversidade Lexical e Surpresa informacional** dos primeiros 5 segundos do corte (evitando ganchos repetitivos ou gagueiras sem conteúdo).",
        ],
    ),
    (
        "10_21-09_Machine_Learning_and_Text_Classification_I",
        "21/09 — Machine Learning and Text Classification I (`nlp-080-ml-text-classification-v2026.pptx`)",
        "Bloco 2: Classificação de Texto & Análise de Sentimentos",
        [
            "Classificação supervisionada de texto: **Naive Bayes Multinomial** (log-verossimilhanças $\\log P(c) + \\sum_k \\log P(w_k \\mid c)$ com suavização de Laplace) e Regressão Logística.",
            "Engenharia de features textuais (unigramas, bigramas, léxicos de sentimento/emoção, pontuação de exclamação/interrogação).",
            "Aplicação direta no GTAVI Cuts: Classificador Naive Bayes + Léxico de Polaridade/Ação para separar automaticamente: `(1) Reação Explosiva / Gameplay Viral`, `(2) Cutscene Passiva em Inglês`, `(3) Risco de Brand Safety / Reclamação Financeira`.",
        ],
    ),
    (
        "11_23-09_Machine_Learning_and_Text_Classification_II",
        "23/09 — Machine Learning and Text Classification II (Validação Cruzada, Supervisão Fraca)",
        "Bloco 2: Classificação & Projeto 2 (Extração de KG com ML)",
        [
            "Desbalanceamento de classes, validação cruzada estratificada, *Weak Supervision* (heurísticas + rotulagem distante) e classificadores de relações entre entidades.",
            "Integração do classificador de ML na construção e filtragem de arestas do Grafo de Conhecimento (Projeto 2).",
        ],
    ),
    (
        "12_28-09_Semantic_Vector_and_Embeddings",
        "28/09 e 30/09 — Semantic Vectors, Word2Vec (Skip-gram & CBOW)",
        "Bloco 2/3: Embeddings Densos",
        [
            "Transição de vetores esparsos de alta dimensão (TF-IDF/PPMI) para **Embeddings Densos** de baixa dimensão ($d \\in [50, 768]$).",
            "**Word2Vec (Mikolov et al.)**: arquiteturas **CBOW** (prediz palavra central a partir do contexto) e **Skip-gram com Negative Sampling (SGNS)**.",
            "Álgebra vetorial semântica ($v_{\\text{rei}} - v_{\\text{homem}} + v_{\\text{mulher}} \\approx v_{\\text{rainha}}$) e busca por vizinhos mais próximos via cosseno.",
        ],
    ),
    (
        "13_05-10_Neural_Networks_for_NLP",
        "05/10 e 07/10 — Neural Networks for NLP & Learning (`nlp-100` e `nlp-105`)",
        "Bloco 3: Redes Neurais & Aprendizado",
        [
            "Perceptron, Multilayer Perceptrons (MLPs), funções de ativação não-lineares (ReLU, GELU, Sigmoid, Softmax), Cross-Entropy Loss.",
            "Backpropagation, Gradiente Descendente Estocástico (SGD), regularização (Dropout, Weight Decay / $L_2$) e problemas de *overfitting* em corpora pequenos.",
        ],
    ),
    (
        "14_14-10_Deep_Learning_for_NLP",
        "14/10 e 21/10 — Deep Learning Architectures for NLP (`nlp-110-deep-learning-v2026.pptx`)",
        "Bloco 3: Arquiteturas Profundas para Texto",
        [
            "Camadas de Embedding treináveis (*Lookup Tables*), pooling temporal (Mean/Max Pooling sobre embeddings de janelas) e CNNs 1D para captura de n-gramas locais.",
            "Representação contextual vs. representação estática (problema da polissemia no Word2Vec).",
        ],
    ),
    (
        "15_26-10_Recurrent_Neural_Networks",
        "26/10 — Recurrent Neural Networks (RNNs, LSTMs, GRUs)",
        "Bloco 3: Modelos Sequenciais",
        [
            "Processamento sequencial estado-a-estado $h_t = f(W h_{t-1} + U x_t)$, desvanecimento/explosão do gradiente (*vanishing/exploding gradients*).",
            "Mecanismos de portas em **LSTMs** (forget, input, output gates) e **GRUs**, RNNs Bidirecionais (BiLSTM) para marcação de sequência (POS Tagging / NER) e arquitetura Encoder-Decoder (Seq2Seq).",
        ],
    ),
    (
        "16_28-10_Embedding_and_Knowledge_Graph",
        "28/10 — Embeddings and Knowledge Graphs (KGE & Graph Neural Networks)",
        "Bloco 3: Grafos de Conhecimento + Embeddings",
        [
            "Fusão entre representações simbólicas (Grafos de Conhecimento) e sub-simbólicas (Embeddings): TransE ($h + r \\approx t$), DistMult, ComplEx e introdução a **Graph Neural Networks (GNNs)**.",
            "Link Prediction, Entity Resolution e enriquecimento de consultas usando a topologia do grafo.",
        ],
    ),
    (
        "17_04-11_Attention_and_Transformers",
        "04/11 e 09-11/11 — Attention, Transformers & NER Lab",
        "Bloco 3: Arquitetura Transformer",
        [
            "Gargalo do vetor de contexto fixo no Seq2Seq e mecanismo de **Atenção**: $\\text{Attention}(Q, K, V) = \\text{softmax}\\!\\left(\\frac{QK^T}{\\sqrt{d_k}}\\right)V$.",
            "**Self-Attention, Multi-Head Attention, Positional Encoding**, conexões residuais e LayerNorm (*'Attention Is All You Need'*).",
            "Modelos **Encoder-only (BERT / RoBERTa)**: *Masked Language Modeling (MLM)* e fine-tuning para **NER (Token Classification)** e classificação de sentenças (`[CLS]`).",
        ],
    ),
    (
        "18_16-11_Embedding_World_and_18-11_Decoder_Generative",
        "16/11 e 18/11 — Embedding World, Decoder and Generative LLMs (RAG & Projeto 3)",
        "Bloco 3: Ecossistema de Embeddings, Decoders Autoregressivos e Projeto 3",
        [
            "**Embedding World (16/11):** Sentence Embeddings (SBERT), bancos vetoriais (FAISS/Chroma), busca semântica densa + híbrida (BM25 + Dense) e **RAG (Retrieval-Augmented Generation)**.",
            "**Decoder and Generative (18/11):** Modelos **Decoder-only (GPT / Llama / Qwen)** com máscara causal autoregressiva $P(w_t \\mid w_{<t})$, estratégias de decodificação (*Temperature*, *Top-k*, *Top-p / Nucleus Sampling*) e alinhamento (SFT / RLHF).",
            "**Conexão com Projeto 3 (Apresentação 25/11, Escrita 30/11):** Integração de **Knowledge Graph + Segunda Fonte de Dados + Modelo de Linguagem + Aplicação Prática + Geração de Dataset de Teste**.",
        ],
    ),
]


def build_classroom_and_project_docs():
    for slug, title, block, bullets in CLASSROOM_LESSONS:
        md = [
            f"# {title}\n",
            f"- **Disciplina:** MC896 — Processamento de Línguas Naturais (2026.2 — Prof. André Santanchè, IC-UNICAMP)",
            f"- **Bloco:** {block}\n---\n",
            "## Conceitos-Chave e Formulação\n",
        ]
        for b in bullets:
            md.append(f"- {b}\n")
        (AULAS_MD_DIR / f"{slug}.md").write_text("\n".join(md), encoding="utf-8")

    # Project 1, 2, 3 synthesis
    for p_num in [1, 2, 3]:
        p_readme = BASE_DIR / f"project{p_num}" / "README.md"
        existing_text = p_readme.read_text(encoding="utf-8", errors="replace") if p_readme.exists() else ""
        summary = f"""# Síntese e Guia do Projeto {p_num} — MC896 PLN 2026.2

- **Diretório no Repositório:** `project{p_num}/`
- **Prazos Projeto 3 (Mural Classroom 08/11/2026):**
  - **Apresentações:** `25/11/2026`
  - **Parte Escrita:** `30/11/2026`
  - **Requisitos Obrigatórios do Prof. Santanchè para o Projeto 3:**
    1. Uso obrigatório de uma **segunda fonte de dados** integrada ao Grafo de Conhecimento;
    2. Elaboração de uma **aplicação funcional** que consuma o KG + Modelo de Linguagem;
    3. Metodologia clara de **como gerar conjunto de dados completos para testes** (além das amostras).

---

## Conteúdo Atual do `project{p_num}/README.md`

{existing_text}
"""
        (PROJETOS_MD_DIR / f"Projeto_{p_num}_Sintese_e_Requisitos.md").write_text(
            summary, encoding="utf-8"
        )


def main():
    # 1. Extract all .pptx slides in references/
    pptx_files = sorted(glob.glob(str(BASE_DIR / "references" / "*.pptx")))
    extracted_slides_list = []
    for p in pptx_files:
        p_path = Path(p)
        md_text = extract_pptx_to_markdown(p_path)
        out_name = p_path.stem + ".md"
        (SLIDES_MD_DIR / out_name).write_text(md_text, encoding="utf-8")
        extracted_slides_list.append(out_name)

    # 2. Build all 18 Classroom Lesson Markdown files + Project 1/2/3 guides
    build_classroom_and_project_docs()

    # 3. Discover & transcribe YouTube lectures from Prof. Santanchè
    yt_count = discover_and_save_youtube_lectures()

    # 4. Create Master Index README in knowledge_base/README.md
    master_md = [
        "# Base de Conhecimento Completa — MC896 Processamento de Línguas Naturais (2026.2)\n",
        "> **Professor:** André Santanchè ([Página Oficial da Disciplina](https://www.ic.unicamp.br/~santanch/teaching/nlp/2026-2/) | [Google Classroom](https://classroom.google.com/u/0/c/Nzk4NDkwOTg1MzMw))",
        "> **Gerado automaticamente para estudo, consulta no Projeto 3 (25/11 e 30/11) e integração de técnicas de PLN no GTAVI Cuts.**\n",
        "---\n",
        "## 1. Slides Oficiais Extraídos Integralmente para Markdown (`01_slides_extraidos_md/`)\n",
    ]
    for s_name in extracted_slides_list:
        master_md.append(f"- [`{s_name}`](01_slides_extraidos_md/{s_name})")

    master_md.append("\n## 2. Todas as Aulas do Google Classroom Estruturadas (`02_aulas_classroom_e_conceitos/`)\n")
    for slug, title, block, _ in CLASSROOM_LESSONS:
        master_md.append(f"- **[{title}](02_aulas_classroom_e_conceitos/{slug}.md)** — *{block}*")

    master_md.append(
        f"\n## 3. Vídeos do YouTube e Transcrições (`03_youtube_aulas_e_transcricoes/` — {yt_count} vídeos mapeados)\n"
    )
    master_md.append("- **[Abrir Índice Completo de Vídeos e Transcrições do YouTube](03_youtube_aulas_e_transcricoes/00_INDICE_VIDEOS_YOUTUBE.md)**")

    master_md.append("\n## 4. Síntese dos Projetos 1, 2 e 3 (`04_projetos_kg_e_aplicacoes/`)\n")
    for p_num in [1, 2, 3]:
        master_md.append(
            f"- **[Projeto {p_num} — Síntese e Requisitos](04_projetos_kg_e_aplicacoes/Projeto_{p_num}_Sintese_e_Requisitos.md)**"
        )

    (KB_DIR / "README.md").write_text("\n".join(master_md), encoding="utf-8")
    print(
        f"Base de conhecimento gerada com sucesso em: {KB_DIR}\n"
        f"- Slides PPTX convertidos para MD: {len(extracted_slides_list)}\n"
        f"- Aulas do Classroom documentadas: {len(CLASSROOM_LESSONS)}\n"
        f"- Videos do YouTube mapeados/transcritos: {yt_count}"
    )


if __name__ == "__main__":
    main()
