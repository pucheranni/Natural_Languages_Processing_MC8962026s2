import json
import re
import time
import urllib.request
from pathlib import Path
from youtube_transcript_api import YouTubeTranscriptApi

BASE_DIR = Path(r"C:\Users\gusta\Desktop\Instituto de Computação\MC896 - NLP")
KB_DIR = BASE_DIR / "knowledge_base"
YT_MD_DIR = KB_DIR / "03_youtube_aulas_e_transcricoes"
P3_MAT_DIR = KB_DIR / "05_materiais_oficiais_p3_nlp2learn"
AULAS_MD_DIR = KB_DIR / "02_aulas_classroom_e_conceitos"
PROJETOS_MD_DIR = KB_DIR / "04_projetos_kg_e_aplicacoes"
BIB_DIR = BASE_DIR / "references" / "bibliografia_base_p3"

for d in [YT_MD_DIR, P3_MAT_DIR, AULAS_MD_DIR, PROJETOS_MD_DIR, BIB_DIR]:
    d.mkdir(parents=True, exist_ok=True)


def fetch_bytes(url: str, timeout: int = 30) -> bytes:
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
            "Accept-Language": "pt-BR,pt;q=0.9,en-US;q=0.8",
        },
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def fetch_text(url: str, timeout: int = 30) -> str:
    return fetch_bytes(url, timeout=timeout).decode("utf-8", errors="replace")


def format_seconds(sec: float) -> str:
    s = int(sec)
    h, rem = divmod(s, 3600)
    m, s2 = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s2:02d}"


def fetch_yt_transcript_md(video_id: str) -> tuple[str, int]:
    """Fetches full transcript via youtube-transcript-api (v1.x or v0.x compatible)."""
    try:
        ytt = YouTubeTranscriptApi()
        if hasattr(ytt, "fetch"):
            tlist = ytt.list(video_id)
            chosen = None
            for lang_pref in [["pt", "pt-BR"], ["en", "en-US"]]:
                try:
                    chosen = tlist.find_transcript(lang_pref)
                    break
                except Exception:
                    continue
            if chosen is None:
                for tr in tlist:
                    chosen = tr
                    break
            fetched = chosen.fetch()
            items = [
                {"start": getattr(s, "start", 0.0), "text": getattr(s, "text", "")}
                for s in fetched
            ]
        else:
            items = YouTubeTranscriptApi.get_transcript(
                video_id, languages=["pt", "pt-BR", "en"]
            )
        lines = []
        for it in items:
            txt = re.sub(r"\s+", " ", str(it["text"])).strip()
            if txt:
                lines.append(f"- `[{format_seconds(float(it['start']))}]` {txt}")
        md = "\n".join(lines)
        return md, len(lines)
    except Exception as e:
        return f"_Falha ao extrair transcrição via API ({e})._", 0


EXTRA_2026_VIDEOS = [
    (
        "16",
        "2026-10-01",
        "Language_Models_Knowledge_Graphs_and_Neuro-symbolic_Programming",
        "r3GPwdzi6QY",
        "Language Models, Knowledge Graphs, and Neuro-symbolic Programming - Paradigms 2026 (Prof. André Santanchè)",
    ),
    (
        "17",
        "2026-06-20",
        "Agents_Small_Language_Models_Health_and_Omics",
        "9sjycB0Y5FM",
        "Agents, Small Language Models, Health and Omics - Science|Visualization|Data|Health 2026",
    ),
    (
        "18",
        "2026-06-15",
        "Encoder_Decoder_in_Genomics_and_Graph_Attention_Network_GAT",
        "A0wnKCrU-6s",
        "Encoder/Decoder in Genomics and Graph Attention Network (GAT) - Science|Visualization|Data|Health 2026",
    ),
    (
        "19",
        "2026-05-20",
        "Knowledge_Graphs_Ontologies_Biology_and_Pathways",
        "IY-g4JcJAQ4",
        "Knowledge Graphs, Ontologies, Biology and Pathways - Science|Visualization|Data|Health 2026",
    ),
]


def transcribe_all_videos():
    # Ensure extra 2026 KG+LLM videos have markdown files too
    for num, pub, slug, vid, title in EXTRA_2026_VIDEOS:
        fname = f"{num}_{pub}_{slug}_{vid}.md"
        fpath = YT_MD_DIR / fname
        if not fpath.exists():
            desc = ""
            try:
                html = fetch_text(f"https://www.youtube.com/watch?v={vid}")
                m = re.search(r'"shortDescription":"((?:\\.|[^"\\])*)"', html)
                if m:
                    desc = json.loads(f'"{m.group(1)}"')
            except Exception:
                pass
            fpath.write_text(
                f"""# {title}

- **YouTube URL:** https://www.youtube.com/watch?v={vid}
- **Video ID:** `{vid}`
- **Data de Publicação:** `{pub}`

---

## Descrição Oficial e Links dos Slides/Notebooks

```text
{desc or 'Vídeo complementar do canal oficial @santanche diretamente ligado a Grafos de Conhecimento + Modelos de Linguagem em Saúde.'}
```

---

## Transcrição / Legendas Extraídas

_Pendente_
""",
                encoding="utf-8",
            )

    md_files = sorted(
        [f for f in YT_MD_DIR.glob("*.md") if f.name != "00_INDICE_VIDEOS_YOUTUBE.md"]
    )
    stats = []
    index_lines = [
        "# Vídeos e Transcrições Completas do YouTube — MC896 PLN 2026.2 (Prof. André Santanchè)\n",
        "- **Canal Oficial:** [YouTube @santanche](https://www.youtube.com/@santanche)",
        "- **Página Oficial da Disciplina:** [IC-UNICAMP MC896 2026.2](https://www.ic.unicamp.br/~santanch/teaching/nlp/2026-2/)\n---\n",
    ]

    for idx, md_file in enumerate(md_files, start=1):
        text = md_file.read_text(encoding="utf-8")
        m_vid = re.search(r"Video ID:\*\*\s*`([A-Za-z0-9_-]+)`", text)
        m_title = re.search(r"^#\s+(.+)$", text, re.MULTILINE)
        if not m_vid:
            continue
        vid = m_vid.group(1)
        title = m_title.group(1).strip() if m_title else md_file.stem

        already_ok = (
            "## Transcrição Completa da Aula" in text and len(text) > 15000
        ) or (len(text) > 25000 and "`[" in text)

        if not already_ok:
            print(f"[Transcript] Extraindo {vid} ({md_file.name})...")
            tr_md, n_lines = fetch_yt_transcript_md(vid)
            if n_lines > 0:
                updated = re.sub(
                    r"## Transcrição[\s\S]*$",
                    f"## Transcrição Completa da Aula ({n_lines} segmentos)\n\n{tr_md}\n",
                    text,
                )
                md_file.write_text(updated, encoding="utf-8")
                stats.append((md_file.name, n_lines, len(updated)))
                print(f"  -> OK: {n_lines} segmentos ({len(updated)} chars)")
            else:
                stats.append((md_file.name, 0, len(text)))
                print(f"  -> Aviso: {tr_md}")
            time.sleep(1.2)
        else:
            n_seg = len(re.findall(r"^- `\[", text, re.MULTILINE))
            stats.append((md_file.name, n_seg, len(text)))
            print(f"[Skip/Já completo] {md_file.name} ({n_seg} segmentos, {len(text)} chars)")

        index_lines.append(
            f"{idx}. **[{title}]({md_file.name})** (`{vid}`) — [YouTube](https://www.youtube.com/watch?v={vid})"
        )

    (YT_MD_DIR / "00_INDICE_VIDEOS_YOUTUBE.md").write_text(
        "\n".join(index_lines) + "\n", encoding="utf-8"
    )
    return stats


NLP2LEARN_FILES = {
    "project3_especificacao_oficial.md": "https://raw.githubusercontent.com/santanche/nlp2learn/main/projects/2026/project3/README.md",
    "project3_template_oficial.md": "https://raw.githubusercontent.com/santanche/nlp2learn/main/projects/2026/template/project3/README.md",
    "project3_breaking_sentences.md": "https://raw.githubusercontent.com/santanche/nlp2learn/main/projects/2026/project3/breaking-sentences.md",
    "project2_guia_ideias.md": "https://raw.githubusercontent.com/santanche/nlp2learn/main/projects/2026/project2/guia-ideias.md",
    "to_kg_methodology_encoder_local.md": "https://raw.githubusercontent.com/santanche/nlp2learn/main/to-kg/docs/kg_extraction_methodology.md",
    "to_kg_data_source_multicare.md": "https://raw.githubusercontent.com/santanche/nlp2learn/main/to-kg/docs/data_source.md",
    "to_kg_viewer_design.md": "https://raw.githubusercontent.com/santanche/nlp2learn/main/to-kg/docs/kg_viewer.md",
    "lab_ner_pipeline_design.md": "https://raw.githubusercontent.com/santanche/nlp2learn/main/techniques/ner/docs/ner_pipeline.md",
    "lab_ner_data_and_models.md": "https://raw.githubusercontent.com/santanche/nlp2learn/main/techniques/ner/docs/data_and_models.md",
    "lab_16-11_embedding_world_README.md": "https://raw.githubusercontent.com/santanche/nlp2learn/main/techniques/embedding/README.md",
    "lab_18-11_decoder_generative_README.md": "https://raw.githubusercontent.com/santanche/nlp2learn/main/techniques/generative/README.md",
    "lab_23-11_instruction_following_README.md": "https://raw.githubusercontent.com/santanche/nlp2learn/main/techniques/instructions/README.md",
    "lab_23-11_prompt_engineering_README.md": "https://raw.githubusercontent.com/santanche/nlp2learn/main/techniques/prompt/README.md",
    "lab_title_classification_README.md": "https://raw.githubusercontent.com/santanche/nlp2learn/main/techniques/classification/README.md",
    "cabot_1906_README.md": "https://raw.githubusercontent.com/santanche/nlp2learn/main/data/case-teaching-cabot/README.md",
}


def download_nlp2learn_materials():
    saved = []
    for fname, url in NLP2LEARN_FILES.items():
        try:
            txt = fetch_text(url)
            (P3_MAT_DIR / fname).write_text(txt, encoding="utf-8")
            saved.append(fname)
        except Exception as e:
            print(f"[Erro nlp2learn] {fname}: {e}")
    return saved


SLP3_CHAPTERS = {
    "SLP3_Ch07_Neural_Networks.pdf": "https://web.stanford.edu/~jurafsky/slp3/7.pdf",
    "SLP3_Ch08_RNNs_and_LSTMs.pdf": "https://web.stanford.edu/~jurafsky/slp3/8.pdf",
    "SLP3_Ch09_Transformers.pdf": "https://web.stanford.edu/~jurafsky/slp3/9.pdf",
    "SLP3_Ch10_Large_Language_Models.pdf": "https://web.stanford.edu/~jurafsky/slp3/10.pdf",
    "SLP3_Ch11_Masked_Language_Models_BERT.pdf": "https://web.stanford.edu/~jurafsky/slp3/11.pdf",
    "SLP3_Ch12_PostTraining_InstructionTuning_Alignment.pdf": "https://web.stanford.edu/~jurafsky/slp3/12.pdf",
    "SLP3_Ch13_Retrieval_Augmented_Generation_IR.pdf": "https://web.stanford.edu/~jurafsky/slp3/13.pdf",
}


def download_bibliography_and_datasets():
    downloaded = []
    # 1. Jurafsky & Martin (2026) SLP3 official open PDFs
    slp_dir = BIB_DIR / "Jurafsky_Martin_2026_SLP3"
    slp_dir.mkdir(parents=True, exist_ok=True)
    for fname, url in SLP3_CHAPTERS.items():
        out = slp_dir / fname
        if not out.exists():
            try:
                data = fetch_bytes(url, timeout=45)
                if data[:4] == b"%PDF":
                    out.write_bytes(data)
                    downloaded.append(f"Jurafsky_Martin_2026_SLP3/{fname} ({len(data)//1024} KB)")
            except Exception as e:
                print(f"[Aviso SLP3] {fname}: {e}")
        else:
            downloaded.append(f"Jurafsky_Martin_2026_SLP3/{fname} (cached)")

    # 2. Manning, Raghavan & Schütze (2009) Introduction to Information Retrieval (Open PDF)
    ir_dir = BIB_DIR / "Manning_Raghavan_Schutze_2009_IIR"
    ir_dir.mkdir(parents=True, exist_ok=True)
    ir_pdf = ir_dir / "Introduction_to_Information_Retrieval_Manning_2009.pdf"
    if not ir_pdf.exists():
        try:
            data = fetch_bytes("https://nlp.stanford.edu/IR-book/pdf/irbookonlinereading.pdf", timeout=60)
            if data[:4] == b"%PDF":
                ir_pdf.write_bytes(data)
                downloaded.append(f"Manning_Raghavan_Schutze_2009_IIR/{ir_pdf.name} ({len(data)//1024} KB)")
        except Exception as e:
            print(f"[Aviso IIR] {e}")
    else:
        downloaded.append(f"Manning_Raghavan_Schutze_2009_IIR/{ir_pdf.name} (cached)")

    # 3. Raschka (2024) LLMs-from-scratch official GitHub README & Ch5-7 guides
    raschka_dir = BIB_DIR / "Raschka_2024_Build_LLM_From_Scratch"
    raschka_dir.mkdir(parents=True, exist_ok=True)
    try:
        r_readme = fetch_text("https://raw.githubusercontent.com/rasbt/LLMs-from-scratch/main/README.md")
        (raschka_dir / "Raschka_LLMs_From_Scratch_Official_Repo_Guide.md").write_text(r_readme, encoding="utf-8")
        downloaded.append("Raschka_2024_Build_LLM_From_Scratch/Raschka_LLMs_From_Scratch_Official_Repo_Guide.md")
    except Exception as e:
        print(f"[Aviso Raschka] {e}")

    # 4. MACCROBAT2018 Dataset (Figshare API 9764942 - explicitly cited in Project 3 spec!)
    macc_dir = BIB_DIR / "MACCROBAT2018_Dataset"
    macc_dir.mkdir(parents=True, exist_ok=True)
    macc_zip = macc_dir / "MACCROBAT2018.zip"
    if not macc_zip.exists():
        try:
            meta_json = json.loads(fetch_text("https://api.figshare.com/v2/articles/9764942"))
            files = meta_json.get("files", [])
            for fobj in files:
                dl_url = fobj.get("download_url")
                fn = fobj.get("name", "MACCROBAT2018.zip")
                if dl_url:
                    raw_z = fetch_bytes(dl_url, timeout=60)
                    (macc_dir / fn).write_bytes(raw_z)
                    downloaded.append(f"MACCROBAT2018_Dataset/{fn} ({len(raw_z)//1024} KB)")
        except Exception as e:
            print(f"[Aviso MACCROBAT] {e}")
    else:
        downloaded.append("MACCROBAT2018_Dataset/MACCROBAT2018.zip (cached)")

    # 5. Cabot 1906 Clinical Cases CSV from nlp2learn
    cabot_dir = BIB_DIR / "Cabot_1906_Clinical_Cases"
    cabot_dir.mkdir(parents=True, exist_ok=True)
    try:
        c_csv = fetch_bytes("https://raw.githubusercontent.com/santanche/nlp2learn/main/data/case-teaching-cabot/extracted/csv/case-teaching-cabot.csv")
        (cabot_dir / "case-teaching-cabot.csv").write_bytes(c_csv)
        downloaded.append(f"Cabot_1906_Clinical_Cases/case-teaching-cabot.csv ({len(c_csv)//1024} KB)")
    except Exception as e:
        print(f"[Aviso Cabot] {e}")

    return downloaded


def write_aula_19_and_p3_synthesis():
    aula19 = """# 23/11 — Post-Training, Instruction Following, Prompting e PEFT (LoRA)

- **Disciplina:** MC896 — Processamento de Línguas Naturais (2026.2 — Prof. André Santanchè, IC-UNICAMP)
- **Bloco:** Bloco 3: Alinhamento Pós-Treinamento, Adaptação Eficiente e Projeto 3 (`techniques/instructions/` & `techniques/prompt/`)
- **Prazo Oficial Atualizado (Mural 21/11):** Entrega Escrita e Apresentação do Projeto 3 em **30/11/2026**

---

## Conceitos-Chave e Formulação

- **Pré-treinamento vs. Pós-treinamento (*Post-Training*):**
  - Modelos base (*base models* como `gpt2`, `distilgpt2`, `SmolLM2-135M`) são treinados apenas para prever o próximo token ($P(w_t \\mid w_{<t})$): ao receber uma pergunta, continuam o documento ou entram em loop sem saber parar.
  - **Supervised Fine-Tuning (SFT / Instruction Tuning):** Ajuste fino supervisionado em pares `(instrução, resposta)` calculando a Cross-Entropy Loss apenas nos tokens da resposta, ensinando formato conversacional e parada explícita (`<|endoftext|>` / `<|im_end|>`), como demonstrado em `LaMini-GPT-124M` vs `distilgpt2` (redução de loss de `2.68` para `0.75`).
  - **Alinhamento por Preferência (RLHF / DPO — Direct Preference Optimization):** Alinha o modelo a preferências humanas (`chosen` vs `rejected`), como no par `SmolLM2-135M` $\\to$ `SmolLM2-135M-Instruct` (SFT + DPO no UltraFeedback).
- ** Adaptação sem Alterar Pesos (*Prompt Engineering & In-Context Learning* — `Qwen3-0.6B` e `Qwen3-1.7B`):**
  - **Zero-shot, One-shot e Few-shot Learning:** Condicionamento da distribuição preditiva apenas pelo contexto de entrada (ex.: 1 exemplo muda $\\log P(\\text{fromage})$ de $-15.77$ para $-1.34$).
  - **Chain-of-Thought (CoT) & Thinking Mode:** Geração de passos intermediários de raciocínio (*"Let's think step by step"* / `<think>...</think>` no Qwen3) antes da decisão estruturada.
  - **Vulnerabilidade a Prompt Injection:** Necessidade de guardrails simbólicos/NLI na validação do grafo extraído.
- **PEFT (*Parameter-Efficient Fine-Tuning* — LoRA / QLoRA / Adapters):**
  - Congela a matriz pré-treinada $W_0 \\in \\mathbb{R}^{d \\times k}$ e aprende apenas matrizes de posto baixo $B \\in \\mathbb{R}^{d \\times r}, A \\in \\mathbb{R}^{r \\times k}$ com $r \\ll \\min(d, k)$:
    $$W = W_0 + \\Delta W = W_0 + \\frac{\\alpha}{r} B A$$
  - Viabiliza especializar Transformers/SLMs para NER clínico, Extração de Relações ou *Breaking Sentences* com $<1\\%$ dos parâmetros treináveis!
"""
    (AULAS_MD_DIR / "19_23-11_Post_Training_Instruction_Prompt_and_PEFT.md").write_text(
        aula19, encoding="utf-8"
    )


if __name__ == "__main__":
    print("=== 1. Transcrevendo todas as aulas do YouTube ===")
    yt_stats = transcribe_all_videos()
    print("\n=== 2. Baixando todos os materiais oficiais do P3 no nlp2learn ===")
    nlp_saved = download_nlp2learn_materials()
    print(f"Arquivos nlp2learn salvos: {len(nlp_saved)}")
    print("\n=== 3. Baixando Bibliografia Base e Datasets Complementares ===")
    bib_saved = download_bibliography_and_datasets()
    for b in bib_saved:
        print("  +", b)
    print("\n=== 4. Registrando Aula 19 (23/11 Post-Training & PEFT) ===")
    write_aula_19_and_p3_synthesis()
    print("\nCONCLUIDO COM SUCESSO!")
