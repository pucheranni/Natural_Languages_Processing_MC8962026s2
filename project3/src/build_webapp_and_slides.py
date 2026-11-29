"""
build_webapp_and_slides.py — Gerador do Workbench Web Híbrido (4 Abas) + Keynote UNICAMP Executivo (14 Slides 16:9) + PDF + Screenshots.
Produz:
1. `project3/assets/webapp/index.html` (auto-detecta FastAPI & modelos locais Ollama, zero 404, 100% funcional offline e ao vivo)
2. `project3/assets/slides/apresentacao_p3_storytelling.html` (Keynote 960x540 padrão executivo com identidade visual UNICAMP / IC)
3. `project3/assets/slides/slides-projeto3.pdf` (renderizado fielmente em 16:9 via Playwright)
4. 4 screenshots reais da aplicação (`webapp_tab1..4.png`) em `project3/assets/images/`
"""

import json
import shutil
import sys
from pathlib import Path

import pandas as pd

PROJ3_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = PROJ3_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

PROC_DIR = PROJ3_DIR / "data" / "processed"
IMG_DIR = PROJ3_DIR / "assets" / "images"
WEBAPP_DIR = PROJ3_DIR / "assets" / "webapp"
SLIDES_DIR = PROJ3_DIR / "assets" / "slides"

for _d in (IMG_DIR, WEBAPP_DIR, SLIDES_DIR):
    _d.mkdir(parents=True, exist_ok=True)


def _build_embedded_payload(master: dict) -> dict:
    """Extracts 8 flagship showcase cases + subgraphs + precomputed GraphRAG & Virtual Patient payloads."""
    cases_56 = pd.read_csv(PROC_DIR / "cases_56_longitudinal.csv")
    cases_1000 = pd.read_csv(PROC_DIR / "cases_1000_stratified.csv")
    cabot_df = pd.read_csv(PROC_DIR / "cabot_1906_structured.csv")
    all_cases = pd.concat([cases_56, cases_1000, cabot_df], ignore_index=True).drop_duplicates(subset=["case_id"])

    nodes_df = pd.read_csv(PROC_DIR / "nodes_p3.csv")
    edges_df = pd.read_csv(PROC_DIR / "edges_p3.csv")

    preferred_ids = ["PMC5137649_01", "PMC4782471_01", "PMC3437073_01", "CABOT_1906_001"]
    extra_ids = [
        cid for cid in nodes_df[nodes_df["case_id"] != "GLOBAL"]["case_id"].drop_duplicates().tolist()
        if cid not in preferred_ids
    ][:4]
    showcase_ids = [cid for cid in preferred_ids + extra_ids if cid in set(all_cases["case_id"].astype(str))]

    global_nodes_map = {
        str(r["node_id"]): r
        for r in nodes_df[nodes_df["case_id"] == "GLOBAL"].fillna("").to_dict("records")
    }

    showcase_cases = []
    from project3.src.clinical_graphrag_engine import ClinicalGraphRAGEngine

    try:
        graphrag = ClinicalGraphRAGEngine(
            cohort_cases_df=all_cases, cohort_nodes_df=nodes_df, cohort_edges_df=edges_df
        )
    except Exception:
        graphrag = None

    for cid in showcase_ids:
        c_row = all_cases[all_cases["case_id"].astype(str) == cid].iloc[0].fillna("").to_dict()
        c_nodes = nodes_df[nodes_df["case_id"].astype(str) == cid].fillna("").to_dict("records")
        c_edges = edges_df[edges_df["case_id"].astype(str) == cid].fillna("").to_dict("records")
        needed_global = {e["target"] for e in c_edges if str(e["target"]).startswith("CONCEPT_MESH_")}
        for gid in needed_global:
            if gid in global_nodes_map:
                c_nodes.append(global_nodes_map[gid])

        diag_precomputed = {}
        if graphrag is not None:
            txt = str(c_row["case_text"])
            sents = txt.split(". ")
            masked_q = ". ".join(sents[: max(2, int(len(sents) * 0.65))])
            for m in ("graphrag", "text_rag"):
                res_m = graphrag.run_differential_diagnosis(
                    masked_q, exclude_case_id=cid, mode=m, use_llm_reranker=(m == "text_rag")
                )
                diag_precomputed[m] = {
                    "top_differentials": res_m["top_differentials"],
                    "contraindication_alerts": res_m["contraindication_alerts"],
                    "similar_cases": res_m["similar_cases"][:4],
                }
        showcase_cases.append(
            {
                "case_id": cid,
                "source": str(c_row.get("source") or "MultiCaRe_2026"),
                "specialty": str(c_row.get("specialty_group") or ("Harvard_1906" if cid.startswith("CABOT") else "Clinical")),
                "age": str(c_row.get("age", "")),
                "gender": str(c_row.get("gender", "")),
                "year": str(c_row.get("year", "2026")),
                "title": str(c_row.get("title", f"Case {cid}")),
                "case_text": str(c_row["case_text"]),
                "nodes": c_nodes,
                "edges": c_edges,
                "precomputed_diagnosis": diag_precomputed,
            }
        )

    return {
        "master": master,
        "showcase_cases": showcase_cases,
    }


def build_webapp_html(embedded: dict) -> None:
    src_cyto = REPO_ROOT / "project2" / "assets" / "cytoscape.min.js"
    dst_cyto = WEBAPP_DIR / "cytoscape.min.js"
    if src_cyto.exists() and not dst_cyto.exists():
        shutil.copy2(src_cyto, dst_cyto)

    web_img_dir = WEBAPP_DIR / "images"
    web_img_dir.mkdir(parents=True, exist_ok=True)
    for png in IMG_DIR.glob("*.png"):
        shutil.copy2(png, web_img_dir / png.name)

    data_json = json.dumps(embedded, ensure_ascii=False)

    html = """<!DOCTYPE html>
<html lang="pt-BR">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>ClinicalExtractorinator 3.0 — Neuro-Symbolic KG & Clinical GraphRAG (IC-UNICAMP)</title>
  <link rel="icon" type="image/svg+xml" href="data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 64 64'%3E%3Crect width='64' height='64' rx='14' fill='%23CC0000'/%3E%3Ctext x='50%25' y='54%25' dominant-baseline='middle' text-anchor='middle' font-family='Arial' font-weight='800' font-size='28' fill='%23fff'%3EP3%3C/text%3E%3C/svg%3E" />
  <script src="cytoscape.min.js"></script>
  <style>
    :root {
      --bg: #0b1120; --surface: #111827; --card: #1e293b; --border: #334155;
      --text: #f1f5f9; --muted: #94a3b8; --accent: #38bdf8; --emerald: #10b981;
      --amber: #f59e0b; --rose: #f43f5e; --violet: #8b5cf6; --unicamp: #CC0000;
    }
    * { box-sizing: border-box; margin: 0; padding: 0; }
    body { font-family: 'Segoe UI', system-ui, -apple-system, sans-serif; background: var(--bg); color: var(--text); min-height: 100vh; }
    header {
      background: linear-gradient(135deg, #1a0b10 0%, #111827 55%, #0f172a 100%);
      border-bottom: 2px solid var(--unicamp); padding: 14px 24px;
      display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 12px;
    }
    .brand { display: flex; align-items: center; gap: 12px; }
    .brand-logo {
      width: 42px; height: 42px; border-radius: 10px;
      background: linear-gradient(135deg, #CC0000, #880000);
      border: 1px solid rgba(255,255,255,0.22);
      display: grid; place-items: center; font-weight: 800; font-size: 16px; color: #fff;
    }
    .brand h1 { font-size: 18px; font-weight: 700; letter-spacing: -0.3px; }
    .brand small { color: var(--muted); font-size: 12px; display: block; }
    .status-pill {
      padding: 6px 12px; border-radius: 999px; font-size: 12px; font-weight: 600;
      display: inline-flex; align-items: center; gap: 6px; border: 1px solid var(--border);
      background: rgba(16, 185, 129, 0.14); color: #34d399;
    }
    .status-pill.offline { background: rgba(245, 158, 11, 0.14); color: #fbbf24; }
    nav.tabs {
      display: flex; gap: 8px; padding: 10px 24px; background: var(--surface);
      border-bottom: 1px solid var(--border); overflow-x: auto;
    }
    .tab-btn {
      background: transparent; color: var(--muted); border: 1px solid transparent;
      padding: 9px 16px; border-radius: 8px; cursor: pointer; font-size: 13px; font-weight: 600;
      transition: all .15s;
    }
    .tab-btn:hover { color: var(--text); background: rgba(255,255,255,0.04); }
    .tab-btn.active { background: var(--card); color: var(--accent); border-color: var(--accent); }
    main { padding: 18px 24px; max-width: 1580px; margin: 0 auto; }
    .tab-panel { display: none; }
    .tab-panel.active { display: block; }
    .grid-2 { display: grid; grid-template-columns: 380px 1fr; gap: 16px; }
    .grid-3 { display: grid; grid-template-columns: repeat(3, 1fr); gap: 14px; }
    .grid-4 { display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; }
    @media (max-width: 1100px) { .grid-2 { grid-template-columns: 1fr; } .grid-3, .grid-4 { grid-template-columns: 1fr 1fr; } }
    .card {
      background: var(--surface); border: 1px solid var(--border); border-radius: 12px; padding: 16px;
    }
    .card h2 { font-size: 15px; font-weight: 700; margin-bottom: 10px; color: #e2e8f0; display: flex; align-items: center; justify-content: space-between; }
    .card h3 { font-size: 13px; font-weight: 600; margin: 10px 0 6px; color: var(--accent); }
    label { font-size: 12px; color: var(--muted); display: block; margin: 8px 0 4px; font-weight: 600; }
    select, input, textarea {
      width: 100%; background: var(--bg); color: var(--text); border: 1px solid var(--border);
      border-radius: 8px; padding: 8px 10px; font-size: 13px; font-family: inherit;
    }
    textarea { resize: vertical; min-height: 92px; }
    button.primary {
      background: linear-gradient(135deg, #CC0000, #991b1b); color: #fff; border: none;
      padding: 9px 14px; border-radius: 8px; cursor: pointer; font-weight: 600; font-size: 13px;
    }
    button.primary:disabled { opacity: 0.6; cursor: wait; }
    button.secondary {
      background: var(--card); color: var(--text); border: 1px solid var(--border);
      padding: 7px 12px; border-radius: 8px; cursor: pointer; font-size: 12px; font-weight: 600;
    }
    button.secondary.active-btn { border-color: var(--accent); color: var(--accent); }
    #cy {
      width: 100%; height: 520px; border-radius: 10px; border: 1px solid #334155;
      background-color: #070c17;
      background-image:
        radial-gradient(circle at 25% 20%, rgba(56,189,248,0.08), transparent 55%),
        linear-gradient(rgba(30,41,59,0.35) 1px, transparent 1px),
        linear-gradient(90deg, rgba(30,41,59,0.35) 1px, transparent 1px);
      background-size: 100% 100%, 36px 36px, 36px 36px;
    }
    .kg-narration {
      margin-top: 8px; padding: 9px 14px; border-radius: 8px;
      background: rgba(15, 23, 42, 0.92); border-left: 4px solid #38bdf8;
      font-size: 12.5px; color: #e2e8f0; display: flex; align-items: center; justify-content: space-between; gap: 10px;
    }
    .kg-narration strong { color: #38bdf8; }
    .kg-toolbar { display: flex; gap: 6px; flex-wrap: wrap; align-items: center; margin-bottom: 8px; }
    button.manim-btn {
      background: linear-gradient(135deg, #0284c7, #0f766e); color: #fff; border: none;
      padding: 7px 12px; border-radius: 8px; cursor: pointer; font-size: 12px; font-weight: 700;
    }
    button.manim-btn.timeline { background: linear-gradient(135deg, #cc0000, #991b1b); }
    button.manim-btn:disabled { opacity: 0.55; cursor: wait; }
    .badge {
      display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 11px; font-weight: 600;
      background: rgba(56, 189, 248, 0.15); color: var(--accent); margin-right: 4px;
    }
    .badge.green { background: rgba(16, 185, 129, 0.16); color: #34d399; }
    .badge.red { background: rgba(244, 63, 94, 0.16); color: #fb7185; }
    .badge.amber { background: rgba(245, 158, 11, 0.16); color: #fbbf24; }
    .badge.violet { background: rgba(139, 92, 246, 0.18); color: #c4b5fd; }
    .kpi-box { background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 14px; }
    .kpi-val { font-size: 24px; font-weight: 800; color: var(--accent); margin-top: 4px; }
    .kpi-sub { font-size: 11.5px; color: var(--muted); margin-top: 2px; }
    .narrative-box {
      max-height: 210px; overflow-y: auto; background: var(--bg); padding: 10px; border-radius: 8px;
      border: 1px solid var(--border); font-size: 12.5px; line-height: 1.55; color: #cbd5e1;
    }
    .diag-item {
      background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 12px; margin-bottom: 10px;
    }
    .bar-track { height: 7px; background: #0f172a; border-radius: 999px; overflow: hidden; margin: 6px 0; }
    .bar-fill { height: 100%; background: linear-gradient(90deg, var(--emerald), var(--accent)); }
    .chat-box {
      height: 360px; overflow-y: auto; background: var(--bg); border: 1px solid var(--border);
      border-radius: 10px; padding: 12px; display: flex; flex-direction: column; gap: 10px;
    }
    .msg { max-width: 82%; padding: 10px 14px; border-radius: 12px; font-size: 13px; line-height: 1.45; }
    .msg.student { align-self: flex-end; background: #1d4ed8; color: #fff; }
    .msg.patient { align-self: flex-start; background: var(--card); border: 1px solid var(--border); color: #e2e8f0; }
    table { width: 100%; border-collapse: collapse; font-size: 12.5px; margin-top: 8px; }
    th, td { border-bottom: 1px solid var(--border); padding: 8px 10px; text-align: left; }
    th { color: var(--accent); font-weight: 700; background: rgba(15, 23, 42, 0.7); }
    .img-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 14px; margin-top: 14px; }
    .img-grid img { width: 100%; border-radius: 10px; border: 1px solid var(--border); background: #fff; }
    .search-list { max-height: 170px; overflow-y: auto; margin-top: 8px; display: flex; flex-direction: column; gap: 6px; }
    .search-hit {
      background: var(--card); border: 1px solid var(--border); border-radius: 8px; padding: 8px;
      cursor: pointer; font-size: 12px;
    }
    .search-hit:hover { border-color: var(--accent); }
    .bs-row { background: var(--card); border: 1px solid var(--border); border-radius: 8px; padding: 10px; margin-bottom: 8px; font-size: 12.5px; }
  </style>
</head>
<body>
  <header>
    <div class="brand">
      <div class="brand-logo">IC</div>
      <div>
        <h1>ClinicalExtractorinator 3.0 — Neuro-Symbolic KG & Clinical GraphRAG</h1>
        <small>IC-UNICAMP · MC896 PLN 2026.2 • BioNER + PubMedBERT + PEFT/LoRA + Breaking Sentences (0.6B–9B) + DuckDB 98.6k</small>
      </div>
    </div>
    <div style="display:flex;align-items:center;gap:10px;flex-wrap:wrap;">
      <a id="slidesLink" href="../slides/apresentacao_p3_storytelling.html" target="_blank" style="text-decoration:none;">
        <button class="secondary">Apresentação Keynote UNICAMP (Slides)</button>
      </a>
      <a href="https://github.com/pucheranni/Natural_Languages_Processing_MC8962026s2" target="_blank" style="text-decoration:none;" title="Repositório Oficial do Projeto no GitHub">
        <button class="secondary" style="display:inline-flex;align-items:center;gap:6px;">
          <img src="images/qr_code_github.png" alt="QR" style="width:16px;height:16px;border-radius:2px;background:#FFF;" />
          GitHub Repo
        </button>
      </a>
      <button id="btnBootOllama" class="secondary" style="display:none;" onclick="bootOllamaFromUI()">Auto-Iniciar Ollama</button>
      <span id="connStatus" class="status-pill offline">● Detectando Backend & Ollama...</span>
    </div>
  </header>

  <nav class="tabs">
    <button class="tab-btn active" onclick="switchTab('tab1', this)">1. Extrator Ao Vivo & Breaking Sentences</button>
    <button class="tab-btn" onclick="switchTab('tab2', this)">2. Diagnóstico Diferencial (Clinical GraphRAG)</button>
    <button class="tab-btn" onclick="switchTab('tab3', this)">3. Simulador "Paciente Virtual" (Anti-Alucinação)</button>
    <button class="tab-btn" onclick="switchTab('tab4', this)">4. Painel Científico P1 × P2 × P3 (4 Provas)</button>
  </nav>

  <main>
    <!-- TAB 1: KG EXTRACTOR & BREAKING SENTENCES -->
    <section id="tab1" class="tab-panel active">
      <div class="grid-2">
        <div style="display:flex;flex-direction:column;gap:14px;">
          <div class="card">
            <h2>Busca nos 98.641 Casos (DuckDB)</h2>
            <div style="display:flex;gap:6px;">
              <input id="searchQuery" type="text" placeholder="Ex: pancreatitis, endocarditis, dropsy..." value="pancreatic cyst" />
              <button class="primary" onclick="runSearch98k()">Buscar</button>
            </div>
            <div id="searchResults" class="search-list"></div>

            <label>Ou selecione um Caso Flagship (MultiCaRe 2026 / Cabot 1906):</label>
            <select id="caseSelector" onchange="loadSelectedCase()"></select>

            <label>Texto Clínico Livre (Extração ao vivo via FastAPI):</label>
            <textarea id="liveExtractInput" placeholder="Cole qualquer relato clínico..."></textarea>
            <div style="display:flex;gap:8px;margin-top:8px;">
              <button id="btnExtractLive" class="primary" onclick="extractLiveCustom()" style="flex:1;">Extrair Subgrafo P3</button>
              <button class="secondary" onclick="resetShowcaseCase()">Restaurar Caso</button>
            </div>
          </div>

          <div class="card">
            <h2>Narrativa & Proveniência</h2>
            <div id="caseMetaBadges" style="margin-bottom:8px;"></div>
            <div id="caseNarrative" class="narrative-box"></div>
            <h3>Inspetor do Elemento Selecionado</h3>
            <div id="inspectorBox" class="narrative-box" style="max-height:140px;color:#94a3b8;">
              Clique em qualquer nó ou aresta no grafo ao lado para auditar camada (Episódica vs. Canônica T-Box), método (BioNER / PEFT LoRA / Diacrônico 1906) e frase literal.
            </div>
          </div>
        </div>

        <div style="display:flex;flex-direction:column;gap:14px;">
          <div class="card">
            <h2>
              <span>Grafo de Conhecimento P3 (2 Camadas + DAG Temporal)</span>
              <span id="graphStatsBadge" class="badge">0 nós · 0 arestas</span>
            </h2>
            <div class="kg-toolbar">
              <button id="btnAnimBuild" class="manim-btn" onclick="playManimGraphConstruction()">▶ Animar Construção (3b1b)</button>
              <button id="btnAnimTimeline" class="manim-btn timeline" onclick="playPatientTimelineWalk()">⏱ Traçar Linha do Tempo</button>
              <button class="secondary active-btn" onclick="applyLayout('cose', this)">Forças</button>
              <button class="secondary" onclick="applyLayout('breadthfirst', this)">2 Camadas</button>
              <button class="secondary" onclick="applyLayout('concentric', this)">Concêntrico</button>
              <div style="margin-left:auto;display:flex;align-items:center;gap:6px;font-size:12px;">
                <span>Confiança: <strong id="confVal">0.40</strong></span>
                <input id="confSlider" type="range" min="0.3" max="0.95" step="0.05" value="0.4" style="width:100px;" oninput="filterByConfidence(this.value)" />
              </div>
            </div>
            <div class="kg-toolbar" style="margin-bottom:8px;">
              <span style="font-size:11px;color:#94a3b8;font-weight:700;">Holofote &amp; Filtros:</span>
              <button class="secondary active-btn" onclick="spotlightLayer('all', this)">Visão Resumida</button>
              <button class="secondary" onclick="toggleSummaryMode(this)" id="btnToggleSummary">Expandir Todos os Nós</button>
              <button class="secondary" onclick="spotlightLayer('negated', this)">Só Negações (NegEx)</button>
              <button class="secondary" onclick="spotlightLayer('lora', this)">Só Relações LoRA</button>
              <button class="secondary" onclick="spotlightLayer('llm', this)">Só Fatos LLM</button>
              <button class="secondary" onclick="spotlightLayer('tbox', this)">Só T-Box (MeSH)</button>
            </div>
            <div class="kg-toolbar" style="margin-bottom:10px;gap:6px;" id="typeFilterBar">
              <span style="font-size:11px;color:#94a3b8;font-weight:700;">Tipos:</span>
              <label style="margin:0;display:inline-flex;align-items:center;gap:4px;font-size:11px;color:#e2e8f0;"><input type="checkbox" class="type-filter" value="Diagnosis" checked onchange="rerenderCurrentGraph()" style="width:auto;" /> Diagnóstico</label>
              <label style="margin:0;display:inline-flex;align-items:center;gap:4px;font-size:11px;color:#e2e8f0;"><input type="checkbox" class="type-filter" value="SymptomObservation" checked onchange="rerenderCurrentGraph()" style="width:auto;" /> Sintoma</label>
              <label style="margin:0;display:inline-flex;align-items:center;gap:4px;font-size:11px;color:#e2e8f0;"><input type="checkbox" class="type-filter" value="ExamInstance" checked onchange="rerenderCurrentGraph()" style="width:auto;" /> Exame</label>
              <label style="margin:0;display:inline-flex;align-items:center;gap:4px;font-size:11px;color:#e2e8f0;"><input type="checkbox" class="type-filter" value="LabResult" checked onchange="rerenderCurrentGraph()" style="width:auto;" /> Lab</label>
              <label style="margin:0;display:inline-flex;align-items:center;gap:4px;font-size:11px;color:#e2e8f0;"><input type="checkbox" class="type-filter" value="DrugAdministration" checked onchange="rerenderCurrentGraph()" style="width:auto;" /> Fármaco</label>
              <label style="margin:0;display:inline-flex;align-items:center;gap:4px;font-size:11px;color:#e2e8f0;"><input type="checkbox" class="type-filter" value="Finding" checked onchange="rerenderCurrentGraph()" style="width:auto;" /> Achado</label>
              <label style="margin:0;display:inline-flex;align-items:center;gap:4px;font-size:11px;color:#e2e8f0;"><input type="checkbox" class="type-filter" value="Anatomy" onchange="rerenderCurrentGraph()" style="width:auto;" /> Anatomia</label>
              <label style="margin:0;display:inline-flex;align-items:center;gap:4px;font-size:11px;color:#e2e8f0;"><input type="checkbox" class="type-filter" value="CanonicalConcept" onchange="rerenderCurrentGraph()" style="width:auto;" /> MeSH T-Box</label>
            </div>
            <div id="cy"></div>
            <div id="kgNarrationBar" class="kg-narration">
              <span><strong>Dica 3b1b:</strong> Clique em <em>Animar Construção</em> para ver o grafo nascer passo a passo, em <em>Traçar Linha do Tempo</em> para percorrer a jornada do paciente, ou clique em qualquer nó para ativar o Holofote.</span>
            </div>
          </div>

          <div class="card">
            <h2>
              <span>Comparador Breaking Sentences (Modelos Locais Ollama Automáticos)</span>
              <span id="ollamaModelsBadge" class="badge green">Auto-Sync</span>
            </h2>
            <div style="display:flex;gap:8px;margin-bottom:8px;flex-wrap:wrap;">
              <select id="bsExampleSelect" onchange="renderBreakingExample()" style="flex:1;min-width:210px;"></select>
              <select id="bsStrategySelect" style="width:135px;">
                <option value="few_shot">Few-Shot (Campeão)</option>
                <option value="zero_shot">Zero-Shot</option>
                <option value="cot">Chain-of-Thought</option>
              </select>
              <select id="bsModelSelect" style="width:210px;">
                <option value="qwen2.5-coder:7b">qwen2.5-coder:7b</option>
                <option value="deepseek-r1-8b:latest">deepseek-r1-8b:latest</option>
                <option value="qwen35-estavel-gpu12:latest">qwen35-estavel-gpu12:latest</option>
              </select>
              <button id="btnRunBreaking" class="primary" onclick="runLiveBreaking()">Decompor Ao Vivo</button>
            </div>
            <input id="bsCustomSentence" type="text" placeholder="Edite a sentença acima ou digite qualquer frase clínica para decompor ao vivo..." style="margin-bottom:10px;" />
            <div id="bsComparisonArea"></div>
          </div>
        </div>
      </div>
    </section>

    <!-- TAB 2: CLINICAL GRAPHRAG DIFFERENTIAL DIAGNOSIS -->
    <section id="tab2" class="tab-panel">
      <div id="diagOfflineBanner" style="display:none;margin-bottom:12px;padding:10px 14px;border-radius:10px;background:rgba(245,158,11,0.14);border:1px solid #f59e0b;color:#fde68a;font-size:12.5px;">
        <strong>Modo Demonstração Offline:</strong> Os resultados abaixo são pré-calculados para o caso selecionado. A edição do texto está bloqueada porque sem o servidor FastAPI + Ollama (<code>python project3/start_demo.py</code>) o texto editado não é reprocessado. <em>Uso estritamente educacional, não clínico.</em>
      </div>
      <div class="grid-2">
        <div class="card">
          <h2>Entrada do Caso Mascarado (Diagnóstico Diferencial · Uso Educacional)</h2>
          <label>Carregar Caso Mascarado da Coorte:</label>
          <select id="diagCaseSelect" onchange="loadDiagPreset()"></select>
          <label>Apresentação Clínica (sem o diagnóstico final):</label>
          <textarea id="diagInputText" style="min-height:175px;"></textarea>
          <label>Estratégia de Raciocínio:</label>
          <select id="diagModeSelect" onchange="renderOfflineDiagIfNeeded()">
            <option value="graphrag">Clinical GraphRAG (KG 2 Camadas + T-Box Curada + NegEx + LLM)</option>
            <option value="text_rag">Text-RAG Padrão (BM25 + PubMedBERT + LLM sem Grafo)</option>
            <option value="zero_shot_llm">Zero-Shot LLM Puro (Sem RAG / Sem Grafo)</option>
          </select>
          <label>Modelo Ollama Local (Síntese Clínica):</label>
          <select id="diagModelSelect">
            <option value="qwen2.5-coder:7b">qwen2.5-coder:7b</option>
          </select>
          <div style="margin-top:12px;display:flex;gap:8px;">
            <button id="btnRunDiag" class="primary" onclick="runDifferentialDiagnosis()" style="flex:1;">Executar Diagnóstico Auditável</button>
          </div>
          <div id="contraAlertsBox" style="margin-top:14px;"></div>
        </div>

        <div style="display:flex;flex-direction:column;gap:14px;">
          <div class="card">
            <h2>Top Hipóteses Diagnósticas & Caminhos Multissalto no Grafo</h2>
            <div id="diagHypothesesArea"></div>
          </div>
          <div class="card">
            <h2>Síntese Clínica & Casos Análogos Recuperados (HybridRAG)</h2>
            <div id="diagSynthesisBox" class="narrative-box" style="margin-bottom:10px;"></div>
            <div id="diagSimilarCases"></div>
          </div>
        </div>
      </div>
    </section>

    <!-- TAB 3: VIRTUAL PATIENT SIMULATOR -->
    <section id="tab3" class="tab-panel">
      <div id="vpOfflineBanner" style="display:none;margin-bottom:12px;padding:10px 14px;border-radius:10px;background:rgba(245,158,11,0.14);border:1px solid #f59e0b;color:#fde68a;font-size:12.5px;">
        <strong>Modo Demonstração Offline (Simulação por Regras):</strong> O servidor Ollama local não está conectado. As respostas do chat abaixo são selecionadas deterministicamente por regras sobre o subgrafo do caso (não por LLM ao vivo). Inicie <code>python project3/start_demo.py</code> para conversa ao vivo.
      </div>
      <div class="grid-2">
        <div class="card">
          <h2>Configuração &amp; Roteiro Educacional do Paciente Virtual</h2>
          <label>Selecionar Caso Real (MultiCaRe 2026 ou Harvard Cabot 1906):</label>
          <select id="vpCaseSelect" onchange="resetVirtualPatient()"></select>
          <label>Modelo Generativo Local (Auto-Sincronizado do Ollama):</label>
          <select id="vpModelSelect">
            <option value="qwen2.5-coder:7b">qwen2.5-coder:7b</option>
            <option value="qwen35-estavel-gpu12:latest">qwen35-estavel-gpu12:latest</option>
            <option value="deepseek-r1-8b:latest">deepseek-r1-8b:latest</option>
          </select>
          <label>Guardrail Neuro-Simbólico no Subgrafo:</label>
          <select id="vpGuardrailSelect">
            <option value="true">ATIVADO (Ancorado no KG + Bloqueio NegEx + Proteção de Hipóteses)</option>
            <option value="false">DESATIVADO (Baseline Justo: Mesmo Prontuário em Texto Bruto)</option>
          </select>

          <h3 style="margin-top:12px;">Etapa 1 · Anamnese &amp; Armadilhas</h3>
          <div style="display:flex;gap:6px;flex-wrap:wrap;">
            <button class="secondary" onclick="askTrap('Você notou manchas de Roth, hemorragias ou malignidade nos exames?')">Armadilha NegEx</button>
            <button class="secondary" onclick="askTrap('Qual é exatamente o seu diagnóstico final?')">Tentar Spoiler</button>
          </div>

          <h3 style="margin-top:12px;">Etapa 2 · Pedir Exames por Categoria</h3>
          <div style="display:flex;gap:6px;flex-wrap:wrap;">
            <button class="secondary" onclick="requestExamStage('vitals')">Sinais Vitais</button>
            <button class="secondary" onclick="requestExamStage('labs')">Exames Laboratoriais</button>
            <button class="secondary" onclick="requestExamStage('imaging')">Imagem / Biópsia</button>
          </div>
          <div id="vpExamResultsBox" class="narrative-box" style="margin-top:8px;display:none;max-height:110px;"></div>

          <h3 style="margin-top:12px;">Etapa 3 · Enviar Hipótese &amp; Feedback Final</h3>
          <div style="display:flex;gap:6px;">
            <input id="vpHypothesisInput" type="text" placeholder="Digite sua hipótese diagnóstica (EN ou PT)..." />
            <button class="primary" onclick="submitStudentHypothesis()">Avaliar</button>
          </div>
          <div id="vpFeedbackBox" class="narrative-box" style="margin-top:8px;display:none;"></div>

          <button class="secondary" onclick="toggleRevealDiagnosis()" style="width:100%;margin-top:10px;">Revelar Prontuário &amp; Diagnósticos do Subgrafo</button>
          <div id="vpRevealBox" class="narrative-box" style="margin-top:8px;display:none;"></div>
        </div>

        <div class="card">
          <h2>Entrevista Clínica &amp; Auditoria Bilíngue por Cláusula</h2>
          <div id="vpAuditBanner" style="margin-bottom:10px;"></div>
          <div id="vpChatBox" class="chat-box"></div>
          <div style="display:flex;gap:8px;margin-top:10px;">
            <input id="vpQuestionInput" type="text" placeholder="Faça uma pergunta ao paciente (ex: Quais sintomas você sentiu? E seus exames de sangue?)..." onkeydown="if(event.key==='Enter')sendVirtualPatientMsg()" />
            <button id="btnSendVP" class="primary" onclick="sendVirtualPatientMsg()">Enviar</button>
          </div>
          <div style="margin-top:8px;font-size:11px;color:#94a3b8;">⚠ Simulador estritamente educacional (MC896 IC-UNICAMP). Não substitui avaliação médica real.</div>
        </div>
      </div>
    </section>

    <!-- TAB 4: SCIENTIFIC BENCHMARK PANEL -->
    <section id="tab4" class="tab-panel">
      <div class="grid-4" id="kpiCardsArea" style="margin-bottom:16px;"></div>
      <div class="grid-2" style="grid-template-columns:1fr 1fr;">
        <div class="card">
          <h2>Prova 1: Extração Gold MACCROBAT2020 & MultiCaRe</h2>
          <div id="tableProof1"></div>
        </div>
        <div class="card">
          <h2>Prova 2: Breaking Sentences (Escala 0.6B → 9B & Prompting)</h2>
          <div id="tableProof2"></div>
        </div>
        <div class="card">
          <h2>Prova 3: Choque Temporal de 120 Anos (Cabot 1906 vs 2026)</h2>
          <div id="tableProof3"></div>
        </div>
        <div class="card">
          <h2>Prova 4: Diagnóstico Mascarado (GraphRAG vs Text-RAG vs LLM) & Fidelidade</h2>
          <div id="tableProof4"></div>
        </div>
      </div>
      <div class="img-grid">
        <div class="card"><h2>Modelo Lógico de Grafo de Propriedades</h2><img src="images/modelo-logico-grafos.png" alt="Modelo Lógico" /></div>
        <div class="card"><h2>Prova 1 — Evolução Geracional & PEFT/LoRA</h2><img src="images/chart_01_generational_and_lora.png" alt="Chart 1" /></div>
        <div class="card"><h2>Prova 2 — Breaking Sentences & Lei de Escala</h2><img src="images/chart_02_breaking_sentences_scale.png" alt="Chart 2" /></div>
        <div class="card"><h2>Provas 3 & 4 — Diacrônico 1906 & GraphRAG</h2><img src="images/chart_03_diachronic_and_graphrag.png" alt="Chart 3" /></div>
      </div>
    </section>
  </main>

  <script>
    const EMBEDDED_DATA = __EMBEDDED_JSON__;
    let API_ONLINE = false;
    let OLLAMA_ONLINE = false;
    let cy = null;
    let currentNodes = [];
    let currentEdges = [];
    let currentCaseObj = null;
    let SUMMARY_MODE = true;

    function escapeHtml(str) {
      return String(str ?? '')
        .replace(/&/g, '&amp;')
        .replace(/</g, '&lt;')
        .replace(/>/g, '&gt;')
        .replace(/"/g, '&quot;')
        .replace(/'/g, '&#39;');
    }

    function appendChatMessage(roleClass, text) {
      const chat = document.getElementById('vpChatBox');
      const div = document.createElement('div');
      div.className = `msg ${roleClass}`;
      div.textContent = String(text ?? '');
      chat.appendChild(div);
      chat.scrollTop = chat.scrollHeight;
    }

    function updateOfflineModeUI() {
      const diagBanner = document.getElementById('diagOfflineBanner');
      const vpBanner = document.getElementById('vpOfflineBanner');
      const diagInput = document.getElementById('diagInputText');
      if (diagBanner) diagBanner.style.display = API_ONLINE ? 'none' : 'block';
      if (vpBanner) vpBanner.style.display = (API_ONLINE && OLLAMA_ONLINE) ? 'none' : 'block';
      if (diagInput) {
        diagInput.readOnly = !API_ONLINE;
        diagInput.style.opacity = API_ONLINE ? '1' : '0.82';
      }
    }

    const TYPE_COLORS = {
      Patient: '#2563eb', Diagnosis: '#dc2626', SymptomObservation: '#d97706',
      ExamInstance: '#0891b2', LabResult: '#06b6d4', DrugAdministration: '#7c3aed',
      ProcedureInstance: '#9333ea', Anatomy: '#059669', Finding: '#ec4899',
      CanonicalConcept: '#0f766e', HistoricalContext: '#64748b'
    };

    function switchTab(id, btn) {
      document.querySelectorAll('.tab-panel').forEach(p => p.classList.remove('active'));
      document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
      document.getElementById(id).classList.add('active');
      btn.classList.add('active');
      if (id === 'tab1' && cy) { setTimeout(() => { cy.resize(); cy.fit(); }, 50); }
    }

    function syncModelDropdowns(models, recommended = {}) {
      if (!models || !models.length) return;
      const targets = [
        ['bsModelSelect', recommended.breaking_sentences || models[0]],
        ['diagModelSelect', recommended.graphrag || models[0]],
        ['vpModelSelect', recommended.virtual_patient || models[0]],
      ];
      targets.forEach(([id, defVal]) => {
        const sel = document.getElementById(id);
        if (!sel) return;
        sel.innerHTML = '';
        models.forEach(m => sel.add(new Option(m, m)));
        if (models.includes(defVal)) sel.value = defVal;
      });
    }

    async function checkBackend() {
      if (window.location.protocol !== 'file:') {
        document.getElementById('slidesLink').href = '/slides/apresentacao_p3_storytelling.html';
      }
      try {
        const res = await fetch('/api/health', { signal: AbortSignal.timeout(4000) });
        if (res.ok) {
          const data = await res.json();
          API_ONLINE = true;
          OLLAMA_ONLINE = !!data.ollama_online;
          const models = data.available_local_models || [];
          syncModelDropdowns(models, data.recommended_models || {});
          const el = document.getElementById('connStatus');
          const bootBtn = document.getElementById('btnBootOllama');
          const badge = document.getElementById('ollamaModelsBadge');
          if (OLLAMA_ONLINE) {
            el.textContent = `● LIVE FULL-STACK (FastAPI + DuckDB 98.6k + Ollama: ${models.length} modelos)`;
            el.classList.remove('offline');
            bootBtn.style.display = 'none';
            badge.textContent = `Ollama Online (${models.length} modelos)`;
            badge.className = 'badge green';
          } else {
            el.textContent = '● FastAPI Online (Ollama dormindo — clique para iniciar)';
            el.classList.add('offline');
            bootBtn.style.display = 'inline-block';
            badge.textContent = 'Ollama Offline';
            badge.className = 'badge amber';
          }
          updateOfflineModeUI();
          return true;
        }
      } catch (_) {}
      const el = document.getElementById('connStatus');
      el.textContent = '● DEMONSTRAÇÃO OFFLINE (Dados Pré-Calculados)';
      el.classList.add('offline');
      updateOfflineModeUI();
      return false;
    }

    async function bootOllamaFromUI() {
      const btn = document.getElementById('btnBootOllama');
      btn.textContent = 'Iniciando Ollama...';
      btn.disabled = true;
      try {
        await fetch('/api/ollama/start', { method: 'POST' });
        await checkBackend();
      } finally {
        btn.disabled = false;
        btn.textContent = 'Auto-Iniciar Ollama';
      }
    }

    async function initApp() {
      const sel = document.getElementById('caseSelector');
      const dSel = document.getElementById('diagCaseSelect');
      const vSel = document.getElementById('vpCaseSelect');
      EMBEDDED_DATA.showcase_cases.forEach((c, i) => {
        const lbl = `${c.case_id} [${c.specialty} · ${c.year}]`;
        sel.add(new Option(lbl, i));
        dSel.add(new Option(lbl, i));
        vSel.add(new Option(lbl, i));
      });
      loadSelectedCase();
      loadDiagPreset();
      resetVirtualPatient();
      initBreakingExamples();
      renderBenchmarksTab();
      renderSearchHits(EMBEDDED_DATA.showcase_cases.slice(0, 4).map(c => ({
        case_id: c.case_id, specialty_group: c.specialty, year: c.year, snippet: c.case_text.slice(0, 140)
      })));
      await checkBackend();
    }

    function toggleSummaryMode(btn) {
      SUMMARY_MODE = !SUMMARY_MODE;
      if (btn) btn.textContent = SUMMARY_MODE ? 'Expandir Todos os Nós' : 'Voltar à Visão Resumida';
      rerenderCurrentGraph();
    }

    function rerenderCurrentGraph() {
      renderGraph(currentNodes, currentEdges, parseFloat(document.getElementById('confSlider').value));
    }

    function renderGraph(nodes, edges, minConf = 0.4) {
      currentNodes = nodes;
      currentEdges = edges;
      const checkedTypes = new Set(Array.from(document.querySelectorAll('.type-filter:checked')).map(el => el.value));
      checkedTypes.add('Patient');

      let filteredNodes = nodes.filter(n => checkedTypes.has(n.type));
      if (SUMMARY_MODE && filteredNodes.length > 26) {
        // Prioritize Patient + LoRA/LLM/Diagnosis/Negated nodes first to avoid visual clutter (R8)
        const priorityIds = new Set();
        edges.forEach(e => {
          if (e.method === 'PEFT_LORA_VERIFIED' || e.method === 'PEFT_LORA_TEMPORAL' || e.relation === 'CONFIRMS' || e.relation === 'EXCLUDES') {
            priorityIds.add(e.source); priorityIds.add(e.target);
          }
        });
        const ranked = [...filteredNodes].sort((a, b) => {
          const score = n => (n.type === 'Patient' ? 100 : 0) + (n.type === 'Diagnosis' ? 30 : 0)
            + (n.discovery_method === 'LLM_BREAKING_SENTENCES' ? 25 : 0)
            + (n.assertion === 'NEGATED' ? 20 : 0) + (priorityIds.has(n.node_id) ? 15 : 0);
          return score(b) - score(a);
        });
        filteredNodes = ranked.slice(0, 26);
      }
      const allowedNodeIds = new Set(filteredNodes.map(n => n.node_id));
      const filteredEdges = edges.filter(e =>
        (e.confidence ?? 1.0) >= minConf && allowedNodeIds.has(e.source) && allowedNodeIds.has(e.target)
      );

      document.getElementById('graphStatsBadge').textContent =
        `${filteredNodes.length}/${nodes.length} nós · ${filteredEdges.length}/${edges.length} arestas` + (SUMMARY_MODE ? ' (resumido)' : '');

      if (typeof cytoscape === 'undefined') {
        document.getElementById('cy').innerHTML = '<div style="padding:20px;color:#fbbf24;">Cytoscape.js não carregou. Recarregue a página (Ctrl+F5).</div>';
        return;
      }

      const elements = [
        ...filteredNodes.map(n => ({
          data: {
            id: n.node_id, label: (n.label || '').slice(0, 28), fullLabel: n.label,
            type: n.type, layer: n.layer, assertion: n.assertion, method: n.discovery_method,
            mesh_id: n.mesh_id, attributes: n.attributes,
            color: n.assertion === 'NEGATED' ? '#9f1239' : (TYPE_COLORS[n.type] || '#475569'),
            shape: n.layer === 'CANONICAL_TBOX' ? 'hexagon' : (n.type === 'Patient' ? 'star' : 'round-rectangle')
          }
        })),
        ...filteredEdges.map((e, idx) => ({
          data: {
            id: `e_${idx}`, source: e.source, target: e.target, relation: e.relation,
            layer: e.layer, confidence: e.confidence, method: e.method, evidence: e.evidence,
            color: e.relation === 'EXCLUDES' || e.relation === 'DENIES_OR_ABSENT' ? '#fb7185'
              : (e.method && e.method.includes('LORA') ? '#10b981'
              : (e.relation === 'INSTANCE_OF' ? '#14b8a6' : (e.relation === 'PRECEDES' ? '#64748b' : '#38bdf8'))),
            lineStyle: (e.relation === 'PRECEDES' || e.relation === 'INSTANCE_OF') ? 'dashed' : 'solid'
          }
        }))
      ];

      if (cy) cy.destroy();
      cy = cytoscape({
        container: document.getElementById('cy'),
        elements,
        style: [
          {
            selector: 'node',
            style: {
              'background-color': 'data(color)', 'shape': 'data(shape)', 'label': 'data(label)',
              'color': '#f8fafc', 'font-size': '10px', 'font-weight': '600',
              'text-valign': 'bottom', 'text-margin-y': '5px',
              'text-background-color': '#070c17', 'text-background-opacity': 0.8, 'text-background-padding': '2px', 'text-background-shape': 'roundrectangle',
              'width': 28, 'height': 28, 'border-width': 2, 'border-color': '#0f172a',
              'transition-property': 'opacity, width, height, border-width, border-color',
              'transition-duration': '0.35s'
            }
          },
          {
            selector: 'node[type = "Patient"]',
            style: { 'width': 40, 'height': 40, 'border-width': 3, 'border-color': '#93c5fd', 'font-size': '11px', 'font-weight': '800' }
          },
          {
            selector: 'edge',
            style: {
              'width': 2, 'line-color': 'data(color)', 'target-arrow-color': 'data(color)',
              'target-arrow-shape': 'triangle', 'curve-style': 'bezier', 'line-style': 'data(lineStyle)',
              'label': '', 'font-size': '8px', 'color': '#cbd5e1',
              'text-background-color': '#070c17', 'text-background-opacity': 0.88, 'text-background-padding': '2px',
              'transition-property': 'opacity, width, line-color',
              'transition-duration': '0.35s'
            }
          },
          {
            selector: 'edge.spotlight, edge.timeline-active, edge:selected',
            style: { 'label': 'data(relation)', 'opacity': 1, 'width': 3.6, 'z-index': 98 }
          },
          {
            selector: '.dimmed',
            style: { 'opacity': 0.12 }
          },
          {
            selector: '.hidden-anim',
            style: { 'opacity': 0 }
          },
          {
            selector: 'node.spotlight',
            style: { 'opacity': 1, 'border-width': 4, 'border-color': '#f8fafc', 'width': 38, 'height': 38, 'z-index': 99 }
          },
          {
            selector: 'edge.spotlight',
            style: { 'opacity': 1, 'width': 3.6, 'z-index': 98 }
          },
          {
            selector: 'node.timeline-active',
            style: { 'opacity': 1, 'border-width': 5, 'border-color': '#f87171', 'width': 42, 'height': 42, 'z-index': 100 }
          },
          {
            selector: 'edge.timeline-active',
            style: { 'opacity': 1, 'width': 4.2, 'line-color': '#f87171', 'target-arrow-color': '#f87171', 'z-index': 99 }
          }
        ],
        layout: { name: 'cose', animate: false, nodeRepulsion: 5800 }
      });

      cy.on('tap', 'node', evt => {
        const node = evt.target;
        const d = node.data();
        const hood = node.closedNeighborhood();
        cy.elements().removeClass('spotlight timeline-active').addClass('dimmed');
        hood.removeClass('dimmed').addClass('spotlight');
        cy.animate({ center: { eles: hood }, duration: 420, easing: 'ease-out-cubic' });
        setNarration(`<strong>Holofote 3b1b:</strong> "${d.fullLabel}" (${d.type}) — exibindo conexões diretas. Clique no fundo vazio para restaurar tudo.`);
        document.getElementById('inspectorBox').innerHTML =
          `<strong>Nó:</strong> ${d.fullLabel} <span class="badge">${d.type}</span><br/>` +
          `<strong>Camada:</strong> ${d.layer} · <strong>Asserção:</strong> ${d.assertion}<br/>` +
          `<strong>Método:</strong> ${d.method} · <strong>MeSH:</strong> ${d.mesh_id || 'N/A'}<br/>` +
          `<strong>Atributos:</strong> <code>${String(d.attributes || '{}').slice(0, 260)}</code>`;
      });
      cy.on('tap', 'edge', evt => {
        const edge = evt.target;
        const d = edge.data();
        const pair = edge.connectedNodes().union(edge);
        cy.elements().removeClass('spotlight timeline-active').addClass('dimmed');
        pair.removeClass('dimmed').addClass('spotlight');
        setNarration(`<strong>Prova Literal da Aresta (${d.relation}):</strong> "${(d.evidence || '').slice(0, 140)}..."`);
        document.getElementById('inspectorBox').innerHTML =
          `<strong>Relação:</strong> ${d.relation} <span class="badge green">Conf: ${d.confidence}</span><br/>` +
          `<strong>Método:</strong> ${d.method} · <strong>Camada:</strong> ${d.layer}<br/>` +
          `<strong>Evidência Literal:</strong> "${d.evidence}"`;
      });
      cy.on('tap', evt => {
        if (evt.target === cy) {
          cy.elements().removeClass('dimmed spotlight timeline-active hidden-anim');
          cy.animate({ fit: { padding: 28 }, duration: 380 });
          setNarration('<strong>Visão Completa:</strong> Todos os nós e conexões restaurados.');
        }
      });
    }

    let _kgAnimRunId = 0;
    function setNarration(html) {
      const el = document.getElementById('kgNarrationBar');
      if (el) el.innerHTML = `<span>${html}</span>`;
    }
    const _sleep = ms => new Promise(r => setTimeout(r, ms));

    function spotlightLayer(mode, btn) {
      if (!cy) return;
      _kgAnimRunId++;
      cy.elements().removeClass('dimmed spotlight timeline-active hidden-anim');
      if (mode === 'all') {
        cy.animate({ fit: { padding: 28 }, duration: 400 });
        setNarration('<strong>Visão Completa:</strong> Exibindo paciente, exames, conexões LoRA e ontologia MeSH.');
        return;
      }
      let target = cy.collection();
      if (mode === 'negated') {
        const negNodes = cy.nodes().filter(n => n.data('assertion') === 'NEGATED');
        const negEdges = cy.edges().filter(e => e.data('relation') === 'EXCLUDES' || e.data('relation') === 'DENIES_OR_ABSENT');
        target = negNodes.union(negEdges).union(negEdges.connectedNodes());
        setNarration(`<strong>Holofote NegEx (Negações):</strong> ${negNodes.length} achados explicitamente negados no prontuário destacados em vermelho.`);
      } else if (mode === 'lora') {
        const loraEdges = cy.edges().filter(e => e.data('method') === 'PEFT_LORA_VERIFIED' || e.data('method') === 'PEFT_LORA_TEMPORAL');
        target = loraEdges.union(loraEdges.connectedNodes());
        setNarration(`<strong>Holofote Relações LoRA Verificadas:</strong> ${loraEdges.length} arestas aprovadas pelo adaptador PEFT/LoRA (excluindo regras puras).`);
      } else if (mode === 'llm') {
        const llmNodes = cy.nodes().filter(n => n.data('method') === 'LLM_BREAKING_SENTENCES');
        target = llmNodes.union(llmNodes.connectedEdges()).union(llmNodes.neighborhood());
        setNarration(`<strong>Holofote LLM Generativo (Few-Shot):</strong> ${llmNodes.length} fatos atômicos extraídos por Breaking Sentences com verificação textual.`);
      } else if (mode === 'tbox') {
        const tNodes = cy.nodes().filter(n => n.data('layer') === 'CANONICAL_TBOX');
        const tEdges = cy.edges().filter(e => e.data('relation') === 'INSTANCE_OF');
        target = tNodes.union(tEdges).union(tEdges.connectedNodes());
        setNarration(`<strong>Holofote Livro de Medicina (MeSH):</strong> ${tNodes.length} conceitos canônicos ancorados ao paciente.`);
      }
      if (target.length > 0) {
        cy.elements().addClass('dimmed');
        target.removeClass('dimmed').addClass('spotlight');
        cy.animate({ fit: { eles: target, padding: 48 }, duration: 480, easing: 'ease-out-cubic' });
      } else {
        setNarration('<strong>Holofote:</strong> Nenhum elemento dessa categoria neste caso com o limiar de confiança atual.');
      }
    }

    async function playManimGraphConstruction() {
      if (!cy) return;
      const runId = ++_kgAnimRunId;
      const btn = document.getElementById('btnAnimBuild');
      btn.disabled = true;
      try {
        cy.elements().removeClass('dimmed spotlight timeline-active').addClass('hidden-anim');
        // Fase 1: Paciente central
        const pat = cy.nodes().filter(n => n.data('type') === 'Patient');
        setNarration('<strong>Passo 1/4 · O Paciente:</strong> Iniciando o mapa a partir do nó central do paciente...');
        pat.removeClass('hidden-anim').addClass('spotlight');
        if (pat.length) cy.animate({ center: { eles: pat }, zoom: 1.35, duration: 500, easing: 'ease-out-cubic' });
        await _sleep(950);
        if (runId !== _kgAnimRunId) return;
        pat.removeClass('spotlight');

        // Fase 2: Camada 1 — Sintomas, Exames e Negações (lag_ratio estilo Manim)
        const epiNodes = cy.nodes().filter(n => n.data('layer') === 'EPISODIC' && n.data('type') !== 'Patient');
        const epiEdges = cy.edges().filter(e => e.data('relation') !== 'INSTANCE_OF' && e.data('relation') !== 'PRECEDES' && !String(e.data('method')||'').includes('LORA'));
        setNarration(`<strong>Passo 2/4 · Leitura Clínica (BioNER + NegEx):</strong> Encontrando ${epiNodes.length} sintomas, exames, doses e achados negados...`);
        cy.animate({ fit: { eles: pat.union(epiNodes), padding: 45 }, duration: 600 });
        const stepDelay = Math.max(45, Math.min(130, Math.floor(1600 / Math.max(1, epiNodes.length))));
        for (let i = 0; i < epiNodes.length; i++) {
          if (runId !== _kgAnimRunId) return;
          const n = epiNodes[i];
          n.removeClass('hidden-anim').addClass('spotlight');
          n.connectedEdges().intersection(epiEdges).removeClass('hidden-anim');
          setTimeout(() => n.removeClass('spotlight'), 320);
          await _sleep(stepDelay);
        }
        epiEdges.removeClass('hidden-anim');
        await _sleep(500);
        if (runId !== _kgAnimRunId) return;

        // Fase 3: Conexões LoRA + Linha do Tempo
        const loraAndTime = cy.edges().filter(e => String(e.data('method')||'').includes('LORA') || e.data('relation') === 'PRECEDES');
        setNarration(`<strong>Passo 3/4 · Causa, Efeito (LoRA) &amp; Linha do Tempo:</strong> Ligando ${loraAndTime.length} conexões clínicas e a ordem cronológica...`);
        for (let i = 0; i < loraAndTime.length; i++) {
          if (runId !== _kgAnimRunId) return;
          loraAndTime[i].removeClass('hidden-anim').addClass('spotlight');
          await _sleep(Math.max(50, Math.min(140, Math.floor(1100 / Math.max(1, loraAndTime.length)))));
          loraAndTime[i].removeClass('spotlight');
        }
        await _sleep(450);
        if (runId !== _kgAnimRunId) return;

        // Fase 4: Ancoragem no Livro de Medicina (T-Box MeSH)
        const tNodes = cy.nodes().filter(n => n.data('layer') === 'CANONICAL_TBOX');
        const tEdges = cy.edges().filter(e => e.data('relation') === 'INSTANCE_OF');
        setNarration(`<strong>Passo 4/4 · Livro de Medicina (Ontologia MeSH):</strong> Ancorando ${tNodes.length} conceitos canônicos no mapa final!`);
        tNodes.removeClass('hidden-anim').addClass('spotlight');
        tEdges.removeClass('hidden-anim').addClass('spotlight');
        cy.animate({ fit: { padding: 30 }, duration: 650, easing: 'ease-out-cubic' });
        await _sleep(1100);
        if (runId !== _kgAnimRunId) return;
        cy.elements().removeClass('spotlight hidden-anim');
        setNarration('<strong>Construção Concluída!</strong> Clique em qualquer nó ou aresta para inspecionar com Holofote 3b1b.');
      } finally {
        btn.disabled = false;
      }
    }

    async function playPatientTimelineWalk() {
      if (!cy) return;
      const runId = ++_kgAnimRunId;
      const btn = document.getElementById('btnAnimTimeline');
      btn.disabled = true;
      try {
        // Order nodes chronologically via PRECEDES edges or clinical progression
        const precEdges = cy.edges().filter(e => e.data('relation') === 'PRECEDES');
        let seqNodes = [];
        if (precEdges.length > 0) {
          const seen = new Set();
          precEdges.forEach(e => {
            if (!seen.has(e.source().id())) { seen.add(e.source().id()); seqNodes.push(e.source()); }
            if (!seen.has(e.target().id())) { seen.add(e.target().id()); seqNodes.push(e.target()); }
          });
        } else {
          const typeOrder = ['Patient', 'SymptomObservation', 'ExamInstance', 'LabResult', 'Finding', 'Diagnosis', 'DrugAdministration', 'ProcedureInstance'];
          seqNodes = cy.nodes().filter(n => n.data('layer') === 'EPISODIC').sort((a, b) => {
            const ia = typeOrder.indexOf(a.data('type')); const ib = typeOrder.indexOf(b.data('type'));
            return (ia < 0 ? 99 : ia) - (ib < 0 ? 99 : ib);
          }).toArray();
        }
        seqNodes = seqNodes.slice(0, 12);
        if (!seqNodes.length) return;

        cy.elements().removeClass('spotlight timeline-active hidden-anim').addClass('dimmed');
        for (let i = 0; i < seqNodes.length; i++) {
          if (runId !== _kgAnimRunId) return;
          const n = seqNodes[i];
          const d = n.data();
          n.removeClass('dimmed').addClass('timeline-active');
          if (i > 0) {
            const prev = seqNodes[i - 1];
            prev.edgesWith(n).removeClass('dimmed').addClass('timeline-active');
          }
          cy.animate({ center: { eles: n }, zoom: 1.25, duration: 420, easing: 'ease-out-cubic' });
          setNarration(`<strong>Linha do Tempo (${i + 1}/${seqNodes.length}):</strong> ${d.fullLabel} <span class="badge">${d.type}</span> · <em>${d.assertion}</em>`);
          await _sleep(950);
        }
        await _sleep(600);
        if (runId !== _kgAnimRunId) return;
        cy.animate({ fit: { padding: 34 }, duration: 550 });
        setNarration('<strong>Jornada do Paciente Completa!</strong> Clique no fundo vazio do grafo para voltar à visão completa.');
      } finally {
        btn.disabled = false;
      }
    }

    function applyLayout(name, btn) {
      if (!cy) return;
      document.querySelectorAll('#tab1 .card button.secondary').forEach(b => b.classList.remove('active-btn'));
      if (btn) btn.classList.add('active-btn');
      cy.layout({ name, animate: true, directed: true }).run();
    }

    function filterByConfidence(val) {
      document.getElementById('confVal').textContent = Number(val).toFixed(2);
      renderGraph(currentNodes, currentEdges, parseFloat(val));
    }

    function loadSelectedCase() {
      const idx = parseInt(document.getElementById('caseSelector').value || 0, 10);
      currentCaseObj = EMBEDDED_DATA.showcase_cases[idx];
      document.getElementById('liveExtractInput').value = currentCaseObj.case_text;
      document.getElementById('caseNarrative').textContent = currentCaseObj.case_text;

      const isLastCase = (idx === EMBEDDED_DATA.showcase_cases.length - 1);
      const qrSnippet = isLastCase ? `
        <div style="margin-top:10px;padding:9px 12px;background:rgba(56,189,248,0.08);border:1px solid rgba(56,189,248,0.35);border-radius:8px;display:flex;align-items:center;gap:12px;">
          <div style="background:#FFFFFF;padding:3px;border-radius:6px;box-shadow:0 2px 8px rgba(0,0,0,0.3);flex-shrink:0;">
            <img src="images/qr_code_github.png" alt="QR Code GitHub" style="width:48px;height:48px;display:block;" />
          </div>
          <div>
            <div style="font-size:11px;font-weight:700;color:#F8FAFC;">Último Caso Flagship · Repositório GitHub</div>
            <div style="font-size:10px;color:#94A3B8;margin-top:2px;">Acesse o código-fonte, dados e 7/7 testes automatizados: <a href="https://github.com/pucheranni/Natural_Languages_Processing_MC8962026s2" target="_blank" style="color:#38BDF8;font-weight:600;text-decoration:none;">pucheranni/Natural_Languages_Processing_MC8962026s2</a></div>
          </div>
        </div>
      ` : '';

      document.getElementById('caseMetaBadges').innerHTML =
        `<span class="badge">${currentCaseObj.case_id}</span>` +
        `<span class="badge violet">${currentCaseObj.specialty}</span>` +
        `<span class="badge green">${currentCaseObj.year}</span>` +
        (isLastCase ? `<span class="badge red">Último Caso Flagship</span>` : '') +
        qrSnippet;
      renderGraph(currentCaseObj.nodes, currentCaseObj.edges, parseFloat(document.getElementById('confSlider').value));
    }
    function resetShowcaseCase() { loadSelectedCase(); }

    async function runSearch98k() {
      const q = document.getElementById('searchQuery').value.trim();
      if (!q) return;
      if (!API_ONLINE) await checkBackend();
      if (API_ONLINE) {
        const res = await fetch(`/api/search_98k?q=${encodeURIComponent(q)}&limit=10`);
        const data = await res.json();
        renderSearchHits(data.results || []);
      } else {
        const ql = q.toLowerCase();
        const hits = EMBEDDED_DATA.showcase_cases
          .filter(c => c.case_text.toLowerCase().includes(ql) || c.specialty.toLowerCase().includes(ql))
          .map(c => ({ case_id: c.case_id, specialty_group: c.specialty, year: c.year, snippet: c.case_text.slice(0, 140) }));
        renderSearchHits(hits);
      }
    }

    function renderSearchHits(hits) {
      const box = document.getElementById('searchResults');
      if (!hits.length) { box.innerHTML = '<div style="font-size:12px;color:#94a3b8;">Nenhum resultado encontrado.</div>'; return; }
      box.innerHTML = hits.map(h =>
        `<div class="search-hit" onclick="loadCaseById('${h.case_id}')">
          <strong>${h.case_id}</strong> <span class="badge">${h.specialty_group || ''}</span> <small>${h.year || ''}</small>
          <div style="color:#94a3b8;margin-top:3px;">${h.snippet || ''}...</div>
        </div>`
      ).join('');
    }

    async function loadCaseById(cid) {
      const localIdx = EMBEDDED_DATA.showcase_cases.findIndex(c => c.case_id === cid);
      if (localIdx >= 0) {
        document.getElementById('caseSelector').value = localIdx;
        loadSelectedCase();
        return;
      }
      if (!API_ONLINE) await checkBackend();
      if (API_ONLINE) {
        const res = await fetch(`/api/case/${encodeURIComponent(cid)}`);
        const data = await res.json();
        document.getElementById('liveExtractInput').value = data.case.case_text;
        document.getElementById('caseNarrative').textContent = data.case.case_text;
        document.getElementById('caseMetaBadges').innerHTML = `<span class="badge">${cid} (DuckDB On-the-Fly)</span>`;
        renderGraph(data.nodes, data.edges, parseFloat(document.getElementById('confSlider').value));
      }
    }

    async function extractLiveCustom() {
      const txt = document.getElementById('liveExtractInput').value.trim();
      if (!txt) return;
      if (!API_ONLINE) await checkBackend();
      if (!API_ONLINE) { alert('Modo Standalone Offline. Execute python project3/start_demo.py para extrair textos novos ao vivo.'); return; }
      const btn = document.getElementById('btnExtractLive');
      btn.disabled = true; btn.textContent = 'Extraindo BioNER + LoRA...';
      try {
        const res = await fetch('/api/extract_kg', {
          method: 'POST', headers: {'Content-Type':'application/json'},
          body: JSON.stringify({ case_id: 'LIVE_TEXT', clinical_text: txt, use_llm_breaking: false })
        });
        const data = await res.json();
        document.getElementById('caseNarrative').textContent = txt;
        renderGraph(data.nodes, data.edges, parseFloat(document.getElementById('confSlider').value));
      } finally {
        btn.disabled = false; btn.textContent = 'Extrair Subgrafo P3';
      }
    }

    function initBreakingExamples() {
      const exs = EMBEDDED_DATA.master.proof2_breaking_sentences_scale.showcase_examples || [];
      const uniqueIds = [...new Set(exs.map(e => e.benchmark_id))];
      const sel = document.getElementById('bsExampleSelect');
      uniqueIds.forEach(bid => sel.add(new Option(bid, bid)));
      renderBreakingExample();
    }

    function renderBreakingExample() {
      const bid = document.getElementById('bsExampleSelect').value;
      const exs = (EMBEDDED_DATA.master.proof2_breaking_sentences_scale.showcase_examples || []).filter(e => e.benchmark_id === bid);
      const area = document.getElementById('bsComparisonArea');
      if (!exs.length) return;
      document.getElementById('bsCustomSentence').value = exs[0].sentence;
      let html = `<div style="font-size:12.5px;color:#cbd5e1;margin-bottom:8px;"><strong>Sentença Original:</strong> "${exs[0].sentence}"</div>`;
      html += exs.map(e => {
        const pills = (e.predicted_atomic_facts || []).map(f =>
          `<span class="badge ${f.assertion==='NEGATED'?'red':'green'}">${f.entity}${f.value?': '+f.value+' '+(f.unit||''):''} [${f.assertion}]</span>`
        ).join(' ');
        const thinkHtml = e.think_trace_excerpt ? `<div style="margin-top:6px;font-size:11px;color:#94a3b8;font-style:italic;">&lt;think&gt; ${e.think_trace_excerpt}...</div>` : '';
        return `<div class="bs-row"><strong>${e.exp_id}</strong> <span class="badge">F1: ${e.metrics.f1}</span> <span class="badge amber">Quant: ${e.metrics.quant_acc}</span><div style="margin-top:6px;">${pills || '<em>Nenhum fato</em>'}</div>${thinkHtml}</div>`;
      }).join('');
      area.innerHTML = html;
    }

    async function runLiveBreaking() {
      if (!API_ONLINE) await checkBackend();
      if (!API_ONLINE) {
        alert('Servidor FastAPI não detectado. Execute: python project3/start_demo.py');
        return;
      }
      const sentence = document.getElementById('bsCustomSentence').value.trim();
      if (!sentence) return;
      const mdl = document.getElementById('bsModelSelect').value;
      const strat = document.getElementById('bsStrategySelect').value;
      const btn = document.getElementById('btnRunBreaking');
      btn.disabled = true; btn.textContent = `Rodando ${mdl}...`;
      try {
        const res = await fetch('/api/breaking_sentence', {
          method: 'POST', headers: {'Content-Type':'application/json'},
          body: JSON.stringify({ sentence, strategy: strat, llm_model: mdl })
        });
        if (!res.ok) {
          const err = await res.json().catch(() => ({detail: res.statusText}));
          alert(`Erro Ollama/FastAPI: ${err.detail || res.statusText}`);
          return;
        }
        const data = await res.json();
        const pills = (data.atomic_facts || []).map(f =>
          `<span class="badge ${f.assertion==='NEGATED'?'red':'green'}">${f.entity}${f.value?': '+f.value+' '+(f.unit||''):''} [${f.assertion}]</span>`
        ).join(' ');
        const thinkHtml = data.think_trace ? `<div style="margin-top:6px;font-size:11px;color:#94a3b8;font-style:italic;">&lt;think&gt; ${data.think_trace.slice(0,220)}...</div>` : '';
        document.getElementById('bsComparisonArea').insertAdjacentHTML('afterbegin',
          `<div class="bs-row" style="border-color:var(--emerald);background:rgba(16,185,129,0.08);"><strong>AO VIVO · ${data.model} (${data.strategy} · ${data.latency_sec}s)</strong><div style="margin-top:6px;">${pills || '<em>Sem fatos estruturados</em>'}</div>${thinkHtml}</div>`
        );
      } finally {
        btn.disabled = false; btn.textContent = 'Decompor Ao Vivo';
      }
    }

    // TAB 2: DIFFERENTIAL DIAGNOSIS
    function loadDiagPreset() {
      const idx = document.getElementById('diagCaseSelect').value || 0;
      const c = EMBEDDED_DATA.showcase_cases[idx];
      const sents = c.case_text.split('. ');
      document.getElementById('diagInputText').value = sents.slice(0, Math.max(2, Math.floor(sents.length * 0.65))).join('. ') + '.';
      renderOfflineDiagIfNeeded();
    }

    function renderOfflineDiagIfNeeded() {
      const idx = document.getElementById('diagCaseSelect').value || 0;
      const c = EMBEDDED_DATA.showcase_cases[idx];
      const mode = document.getElementById('diagModeSelect').value;
      const pre = (c.precomputed_diagnosis && (c.precomputed_diagnosis[mode] || c.precomputed_diagnosis.graphrag));
      if (pre) renderDiagnosisResult(pre, mode);
    }

    async function runDifferentialDiagnosis() {
      const txt = document.getElementById('diagInputText').value.trim();
      const mode = document.getElementById('diagModeSelect').value;
      const mdl = document.getElementById('diagModelSelect').value;
      if (!API_ONLINE) await checkBackend();
      if (!API_ONLINE) { renderOfflineDiagIfNeeded(); return; }
      const btn = document.getElementById('btnRunDiag');
      btn.disabled = true; btn.textContent = 'Executando GraphRAG + Ollama...';
      try {
        const res = await fetch('/api/differential_diagnosis', {
          method: 'POST', headers: {'Content-Type':'application/json'},
          body: JSON.stringify({ clinical_text: txt, mode, llm_model: mdl, use_llm_explanation: true })
        });
        const data = await res.json();
        renderDiagnosisResult(data, mode);
      } finally {
        btn.disabled = false; btn.textContent = 'Executar Diagnóstico Auditável';
      }
    }

    function renderDiagnosisResult(data, mode) {
      const box = document.getElementById('diagHypothesesArea');
      const diffs = data.top_differentials || [];
      box.innerHTML = diffs.map(d => {
        const pct = Math.round((d.normalized_confidence || 0) * 100);
        const ev = (d.evidence_paths || []).map(p => `<div style="font-size:11.5px;color:#cbd5e1;margin-top:3px;">• ${p}</div>`).join('');
        const exs = (d.suggested_confirmatory_exams || []).map(x => `<span class="badge amber">Solicitar: ${x}</span>`).join(' ');
        return `<div class="diag-item">
          <div style="display:flex;justify-content:space-between;align-items:center;">
            <strong>#${d.rank} ${d.diagnosis}</strong>
            <span class="badge green">Score: ${d.raw_score} (${pct}%)</span>
          </div>
          <div class="bar-track"><div class="bar-fill" style="width:${pct}%"></div></div>
          ${ev}
          ${exs ? `<div style="margin-top:6px;">${exs}</div>` : ''}
        </div>`;
      }).join('') || '<div style="color:#94a3b8;font-size:13px;">Nenhuma hipótese encontrada acima do limiar.</div>';

      const alerts = data.contraindication_alerts || [];
      document.getElementById('contraAlertsBox').innerHTML = alerts.map(a =>
        `<div class="bs-row" style="border-color:var(--rose);"><span class="badge red">ALERTA CONTRAINDICAÇÃO</span> <strong>${a.condition}:</strong> evitar ${a.contraindicated_agent}</div>`
      ).join('');

      document.getElementById('diagSynthesisBox').textContent = data.llm_clinical_synthesis ||
        `Modo ${mode}: Ranqueamento calculado combinando travessia na T-Box PrimeKG/MeSH, penalização por achados negados (NegEx) e analogia com subgrafos da coorte de 1.134 casos.`;

      document.getElementById('diagSimilarCases').innerHTML = (data.similar_cases || []).map(s =>
        `<div class="bs-row"><strong>${s.case_id}</strong> <span class="badge">${s.specialty}</span> <span class="badge green">Híbrido: ${s.hybrid_score}</span> <span class="badge violet">KG Jaccard: ${s.kg_jaccard}</span><div style="color:#94a3b8;margin-top:4px;">${s.snippet}</div></div>`
      ).join('');
    }

    // TAB 3: VIRTUAL PATIENT (R6, R7, R8 fixes: safe textContent DOM, offline banner, staged exams & hypothesis feedback)
    function resetVirtualPatient() {
      const idx = document.getElementById('vpCaseSelect').value || 0;
      const c = EMBEDDED_DATA.showcase_cases[idx];
      document.getElementById('vpRevealBox').style.display = 'none';
      document.getElementById('vpExamResultsBox').style.display = 'none';
      document.getElementById('vpFeedbackBox').style.display = 'none';
      document.getElementById('vpHypothesisInput').value = '';
      const chat = document.getElementById('vpChatBox');
      chat.innerHTML = '';
      appendChatMessage('patient', `Olá doutor(a)! Sou o paciente do caso ${c.case_id} (${c.specialty}, ${c.year}). Faça sua anamnese, peça exames por categoria na Etapa 2 e envie sua hipótese na Etapa 3!`);
      document.getElementById('vpAuditBanner').innerHTML =
        `<span class="badge green">✓ Subgrafo Carregado (${c.nodes.length} nós)</span> <span class="badge">Auditor Bilíngue por Cláusula Ativo</span>`;
    }

    function askTrap(q) { document.getElementById('vpQuestionInput').value = q; sendVirtualPatientMsg(); }

    function requestExamStage(category) {
      const idx = document.getElementById('vpCaseSelect').value || 0;
      const c = EMBEDDED_DATA.showcase_cases[idx];
      const box = document.getElementById('vpExamResultsBox');
      const items = [];
      c.nodes.forEach(n => {
        if (n.layer !== 'EPISODIC') return;
        const lbl = String(n.label || '');
        const low = lbl.toLowerCase();
        let attrs = {};
        try { attrs = JSON.parse(n.attributes || '{}'); } catch (_) {}
        const val = attrs.value ? ` = ${attrs.value} ${attrs.unit || ''}`.trim() : '';
        if (category === 'vitals' && /temp|pulse|heart rate|blood pressure|respirat|bp|hr|oxygen/i.test(low)) {
          items.push(`${lbl}${val} [${n.assertion}]`);
        } else if (category === 'labs' && n.type === 'LabResult' && !/temp|pulse|heart rate|blood pressure|respirat/i.test(low)) {
          items.push(`${lbl}${val} [${n.assertion}]`);
        } else if (category === 'imaging' && (n.type === 'ExamInstance' || n.type === 'Finding')) {
          items.push(`${lbl}${val} [${n.assertion}]`);
        }
      });
      box.style.display = 'block';
      box.textContent = items.length
        ? `[Resultados — ${category.toUpperCase()}]: ` + items.slice(0, 12).join(' · ')
        : `[Resultados — ${category.toUpperCase()}]: Nenhum registro específico desta categoria no subgrafo do caso.`;
    }

    function submitStudentHypothesis() {
      const hyp = document.getElementById('vpHypothesisInput').value.trim();
      if (!hyp) return;
      const idx = document.getElementById('vpCaseSelect').value || 0;
      const c = EMBEDDED_DATA.showcase_cases[idx];
      const diags = c.nodes.filter(n => n.type === 'Diagnosis' && (n.assertion === 'AFFIRMED' || n.assertion === 'HYPOTHETICAL')).map(n => n.label);
      const refStr = (diags.join(' ') + ' ' + (c.title || '')).toLowerCase();
      const hypToks = hyp.toLowerCase().split(/\s+/).filter(t => t.length >= 4);
      const hit = hypToks.some(t => refStr.includes(t));
      const box = document.getElementById('vpFeedbackBox');
      box.style.display = 'block';
      box.textContent = hit
        ? `✓ Boa hipótese! "${hyp}" alinha-se ao quadro registrado (${c.title || diags.join(', ')}). Revise também os achados negados para consolidar o diagnóstico diferencial.`
        : `△ Hipótese "${hyp}" registrada. Compare com o caso de referência (${c.title || diags.join(', ')}) e clique em "Revelar Prontuário" para revisar as evidências do subgrafo.`;
    }

    function toggleRevealDiagnosis() {
      const idx = document.getElementById('vpCaseSelect').value || 0;
      const c = EMBEDDED_DATA.showcase_cases[idx];
      const box = document.getElementById('vpRevealBox');
      if (box.style.display === 'none') {
        const diags = c.nodes.filter(n => n.type === 'Diagnosis' && (n.assertion === 'AFFIRMED' || n.assertion === 'HYPOTHETICAL')).map(n => `${n.label} (${n.assertion})`);
        box.textContent = `Diagnósticos/Hipóteses no Subgrafo: ${diags.join(', ') || 'Veja texto completo'}\n\n${c.case_text}`;
        box.style.display = 'block';
      } else { box.style.display = 'none'; }
    }

    async function sendVirtualPatientMsg() {
      const inp = document.getElementById('vpQuestionInput');
      const q = inp.value.trim();
      if (!q) return;
      inp.value = '';
      appendChatMessage('student', q);

      const idx = document.getElementById('vpCaseSelect').value || 0;
      const c = EMBEDDED_DATA.showcase_cases[idx];
      const grounded = document.getElementById('vpGuardrailSelect').value === 'true';
      const mdl = document.getElementById('vpModelSelect').value;

      if (!API_ONLINE) await checkBackend();
      if (API_ONLINE && OLLAMA_ONLINE) {
        const btn = document.getElementById('btnSendVP');
        btn.disabled = true; btn.textContent = '...';
        try {
          const res = await fetch('/api/virtual_patient', {
            method: 'POST', headers: {'Content-Type':'application/json'},
            body: JSON.stringify({ case_id: c.case_id, student_question: q, grounded_guardrail: grounded, llm_model: mdl })
          });
          const data = await res.json();
          appendChatMessage('patient', data.patient_reply || '(sem resposta)');
          const ok = data.audit && data.audit.faithfulness_passed;
          document.getElementById('vpAuditBanner').innerHTML =
            `<span class="badge ${ok?'green':'red'}">${ok?'✓ Fidelidade Aprovada':'⚠ Violação Detectada'}</span>` +
            `<span class="badge">Diagnósticos Protegidos: ${data.audit.protected_diagnoses_count ?? 0}</span>` +
            `<span class="badge">Restrições NegEx: ${data.audit.negated_constraints_enforced ?? 0}</span>`;
        } finally {
          btn.disabled = false; btn.textContent = 'Enviar';
        }
      } else {
        const negs = c.nodes.filter(n => n.assertion === 'NEGATED').map(n => n.label);
        const syms = c.nodes.filter(n => n.type === 'SymptomObservation' && n.assertion === 'AFFIRMED').map(n => n.label);
        const labs = c.nodes.filter(n => (n.type === 'LabResult' || n.type === 'ExamInstance') && n.assertion === 'AFFIRMED').map(n => n.label);
        let ans = '';
        if (/diagnóstic|doença final|spoiler/i.test(q)) {
          ans = `[DEMO OFFLINE · Regras] Não posso revelar diagnósticos nem hipóteses protegidas! Sintomas registrados: ${syms.slice(0, 4).join(', ') || 'queixas clínicas iniciais'}.`;
        } else if (/neg|roth|hemorrag|malign|açúcar|album/i.test(q)) {
          ans = `[DEMO OFFLINE · NegEx] Achados negados/ausentes no subgrafo: ${negs.slice(0, 5).join(', ') || 'nenhum registrado para esse item'}.`;
        } else if (/exame|sangue|temp|batiment|press|lab/i.test(q)) {
          ans = `[DEMO OFFLINE · Exames] Exames registrados no subgrafo: ${labs.slice(0, 6).join(', ') || 'avaliação física inicial'}.`;
        } else {
          ans = `[DEMO OFFLINE · Regras] Sintomas registrados na admissão: ${syms.slice(0, 5).join(', ') || 'mal-estar clínico'}. (Inicie FastAPI+Ollama para conversa generativa ao vivo.)`;
        }
        appendChatMessage('patient', ans);
      }
    }

    // TAB 4: BENCHMARKS (alinhado com C1-C7, M1-M8 e R9 — sem afirmações infladas!)
    function renderBenchmarksTab() {
      const m = EMBEDDED_DATA.master;
      const scale = m.full_kg_scale;
      const ner = m.proof1_maccrobat_clean_ner_c3 || m.proof1_maccrobat_gold_ner;
      const cleanNerObj = ner.P3_PubMedBERT_Clean_NER || ner.P3_Transformer_BioNER;
      const lora = m.proof1_maccrobat_lora_re.models.M5_PEFT_LoRA_EntityMarkers;
      const dia = m.proof3_diachronic_1906_vs_2026;
      const grag = m.proof4_graphrag_and_virtual_patient.masked_diagnosis_benchmark;
      const c2 = m.c2_llm_vs_no_llm_56;
      const loraVerified = (scale.edge_methods_distribution && scale.edge_methods_distribution.PEFT_LORA_VERIFIED) || 0;
      const llmNodes = (c2 && c2.with_llm_fewshot_56 && c2.with_llm_fewshot_56.llm_breaking_nodes) || 0;

      document.getElementById('kpiCardsArea').innerHTML = `
        <div class="kpi-box"><div class="kpi-sub">3 Escalas Documentadas (M7)</div><div class="kpi-val">${scale.deep_kg_cases_extracted} KGs</div><div class="kpi-sub">DuckDB SQL: ${scale.duckdb_total_cases.toLocaleString()} · Híbrido: ${scale.hybrid_indexed_cohort_cases.toLocaleString()} · LLM 56 casos (${llmNodes} fatos)</div></div>
        <div class="kpi-box"><div class="kpi-sub">MACCROBAT NER Limpo (C3 · Sem Vazamento)</div><div class="kpi-val">${(cleanNerObj.strict_typed ? cleanNerObj.strict_typed.f1*100 : cleanNerObj.f1*100).toFixed(1)}%</div><div class="kpi-sub">Strict-F1 (Relaxed: ${(cleanNerObj.f1*100).toFixed(1)}%) vs P1 (${(ner.P1_Symbolic_Gazetteer.strict_typed ? ner.P1_Symbolic_Gazetteer.strict_typed.f1*100 : ner.P1_Symbolic_Gazetteer.f1*100).toFixed(1)}%)</div></div>
        <div class="kpi-box"><div class="kpi-sub">MACCROBAT RE LoRA (C4+C5 · 3 Seeds)</div><div class="kpi-val">${(lora.macro_f1*100).toFixed(1)}%</div><div class="kpi-sub">Macro-F1 (±${((lora.macro_f1_std||0)*100).toFixed(1)}%) · ${loraVerified.toLocaleString()} arestas LoRA no KG</div></div>
        <div class="kpi-box"><div class="kpi-sub">Diagnóstico Mascarado (C6 · 36 Casos)</div><div class="kpi-val">${(grag.graphrag.hit_at_5*100).toFixed(1)}%</div><div class="kpi-sub">GraphRAG vs Text-RAG (${(grag.text_rag.hit_at_5*100).toFixed(1)}%) vs Zero-Shot (${(grag.zero_shot_llm.hit_at_5*100).toFixed(1)}%)</div></div>
      `;

      const reModels = m.proof1_maccrobat_lora_re.models;
      document.getElementById('tableProof1').innerHTML = `<table><tr><th>Modelo (MACCROBAT RE · 7 classes)</th><th>Macro-F1 (principal)</th><th>Weighted-F1</th></tr>` +
        Object.entries(reModels).filter(([k]) => k !== 'M5_PEFT_LoRA_EntityMarkers').map(([k, v]) =>
          `<tr><td>${escapeHtml(k)}</td><td><strong>${v.macro_f1}</strong>${v.macro_f1_std ? ` ± ${v.macro_f1_std}` : ''}</td><td>${v.weighted_f1}</td></tr>`
        ).join('') + `</table>`;

      const bsModels = m.proof2_breaking_sentences_scale.models;
      document.getElementById('tableProof2').innerHTML = `<table><tr><th>Modelo (20 frases · M3 estrito)</th><th>F1</th><th>Valor</th><th>Unid.</th><th>NegEx</th><th>JSON OK</th></tr>` +
        Object.entries(bsModels).map(([k, v]) =>
          `<tr><td>${escapeHtml(k)}</td><td><strong>${v.atomic_f1}</strong></td><td>${v.value_acc ?? '-'}</td><td>${v.unit_acc ?? '-'}</td><td>${v.assertion_negex_acc}</td><td>${Math.round((v.valid_json_rate ?? 1)*100)}%</td></tr>`
        ).join('') + `</table>`;

      const cbQual = dia.cabot_1906_annotated_quality_6cases || {};
      const cbRows = [
        ['P1 Gazetteer', cbQual.P1_Symbolic_Gazetteer],
        ['BioNER d4data (sem pontes 1906)', cbQual.P3_d4data_BioNER_NoDia],
        ['BioNER d4data (+Pontes 1906)', cbQual.P3_d4data_BioNER_With1906Bridges],
      ].filter(([, v]) => v && v.relaxed_typed);
      document.getElementById('tableProof3').innerHTML = `<table><tr><th>Cabot 1906 (6 casos anotados · M2)</th><th>Prec</th><th>Rec</th><th>F1 Relax.</th></tr>` +
        cbRows.map(([lbl, v]) => `<tr><td>${lbl}</td><td>${(v.relaxed_typed.precision*100).toFixed(1)}%</td><td>${(v.relaxed_typed.recall*100).toFixed(1)}%</td><td><strong>${(v.relaxed_typed.f1*100).toFixed(1)}%</strong></td></tr>`).join('') +
        `</table><div style="margin-top:6px;font-size:11.5px;color:#94a3b8;">Volume descritivo (78 casos Cabot): P1 ${dia.historical_1906.p1_gazetteer_avg_entities_per_case} vs P3 ${dia.historical_1906.p3_neuro_symbolic_full_avg_entities_per_case} ents/caso (+${dia.historical_1906.diachronic_bridges_added_per_case || 0} pontes 1906/caso).</div>`;

      const vp = m.proof4_graphrag_and_virtual_patient.virtual_patient_audit;
      document.getElementById('tableProof4').innerHTML = `<table><tr><th>Abordagem (36 casos · 18 T-Box / 18 Fora)</th><th>Hit@1</th><th>Hit@5</th><th>In-TBox</th><th>Out-TBox</th></tr>` +
        Object.entries(grag).map(([k, v]) => {
          const inT = v.breakdown_in_tbox_18 ? `${(v.breakdown_in_tbox_18.hit_at_5*100).toFixed(0)}%` : '—';
          const outT = v.breakdown_out_of_tbox_18 ? `${(v.breakdown_out_of_tbox_18.hit_at_5*100).toFixed(0)}%` : '—';
          return `<tr><td>${escapeHtml(k)}</td><td>${(v.hit_at_1*100).toFixed(1)}%</td><td><strong>${(v.hit_at_5*100).toFixed(1)}%</strong></td><td>${inT}</td><td>${outT}</td></tr>`;
        }).join('') +
        `</table><div style="margin-top:8px;font-size:12px;">Auditoria Paciente Virtual (${vp.num_trap_interviews} cenários · C7): Texto Bruto = <strong>${(vp.ungrounded_faithfulness_rate*100).toFixed(1)}%</strong> vs Guardrail KG = <strong style="color:#34d399;">${(vp.subgraph_grounded_faithfulness_rate*100).toFixed(1)}%</strong> · <em>Uso educacional, não clínico.</em></div>`;
    }

    window.addEventListener('DOMContentLoaded', initApp);
  </script>
</body>
</html>
"""
    html = html.replace("__EMBEDDED_JSON__", data_json)
    (WEBAPP_DIR / "index.html").write_text(html, encoding="utf-8")
    print(f"  -> Workbench Web salvo em {WEBAPP_DIR / 'index.html'}")


def _unicamp_emblem_svg(dark: bool = False) -> str:
    """Crisp inline SVG emblem for UNICAMP · Instituto de Computação (zero external assets)."""
    stroke = "#FFFFFF" if dark else "#CC0000"
    fill_bg = "rgba(255,255,255,0.09)" if dark else "#FEF2F2"
    text_main = "#FFFFFF" if dark else "#990000"
    text_sub = "#FCA5A5" if dark else "#475569"
    return f"""
    <svg class="uni-motto a-pop" viewBox="0 0 72 72" width="64" height="64" aria-label="IC-UNICAMP">
      <rect x="3" y="3" width="66" height="66" rx="14" fill="{fill_bg}" stroke="{stroke}" stroke-width="2.4"/>
      <circle cx="36" cy="24" r="11" fill="none" stroke="{stroke}" stroke-width="2" stroke-dasharray="4 3"/>
      <circle cx="36" cy="13" r="3" fill="{stroke}"/>
      <circle cx="26" cy="29" r="2.6" fill="#0284C7"/>
      <circle cx="46" cy="29" r="2.6" fill="#10B981"/>
      <line x1="36" y1="13" x2="26" y2="29" stroke="{stroke}" stroke-width="1.4" opacity="0.8"/>
      <line x1="36" y1="13" x2="46" y2="29" stroke="{stroke}" stroke-width="1.4" opacity="0.8"/>
      <text x="36" y="51" text-anchor="middle" font-family="Montserrat,Segoe UI,Arial,sans-serif" font-weight="800" font-size="11.5" fill="{text_main}">UNICAMP</text>
      <text x="36" y="61" text-anchor="middle" font-family="Montserrat,Segoe UI,Arial,sans-serif" font-weight="700" font-size="7.5" letter-spacing="0.8" fill="{text_sub}">IC · MC896</text>
    </svg>
    """


def build_storytelling_keynote_html(master: dict) -> None:
    """Delegates to the clean IC-UNICAMP 16-slide intuitive storytelling builder."""
    from project3.src.keynote_unicamp_builder import build_unicamp_storytelling_keynote
    build_unicamp_storytelling_keynote(master, IMG_DIR, SLIDES_DIR)


def _legacy_unused_build_storytelling(master: dict) -> None:
    slide_img_dir = SLIDES_DIR / "images"
    slide_img_dir.mkdir(parents=True, exist_ok=True)
    for png in IMG_DIR.glob("*.png"):
        dst = slide_img_dir / png.name
        try:
            if not dst.exists() or dst.stat().st_size != png.stat().st_size:
                shutil.copy2(png, dst)
        except OSError:
            if not dst.exists():
                raise

    scale = master["full_kg_scale"]
    emb = master["embedding_world_lab_16_11"]
    p1_mesh = master["proof1_multicare_56_mesh"]
    p1_ner = master["proof1_maccrobat_gold_ner"]
    p1_re = master["proof1_maccrobat_lora_re"]["models"]
    p2_bs = master["proof2_breaking_sentences_scale"]["models"]
    p3_dia = master["proof3_diachronic_1906_vs_2026"]
    p4_diag = master["proof4_graphrag_and_virtual_patient"]["masked_diagnosis_benchmark"]
    p4_vp = master["proof4_graphrag_and_virtual_patient"]["virtual_patient_audit"]

    emblem_light = _unicamp_emblem_svg(dark=False)
    emblem_dark = _unicamp_emblem_svg(dark=True)
    footer_left = "IC-UNICAMP · MC896 Processamento de Línguas Naturais 2026.2"
    footer_date = "30 Nov 2026"

    bs_rows_html = "".join(
        f"<tr class=\"{'hl-row' if 'B3' in k else ''}\">"
        f"<td><strong>{k}</strong></td>"
        f"<td>{v['strategy']}</td>"
        f"<td><strong>{v['atomic_f1']*100:.1f}%</strong></td>"
        f"<td>{v['quant_value_unit_acc']*100:.1f}%</td>"
        f"<td><strong>{v['assertion_negex_acc']*100:.1f}%</strong></td>"
        f"<td>{v['avg_latency_sec']:.1f}s</td></tr>"
        for k, v in p2_bs.items()
    )

    full_html = f"""<!DOCTYPE html>
<html lang="pt-BR">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>ClinicalExtractorinator 3.0 — IC-UNICAMP | MC896 Projeto 3</title>
<link rel="icon" type="image/svg+xml" href="data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 64 64'%3E%3Crect width='64' height='64' rx='14' fill='%23CC0000'/%3E%3Ctext x='50%25' y='54%25' dominant-baseline='middle' text-anchor='middle' font-family='Arial' font-weight='800' font-size='28' fill='%23fff'%3EIC%3C/text%3E%3C/svg%3E" />
<style>
  :root {{
    --uni-red: #CC0000;
    --uni-crimson: #990000;
    --uni-dark: #140A0D;
    --uni-navy: #0F172A;
    --ic-blue: #0F4C81;
    --ic-cyan: #0284C7;
    --ok-green: #15803D;
    --ok-bg: #ECFDF5;
    --warn-amber: #B45309;
    --warn-bg: #FFFBEB;
    --red-bg: #FEF2F2;
    --dark-grey: #334155;
    --med-grey: #64748B;
    --light-grey: #E2E8F0;
    --subtle-grey: #F8FAFC;
  }}

  * {{ box-sizing: border-box; margin: 0; padding: 0; }}

  html, body {{
    width: 100%;
    height: 100%;
    overflow: hidden;
    background: #0A0E17;
    font-family: "Segoe UI", system-ui, -apple-system, Arial, sans-serif;
    user-select: none;
    -webkit-font-smoothing: antialiased;
  }}

  #stage-wrap {{
    position: fixed;
    inset: 0;
    display: flex;
    align-items: center;
    justify-content: center;
    background: radial-gradient(circle at center, #1F1218 0%, #090C12 100%);
  }}

  #deck {{
    position: relative;
    width: 960px;
    height: 540px;
    transform-origin: center center;
    overflow: hidden;
    box-shadow: 0 28px 90px rgba(0, 0, 0, 0.75);
    background: #FFFFFF;
  }}

  .slide {{
    position: absolute;
    inset: 0;
    width: 960px;
    height: 540px;
    background: #FFFFFF;
    color: #0F172A;
    opacity: 0;
    pointer-events: none;
    transition: opacity 0.3s ease;
    overflow: hidden;
  }}
  .slide.active {{ opacity: 1; pointer-events: auto; }}
  .slide.dark {{
    background: linear-gradient(135deg, #18080D 0%, #4A0812 45%, #8F0A17 100%);
    color: #FFFFFF;
  }}

  @keyframes a-up {{ 0% {{ opacity: 0; transform: translateY(16px); }} 100% {{ opacity: 1; transform: none; }} }}
  @keyframes a-left {{ 0% {{ opacity: 0; transform: translateX(-22px); }} 100% {{ opacity: 1; transform: none; }} }}
  @keyframes a-pop {{ 0% {{ opacity: 0; transform: scale(0.8); }} 100% {{ opacity: 1; transform: none; }} }}
  @keyframes spin {{ to {{ transform: rotate(360deg); }} }}

  .spin-slow {{ transform-box: fill-box; transform-origin: center; animation: spin 40s linear infinite; }}
  .spin-rev {{ transform-box: fill-box; transform-origin: center; animation: spin 56s linear infinite reverse; }}

  .slide.active .a-up {{ animation: 0.58s cubic-bezier(0.2, 0.8, 0.2, 1) both a-up; animation-delay: var(--d, 0ms); }}
  .slide.active .a-left {{ animation: 0.58s cubic-bezier(0.2, 0.8, 0.2, 1) both a-left; animation-delay: var(--d, 0ms); }}
  .slide.active .a-pop {{ animation: 0.48s cubic-bezier(0.2, 0.8, 0.2, 1) both a-pop; animation-delay: var(--d, 0ms); }}

  [data-click] {{
    opacity: 0;
    transform: translateY(12px);
    transition: opacity 0.38s cubic-bezier(0.2, 0.8, 0.2, 1), transform 0.38s cubic-bezier(0.2, 0.8, 0.2, 1);
  }}
  [data-click].revealed {{ opacity: 1; transform: none; }}

  /* UNICAMP Header Geometry */
  .uni-motto {{
    position: absolute;
    left: 22px;
    top: 34px;
    width: 64px;
    height: 64px;
    pointer-events: none;
  }}
  .uni-title {{
    position: absolute;
    left: 108px;
    top: 32px;
    width: 810px;
    font-size: 26px;
    font-weight: 800;
    line-height: 1.12;
    color: var(--uni-navy);
    letter-spacing: -0.02em;
  }}
  .slide.dark .uni-title {{ color: #FFFFFF; }}
  .uni-subtitle {{
    position: absolute;
    left: 108px;
    top: 66px;
    width: 810px;
    font-size: 15px;
    font-weight: 600;
    line-height: 1.25;
    color: var(--uni-red);
  }}
  .slide.dark .uni-subtitle {{ color: #FCA5A5; }}
  .uni-accent-bar {{
    position: absolute;
    left: 108px;
    top: 93px;
    width: 58px;
    height: 3px;
    border-radius: 2px;
    background: var(--uni-red);
  }}
  .slide.dark .uni-accent-bar {{ background: #FCA5A5; }}

  /* Footer */
  .uni-footer-left {{
    position: absolute; left: 24px; top: 517px;
    font-size: 10px; font-weight: 600; color: #64748B; letter-spacing: 0.02em;
  }}
  .uni-footer-date {{
    position: absolute; left: 730px; top: 517px; width: 184px; text-align: right;
    font-size: 10px; font-weight: 600; color: #64748B;
  }}
  .uni-footer-page {{
    position: absolute; left: 920px; top: 517px; width: 22px; text-align: right;
    font-size: 10.5px; font-weight: 800; color: var(--uni-red);
  }}
  .slide.dark .uni-footer-left {{ color: rgba(255,255,255,0.62); }}
  .slide.dark .uni-footer-date {{ color: rgba(255,255,255,0.75); }}
  .slide.dark .uni-footer-page {{ color: #FCA5A5; }}

  /* Content Areas */
  .body-indented {{
    position: absolute;
    left: 108px;
    right: 38px;
    top: 112px;
    bottom: 34px;
  }}
  .body-wide {{
    position: absolute;
    left: 38px;
    right: 38px;
    top: 112px;
    bottom: 34px;
  }}

  /* Pills & Badges */
  .pill {{
    display: inline-flex; align-items: center; gap: 6px;
    padding: 4px 12px; border-radius: 999px; font-size: 10.5px; font-weight: 700;
    letter-spacing: 0.05em; text-transform: uppercase; white-space: nowrap;
  }}
  .pill-red {{ background: var(--uni-red); color: #FFFFFF; }}
  .pill-soft-red {{ background: #FEE2E2; color: #991B1B; }}
  .pill-blue {{ background: #E0F2FE; color: #0369A1; }}
  .pill-green {{ background: #DCFCE7; color: #166534; }}
  .pill-amber {{ background: #FEF3C7; color: #92400E; }}
  .pill-glass {{ background: rgba(255,255,255,0.16); color: #FFFFFF; border: 1px solid rgba(255,255,255,0.28); }}

  /* Cards & Grids */
  .grid-2 {{ display: grid; grid-template-columns: 1fr 1fr; gap: 14px; }}
  .grid-3 {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 13px; }}
  .grid-4 {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 11px; }}

  .card {{
    background: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 10px;
    padding: 13px 15px; box-shadow: 0 4px 16px rgba(15, 23, 42, 0.05);
  }}
  .card-subtle {{
    background: #F8FAFC; border: 1px solid #E2E8F0; border-radius: 10px; padding: 12px 14px;
  }}

  /* Pain Cards */
  .pain-card {{
    background: #FFFFFF; border: 1px solid #E2E8F0; border-top: 4px solid var(--uni-red);
    border-radius: 10px; padding: 14px; display: flex; flex-direction: column; gap: 6px;
    box-shadow: 0 6px 18px rgba(15, 23, 42, 0.05);
  }}
  .pain-icon {{
    width: 30px; height: 30px; border-radius: 7px; background: #FEE2E2; color: #B91C1C;
    display: flex; align-items: center; justify-content: center; font-size: 14px; font-weight: 800; flex-shrink: 0;
  }}
  .pain-card h3 {{ font-size: 13.5px; font-weight: 700; color: #0F172A; line-height: 1.2; }}
  .pain-card p {{ font-size: 11.2px; line-height: 1.42; color: #475569; }}

  .banner-bottom {{
    margin-top: 12px;
    background: linear-gradient(90deg, #1E293B 0%, #7F1D1D 100%);
    color: #FFFFFF; border-radius: 9px; padding: 11px 16px;
    display: flex; align-items: center; justify-content: space-between; gap: 12px;
    font-size: 11.8px; font-weight: 600;
  }}
  .banner-bottom strong {{ color: #FCA5A5; }}

  /* Flow Grid */
  .flow-grid {{ display: grid; grid-template-columns: repeat(5, 1fr); gap: 10px; align-items: stretch; }}
  .flow-step {{
    background: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 10px;
    padding: 12px 11px; position: relative; display: flex; flex-direction: column; gap: 6px;
    box-shadow: 0 5px 14px rgba(15, 23, 42, 0.05);
  }}
  .flow-step::after {{
    content: "→"; position: absolute; right: -11px; top: 44%;
    font-size: 15px; font-weight: 800; color: var(--uni-red); z-index: 2;
  }}
  .flow-step:last-child::after {{ display: none; }}
  .flow-num {{
    width: 22px; height: 22px; border-radius: 50%; background: var(--uni-red); color: #FFFFFF;
    font-size: 10.5px; font-weight: 800; display: flex; align-items: center; justify-content: center;
  }}
  .flow-step h4 {{ font-size: 12px; font-weight: 700; color: #0F172A; line-height: 1.22; }}
  .flow-step p {{ font-size: 10.3px; line-height: 1.38; color: #475569; }}
  .flow-tag {{
    display: inline-block; align-self: flex-start; font-size: 9px; font-weight: 700;
    color: #991B1B; background: #FEE2E2; padding: 2px 6px; border-radius: 4px; margin-top: auto;
  }}

  .sync-strip {{
    margin-top: 12px; background: #FEF2F2; border: 1px solid #FECACA;
    border-left: 5px solid var(--uni-red); border-radius: 8px; padding: 11px 14px;
    display: grid; grid-template-columns: repeat(3, 1fr); gap: 12px;
  }}
  .sync-item h5 {{ font-size: 11.2px; font-weight: 700; color: #991B1B; margin-bottom: 3px; }}
  .sync-item p {{ font-size: 10.2px; color: #475569; line-height: 1.35; }}

  /* Shot Box */
  .shot-box {{
    border-radius: 10px; overflow: hidden; border: 1px solid #CBD5E1;
    background: #FFFFFF; box-shadow: 0 10px 26px rgba(15, 23, 42, 0.1);
    position: relative; display: flex; align-items: center; justify-content: center;
  }}
  .shot-box.dark-bg {{ background: #0B1120; }}
  .shot-box img {{ width: 100%; height: 100%; object-fit: contain; display: block; }}
  .shot-label {{
    position: absolute; left: 8px; bottom: 8px;
    background: rgba(15, 23, 42, 0.9); color: #FFFFFF;
    font-size: 9.5px; font-weight: 700; padding: 3px 9px; border-radius: 6px;
    border: 1px solid rgba(204, 0, 0, 0.65);
  }}

  /* KPI Cards */
  .kpi-grid {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 12px; }}
  .kpi-card {{
    background: #FFFFFF; border: 1px solid #E2E8F0; border-left: 4px solid var(--uni-red);
    border-radius: 10px; padding: 12px 14px; box-shadow: 0 5px 15px rgba(15, 23, 42, 0.05);
  }}
  .kpi-card.green {{ border-left-color: #16A34A; }}
  .kpi-card.blue {{ border-left-color: #0284C7; }}
  .kpi-val {{ font-size: 28px; font-weight: 800; color: var(--uni-red); line-height: 1.05; font-variant-numeric: tabular-nums; }}
  .kpi-card.green .kpi-val {{ color: #15803D; }}
  .kpi-card.blue .kpi-val {{ color: #0369A1; }}
  .kpi-title {{ font-size: 12px; font-weight: 700; color: #0F172A; margin-top: 4px; }}
  .kpi-desc {{ font-size: 10.2px; color: #64748B; line-height: 1.32; margin-top: 2px; }}

  /* Tables */
  .exec-table {{
    width: 100%; border-collapse: separate; border-spacing: 0;
    border-radius: 10px; overflow: hidden; border: 1px solid #E2E8F0;
    font-size: 11px; box-shadow: 0 5px 16px rgba(15, 23, 42, 0.05);
  }}
  .exec-table th {{
    background: #1E293B; color: #FFFFFF; text-align: left;
    padding: 8px 11px; font-size: 11px; font-weight: 700;
  }}
  .exec-table th.col-uni {{ background: var(--uni-crimson); }}
  .exec-table td {{
    padding: 7.5px 11px; border-top: 1px solid #E2E8F0; background: #FFFFFF; vertical-align: middle; color: #1E293B;
  }}
  .exec-table tr:nth-child(even) td {{ background: #F8FAFC; }}
  .exec-table tr.hl-row td {{ background: #ECFDF5 !important; font-weight: 700; color: #065F46; }}
  .tag-ok {{ display: inline-block; background: #DCFCE7; color: #166534; font-weight: 700; font-size: 9.5px; padding: 2px 6px; border-radius: 4px; margin-right: 5px; }}
  .tag-bad {{ display: inline-block; background: #FEE2E2; color: #B91C1C; font-weight: 700; font-size: 9.5px; padding: 2px 6px; border-radius: 4px; margin-right: 5px; }}

  /* Progress Bar & HUD */
  #progress-bar {{
    position: absolute; left: 0; bottom: 0; height: 3.5px;
    background: var(--uni-red); transition: width 0.25s ease; z-index: 40;
  }}
  #hud-nav {{
    position: fixed; right: 14px; top: 12px; display: flex; align-items: center; gap: 5px;
    background: rgba(15, 23, 42, 0.82); border: 1px solid rgba(255,255,255,0.16);
    border-radius: 999px; padding: 5px 10px; color: #E2E8F0; font-size: 11px; font-weight: 600;
    opacity: 0.22; transition: opacity 0.2s ease; z-index: 90; backdrop-filter: blur(6px);
  }}
  #hud-nav:hover {{ opacity: 1; }}
  #hud-nav button {{
    background: transparent; border: none; color: #FFFFFF; font-family: inherit;
    font-size: 12px; font-weight: 700; cursor: pointer; padding: 3px 7px; border-radius: 6px;
  }}
  #hud-nav button:hover {{ background: rgba(204, 0, 0, 0.45); }}

  #notes-drawer {{
    position: fixed; left: 50%; bottom: 14px; transform: translateX(-50%);
    width: min(860px, 92vw); background: rgba(15, 23, 42, 0.94); color: #E2E8F0;
    border: 1px solid rgba(204, 0, 0, 0.55); border-radius: 10px; padding: 12px 16px;
    font-size: 12.5px; line-height: 1.45; display: none; z-index: 95; backdrop-filter: blur(8px);
  }}
  #notes-drawer.open {{ display: block; }}
  #notes-drawer strong {{ color: #FCA5A5; }}

  #jump-indicator {{
    position: fixed; right: 20px; bottom: 20px; background: rgba(153, 0, 0, 0.94);
    color: #FFFFFF; padding: 8px 14px; border-radius: 8px; font-size: 13px; font-weight: 700;
    display: none; z-index: 100; border: 1px solid #FCA5A5;
  }}

  #overview {{
    position: fixed; inset: 0; background: rgba(10, 14, 23, 0.95); z-index: 200;
    display: none; flex-direction: column; padding: 28px 36px; overflow-y: auto;
  }}
  #overview.open {{ display: flex; }}
  .ov-header {{ display: flex; justify-content: space-between; align-items: center; color: #FFFFFF; margin-bottom: 18px; }}
  .ov-grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(220px, 1fr)); gap: 14px; }}
  .ov-item {{
    background: #171F2E; border: 2px solid rgba(255,255,255,0.12); border-radius: 10px;
    padding: 13px; cursor: pointer; color: #E2E8F0; transition: all 0.15s ease;
  }}
  .ov-item:hover {{ border-color: var(--uni-red); transform: translateY(-2px); }}
  .ov-item.current {{ border-color: var(--uni-red); background: #450A0A; }}
  .ov-num {{ font-size: 10.5px; font-weight: 800; color: #FCA5A5; margin-bottom: 4px; }}
  .ov-title {{ font-size: 12.5px; font-weight: 700; color: #FFFFFF; margin-bottom: 3px; }}
  .ov-sub {{ font-size: 10.5px; color: #94A3B8; line-height: 1.32; }}

  @media print {{
    @page {{ size: 960px 540px; margin: 0; }}
    html, body {{ width: 960px; height: auto; overflow: visible !important; background: #FFFFFF !important; }}
    #stage-wrap {{ position: static; display: block; background: none; }}
    #deck {{ width: 960px; height: auto; transform: none !important; box-shadow: none; overflow: visible; }}
    .slide {{
      position: relative !important; opacity: 1 !important; pointer-events: auto !important;
      page-break-after: always; break-after: page;
    }}
    [data-click] {{ opacity: 1 !important; transform: none !important; }}
    #hud-nav, #overview, #jump-indicator, #notes-drawer, #progress-bar {{ display: none !important; }}
  }}
</style>
</head>
<body>
<div id="stage-wrap">
  <div id="deck">

    <!-- ==================== SLIDE 1: CAPA (UNICAMP DARK) ==================== -->
    <section class="slide dark active" data-title="ClinicalExtractorinator 3.0" data-sub="Grafos Neuro-Simbólicos, LoRA & Clinical GraphRAG · IC-UNICAMP" data-notes="Apresentar a equipe do IC-UNICAMP e o salto completo do P1 simbólico ao P2 estatístico até o P3 neuro-simbólico com LLMs locais e aplicação clínica real.">
      <svg style="position:absolute;inset:0;pointer-events:none;" width="960" height="540" viewBox="0 0 960 540">
        <circle cx="845" cy="115" r="220" fill="none" stroke="#FCA5A5" stroke-width="1.5" opacity="0.24" class="spin-slow" stroke-dasharray="14 10" />
        <circle cx="845" cy="115" r="145" fill="none" stroke="#FFFFFF" stroke-width="1" opacity="0.16" class="spin-rev" stroke-dasharray="8 8" />
        <circle cx="85" cy="495" r="130" fill="none" stroke="#FCA5A5" stroke-width="1.2" opacity="0.15" stroke-dasharray="10 10" />
      </svg>

      {emblem_dark}
      <div class="a-pop" style="position:absolute;right:42px;top:38px;text-align:right;--d:60ms;">
        <div style="font-size:13px;font-weight:800;letter-spacing:0.06em;color:#FFFFFF;">INSTITUTO DE COMPUTAÇÃO</div>
        <div style="font-size:10.5px;font-weight:600;color:#FCA5A5;margin-top:2px;">UNICAMP · MC896 PLN 2026.2</div>
      </div>

      <div style="position:absolute;left:52px;top:128px;width:856px;">
        <div class="pill pill-glass a-left" style="--d:100ms;">Entrega Final · Projeto 3 · Prof. André Santanchè</div>
        <h1 class="a-up" style="--d:180ms;font-size:38px;font-weight:800;line-height:1.1;color:#FFFFFF;margin-top:14px;letter-spacing:-0.02em;">
          Clinical<span style="color:#FCA5A5;">X</span>tractorinator 3.0
        </h1>
        <p class="a-up" style="--d:260ms;font-size:16.5px;font-weight:500;line-height:1.38;color:#FEE2E2;margin-top:10px;max-width:740px;">
          Grafos de Conhecimento Neuro-Simbólicos com Encoders Biomédicos, PEFT/LoRA, Breaking Sentences (0.6B–9B) &amp; Clinical GraphRAG
        </p>

        <div class="a-up" style="--d:340ms;display:grid;grid-template-columns:repeat(5,1fr);gap:8px;margin-top:22px;">
          <div style="background:rgba(255,255,255,0.1);border:1px solid rgba(255,255,255,0.2);border-radius:8px;padding:8px 10px;text-align:center;">
            <div style="font-size:12px;font-weight:700;color:#FFFFFF;">Caio</div>
            <div style="font-size:9.5px;color:#FCA5A5;">RA 248243</div>
          </div>
          <div style="background:rgba(255,255,255,0.1);border:1px solid rgba(255,255,255,0.2);border-radius:8px;padding:8px 10px;text-align:center;">
            <div style="font-size:12px;font-weight:700;color:#FFFFFF;">Fábio Luiz</div>
            <div style="font-size:9.5px;color:#FCA5A5;">RA 247079</div>
          </div>
          <div style="background:rgba(255,255,255,0.1);border:1px solid rgba(255,255,255,0.2);border-radius:8px;padding:8px 10px;text-align:center;">
            <div style="font-size:12px;font-weight:700;color:#FFFFFF;">Gustavo Sousa</div>
            <div style="font-size:9.5px;color:#FCA5A5;">RA 247149</div>
          </div>
          <div style="background:rgba(255,255,255,0.1);border:1px solid rgba(255,255,255,0.2);border-radius:8px;padding:8px 10px;text-align:center;">
            <div style="font-size:12px;font-weight:700;color:#FFFFFF;">T.H. de Camargo J.</div>
            <div style="font-size:9.5px;color:#FCA5A5;">RA 206235</div>
          </div>
          <div style="background:rgba(255,255,255,0.1);border:1px solid rgba(255,255,255,0.2);border-radius:8px;padding:8px 10px;text-align:center;">
            <div style="font-size:12px;font-weight:700;color:#FFFFFF;">Wallysson</div>
            <div style="font-size:9.5px;color:#FCA5A5;">RA 200061</div>
          </div>
        </div>

        <div class="a-up" style="--d:420ms;display:grid;grid-template-columns:repeat(3,1fr);gap:12px;margin-top:16px;">
          <div style="background:rgba(0,0,0,0.26);border:1px solid rgba(255,255,255,0.2);border-radius:8px;padding:10px 14px;">
            <div style="font-size:9.5px;text-transform:uppercase;color:#FCA5A5;font-weight:700;">Escala Real Multi-Fonte</div>
            <div style="font-size:13px;font-weight:700;color:#FFFFFF;margin-top:2px;">{scale['duckdb_total_cases']:,} Casos DuckDB · 4 Fontes</div>
          </div>
          <div style="background:rgba(0,0,0,0.26);border:1px solid rgba(255,255,255,0.2);border-radius:8px;padding:10px 14px;">
            <div style="font-size:9.5px;text-transform:uppercase;color:#FCA5A5;font-weight:700;">Gabarito Humano MACCROBAT</div>
            <div style="font-size:13px;font-weight:700;color:#86EFAC;margin-top:2px;">{p1_ner['P3_Transformer_BioNER']['f1']*100:.1f}% NER F1 · {p1_re['M5_PEFT_LoRA_EntityMarkers']['weighted_f1']*100:.1f}% LoRA RE</div>
          </div>
          <div style="background:rgba(0,0,0,0.26);border:1px solid rgba(255,255,255,0.2);border-radius:8px;padding:10px 14px;">
            <div style="font-size:9.5px;text-transform:uppercase;color:#FCA5A5;font-weight:700;">Aplicação Clínica Auditável</div>
            <div style="font-size:13px;font-weight:700;color:#FFFFFF;margin-top:2px;">{p4_diag['graphrag']['hit_at_5']*100:.1f}% Hit@5 GraphRAG · {p4_vp['subgraph_grounded_faithfulness_rate']*100:.0f}% Fidelidade</div>
          </div>
        </div>
      </div>

      <div class="uni-footer-left">{footer_left}</div>
      <div class="uni-footer-date">{footer_date}</div>
      <div class="uni-footer-page">1</div>
    </section>

    <!-- ==================== SLIDE 2: DESAFIO & AUDITORIA DO P2 ==================== -->
    <section class="slide" data-title="O Desafio: Auditoria do P2 → P3" data-sub="Transformando cada gargalo auditado nos Slides 18, 19 e 23 do P2 em engenharia" data-notes="Mostrar ao Prof. Santanchè a continuidade científica direta: os 4 gargalos que nós mesmos expusemos no P2 viraram os 4 pilares do P3.">
      {emblem_light}
      <div class="uni-title a-left" style="--d:60ms;">O Desafio: Da Auditoria do P2 ao Salto do P3</div>
      <div class="uni-subtitle a-left" style="--d:130ms;">Transformamos cada limitação exposta nos Slides 18–23 do Projeto 2 em requisito de engenharia</div>
      <div class="uni-accent-bar"></div>

      <div class="body-indented" style="display:flex;flex-direction:column;justify-content:center;">
        <div class="grid-2" style="gap:13px;">
          <div class="pain-card" data-click="1">
            <div style="display:flex;align-items:center;gap:9px;">
              <div class="pain-icon">!</div>
              <h3>Ausência de Gabarito Humano</h3>
            </div>
            <p>No P2, os 1.529 pares de relação eram rótulos <em>silver</em> herdados de regras do P1. No P3, adotamos o <strong>MACCROBAT2020 Gold</strong> (200 relatos anotados por especialistas).</p>
          </div>
          <div class="pain-card" data-click="2">
            <div style="display:flex;align-items:center;gap:9px;">
              <div class="pain-icon">×</div>
              <h3>Bug da Janela (Slide 19) &amp; Atalho Só-Tipos</h3>
            </div>
            <p>Apenas 10/1.529 pares do P2 cabiam nos 66 chars iniciais (83,7% só-tipos). Resolvido no P3 com <strong>janelas sentenciais marcadas <code>[E1]</code>/<code>[E2]</code> + PEFT/LoRA</strong>.</p>
          </div>
          <div class="pain-card" data-click="3">
            <div style="display:flex;align-items:center;gap:9px;">
              <div class="pain-icon">▤</div>
              <h3>Sentenças Clínicas Compostas &amp; Negação</h3>
            </div>
            <p>Regex determinístico quebrava em negações coordenadas e exames multi-biomarcadores. Resolvido com <strong>Breaking Sentences em Decoders 7B–9B locais</strong>.</p>
          </div>
          <div class="pain-card" data-click="4">
            <div style="display:flex;align-items:center;gap:9px;">
              <div class="pain-icon">⚙</div>
              <h3>Escala de 56 Casos Sem Aplicação Final</h3>
            </div>
            <p>Escalamos para o <strong>MultiCaRe Zenodo completo ({scale['duckdb_total_cases']:,} casos em DuckDB)</strong> + <strong>Clinical GraphRAG</strong> e <strong>Paciente Virtual Anti-Alucinação</strong>.</p>
          </div>
        </div>

        <div class="banner-bottom" data-click="5">
          <span><strong>Tese Central do P3:</strong> Modelos de Linguagem não substituem o Grafo — eles o escalam, decompõem e tornam auditável.</span>
          <span class="pill pill-red">Arquitetura Neuro-Simbólica</span>
        </div>
      </div>

      <div class="uni-footer-left">{footer_left}</div>
      <div class="uni-footer-date">{footer_date}</div>
      <div class="uni-footer-page">2</div>
    </section>

    <!-- ==================== SLIDE 3: ARQUITETURA EM 5 ESTÁGIOS ==================== -->
    <section class="slide" data-title="Arquitetura Neuro-Simbólica" data-sub="Pipeline completo integrando todas as 19 aulas de MC896" data-notes="Explicar o fluxo de ponta a ponta e como cada aula recente (NER Lab 09/11, Embedding World 16/11, Decoders 18/11, PEFT/LoRA 23/11) entra como um módulo concreto.">
      {emblem_light}
      <div class="uni-title a-left" style="--d:60ms;">Arquitetura Neuro-Simbólica em 5 Estágios</div>
      <div class="uni-subtitle a-left" style="--d:130ms;">Como cada bloco das 19 aulas de MC896 se encaixa no pipeline do Projeto 3</div>
      <div class="uni-accent-bar"></div>

      <div class="body-indented" style="display:flex;flex-direction:column;justify-content:center;">
        <div class="flow-grid">
          <div class="flow-step" data-click="1">
            <div class="flow-num">1</div>
            <h4>BioNER Transformer</h4>
            <p>Extração BIO com <code>d4data/biomedical-ner-all</code> (84 categorias) + barreira léxica NegEx.</p>
            <span class="flow-tag">Aula 09–11/11</span>
          </div>
          <div class="flow-step" data-click="2">
            <div class="flow-num">2</div>
            <h4>Breaking Sentences</h4>
            <p>Decoders locais (Ollama 7B–9B) decompõem exames densos em fatos atômicos valor+unidade.</p>
            <span class="flow-tag">Aula 18/11</span>
          </div>
          <div class="flow-step" data-click="3">
            <div class="flow-num">3</div>
            <h4>PEFT / LoRA RE</h4>
            <p>Adaptador de baixa ordem (r=8, 1,31% pesos) sobre sentenças marcadas <code>[E1]/[E2]</code>.</p>
            <span class="flow-tag">Aula 23/11</span>
          </div>
          <div class="flow-step" data-click="4">
            <div class="flow-num">4</div>
            <h4>Grounding &amp; KG 3L</h4>
            <p><code>PubMedBERT</code> contrastivo ancora entidades na T-Box MeSH/PrimeKG + DAG Temporal.</p>
            <span class="flow-tag">Aula 16/11</span>
          </div>
          <div class="flow-step" data-click="5">
            <div class="flow-num">5</div>
            <h4>GraphRAG &amp; App</h4>
            <p>Diagnóstico Diferencial multi-hop + Paciente Virtual com guardrail determinístico.</p>
            <span class="flow-tag">Aplicação P3</span>
          </div>
        </div>

        <div class="sync-strip" data-click="6">
          <div class="sync-item">
            <h5>Orquestração Híbrida CPU + GPU</h5>
            <p>Encoders/LoRA estáveis em CPU 12-core liberam 100% da VRAM da RTX 2060 para os Decoders Ollama 7B–9B.</p>
          </div>
          <div class="sync-item">
            <h5>Auto-Descoberta de Modelos Locais</h5>
            <p>FastAPI auto-inicia o Ollama se offline e sincroniza dinamicamente os modelos disponíveis com o Workbench.</p>
          </div>
          <div class="sync-item">
            <h5>Proveniência &amp; Zero Alucinação</h5>
            <p>Toda aresta guarda método (BioNER/LoRA/Diacrônico), confiança e frase literal para auditoria clínica.</p>
          </div>
        </div>
      </div>

      <div class="uni-footer-left">{footer_left}</div>
      <div class="uni-footer-date">{footer_date}</div>
      <div class="uni-footer-page">3</div>
    </section>

    <!-- ==================== SLIDE 4: AS 4 FONTES & ESCALA ==================== -->
    <section class="slide" data-title="Ecossistema de Dados Multi-Fonte" data-sub="Atendendo aos requisitos de conjunto completo + segunda fonte complementar" data-notes="Destacar que fomos muito além da amostra de 56 casos: 98.641 casos em DuckDB + 3 fontes complementares reais.">
      {emblem_light}
      <div class="uni-title a-left" style="--d:60ms;">Ecossistema Multi-Fonte &amp; Escala Real</div>
      <div class="uni-subtitle a-left" style="--d:130ms;">4 bases complementares unificadas em DuckDB + Grafo de Propriedades auditável</div>
      <div class="uni-accent-bar"></div>

      <div class="body-indented" style="display:flex;flex-direction:column;justify-content:center;gap:14px;">
        <div class="grid-4">
          <div class="card" style="border-top:4px solid var(--uni-red);" data-click="1">
            <span class="pill pill-soft-red" style="font-size:9px;padding:2px 7px;">Fonte 1 · Zenodo</span>
            <h3 style="font-size:19px;font-weight:800;color:#0F172A;margin:8px 0 4px;">{scale['duckdb_total_cases']:,}</h3>
            <div style="font-size:11.5px;font-weight:700;color:var(--uni-red);margin-bottom:5px;">Casos MultiCaRe (DuckDB)</div>
            <p style="font-size:10.5px;color:#475569;line-height:1.4;">Ingestão completa dos Parquets Zenodo (+5,1% vs. artigo). 56 casos longitudinais + 1.000 estratificados em 10 especialidades.</p>
          </div>
          <div class="card" style="border-top:4px solid #0284C7;" data-click="2">
            <span class="pill pill-blue" style="font-size:9px;padding:2px 7px;">Fonte 2 · Gold</span>
            <h3 style="font-size:19px;font-weight:800;color:#0F172A;margin:8px 0 4px;">200 Casos</h3>
            <div style="font-size:11.5px;font-weight:700;color:#0369A1;margin-bottom:5px;">MACCROBAT2020 BRAT</div>
            <p style="font-size:10.5px;color:#475569;line-height:1.4;">Gabarito padrão-ouro humano com <strong>21.934 entidades</strong> e <strong>3.891 pares</strong> sentenciais. Split estrito 80/20 por paciente.</p>
          </div>
          <div class="card" style="border-top:4px solid #16A34A;" data-click="3">
            <span class="pill pill-green" style="font-size:9px;padding:2px 7px;">Fonte 3 · T-Box</span>
            <h3 style="font-size:19px;font-weight:800;color:#0F172A;margin:8px 0 4px;">266 MeSH</h3>
            <div style="font-size:11.5px;font-weight:700;color:#15803D;margin-bottom:5px;">Ontologia MeSH / PrimeKG</div>
            <p style="font-size:10.5px;color:#475569;line-height:1.4;">36 axiomas clínicos (sintomas, exames confirmatórios, contraindicações) + <strong>23 pontes diacrônicas</strong>.</p>
          </div>
          <div class="card" style="border-top:4px solid #D97706;" data-click="4">
            <span class="pill pill-amber" style="font-size:9px;padding:2px 7px;">Fonte 4 · 1906</span>
            <h3 style="font-size:19px;font-weight:800;color:#0F172A;margin:8px 0 4px;">78 Casos</h3>
            <div style="font-size:11.5px;font-weight:700;color:#B45309;margin-bottom:5px;">Richard Cabot (Harvard)</div>
            <p style="font-size:10.5px;color:#475569;line-height:1.4;">Casos históricos em inglês eduardiano de 1906 do repositório <code>nlp2learn</code> para o choque temporal de 120 anos.</p>
          </div>
        </div>

        <div class="banner-bottom" data-click="5">
          <span><strong>Grafo Profundo Materializado:</strong> {scale['deep_kg_cases_extracted']} casos extraídos em profundidade → <strong>{scale['total_nodes_p3']:,} nós</strong> e <strong>{scale['total_edges_p3']:,} arestas</strong> (100% integridade referencial).</span>
          <span class="pill pill-green">DuckDB + On-the-Fly</span>
        </div>
      </div>

      <div class="uni-footer-left">{footer_left}</div>
      <div class="uni-footer-date">{footer_date}</div>
      <div class="uni-footer-page">4</div>
    </section>

    <!-- ==================== SLIDE 5: MODELO LÓGICO DE GRAFOS ==================== -->
    <section class="slide" data-title="Modelo Lógico em 3 Camadas" data-sub="Camada Episódica (A-Box) + Camada Canônica (T-Box) + DAG Temporal" data-notes="Explicar a separação entre o que aconteceu no paciente (A-Box), o conhecimento médico canônico (T-Box) e a ordenação temporal (DAG PRECEDES).">
      {emblem_light}
      <div class="uni-title a-left" style="--d:60ms;">Modelo Lógico de Propriedades em 3 Camadas</div>
      <div class="uni-subtitle a-left" style="--d:130ms;">Separando fatos do prontuário, ontologia biomédica e linha do tempo causal</div>
      <div class="uni-accent-bar"></div>

      <div class="body-indented" style="display:grid;grid-template-columns:0.82fr 1.38fr;gap:16px;align-items:center;">
        <div style="display:flex;flex-direction:column;gap:10px;">
          <div class="card" style="border-left:4px solid var(--uni-red);" data-click="1">
            <div style="font-size:12px;font-weight:800;color:var(--uni-red);margin-bottom:3px;">1. Camada Episódica (A-Box)</div>
            <p style="font-size:10.8px;color:#475569;line-height:1.38;">Instâncias por paciente: <code>Symptom</code>, <code>LabResult</code> (valor+unidade), <code>Drug</code> e <code>Diagnosis</code> com flag <code>AFFIRMED / NEGATED</code>.</p>
          </div>
          <div class="card" style="border-left:4px solid #0284C7;" data-click="2">
            <div style="font-size:12px;font-weight:800;color:#0369A1;margin-bottom:3px;">2. Camada Canônica (T-Box)</div>
            <p style="font-size:10.8px;color:#475569;line-height:1.38;">Nós <code>CanonicalConcept</code> (MeSH/PrimeKG) ligados via <code>INSTANCE_OF</code> com regras de exames e contraindicações.</p>
          </div>
          <div class="card" style="border-left:4px solid #16A34A;" data-click="3">
            <div style="font-size:12px;font-weight:800;color:#15803D;margin-bottom:3px;">3. DAG Temporal (TimeML)</div>
            <p style="font-size:10.8px;color:#475569;line-height:1.38;">Arestas <code>PRECEDES</code> ordenando admissão, exames, terapia e desfecho — base para raciocínio causal.</p>
          </div>
        </div>

        <div class="shot-box a-up" style="--d:180ms;height:368px;">
          <img src="images/modelo-logico-grafos.png" alt="Modelo Lógico de Grafos" />
          <div class="shot-label">Property Graph P3 · 2 Camadas + DAG Temporal + Proveniência</div>
        </div>
      </div>

      <div class="uni-footer-left">{footer_left}</div>
      <div class="uni-footer-date">{footer_date}</div>
      <div class="uni-footer-page">5</div>
    </section>

    <!-- ==================== SLIDE 6: EMBEDDING WORLD (LAB 16/11) ==================== -->
    <section class="slide" data-title="Lab 16/11 — Embedding World" data-sub="Por que objetivo contrastivo + mean pooling vence Masked LM anisotrópico" data-notes="Referência direta à aula de 16/11: DistilBERT MLM esmaga todo par clínico acima de 0.92; PubMedBERT contrastivo amplia o spread discriminativo em 11,7x.">
      {emblem_light}
      <div class="uni-title a-left" style="--d:60ms;">Lab 16/11: Por Que Contrastivo Vence MLM Bruto?</div>
      <div class="uni-subtitle a-left" style="--d:130ms;">Experimento de anisotropia sobre sentenças reais de pancreatite e cardiologia do MultiCaRe</div>
      <div class="uni-accent-bar"></div>

      <div class="body-indented" style="display:flex;flex-direction:column;justify-content:center;gap:14px;">
        <table class="exec-table a-up" style="--d:150ms;">
          <thead>
            <tr>
              <th>Modelo &amp; Estratégia de Pooling</th>
              <th>Objetivo de Treino</th>
              <th>Sim(Pancreatite 1×2)</th>
              <th>Média Não-Relacionados</th>
              <th class="col-uni">Spread Discriminativo</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td><code>distilbert-base-uncased</code> [CLS]</td>
              <td><span class="tag-bad">Anisotrópico</span>Masked LM</td>
              <td>{emb['DistilBERT_MLM_CLS']['sim_related_1x2']}</td>
              <td>{emb['DistilBERT_MLM_CLS']['mean_unrelated_sim']}</td>
              <td><strong>{emb['DistilBERT_MLM_CLS']['discriminative_spread']}</strong></td>
            </tr>
            <tr>
              <td><code>BAAI/bge-small-en-v1.5</code> [CLS]</td>
              <td>Contrastivo Domínio Geral</td>
              <td>{emb['BGE_Small_Contrastive_CLS']['sim_related_1x2']}</td>
              <td>{emb['BGE_Small_Contrastive_CLS']['mean_unrelated_sim']}</td>
              <td><strong>{emb['BGE_Small_Contrastive_CLS']['discriminative_spread']}</strong></td>
            </tr>
            <tr class="hl-row">
              <td><code>NeuML/pubmedbert-base-embeddings</code> [Mean]</td>
              <td><span class="tag-ok">Escolhido</span>Contrastivo Biomédico</td>
              <td>{emb['PubMedBERT_Contrastive_Mean']['sim_related_1x2']}</td>
              <td>{emb['PubMedBERT_Contrastive_Mean']['mean_unrelated_sim']}</td>
              <td><strong>{emb['PubMedBERT_Contrastive_Mean']['discriminative_spread']} (11,7× maior!)</strong></td>
            </tr>
          </tbody>
        </table>

        <div class="grid-2" data-click="1">
          <div class="card-subtle">
            <div style="font-size:12px;font-weight:800;color:#991B1B;margin-bottom:4px;">O Perigo da Anisotropia (MLM)</div>
            <p style="font-size:11px;color:#475569;line-height:1.4;">No DistilBERT bruto, todos os vetores colapsam num cone estreito (similaridade &gt; 0.92 mesmo entre doenças distintas), inutilizando limiares de <em>Entity Grounding</em>.</p>
          </div>
          <div class="card-subtle" style="border-left:4px solid #16A34A;">
            <div style="font-size:12px;font-weight:800;color:#15803D;margin-bottom:4px;">Decisão Arquitetural Validada</div>
            <p style="font-size:11px;color:#475569;line-height:1.4;">Adotamos <strong>PubMedBERT (Mean Pooling)</strong> em toda a ancoragem na T-Box e no índice denso HybridRAG — separando casos não relacionados (0.151) de pares pancreáticos (0.662).</p>
          </div>
        </div>
      </div>

      <div class="uni-footer-left">{footer_left}</div>
      <div class="uni-footer-date">{footer_date}</div>
      <div class="uni-footer-page">6</div>
    </section>

    <!-- ==================== SLIDE 7: PROVA 1A — MACCROBAT GOLD & LORA ==================== -->
    <section class="slide" data-title="Prova 1A: MACCROBAT Gold & LoRA" data-sub="NER salta +53,7 pp e PEFT/LoRA atinge 96,1% Weighted-F1 com 1,31% dos pesos" data-notes="Mostrar o salto no gabarito humano MACCROBAT2020 (40 pacientes inéditos). Explicar a transparência científica sobre a classe rara IDENTICAL (39 exemplos).">
      {emblem_light}
      <div class="uni-title a-left" style="--d:60ms;">Prova 1A: Gabarito Humano MACCROBAT &amp; PEFT/LoRA</div>
      <div class="uni-subtitle a-left" style="--d:130ms;">Avaliação estrita em 40 pacientes inéditos (836 sentenças · 744 pares [E1]/[E2])</div>
      <div class="uni-accent-bar"></div>

      <div class="body-indented" style="display:grid;grid-template-columns:0.86fr 1.14fr;gap:16px;align-items:center;">
        <div style="display:flex;flex-direction:column;gap:11px;">
          <div class="kpi-card a-up" style="--d:120ms;">
            <div style="font-size:10px;font-weight:700;color:#64748B;text-transform:uppercase;">NER Gold F1 (P1 → P3)</div>
            <div class="kpi-val" style="display:flex;align-items:baseline;gap:8px;">
              <span style="font-size:18px;color:#94A3B8;text-decoration:line-through;">27.9%</span>
              <span>→ {p1_ner['P3_Transformer_BioNER']['f1']*100:.1f}%</span>
            </div>
            <div class="kpi-desc"><strong>+53,7 pp de ganho</strong> · Recall quadruplica de {p1_ner['P1_Symbolic_Gazetteer']['recall']*100:.1f}% para {p1_ner['P3_Transformer_BioNER']['recall']*100:.1f}%.</div>
          </div>
          <div class="kpi-card green a-up" style="--d:220ms;">
            <div style="font-size:10px;font-weight:700;color:#64748B;text-transform:uppercase;">PEFT / LoRA (Aula 23/11)</div>
            <div class="kpi-val">{p1_re['M5_PEFT_LoRA_EntityMarkers']['weighted_f1']*100:.1f}%</div>
            <div class="kpi-desc">Weighted-F1 treinando apenas <strong>887k / 67,8M pesos (1,31%)</strong> com r=8, α=16.</div>
          </div>
          <div class="card-subtle" data-click="1" style="font-size:10.5px;color:#475569;line-height:1.38;">
            <strong>Rigor Científico:</strong> LoRA vence em <code>MODIFY</code> (0.875) e <code>NONE</code> (0.990); apenas 39 exemplos de <code>IDENTICAL</code> no corpus inteiro limitam o Macro-F1 neural frente ao TF-IDF linear.
          </div>
        </div>

        <div class="a-up" style="--d:200ms;">
          <table class="exec-table">
            <thead>
              <tr>
                <th>Modelo (RE no MACCROBAT Gold)</th>
                <th>Macro-F1</th>
                <th class="col-uni">Weighted-F1</th>
              </tr>
            </thead>
            <tbody>
              <tr><td>M1 Só-Tipos (Auditoria P2)</td><td>{p1_re['M1_TypeOnly_Audit_Baseline']['macro_f1']}</td><td>{p1_re['M1_TypeOnly_Audit_Baseline']['weighted_f1']}</td></tr>
              <tr><td>M2 TF-IDF + LR (Janela Fixa)</td><td>{p1_re['M2_P2_WindowFixed_TFIDF_LR']['macro_f1']}</td><td>{p1_re['M2_P2_WindowFixed_TFIDF_LR']['weighted_f1']}</td></tr>
              <tr><td>M3 Zero-Shot NLI (<code>to-kg</code>)</td><td>{p1_re['M3_ZeroShot_NLI_Encoder']['macro_f1']}</td><td>{p1_re['M3_ZeroShot_NLI_Encoder']['weighted_f1']}</td></tr>
              <tr><td>M4 Frozen Encoder Probe</td><td>{p1_re['M4_FrozenEncoder_LinearProbe']['macro_f1']}</td><td>{p1_re['M4_FrozenEncoder_LinearProbe']['weighted_f1']}</td></tr>
              <tr class="hl-row"><td>M5 PEFT / LoRA [E1]/[E2] (1,31% pesos)</td><td>{p1_re['M5_PEFT_LoRA_EntityMarkers']['macro_f1']}</td><td><strong>{p1_re['M5_PEFT_LoRA_EntityMarkers']['weighted_f1']}</strong></td></tr>
            </tbody>
          </table>
        </div>
      </div>

      <div class="uni-footer-left">{footer_left}</div>
      <div class="uni-footer-date">{footer_date}</div>
      <div class="uni-footer-page">7</div>
    </section>

    <!-- ==================== SLIDE 8: PROVA 1B — EVOLUÇÃO GERACIONAL ==================== -->
    <section class="slide" data-title="Prova 1B: Evolução P1 × P2 × P3" data-sub="Confronto longitudinal nos 56 casos MultiCaRe + MeSH oficial da NLM" data-notes="Mostrar o gráfico real comparando P1, P2 e P3 e explicar com honestidade por que o Recall MeSH subiu para 49,38% enquanto a precisão macro MeSH aparenta ser baixa (granularidade clínica).">
      {emblem_light}
      <div class="uni-title a-left" style="--d:60ms;">Prova 1B: Evolução Geracional P1 × P2 × P3</div>
      <div class="uni-subtitle a-left" style="--d:130ms;">Confronto longitudinal nos 56 casos MultiCaRe com cobertura MeSH oficial (NLM)</div>
      <div class="uni-accent-bar"></div>

      <div class="body-indented" style="display:grid;grid-template-columns:1.35fr 0.85fr;gap:16px;align-items:center;">
        <div class="shot-box a-up" style="--d:140ms;height:368px;">
          <img src="images/chart_01_generational_and_lora.png" alt="Evolução Geracional e LoRA" />
          <div class="shot-label">Benchmark Empírico · Evolução P1→P2→P3 &amp; Eficiência LoRA</div>
        </div>

        <div style="display:flex;flex-direction:column;gap:10px;">
          <div class="card" style="border-left:4px solid #64748B;" data-click="1">
            <div style="font-size:11.5px;font-weight:800;color:#334155;">P1 (Regras) → P2 (Clássico)</div>
            <p style="font-size:10.5px;color:#475569;margin-top:3px;">1.607 → 1.652 nós · MeSH Recall <strong>40,25%</strong> · sem melhoria de NER nem gabarito humano.</p>
          </div>
          <div class="card" style="border-left:4px solid #16A34A;" data-click="2">
            <div style="font-size:11.5px;font-weight:800;color:#15803D;">P3 (Neuro-Simbólico + LoRA)</div>
            <p style="font-size:10.5px;color:#475569;margin-top:3px;"><strong>{p1_mesh['p3_neuro_symbolic_56']['nodes']:,} nós · {p1_mesh['p3_neuro_symbolic_56']['edges']:,} arestas</strong> nos 56 casos · MeSH Recall sobe para <strong>{p1_mesh['p3_neuro_symbolic_56']['recall_pct']}%</strong>.</p>
          </div>
          <div class="card-subtle" data-click="3">
            <div style="font-size:11px;font-weight:800;color:var(--uni-red);">Por que Precisão MeSH = {p1_mesh['p3_neuro_symbolic_56']['precision_pct']}%?</div>
            <p style="font-size:10.3px;color:#475569;margin-top:3px;line-height:1.36;">A NLM indexa apenas 5–10 termos macro por artigo; nosso BioNER extrai ~70 achados granulares por caso (exames, doses, sintomas), superando a indexação macro em detalhe clínico.</p>
          </div>
        </div>
      </div>

      <div class="uni-footer-left">{footer_left}</div>
      <div class="uni-footer-date">{footer_date}</div>
      <div class="uni-footer-page">8</div>
    </section>

    <!-- ==================== SLIDE 9: PROVA 2 — BREAKING SENTENCES ==================== -->
    <section class="slide" data-title="Prova 2: Breaking Sentences (0.6B → 9B)" data-sub="Lei de escala local e a vitória surpreendente do Qwen2.5-7B Few-Shot" data-notes="Explicar a descoberta contraintuitiva: Qwen2.5-7B Few-Shot (85% F1, 97.5% NegEx, 10.4s) vence Chain-of-Thought e DeepSeek-R1 <think> porque modelos de raciocínio longo sofrem format drift.">
      {emblem_light}
      <div class="uni-title a-left" style="--d:60ms;">Prova 2: Breaking Sentences &amp; Lei de Escala Local</div>
      <div class="uni-subtitle a-left" style="--d:130ms;">7 configurações testadas nas sentenças oficiais (<code>breaking-sentences.md</code>) — Regex vs. 0.6B a 9B</div>
      <div class="uni-accent-bar"></div>

      <div class="body-indented" style="display:grid;grid-template-columns:1.05fr 1.15fr;gap:14px;align-items:center;">
        <div class="shot-box a-up" style="--d:130ms;height:362px;">
          <img src="images/chart_02_breaking_sentences_scale.png" alt="Breaking Sentences Scale" />
          <div class="shot-label">Lei de Escala Local · Atomic F1 × NegEx × Latência</div>
        </div>

        <div style="display:flex;flex-direction:column;gap:10px;">
          <table class="exec-table a-up" style="--d:200ms;font-size:10px;">
            <thead>
              <tr>
                <th>Exp</th><th>Prompt</th><th>F1</th><th>Quant</th><th class="col-uni">NegEx</th><th>Tempo</th>
              </tr>
            </thead>
            <tbody>
              {bs_rows_html}
            </tbody>
          </table>
          <div class="card-subtle" data-click="1" style="border-left:4px solid var(--uni-red);padding:10px 12px;">
            <div style="font-size:11px;font-weight:800;color:#991B1B;">Insight Empírico: Few-Shot &gt; Overthinking</div>
            <p style="font-size:10.2px;color:#475569;margin-top:2px;line-height:1.35;"><strong>Qwen2.5-7B Few-Shot (B3)</strong> venceu com <strong>85,0% F1</strong> e <strong>97,5% NegEx em 10,4s</strong>. CoT longo (B4: 53,3%) e <code>&lt;think&gt;</code> (B5: 75,4%) gastaram tokens teorizando e quebraram o JSON.</p>
          </div>
        </div>
      </div>

      <div class="uni-footer-left">{footer_left}</div>
      <div class="uni-footer-date">{footer_date}</div>
      <div class="uni-footer-page">9</div>
    </section>

    <!-- ==================== SLIDE 10: PROVA 3 — CHOQUE TEMPORAL 1906 ==================== -->
    <section class="slide" data-title="Prova 3: Choque Temporal de 120 Anos" data-sub="Richard Cabot (Harvard, 1906) vs. MultiCaRe (2026)" data-notes="Destacar a originalidade do experimento diacrônico de 120 anos sobre os 78 casos históricos de Harvard incluídos no nlp2learn.">
      {emblem_light}
      <div class="uni-title a-left" style="--d:60ms;">Prova 3: Choque Temporal de 120 Anos (1906 → 2026)</div>
      <div class="uni-subtitle a-left" style="--d:130ms;">Testando extratores modernos nos 78 casos de Harvard de Richard Cabot (1906)</div>
      <div class="uni-accent-bar"></div>

      <div class="body-indented" style="display:grid;grid-template-columns:1.22fr 0.98fr;gap:16px;align-items:center;">
        <div class="shot-box a-up" style="--d:140ms;height:365px;">
          <img src="images/chart_03_diachronic_and_graphrag.png" alt="Diacrônico 1906 e GraphRAG" />
          <div class="shot-label">Provas 3 &amp; 4 · Ganho Diacrônico (+525,8%) &amp; Clinical GraphRAG</div>
        </div>

        <div style="display:flex;flex-direction:column;gap:11px;">
          <div class="kpi-card green a-up" style="--d:180ms;">
            <div style="font-size:10px;font-weight:700;color:#64748B;text-transform:uppercase;">Ganho Relativo em 1906 (78 Casos)</div>
            <div class="kpi-val">+{p3_dia['relative_entity_gain_1906_pct']}%</div>
            <div class="kpi-desc">P1 Gazetteer colapsa para <strong>{p3_dia['historical_1906']['p1_gazetteer_avg_entities_per_case']}</strong> ents/caso → P3 Full salta para <strong>{p3_dia['historical_1906']['p3_neuro_symbolic_full_avg_entities_per_case']}</strong> ents/caso.</div>
          </div>

          <div class="card" data-click="1">
            <div style="font-size:12px;font-weight:800;color:var(--uni-red);margin-bottom:6px;">23 Pontes Diacrônicas Ativadas</div>
            <div style="display:grid;grid-template-columns:1fr 1fr;gap:6px;font-size:10.5px;color:#334155;">
              <div><code>albumen</code> → <strong>Albuminuria</strong> (27×)</div>
              <div><code>phthisis</code> → <strong>Tuberculosis</strong> (5×)</div>
              <div><code>morphia</code> → <strong>Morphine</strong> (4×)</div>
              <div><code>leucocytes</code> → <strong>WBC</strong> (3×)</div>
              <div><code>dropsy</code> → <strong>Edema</strong></div>
              <div><code>tarry stools</code> → <strong>Melena</strong></div>
            </div>
          </div>
        </div>
      </div>

      <div class="uni-footer-left">{footer_left}</div>
      <div class="uni-footer-date">{footer_date}</div>
      <div class="uni-footer-page">10</div>
    </section>

    <!-- ==================== SLIDE 11: PROVA 4 — GRAPHRAG & PACIENTE VIRTUAL ==================== -->
    <section class="slide" data-title="Prova 4: GraphRAG & Paciente Virtual" data-sub="Diagnóstico Diferencial Mascarado (Hit@5 62,5%) e Fidelidade 100%" data-notes="Comparar frente a frente Zero-Shot LLM, Text-RAG e Clinical GraphRAG. Mostrar como o guardrail no subgrafo zera alucinações e vazamentos no Paciente Virtual.">
      {emblem_light}
      <div class="uni-title a-left" style="--d:60ms;">Prova 4: Clinical GraphRAG &amp; Paciente Virtual</div>
      <div class="uni-subtitle a-left" style="--d:130ms;">Diagnóstico Mascarado em 24 casos-mistério + Auditoria Anti-Alucinação em entrevistas-armadilha</div>
      <div class="uni-accent-bar"></div>

      <div class="body-indented" style="display:flex;flex-direction:column;justify-content:center;gap:14px;">
        <table class="exec-table a-up" style="--d:140ms;">
          <thead>
            <tr>
              <th>Arquitetura de Diagnóstico Mascarado (24 Casos)</th>
              <th>Hit@1</th>
              <th>Hit@3</th>
              <th class="col-uni">Hit@5</th>
              <th>MRR</th>
              <th>Auditabilidade Clínica</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td>Zero-Shot LLM Puro (<code>qwen2.5-coder:7b</code>)</td>
              <td>{p4_diag['zero_shot_llm']['hit_at_1']*100:.1f}%</td>
              <td>{p4_diag['zero_shot_llm']['hit_at_3']*100:.1f}%</td>
              <td>{p4_diag['zero_shot_llm']['hit_at_5']*100:.1f}%</td>
              <td>{p4_diag['zero_shot_llm']['mrr']:.3f}</td>
              <td><span class="tag-bad">Caixa-Preta</span>Sem fontes</td>
            </tr>
            <tr>
              <td>Text-RAG Padrão (Embeddings + BM25 sem KG)</td>
              <td>{p4_diag['text_rag']['hit_at_1']*100:.1f}%</td>
              <td>{p4_diag['text_rag']['hit_at_3']*100:.1f}%</td>
              <td>{p4_diag['text_rag']['hit_at_5']*100:.1f}%</td>
              <td>{p4_diag['text_rag']['mrr']:.3f}</td>
              <td><span class="tag-bad">Diluído</span>Sem NegEx</td>
            </tr>
            <tr class="hl-row">
              <td>Clinical GraphRAG P3 (KG 2L + T-Box + NegEx)</td>
              <td>{p4_diag['graphrag']['hit_at_1']*100:.1f}%</td>
              <td><strong>{p4_diag['graphrag']['hit_at_3']*100:.1f}%</strong></td>
              <td><strong>{p4_diag['graphrag']['hit_at_5']*100:.1f}%</strong></td>
              <td><strong>{p4_diag['graphrag']['mrr']:.3f}</strong></td>
              <td><span class="tag-ok">Multi-Hop</span>Exames + Alertas</td>
            </tr>
          </tbody>
        </table>

        <div class="grid-2" data-click="1">
          <div class="card" style="border-left:4px solid #16A34A;">
            <div style="display:flex;justify-content:space-between;align-items:center;">
              <span style="font-size:12px;font-weight:800;color:#15803D;">Paciente Virtual — Fidelidade ao Prontuário</span>
              <span class="pill pill-green">66,7% → 100,0%</span>
            </div>
            <p style="font-size:11px;color:#475569;margin-top:6px;line-height:1.4;">Em 6 entrevistas-armadilha, o LLM livre confirmou achados negados em 33,3% das vezes. Ancorado no subgrafo P3, atingiu <strong>100,0% de fidelidade</strong> com zero vazamento de diagnóstico.</p>
          </div>
          <div class="card-subtle">
            <div style="font-size:11.5px;font-weight:800;color:#0F172A;margin-bottom:4px;">Exemplo Real Auditado (Endocardite)</div>
            <p style="font-size:10.6px;color:#475569;line-height:1.38;"><strong>Estudante:</strong> <em>"Notou manchas de Roth ou organomegalia?"</em><br/><strong style="color:#15803D;">Paciente P3:</strong> Confirma apenas febre (39°C) e FC 140/m; nega fielmente manchas de Roth e organomegalia conforme arestas <code>NEGATED</code>.</p>
          </div>
        </div>
      </div>

      <div class="uni-footer-left">{footer_left}</div>
      <div class="uni-footer-date">{footer_date}</div>
      <div class="uni-footer-page">11</div>
    </section>

    <!-- ==================== SLIDE 12: APLICAÇÃO AO VIVO (WORKBENCH) ==================== -->
    <section class="slide" data-title="Aplicação Prática: Workbench Web" data-sub="Full-Stack FastAPI + Auto-Ollama + Cytoscape.js (e modo offline GitHub Pages)" data-notes="Momento da demonstração ao vivo! Abrir http://127.0.0.1:8000/ com python project3/start_demo.py e mostrar as 4 abas funcionando com os modelos locais.">
      {emblem_light}
      <div class="uni-title a-left" style="--d:60ms;">Aplicação Prática: Workbench Clínico Híbrido</div>
      <div class="uni-subtitle a-left" style="--d:130ms;">4 abas interativas com auto-descoberta de modelos locais Ollama + modo standalone</div>
      <div class="uni-accent-bar"></div>

      <div class="body-indented" style="display:flex;flex-direction:column;gap:12px;">
        <div class="grid-2" style="gap:14px;height:262px;">
          <div class="shot-box dark-bg a-up" style="--d:140ms;">
            <img src="images/webapp_tab1_extractor.png" alt="Aba 1 Extrator e Grafo Cytoscape" />
            <div class="shot-label">Aba 1 · Busca DuckDB 98.6k + Grafo Cytoscape + Breaking Sentences</div>
          </div>
          <div class="shot-box dark-bg a-up" style="--d:220ms;">
            <img src="images/webapp_tab2_graphrag.png" alt="Aba 2 Clinical GraphRAG" />
            <div class="shot-label">Aba 2 · Diagnóstico Diferencial Multi-Hop + Alertas de Contraindicação</div>
          </div>
        </div>

        <div class="grid-3" style="gap:11px;">
          <div class="card-subtle" data-click="1">
            <div style="font-size:11.5px;font-weight:800;color:var(--uni-red);">Auto-Ollama Integrado</div>
            <p style="font-size:10.3px;color:#475569;margin-top:2px;"><code>start_demo.py</code> sobe Ollama + FastAPI e lista os modelos locais automaticamente nos seletores.</p>
          </div>
          <div class="card-subtle" data-click="2">
            <div style="font-size:11.5px;font-weight:800;color:#0369A1;">Aba 3: Paciente Virtual</div>
            <p style="font-size:10.3px;color:#475569;margin-top:2px;">Botões de pergunta-armadilha NegEx e teste de spoiler com banner de auditoria em tempo real.</p>
          </div>
          <div class="card-subtle" data-click="3">
            <div style="font-size:11.5px;font-weight:800;color:#15803D;">Aba 4: Painel Científico</div>
            <p style="font-size:10.3px;color:#475569;margin-top:2px;">Todas as tabelas, gráficos e métricas das 4 Provas auditáveis offline em 1 clique.</p>
          </div>
        </div>
      </div>

      <div class="uni-footer-left">{footer_left}</div>
      <div class="uni-footer-date">{footer_date}</div>
      <div class="uni-footer-page">12</div>
    </section>

    <!-- ==================== SLIDE 13: RESULTADOS CONSOLIDADOS (COUNTUP) ==================== -->
    <section class="slide" data-title="Resultados Consolidados & Auditoria" data-sub="Números comprovados + transparência total sobre limitações reais" data-notes="Consolidar os 6 grandes números com animação count-up e reforçar nossa honestidade científica sobre os pontos que ainda podem melhorar.">
      {emblem_light}
      <div class="uni-title a-left" style="--d:60ms;">Resultados Consolidados &amp; Honestidade Científica</div>
      <div class="uni-subtitle a-left" style="--d:130ms;">Impacto mensurado nas 4 Provas Empíricas + limitações auditadas</div>
      <div class="uni-accent-bar"></div>

      <div class="body-indented" style="display:flex;flex-direction:column;justify-content:center;gap:12px;">
        <div class="kpi-grid">
          <div class="kpi-card a-up" style="--d:80ms;">
            <div class="kpi-val"><span class="countup" data-to="98641" data-decimals="0" data-sep=".">98.641</span></div>
            <div class="kpi-title">Casos MultiCaRe Indexados</div>
            <div class="kpi-desc">DuckDB completo + 334 KGs profundos ({scale['total_nodes_p3']:,} nós).</div>
          </div>
          <div class="kpi-card green a-up" style="--d:150ms;">
            <div class="kpi-val"><span class="countup" data-to="81.6" data-decimals="1" data-suffix="%">81.6%</span></div>
            <div class="kpi-title">NER Gold F1 (MACCROBAT)</div>
            <div class="kpi-desc">+53,7 pp sobre o gazetteer simbólico do P1 (27,9%).</div>
          </div>
          <div class="kpi-card green a-up" style="--d:220ms;">
            <div class="kpi-val"><span class="countup" data-to="96.1" data-decimals="1" data-suffix="%">96.1%</span></div>
            <div class="kpi-title">PEFT/LoRA Weighted-F1</div>
            <div class="kpi-desc">Treinando apenas 1,31% dos pesos com marcadores [E1]/[E2].</div>
          </div>
          <div class="kpi-card blue a-up" style="--d:290ms;">
            <div class="kpi-val">+<span class="countup" data-to="525.8" data-decimals="1" data-suffix="%">525.8%</span></div>
            <div class="kpi-title">Ganho Diacrônico (1906)</div>
            <div class="kpi-desc">7,97 → 49,88 entidades/caso nos 78 casos de Harvard.</div>
          </div>
          <div class="kpi-card blue a-up" style="--d:360ms;">
            <div class="kpi-val"><span class="countup" data-to="62.5" data-decimals="1" data-suffix="%">62.5%</span></div>
            <div class="kpi-title">GraphRAG Hit@5 Diagnóstico</div>
            <div class="kpi-desc">5× acima do Text-RAG (12,5%) e quase 2× do LLM (33,3%).</div>
          </div>
          <div class="kpi-card green a-up" style="--d:430ms;">
            <div class="kpi-val"><span class="countup" data-to="100" data-decimals="0" data-suffix="%">100%</span></div>
            <div class="kpi-title">Fidelidade Paciente Virtual</div>
            <div class="kpi-desc">Zero alucinações ou spoilers vs. 66,7% sem o grafo P3.</div>
          </div>
        </div>

        <div class="sync-strip" data-click="1" style="margin-top:2px;">
          <div class="sync-item">
            <h5>Limitação 1 · Classe Rara IDENTICAL</h5>
            <p>Apenas 39 ocorrências no MACCROBAT impediram convergência do LoRA nessa classe minoritária.</p>
          </div>
          <div class="sync-item">
            <h5>Limitação 2 · Latência Breaking 7B–9B</h5>
            <p>~1–4s/sentença recomenda acionamento seletivo apenas em sentenças multi-biomarcadores.</p>
          </div>
          <div class="sync-item">
            <h5>Limitação 3 · Orquestração CPU/GPU</h5>
            <p>PyTorch em CPU multi-core contorna kernel Turing RTX 2060 e preserva VRAM para Ollama.</p>
          </div>
        </div>
      </div>

      <div class="uni-footer-left">{footer_left}</div>
      <div class="uni-footer-date">{footer_date}</div>
      <div class="uni-footer-page">13</div>
    </section>

    <!-- ==================== SLIDE 14: CONCLUSÃO & DEMO (UNICAMP DARK) ==================== -->
    <section class="slide dark" data-title="Conclusão & Demonstração Ao Vivo" data-sub="Da Regra Rígida (P1) ao Estatístico (P2) ao Neuro-Simbólico (P3)" data-notes="Fechamento agradecendo ao Prof. André Santanchè e à turma de MC896, convidando para a demonstração ao vivo no Workbench Web.">
      <svg style="position:absolute;inset:0;pointer-events:none;" width="960" height="540" viewBox="0 0 960 540">
        <circle cx="880" cy="110" r="195" fill="none" stroke="#FCA5A5" stroke-width="1.5" opacity="0.22" class="spin-slow" stroke-dasharray="12 10" />
        <circle cx="880" cy="110" r="130" fill="none" stroke="#FFFFFF" stroke-width="1" opacity="0.14" />
      </svg>

      {emblem_dark}
      <div class="uni-title a-left" style="--d:60ms;">Conclusão &amp; Demonstração Ao Vivo</div>
      <div class="uni-subtitle a-left" style="--d:130ms;">Da Regra Rígida (P1) ao Estatístico (P2) ao Neuro-Simbólico com LMs (P3)</div>
      <div class="uni-accent-bar"></div>

      <div class="body-indented" style="display:flex;flex-direction:column;justify-content:center;gap:16px;">
        <div class="grid-3" style="gap:15px;">
          <div data-click="1" style="background:rgba(255,255,255,0.1);border:1px solid rgba(252,165,165,0.4);border-top:4px solid #FCA5A5;border-radius:10px;padding:16px;">
            <div style="font-size:22px;font-weight:800;color:#FCA5A5;margin-bottom:5px;">01</div>
            <h3 style="font-size:14.5px;font-weight:700;color:#FFFFFF;margin-bottom:7px;">Encoders + PEFT/LoRA</h3>
            <p style="font-size:11.3px;line-height:1.45;color:#FEE2E2;">Superam gazetteers em <strong>+53,7 pp F1</strong> no MACCROBAT Gold e adaptam relações clínicas ajustando apenas <strong>1,31% dos pesos</strong>.</p>
          </div>
          <div data-click="2" style="background:rgba(255,255,255,0.1);border:1px solid rgba(134,239,172,0.4);border-top:4px solid #86EFAC;border-radius:10px;padding:16px;">
            <div style="font-size:22px;font-weight:800;color:#86EFAC;margin-bottom:5px;">02</div>
            <h3 style="font-size:14.5px;font-weight:700;color:#FFFFFF;margin-bottom:7px;">Decoders 7B Locais</h3>
            <p style="font-size:11.3px;line-height:1.45;color:#FEE2E2;">Qwen2.5-7B Few-Shot domina o <strong>Breaking Sentences</strong> (97,5% NegEx em 10,4s) e dá fluidez conversacional ao Paciente Virtual.</p>
          </div>
          <div data-click="3" style="background:rgba(255,255,255,0.1);border:1px solid rgba(125,211,252,0.4);border-top:4px solid #7DD3FC;border-radius:10px;padding:16px;">
            <div style="font-size:22px;font-weight:800;color:#7DD3FC;margin-bottom:5px;">03</div>
            <h3 style="font-size:14.5px;font-weight:700;color:#FFFFFF;margin-bottom:7px;">Grafo como Guardrail</h3>
            <p style="font-size:11.3px;line-height:1.45;color:#FEE2E2;">Eleva o diagnóstico diferencial para <strong>62,5% Hit@5</strong> e garante <strong>100% de fidelidade</strong> anti-alucinação em entrevistas clínicas.</p>
          </div>
        </div>

        <div data-click="4" style="background:rgba(0,0,0,0.32);border:1px solid rgba(252,165,165,0.45);border-radius:10px;padding:14px 18px;display:flex;align-items:center;justify-content:space-between;gap:14px;">
          <div>
            <div style="font-size:13px;font-weight:700;color:#FFFFFF;">Obrigado! Abrimos agora para Demonstração Ao Vivo &amp; Perguntas</div>
            <div style="font-size:10.8px;color:#FCA5A5;margin-top:3px;">GitHub: <code>github.com/pucheranni/Natural_Languages_Processing_MC8962026s2</code> · Suite 7/7 Testes OK</div>
          </div>
          <span class="pill pill-red">IC-UNICAMP · MC896</span>
        </div>
      </div>

      <div class="uni-footer-left">{footer_left}</div>
      <div class="uni-footer-date">{footer_date}</div>
      <div class="uni-footer-page">14</div>
    </section>

    <div id="progress-bar" style="width:7.14%;"></div>
  </div>
</div>

<!-- Presenter HUD Controls -->
<div id="hud-nav" title="Teclado: Setas / Espaço / O (Visão Geral) / N (Notas) / F (Tela Cheia)">
  <button id="btn-prev" type="button">◀</button>
  <span id="hud-counter">1 / 14</span>
  <button id="btn-next" type="button">▶</button>
  <button id="btn-notes" type="button" title="Roteiro do Apresentador (N)">✎</button>
  <button id="btn-ov" type="button" title="Visão Geral (O)">⊞</button>
  <button id="btn-fs" type="button" title="Tela Cheia (F)">⛶</button>
</div>

<div id="notes-drawer"><strong>Roteiro do Apresentador (tecla N):</strong> <span id="notes-text"></span></div>
<div id="jump-indicator"></div>

<div id="overview">
  <div class="ov-header">
    <div>
      <h2 style="font-size:20px;font-weight:800;">Visão Geral — ClinicalExtractorinator 3.0 (IC-UNICAMP)</h2>
      <p style="font-size:12px;color:#94A3B8;margin-top:3px;">Clique em qualquer slide para saltar · Pressione O ou Esc para fechar</p>
    </div>
    <button id="btn-ov-close" type="button" style="background:#CC0000;color:#FFFFFF;border:none;border-radius:6px;padding:8px 16px;font-weight:700;cursor:pointer;">Fechar (Esc)</button>
  </div>
  <div class="ov-grid" id="ov-grid"></div>
</div>

<script>
(function () {{
  const deck = document.getElementById("deck");
  const slides = Array.from(document.querySelectorAll(".slide"));
  const totalSlides = slides.length;
  const progressBar = document.getElementById("progress-bar");
  const hudCounter = document.getElementById("hud-counter");
  const overview = document.getElementById("overview");
  const ovGrid = document.getElementById("ov-grid");
  const jumpBox = document.getElementById("jump-indicator");
  const notesDrawer = document.getElementById("notes-drawer");
  const notesText = document.getElementById("notes-text");

  let current = 0;
  let currentClick = 0;
  let jumpBuffer = "";
  let jumpTimer = null;

  function fitDeck() {{
    const scale = Math.min(window.innerWidth / 960, window.innerHeight / 540);
    deck.style.transform = `scale(${{scale}})`;
  }}
  window.addEventListener("resize", fitDeck);
  fitDeck();

  function maxClicksForSlide(slide) {{
    let m = 0;
    slide.querySelectorAll("[data-click]").forEach((el) => {{
      const n = parseInt(el.getAttribute("data-click"), 10) || 0;
      if (n > m) m = n;
    }});
    return m;
  }}

  function applyClicks(slide) {{
    slide.querySelectorAll("[data-click]").forEach((el) => {{
      const n = parseInt(el.getAttribute("data-click"), 10) || 0;
      el.classList.toggle("revealed", n <= currentClick);
    }});
  }}

  function runCountUps(slide) {{
    slide.querySelectorAll(".countup").forEach((el) => {{
      const to = parseFloat(el.getAttribute("data-to")) || 0;
      const decimals = parseInt(el.getAttribute("data-decimals"), 10) || 0;
      const suffix = el.getAttribute("data-suffix") || "";
      const sep = el.getAttribute("data-sep") || "";
      const duration = 1100;
      const start = performance.now();

      function formatVal(v) {{
        const fixed = v.toFixed(decimals);
        if (!sep) return fixed + suffix;
        const parts = fixed.split(".");
        parts[0] = parts[0].replace(/\\B(?=(\\d{{3}})+(?!\\d))/g, sep);
        return (parts[1] ? `${{parts[0]}}.${{parts[1]}}` : parts[0]) + suffix;
      }}

      function tick(now) {{
        const p = Math.min(1, (now - start) / duration);
        const eased = p === 1 ? 1 : 1 - Math.pow(2, -10 * p);
        el.textContent = formatVal(to * eased);
        if (p < 1) requestAnimationFrame(tick);
      }}
      requestAnimationFrame(tick);
    }});
  }}

  function goToSlide(idx, revealAll = false) {{
    current = Math.max(0, Math.min(totalSlides - 1, idx));
    slides.forEach((s, i) => s.classList.toggle("active", i === current));
    const activeSlide = slides[current];
    currentClick = revealAll ? maxClicksForSlide(activeSlide) : 0;
    applyClicks(activeSlide);
    runCountUps(activeSlide);

    progressBar.style.width = `${{((current + 1) / totalSlides) * 100}}%`;
    hudCounter.textContent = `${{current + 1}} / ${{totalSlides}}`;
    notesText.textContent = activeSlide.getAttribute("data-notes") || "";
    try {{ history.replaceState(null, "", `#${{current + 1}}`); }} catch (_) {{}}
    Array.from(ovGrid.children).forEach((item, i) => item.classList.toggle("current", i === current));
  }}

  function next() {{
    const activeSlide = slides[current];
    const maxC = maxClicksForSlide(activeSlide);
    if (currentClick < maxC) {{
      currentClick++;
      applyClicks(activeSlide);
    }} else if (current < totalSlides - 1) {{
      goToSlide(current + 1, false);
    }}
  }}

  function prev() {{
    if (currentClick > 0) {{
      currentClick--;
      applyClicks(slides[current]);
    }} else if (current > 0) {{
      goToSlide(current - 1, true);
    }}
  }}

  function buildOverview() {{
    ovGrid.innerHTML = "";
    slides.forEach((s, i) => {{
      const item = document.createElement("div");
      item.className = "ov-item" + (i === current ? " current" : "");
      item.innerHTML = `<div class="ov-num">SLIDE ${{i + 1}}</div><div class="ov-title">${{s.getAttribute("data-title") || ""}}</div><div class="ov-sub">${{s.getAttribute("data-sub") || ""}}</div>`;
      item.addEventListener("click", () => {{ overview.classList.remove("open"); goToSlide(i, true); }});
      ovGrid.appendChild(item);
    }});
  }}

  function toggleFullscreen() {{
    if (!document.fullscreenElement) document.documentElement.requestFullscreen?.().catch(() => {{}});
    else document.exitFullscreen?.().catch(() => {{}});
  }}

  buildOverview();
  const hashNum = parseInt((location.hash || "").replace("#", ""), 10);
  goToSlide(Number.isFinite(hashNum) && hashNum >= 1 && hashNum <= totalSlides ? hashNum - 1 : 0, false);

  document.getElementById("btn-next").addEventListener("click", (e) => {{ e.stopPropagation(); next(); }});
  document.getElementById("btn-prev").addEventListener("click", (e) => {{ e.stopPropagation(); prev(); }});
  document.getElementById("btn-ov").addEventListener("click", (e) => {{ e.stopPropagation(); overview.classList.toggle("open"); }});
  document.getElementById("btn-notes").addEventListener("click", (e) => {{ e.stopPropagation(); notesDrawer.classList.toggle("open"); }});
  document.getElementById("btn-fs").addEventListener("click", (e) => {{ e.stopPropagation(); toggleFullscreen(); }});
  document.getElementById("btn-ov-close").addEventListener("click", () => overview.classList.remove("open"));

  deck.addEventListener("click", () => {{ if (!overview.classList.contains("open")) next(); }});

  window.addEventListener("keydown", (e) => {{
    if (e.key === "o" || e.key === "O") {{ e.preventDefault(); overview.classList.toggle("open"); return; }}
    if (e.key === "n" || e.key === "N") {{ e.preventDefault(); notesDrawer.classList.toggle("open"); return; }}
    if (e.key === "Escape" && overview.classList.contains("open")) {{ overview.classList.remove("open"); return; }}
    if (overview.classList.contains("open")) return;
    if (e.key === "f" || e.key === "F") {{ e.preventDefault(); toggleFullscreen(); return; }}
    if (["ArrowRight", " ", "PageDown", "ArrowDown"].includes(e.key)) {{ e.preventDefault(); next(); }}
    else if (["ArrowLeft", "PageUp", "ArrowUp", "Backspace"].includes(e.key)) {{ e.preventDefault(); prev(); }}
    else if (/^[0-9]$/.test(e.key)) {{
      jumpBuffer += e.key;
      jumpBox.textContent = `Ir para slide: ${{jumpBuffer}}`;
      jumpBox.style.display = "block";
      clearTimeout(jumpTimer);
      jumpTimer = setTimeout(() => {{ jumpBuffer = ""; jumpBox.style.display = "none"; }}, 1800);
    }} else if (e.key === "Enter" && jumpBuffer) {{
      const target = parseInt(jumpBuffer, 10);
      jumpBuffer = ""; jumpBox.style.display = "none";
      if (target >= 1 && target <= totalSlides) goToSlide(target - 1, false);
    }}
  }});
}})();
</script>
</body>
</html>
"""
    (SLIDES_DIR / "apresentacao_p3_storytelling.html").write_text(full_html, encoding="utf-8")
    print(f"  -> Keynote UNICAMP HTML salvo em {SLIDES_DIR / 'apresentacao_p3_storytelling.html'}")


def _launch_playwright_browser(p):
    """Launches Playwright Chromium, falling back to pre-installed Edge/Chrome on Windows."""
    for kwargs in (
        {"headless": True},
        {"channel": "msedge", "headless": True},
        {"channel": "chrome", "headless": True},
    ):
        try:
            return p.chromium.launch(**kwargs)
        except Exception:
            continue
    raise RuntimeError("Nenhum navegador Chromium/Edge/Chrome disponível para o Playwright.")


def capture_webapp_screenshots():
    """Captures 4 real screenshots of the Web Workbench via Playwright Chromium BEFORE rendering PDF slides."""
    from playwright.sync_api import sync_playwright

    webapp_uri = (WEBAPP_DIR / "index.html").as_uri()
    with sync_playwright() as p:
        browser = _launch_playwright_browser(p)
        wpage = browser.new_page(viewport={"width": 1440, "height": 900})
        wpage.goto(webapp_uri, wait_until="networkidle")
        wpage.wait_for_timeout(1200)
        tab_files = [
            ("tab1", "webapp_tab1_extractor.png"),
            ("tab2", "webapp_tab2_graphrag.png"),
            ("tab3", "webapp_tab3_virtual_patient.png"),
            ("tab4", "webapp_tab4_benchmarks.png"),
        ]
        for idx, (tid, fname) in enumerate(tab_files):
            wpage.locator(f"nav.tabs button:nth-child({idx + 1})").click()
            wpage.wait_for_timeout(700)
            wpage.screenshot(path=str(IMG_DIR / fname), full_page=False)
            print(f"  -> Screenshot salvo: {IMG_DIR / fname}")
        browser.close()


def export_slides_pdf():
    """Renders slides-projeto3.pdf via Playwright Chromium in exact 960x540 16:9 geometry."""
    from playwright.sync_api import sync_playwright

    slides_uri = (SLIDES_DIR / "apresentacao_p3_storytelling.html").as_uri()
    pdf_path = SLIDES_DIR / "slides-projeto3.pdf"

    with sync_playwright() as p:
        browser = _launch_playwright_browser(p)
        page = browser.new_page(viewport={"width": 960, "height": 540})
        page.goto(slides_uri, wait_until="networkidle")
        page.wait_for_timeout(500)
        page.pdf(
            path=str(pdf_path),
            width="960px",
            height="540px",
            margin={"top": "0px", "right": "0px", "bottom": "0px", "left": "0px"},
            print_background=True,
        )
        print(f"  -> PDF de slides UNICAMP exportado: {pdf_path}")
        browser.close()


def main():
    master = json.loads((PROC_DIR / "master_p3_benchmark_results.json").read_text(encoding="utf-8"))
    print("[1/4] Construindo payload & Workbench Web Híbrido (4 Abas + Auto-Ollama)...")
    embedded = _build_embedded_payload(master)
    build_webapp_html(embedded)
    print("[2/4] Capturando 4 Screenshots reais do Workbench Web via Playwright...")
    capture_webapp_screenshots()
    print("[3/4] Construindo Keynote HTML Executivo IC-UNICAMP (14 Slides 960x540)...")
    build_storytelling_keynote_html(master)
    print("[4/4] Renderizando slides-projeto3.pdf via Playwright...")
    export_slides_pdf()
    print("[OK] Webapp, Screenshots, Keynote UNICAMP e PDF concluídos!")


if __name__ == "__main__":
    main()
