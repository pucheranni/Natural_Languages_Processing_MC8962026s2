"""
keynote_unicamp_builder.py — Keynote Storytelling IC-UNICAMP (16 Slides 960x540 · Visual Clean & Dinâmico).
Melhorias aplicadas:
- Logo OFICIAL da UNICAMP (`unicamp-logo.svg` e variante clara `unicamp-logo-white.svg` para slides escuros).
- Paleta calma e sofisticada: fundo escuro em Obsidian Slate (#0B1120 → #162033), fundo claro em branco puro (#FFFFFF),
  usando o vermelho oficial da UNICAMP (#DA251D) apenas como acento cirúrgico (nunca fundo vermelho cansativo!).
- Dinâmica real: transições direcionais suaves entre slides, barras que crescem animadas ao revelar (`data-bar-w`),
  Bento grid assimétrico, trilha evolutiva P1→P2→P3 desenhada em SVG, Bar Race animado no Breaking Sentences,
  e as 5 cenas interativas estilo 3Blue1Brown (Manim SVG 60 FPS).
"""

import shutil
from pathlib import Path


def build_unicamp_storytelling_keynote(master: dict, img_dir: Path, slides_dir: Path) -> Path:
    slide_img_dir = slides_dir / "images"
    slide_img_dir.mkdir(parents=True, exist_ok=True)
    for png in img_dir.glob("*.png"):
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

    logo_light = '<img src="images/unicamp-logo.svg" class="uni-logo a-pop" alt="UNICAMP" />'
    logo_dark = '<img src="images/unicamp-logo-white.svg" class="uni-logo a-pop" alt="UNICAMP" />'
    footer_left = "IC-UNICAMP · MC896 Processamento de Línguas Naturais (2026.2)"
    footer_date = "30 Nov 2026"

    ner_p1 = p1_ner["P1_Symbolic_Gazetteer"]["f1"] * 100
    ner_p3 = p1_ner["P3_Transformer_BioNER"]["f1"] * 100
    rec_p1 = p1_ner["P1_Symbolic_Gazetteer"]["recall"] * 100
    rec_p3 = p1_ner["P3_Transformer_BioNER"]["recall"] * 100
    lora_wf1 = p1_re["M5_PEFT_LoRA_EntityMarkers"]["weighted_f1"] * 100
    bs_win = next((v for k, v in p2_bs.items() if k.startswith("B3")), next(iter(p2_bs.values())))

    # Pick key Breaking Sentences rows for clean animated bar race
    def _bs_f1(prefix: str, fallback: float) -> float:
        m = next((v for k, v in p2_bs.items() if k.startswith(prefix)), None)
        return round(m["atomic_f1"] * 100, 1) if m else fallback

    bs_b0 = _bs_f1("B0", 37.5)
    bs_b4 = _bs_f1("B4", 53.3)
    bs_b5 = _bs_f1("B5", 75.4)
    bs_b6 = _bs_f1("B6", 79.7)
    bs_b3 = _bs_f1("B3", 85.0)

    full_html = f"""<!DOCTYPE html>
<html lang="pt-BR">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>ClinicalExtractorinator 3.0 — IC-UNICAMP | MC896 Projeto 3</title>
<link rel="icon" type="image/svg+xml" href="images/unicamp-logo.svg" />
<style>
  :root {{
    --uni-red: #DA251D;
    --uni-red-soft: #FEF2F2;
    --ink: #0F172A;
    --ink-soft: #475569;
    --muted: #64748B;
    --line: #E2E8F0;
    --surface: #F8FAFC;
    --blue: #0284C7;
    --green: #16A34A;
    --amber: #D97706;
  }}

  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  html, body {{
    width: 100%; height: 100%; overflow: hidden; background: #070B14;
    font-family: "Segoe UI", system-ui, -apple-system, Arial, sans-serif;
    user-select: none; -webkit-font-smoothing: antialiased;
  }}

  #stage-wrap {{
    position: fixed; inset: 0; display: flex; align-items: center; justify-content: center;
    background: radial-gradient(circle at center, #11192C 0%, #060911 100%);
  }}
  #deck {{
    position: relative; width: 960px; height: 540px; transform-origin: center center;
    overflow: hidden; box-shadow: 0 32px 96px rgba(0,0,0,0.72); background: #FFFFFF;
  }}

  /* Directional smooth slide transitions */
  .slide {{
    position: absolute; inset: 0; width: 960px; height: 540px;
    background: #FFFFFF; color: var(--ink);
    opacity: 0; pointer-events: none;
    transform: translateX(32px);
    transition: opacity 0.42s cubic-bezier(0.22, 1, 0.36, 1), transform 0.48s cubic-bezier(0.22, 1, 0.36, 1);
    overflow: hidden;
  }}
  .slide.prev-out {{ transform: translateX(-32px); }}
  .slide.active {{ opacity: 1; pointer-events: auto; transform: translateX(0); }}

  /* Calm Obsidian Slate Dark Slides (zero harsh red background!) */
  .slide.dark {{
    background: radial-gradient(circle at 82% 18%, #1E293B 0%, #0F172A 52%, #090E1A 100%);
    color: #F8FAFC;
  }}

  @keyframes a-up {{ 0% {{ opacity: 0; transform: translateY(16px); }} 100% {{ opacity: 1; transform: none; }} }}
  @keyframes a-left {{ 0% {{ opacity: 0; transform: translateX(-20px); }} 100% {{ opacity: 1; transform: none; }} }}
  @keyframes a-pop {{ 0% {{ opacity: 0; transform: scale(0.84); }} 100% {{ opacity: 1; transform: none; }} }}
  @keyframes spin {{ to {{ transform: rotate(360deg); }} }}
  @keyframes dash-flow {{ to {{ stroke-dashoffset: -28; }} }}
  @keyframes glow-pulse {{ 0%, 100% {{ opacity: 0.65; }} 50% {{ opacity: 1; }} }}

  .spin-slow {{ transform-box: fill-box; transform-origin: center; animation: spin 46s linear infinite; }}
  .spin-rev {{ transform-box: fill-box; transform-origin: center; animation: spin 64s linear infinite reverse; }}
  .m-flow {{ stroke-dasharray: 8 6; animation: dash-flow 1.35s linear infinite; }}
  .m-pulse {{ animation: glow-pulse 2.2s ease-in-out infinite; }}

  .m-draw {{
    stroke-dasharray: 380; stroke-dashoffset: 380;
    transition: stroke-dashoffset 0.95s cubic-bezier(0.22, 1, 0.36, 1), opacity 0.4s ease;
  }}
  .revealed .m-draw, .m-draw.revealed, .slide.active .m-draw-auto {{ stroke-dashoffset: 0; }}

  .slide.active .a-up {{ animation: 0.56s cubic-bezier(0.2, 0.8, 0.2, 1) both a-up; animation-delay: var(--d, 0ms); }}
  .slide.active .a-left {{ animation: 0.56s cubic-bezier(0.2, 0.8, 0.2, 1) both a-left; animation-delay: var(--d, 0ms); }}
  .slide.active .a-pop {{ animation: 0.46s cubic-bezier(0.2, 0.8, 0.2, 1) both a-pop; animation-delay: var(--d, 0ms); }}

  [data-click] {{
    opacity: 0; transform: translateY(12px);
    transition: opacity 0.44s cubic-bezier(0.22, 1, 0.36, 1), transform 0.44s cubic-bezier(0.22, 1, 0.36, 1);
  }}
  [data-click].revealed {{ opacity: 1; transform: none; }}
  svg [data-click] {{ transform: none; }}

  /* Official UNICAMP Logo Slot */
  .uni-logo {{
    position: absolute; left: 26px; top: 28px; width: 48px; height: 54px;
    object-fit: contain; pointer-events: none;
  }}
  .uni-title {{
    position: absolute; left: 92px; top: 28px; width: 830px;
    font-size: 26px; font-weight: 800; line-height: 1.12; color: var(--ink); letter-spacing: -0.02em;
  }}
  .slide.dark .uni-title {{ color: #F8FAFC; }}
  .uni-subtitle {{
    position: absolute; left: 92px; top: 61px; width: 830px;
    font-size: 14px; font-weight: 600; line-height: 1.25; color: var(--muted);
  }}
  .slide.dark .uni-subtitle {{ color: #94A3B8; }}
  .uni-accent-bar {{
    position: absolute; left: 92px; top: 86px; width: 48px; height: 3px;
    border-radius: 2px; background: var(--uni-red);
  }}

  .uni-footer-left {{ position: absolute; left: 26px; top: 517px; font-size: 10px; font-weight: 600; color: #94A3B8; }}
  .uni-footer-date {{ position: absolute; left: 730px; top: 517px; width: 184px; text-align: right; font-size: 10px; font-weight: 600; color: #94A3B8; }}
  .uni-footer-page {{ position: absolute; left: 920px; top: 517px; width: 22px; text-align: right; font-size: 10.5px; font-weight: 800; color: var(--uni-red); }}
  .slide.dark .uni-footer-left, .slide.dark .uni-footer-date {{ color: #64748B; }}

  .body-indented {{ position: absolute; left: 92px; right: 38px; top: 104px; bottom: 34px; }}

  /* Modern UI Primitives */
  .pill {{
    display: inline-flex; align-items: center; gap: 6px; padding: 4px 11px; border-radius: 999px;
    font-size: 10px; font-weight: 700; letter-spacing: 0.05em; text-transform: uppercase; white-space: nowrap;
  }}
  .pill-red {{ background: var(--uni-red); color: #FFFFFF; }}
  .pill-soft-red {{ background: #FEE2E2; color: #991B1B; }}
  .pill-blue {{ background: #E0F2FE; color: #0369A1; }}
  .pill-green {{ background: #DCFCE7; color: #166534; }}
  .pill-amber {{ background: #FEF3C7; color: #92400E; }}
  .pill-slate {{ background: rgba(255,255,255,0.08); color: #E2E8F0; border: 1px solid rgba(255,255,255,0.16); }}

  .grid-2 {{ display: grid; grid-template-columns: 1fr 1fr; gap: 15px; }}
  .grid-3 {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 14px; }}

  .card {{
    background: #FFFFFF; border: 1px solid var(--line); border-radius: 12px;
    padding: 15px 16px; box-shadow: 0 4px 20px rgba(15, 23, 42, 0.045);
  }}
  .card-subtle {{
    background: var(--surface); border: 1px solid var(--line); border-radius: 11px; padding: 13px 15px;
  }}

  /* 3b1b Dark Canvas */
  .manim-canvas {{
    background: radial-gradient(circle at 20% 20%, #162033 0%, #0B1120 100%);
    border: 1px solid #334155; border-radius: 12px;
    box-shadow: 0 12px 30px rgba(15, 23, 42, 0.18); overflow: hidden; position: relative;
  }}
  .manim-badge {{
    position: absolute; top: 8px; right: 10px;
    background: rgba(15, 23, 42, 0.88); color: #38BDF8; border: 1px solid rgba(56, 189, 248, 0.35);
    font-size: 9.5px; font-weight: 700; padding: 2px 8px; border-radius: 999px;
  }}
  .emb-dot {{ transition: cx 1.15s cubic-bezier(0.22, 1, 0.36, 1), cy 1.15s cubic-bezier(0.22, 1, 0.36, 1); }}
  .emb-halo {{ opacity: 0; transition: opacity 0.8s ease 0.45s; }}
  .emb-separated .emb-halo {{ opacity: 1; }}

  /* Animated Growing Bars */
  .bar-row {{ margin-bottom: 11px; }}
  .bar-head {{ display: flex; justify-content: space-between; font-size: 11.5px; font-weight: 700; color: var(--ink); margin-bottom: 4px; }}
  .bar-bg {{ height: 18px; background: #E2E8F0; border-radius: 999px; overflow: hidden; }}
  .bar-fill {{
    height: 100%; width: 0%; border-radius: 999px;
    display: flex; align-items: center; justify-content: flex-end; padding-right: 9px;
    font-size: 10px; font-weight: 800; color: #FFFFFF; white-space: nowrap;
    transition: width 1.05s cubic-bezier(0.22, 1, 0.36, 1);
  }}

  /* Browser Frame for Live App */
  .browser-frame {{
    border-radius: 11px; overflow: hidden; border: 1px solid #CBD5E1; background: #0B1120;
    box-shadow: 0 12px 28px rgba(15, 23, 42, 0.14); display: flex; flex-direction: column;
  }}
  .browser-bar {{
    height: 22px; background: #1E293B; display: flex; align-items: center; gap: 5px; padding: 0 10px;
    border-bottom: 1px solid #334155;
  }}
  .b-dot {{ width: 7px; height: 7px; border-radius: 50%; }}
  .browser-url {{ margin-left: 8px; font-size: 9px; color: #94A3B8; font-family: monospace; }}
  .browser-frame img {{ width: 100%; flex: 1; object-fit: cover; object-position: top; display: block; }}

  .shot-box {{
    border-radius: 11px; overflow: hidden; border: 1px solid #CBD5E1; background: #FFFFFF;
    box-shadow: 0 10px 26px rgba(15, 23, 42, 0.08); position: relative;
    display: flex; align-items: center; justify-content: center;
  }}
  .shot-box img {{ width: 100%; height: 100%; object-fit: contain; display: block; }}

  /* KPI Grid */
  .kpi-grid {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 12px; }}
  .kpi-card {{
    background: #FFFFFF; border: 1px solid var(--line); border-left: 4px solid var(--uni-red);
    border-radius: 11px; padding: 13px 15px; box-shadow: 0 4px 16px rgba(15, 23, 42, 0.04);
  }}
  .kpi-card.green {{ border-left-color: var(--green); }}
  .kpi-card.blue {{ border-left-color: var(--blue); }}
  .kpi-val {{ font-size: 29px; font-weight: 800; color: var(--ink); line-height: 1.05; font-variant-numeric: tabular-nums; }}
  .kpi-card.green .kpi-val {{ color: #15803D; }}
  .kpi-card.blue .kpi-val {{ color: #0369A1; }}
  .kpi-title {{ font-size: 12px; font-weight: 700; color: var(--ink); margin-top: 4px; }}
  .kpi-desc {{ font-size: 10.3px; color: var(--muted); line-height: 1.32; margin-top: 2px; }}

  /* Pipeline Flow */
  .flow-grid {{ display: grid; grid-template-columns: repeat(5, 1fr); gap: 11px; align-items: stretch; }}
  .flow-step {{
    background: #FFFFFF; border: 1px solid var(--line); border-radius: 11px;
    padding: 14px 12px; position: relative; display: flex; flex-direction: column; gap: 6px;
    box-shadow: 0 4px 14px rgba(15, 23, 42, 0.04);
  }}
  .flow-step::after {{
    content: "→"; position: absolute; right: -12px; top: 44%;
    font-size: 15px; font-weight: 800; color: var(--blue); z-index: 2;
  }}
  .flow-step:last-child::after {{ display: none; }}
  .flow-num {{
    width: 24px; height: 24px; border-radius: 50%; background: var(--ink); color: #FFFFFF;
    font-size: 11px; font-weight: 800; display: flex; align-items: center; justify-content: center;
  }}
  .flow-step h4 {{ font-size: 12.2px; font-weight: 800; color: var(--ink); line-height: 1.22; }}
  .flow-step p {{ font-size: 10.6px; line-height: 1.38; color: var(--ink-soft); }}
  .flow-tag {{
    display: inline-block; align-self: flex-start; font-size: 9.2px; font-weight: 700;
    color: #0369A1; background: #E0F2FE; padding: 2px 7px; border-radius: 4px; margin-top: auto;
  }}

  /* HUD, Notes & Overview */
  #progress-bar {{ position: absolute; left: 0; bottom: 0; height: 3px; background: var(--uni-red); transition: width 0.3s ease; z-index: 40; }}
  #hud-nav {{
    position: fixed; right: 14px; top: 12px; display: flex; align-items: center; gap: 5px;
    background: rgba(15, 23, 42, 0.86); border: 1px solid rgba(255,255,255,0.14);
    border-radius: 999px; padding: 5px 10px; color: #E2E8F0; font-size: 11px; font-weight: 600;
    opacity: 0.22; transition: opacity 0.2s ease; z-index: 90; backdrop-filter: blur(6px);
  }}
  #hud-nav:hover {{ opacity: 1; }}
  #hud-nav button {{
    background: transparent; border: none; color: #FFFFFF; font-family: inherit;
    font-size: 12px; font-weight: 700; cursor: pointer; padding: 3px 7px; border-radius: 6px;
  }}
  #hud-nav button:hover {{ background: rgba(218, 37, 29, 0.45); }}

  #notes-drawer {{
    position: fixed; left: 50%; bottom: 14px; transform: translateX(-50%);
    width: min(860px, 92vw); background: rgba(15, 23, 42, 0.96); color: #E2E8F0;
    border: 1px solid #334155; border-left: 4px solid var(--uni-red); border-radius: 10px; padding: 12px 16px;
    font-size: 12.5px; line-height: 1.45; display: none; z-index: 95;
  }}
  #notes-drawer.open {{ display: block; }}
  #notes-drawer strong {{ color: #38BDF8; }}

  #jump-indicator {{
    position: fixed; right: 20px; bottom: 20px; background: #0F172A; color: #FFFFFF;
    padding: 8px 14px; border-radius: 8px; font-size: 13px; font-weight: 700;
    display: none; z-index: 100; border: 1px solid var(--uni-red);
  }}

  #overview {{
    position: fixed; inset: 0; background: rgba(9, 14, 26, 0.96); z-index: 200;
    display: none; flex-direction: column; padding: 28px 36px; overflow-y: auto;
  }}
  #overview.open {{ display: flex; }}
  .ov-header {{ display: flex; justify-content: space-between; align-items: center; color: #FFFFFF; margin-bottom: 18px; }}
  .ov-grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(220px, 1fr)); gap: 14px; }}
  .ov-item {{
    background: #131D31; border: 2px solid rgba(255,255,255,0.1); border-radius: 10px;
    padding: 13px; cursor: pointer; color: #E2E8F0; transition: all 0.15s ease;
  }}
  .ov-item:hover {{ border-color: #38BDF8; transform: translateY(-2px); }}
  .ov-item.current {{ border-color: var(--uni-red); background: #1E293B; }}
  .ov-num {{ font-size: 10.5px; font-weight: 800; color: #38BDF8; margin-bottom: 4px; }}
  .ov-title {{ font-size: 12.5px; font-weight: 700; color: #FFFFFF; margin-bottom: 3px; }}
  .ov-sub {{ font-size: 10.5px; color: #94A3B8; line-height: 1.32; }}

  @media print {{
    @page {{ size: 960px 540px; margin: 0; }}
    html, body {{ width: 960px; height: auto; overflow: visible !important; background: #FFFFFF !important; }}
    #stage-wrap {{ position: static; display: block; background: none; }}
    #deck {{ width: 960px; height: auto; transform: none !important; box-shadow: none; overflow: visible; }}
    .slide {{ position: relative !important; opacity: 1 !important; transform: none !important; pointer-events: auto !important; page-break-after: always; break-after: page; }}
    [data-click] {{ opacity: 1 !important; transform: none !important; }}
    .m-draw {{ stroke-dashoffset: 0 !important; }}
    .emb-halo {{ opacity: 1 !important; }}
    #hud-nav, #overview, #jump-indicator, #notes-drawer, #progress-bar {{ display: none !important; }}
  }}
</style>
</head>
<body>
<div id="stage-wrap">
  <div id="deck">

    <!-- ==================== SLIDE 1: CAPA (CALM OBSIDIAN SLATE + OFFICIAL UNICAMP LOGO) ==================== -->
    <section class="slide dark active" data-title="ClinicalExtractorinator 3.0" data-sub="Da leitura rígida ao raciocínio clínico auditável · IC-UNICAMP" data-notes="Dar boas-vindas ao Prof. André Santanchè e à turma. Apresentar o objetivo central: transformar prontuários escritos em texto livre em um mapa de conhecimento médico confiável e interativo.">
      <svg style="position:absolute;inset:0;pointer-events:none;" width="960" height="540" viewBox="0 0 960 540">
        <circle cx="840" cy="120" r="215" fill="none" stroke="#38BDF8" stroke-width="1.2" opacity="0.16" class="spin-slow" stroke-dasharray="14 10" />
        <circle cx="840" cy="120" r="145" fill="none" stroke="#DA251D" stroke-width="1.2" opacity="0.24" class="spin-rev" stroke-dasharray="8 8" />
        <circle cx="95" cy="480" r="120" fill="none" stroke="#38BDF8" stroke-width="1" opacity="0.12" stroke-dasharray="10 10" />
      </svg>

      <img src="images/unicamp-logo-white.svg" alt="UNICAMP" class="a-pop" style="position:absolute;left:50px;top:34px;height:62px;--d:0ms;" />
      <div class="a-pop" style="position:absolute;left:120px;top:43px;--d:60ms;">
        <div style="font-size:13px;font-weight:800;letter-spacing:0.06em;color:#F8FAFC;">UNICAMP · INSTITUTO DE COMPUTAÇÃO</div>
        <div style="font-size:11px;font-weight:600;color:#94A3B8;margin-top:2px;">MC896 Processamento de Línguas Naturais · 2026.2</div>
      </div>

      <div style="position:absolute;left:50px;top:134px;width:860px;">
        <div style="display:flex;align-items:center;gap:10px;" class="a-left" style="--d:100ms;">
          <span style="width:28px;height:3px;background:#DA251D;border-radius:2px;"></span>
          <span style="font-size:11px;font-weight:700;letter-spacing:0.08em;color:#38BDF8;text-transform:uppercase;">Entrega Final · Projeto 3 · Prof. André Santanchè</span>
        </div>
        <h1 class="a-up" style="--d:170ms;font-size:42px;font-weight:800;line-height:1.08;color:#FFFFFF;margin-top:12px;letter-spacing:-0.025em;">
          Clinical<span style="color:#DA251D;">X</span>tractorinator 3.0
        </h1>
        <p class="a-up" style="--d:240ms;font-size:17px;font-weight:400;line-height:1.42;color:#CBD5E1;margin-top:10px;max-width:730px;">
          Como unir <strong style="color:#FFFFFF;">Modelos de Linguagem</strong> e <strong style="color:#FFFFFF;">Grafos de Conhecimento</strong> para ler prontuários médicos com precisão — sem inventar um único sintoma.
        </p>

        <div class="a-up" style="--d:320ms;display:grid;grid-template-columns:repeat(5,1fr);gap:8px;margin-top:24px;">
          <div style="background:rgba(255,255,255,0.05);border:1px solid rgba(255,255,255,0.1);border-radius:8px;padding:8px 10px;text-align:center;">
            <div style="font-size:12px;font-weight:700;color:#F8FAFC;">Caio</div><div style="font-size:9.5px;color:#94A3B8;">RA 248243</div>
          </div>
          <div style="background:rgba(255,255,255,0.05);border:1px solid rgba(255,255,255,0.1);border-radius:8px;padding:8px 10px;text-align:center;">
            <div style="font-size:12px;font-weight:700;color:#F8FAFC;">Fábio Luiz</div><div style="font-size:9.5px;color:#94A3B8;">RA 247079</div>
          </div>
          <div style="background:rgba(255,255,255,0.05);border:1px solid rgba(255,255,255,0.1);border-radius:8px;padding:8px 10px;text-align:center;">
            <div style="font-size:12px;font-weight:700;color:#F8FAFC;">Gustavo Sousa</div><div style="font-size:9.5px;color:#94A3B8;">RA 247149</div>
          </div>
          <div style="background:rgba(255,255,255,0.05);border:1px solid rgba(255,255,255,0.1);border-radius:8px;padding:8px 10px;text-align:center;">
            <div style="font-size:12px;font-weight:700;color:#F8FAFC;">T.H. de Camargo J.</div><div style="font-size:9.5px;color:#94A3B8;">RA 206235</div>
          </div>
          <div style="background:rgba(255,255,255,0.05);border:1px solid rgba(255,255,255,0.1);border-radius:8px;padding:8px 10px;text-align:center;">
            <div style="font-size:12px;font-weight:700;color:#F8FAFC;">Wallysson</div><div style="font-size:9.5px;color:#94A3B8;">RA 200061</div>
          </div>
        </div>

        <div class="a-up" style="--d:400ms;display:grid;grid-template-columns:repeat(3,1fr);gap:12px;margin-top:16px;">
          <div style="background:rgba(56,189,248,0.08);border:1px solid rgba(56,189,248,0.22);border-radius:9px;padding:10px 14px;">
            <div style="font-size:9.5px;text-transform:uppercase;color:#38BDF8;font-weight:700;">Escala Real</div>
            <div style="font-size:13px;font-weight:700;color:#FFFFFF;margin-top:2px;">{scale['duckdb_total_cases']:,} prontuários reais</div>
          </div>
          <div style="background:rgba(16,185,129,0.08);border:1px solid rgba(16,185,129,0.25);border-radius:9px;padding:10px 14px;">
            <div style="font-size:9.5px;text-transform:uppercase;color:#34D399;font-weight:700;">Gabarito Médico Humano</div>
            <div style="font-size:13px;font-weight:700;color:#FFFFFF;margin-top:2px;">{ner_p3:.1f}% termos · {lora_wf1:.1f}% conexões</div>
          </div>
          <div style="background:rgba(218,37,29,0.10);border:1px solid rgba(218,37,29,0.32);border-radius:9px;padding:10px 14px;">
            <div style="font-size:9.5px;text-transform:uppercase;color:#FCA5A5;font-weight:700;">Aplicação Segura</div>
            <div style="font-size:13px;font-weight:700;color:#FFFFFF;margin-top:2px;">100% fidelidade no Paciente Virtual</div>
          </div>
        </div>
      </div>

      <div class="uni-footer-left">{footer_left}</div>
      <div class="uni-footer-date">{footer_date}</div>
      <div class="uni-footer-page">1</div>
    </section>

    <!-- ==================== SLIDE 2: O DILEMA (CALM OBSIDIAN) ==================== -->
    <section class="slide dark" data-title="A Pergunta que Move o Projeto" data-sub="Por que nem regras sozinhas nem IA sozinha resolvem prontuários médicos" data-notes="Começar com uma pergunta humana antes de qualquer técnica. Avançar clique por clique mostrando o dilema clássico em saúde.">
      {logo_dark}
      <div style="position:absolute;left:92px;right:54px;top:72px;">
        <div class="pill pill-slate a-left" style="--d:60ms;">O Problema Real</div>
        <h2 class="a-up" style="--d:140ms;font-size:32px;font-weight:800;line-height:1.18;color:#F8FAFC;margin-top:16px;">
          Como fazer uma Inteligência Artificial ler <span style="color:#38BDF8;">98 mil prontuários médicos</span> sem inventar um único sintoma?
        </h2>

        <div class="grid-3" style="margin-top:34px;">
          <div data-click="1" style="background:rgba(255,255,255,0.04);border:1px solid rgba(255,255,255,0.1);border-top:3px solid #EF4444;border-radius:11px;padding:18px;">
            <div style="font-size:10.5px;font-weight:800;color:#F87171;text-transform:uppercase;">Só Regras Fixas</div>
            <h3 style="font-size:16px;font-weight:700;margin:6px 0 8px;color:#FFFFFF;">Rígido demais</h3>
            <p style="font-size:12px;line-height:1.48;color:#CBD5E1;">Se o médico escreve diferente do dicionário ou nega um sintoma no meio da frase, a regra quebra.</p>
          </div>
          <div data-click="2" style="background:rgba(255,255,255,0.04);border:1px solid rgba(255,255,255,0.1);border-top:3px solid #F59E0B;border-radius:11px;padding:18px;">
            <div style="font-size:10.5px;font-weight:800;color:#FBBF24;text-transform:uppercase;">Só IA Generativa</div>
            <h3 style="font-size:16px;font-weight:700;margin:6px 0 8px;color:#FFFFFF;">Inventa com confiança</h3>
            <p style="font-size:12px;line-height:1.48;color:#CBD5E1;">Fala muito bem como médico, mas sem âncora factual pode confirmar exames que deram negativo.</p>
          </div>
          <div data-click="3" style="background:rgba(16,185,129,0.10);border:1px solid rgba(52,211,153,0.4);border-top:3px solid #10B981;border-radius:11px;padding:18px;">
            <div style="font-size:10.5px;font-weight:800;color:#34D399;text-transform:uppercase;">Nossa Solução (P3)</div>
            <h3 style="font-size:16px;font-weight:700;margin:6px 0 8px;color:#FFFFFF;">IA + Mapa de Conhecimento</h3>
            <p style="font-size:12px;line-height:1.48;color:#F1F5F9;">A IA entende o texto complexo; o Grafo guarda os fatos, respeita negações e prova cada resposta.</p>
          </div>
        </div>
      </div>

      <div class="uni-footer-left">{footer_left}</div>
      <div class="uni-footer-date">{footer_date}</div>
      <div class="uni-footer-page">2</div>
    </section>

    <!-- ==================== SLIDE 3: EVOLUÇÃO P1 -> P2 -> P3 (ANIMATED TRACK!) ==================== -->
    <section class="slide" data-title="Nossa Evolução: P1 → P2 → P3" data-sub="O que nossa própria auditoria do Projeto 2 expôs e como resolvemos agora" data-notes="Mostrar a continuidade científica: cada gargalo exposto no P2 foi atacado diretamente no P3.">
      {logo_light}
      <div class="uni-title a-left" style="--d:60ms;">Nossa Evolução: O Que Mudou do P1 ao P3</div>
      <div class="uni-subtitle a-left" style="--d:120ms;">Cada limitação que nós mesmos apontamos no Projeto 2 virou um avanço concreto agora</div>
      <div class="uni-accent-bar"></div>

      <div class="body-indented" style="display:flex;flex-direction:column;justify-content:center;gap:14px;">
        <!-- Animated Horizontal Progress Track -->
        <svg viewBox="0 0 820 56" width="100%" height="56">
          <line x1="80" y1="28" x2="740" y2="28" stroke="#E2E8F0" stroke-width="5" stroke-linecap="round"/>
          <line x1="80" y1="28" x2="410" y2="28" stroke="#F59E0B" stroke-width="5" stroke-linecap="round" class="m-draw" data-click="2"/>
          <line x1="410" y1="28" x2="740" y2="28" stroke="#16A34A" stroke-width="5" stroke-linecap="round" class="m-draw" data-click="3"/>
          <circle cx="80" cy="28" r="14" fill="#64748B" stroke="#FFFFFF" stroke-width="3"/>
          <text x="80" y="32" text-anchor="middle" fill="#FFFFFF" font-size="11" font-weight="800">P1</text>
          <circle cx="410" cy="28" r="14" fill="#D97706" stroke="#FFFFFF" stroke-width="3"/>
          <text x="410" y="32" text-anchor="middle" fill="#FFFFFF" font-size="11" font-weight="800">P2</text>
          <circle cx="740" cy="28" r="16" fill="#16A34A" stroke="#DCFCE7" stroke-width="4"/>
          <text x="740" y="32" text-anchor="middle" fill="#FFFFFF" font-size="11.5" font-weight="800">P3</text>
        </svg>

        <div class="grid-3">
          <div class="card" style="border-top:3px solid #64748B;" data-click="1">
            <span class="pill" style="background:#F1F5F9;color:#475569;">Projeto 1 · Regras</span>
            <h3 style="font-size:15px;font-weight:800;margin:10px 0 6px;">Dicionário Rígido</h3>
            <p style="font-size:11.8px;color:var(--ink-soft);line-height:1.48;">Procurava palavras exatas. Rápido, mas perdia mais de <strong>72% dos termos</strong> reais em prontuários novos.</p>
          </div>
          <div class="card" style="border-top:3px solid #D97706;" data-click="2">
            <span class="pill pill-amber">Projeto 2 · Estatística</span>
            <h3 style="font-size:15px;font-weight:800;margin:10px 0 6px;">3 Gargalos Auditados</h3>
            <p style="font-size:11.8px;color:var(--ink-soft);line-height:1.48;">
              • Sem gabarito anotado por médicos.<br/>
              • Janela curta cortava entidades da frase.<br/>
              • Só 56 casos e nenhuma aplicação final.
            </p>
          </div>
          <div class="card" style="border-top:3px solid #16A34A;background:#F0FDF4;" data-click="3">
            <span class="pill pill-green">Projeto 3 · Hoje</span>
            <h3 style="font-size:15px;font-weight:800;margin:10px 0 6px;color:#14532D;">Modelos + Grafo Auditável</h3>
            <p style="font-size:11.8px;color:#166534;line-height:1.48;">
              • Gabarito médico humano real.<br/>
              • Frase inteira marcada (<code>[E1]/[E2]</code>).<br/>
              • <strong>98.641 casos</strong> + ferramenta clínica ao vivo.
            </p>
          </div>
        </div>
      </div>

      <div class="uni-footer-left">{footer_left}</div>
      <div class="uni-footer-date">{footer_date}</div>
      <div class="uni-footer-page">3</div>
    </section>

    <!-- ==================== SLIDE 4: AS 4 FONTES (MODERN BENTO GRID!) ==================== -->
    <section class="slide" data-title="Com Quais Dados Trabalhamos?" data-sub="Layout Bento: base completa de 98.641 casos + 3 fontes complementares" data-notes="Explicar cada base em linguagem clara usando o Bento Grid: à esquerda o volume massivo do MultiCaRe, à direita as 3 bases complementares que garantem rigor.">
      {logo_light}
      <div class="uni-title a-left" style="--d:60ms;">Com Quais Dados Trabalhamos?</div>
      <div class="uni-subtitle a-left" style="--d:120ms;">4 bases reais combinadas para treinar, validar com médicos e testar generalização</div>
      <div class="uni-accent-bar"></div>

      <div class="body-indented" style="display:grid;grid-template-columns:1.05fr 1.15fr;gap:14px;align-items:stretch;">
        <!-- Big Hero Bento Tile -->
        <div class="manim-canvas a-up" style="--d:100ms;padding:24px;display:flex;flex-direction:column;justify-content:space-between;">
          <div>
            <span class="pill pill-red">Base Principal · DuckDB Local</span>
            <div style="font-size:48px;font-weight:800;color:#FFFFFF;margin-top:16px;line-height:1;">{scale['duckdb_total_cases']:,}</div>
            <div style="font-size:15px;font-weight:700;color:#38BDF8;margin-top:6px;">Prontuários Reais (MultiCaRe Completo)</div>
            <p style="font-size:12px;color:#CBD5E1;margin-top:12px;line-height:1.5;">
              Ingerimos a base inteira do Zenodo em banco analítico rápido — respondendo ao requisito de ir muito além da amostra de 56 casos.
            </p>
          </div>
          <div style="background:rgba(255,255,255,0.06);border:1px solid rgba(255,255,255,0.12);border-radius:9px;padding:11px 13px;font-size:11.5px;color:#E2E8F0;">
            <strong style="color:#34D399;">{scale['deep_kg_cases_extracted']} grafos profundos</strong> materializados → <strong>{scale['total_nodes_p3']:,} nós</strong> e <strong>{scale['total_edges_p3']:,} conexões</strong> (100% íntegras).
          </div>
        </div>

        <!-- 3 Complementary Stacked Bento Tiles -->
        <div style="display:flex;flex-direction:column;gap:11px;justify-content:space-between;">
          <div class="card" style="border-left:4px solid var(--blue);flex:1;display:flex;flex-direction:column;justify-content:center;" data-click="1">
            <div style="display:flex;justify-content:space-between;align-items:center;">
              <strong style="font-size:13.5px;color:var(--ink);">MACCROBAT — Gabarito Médico Humano</strong>
              <span class="pill pill-blue">200 Casos</span>
            </div>
            <p style="font-size:11.3px;color:var(--ink-soft);margin-top:5px;line-height:1.4;">Revisado à mão por especialistas: <strong>21.934 termos</strong> e <strong>3.891 conexões</strong> para treinar o ajuste leve e medir acertos sem viés.</p>
          </div>
          <div class="card" style="border-left:4px solid var(--green);flex:1;display:flex;flex-direction:column;justify-content:center;" data-click="2">
            <div style="display:flex;justify-content:space-between;align-items:center;">
              <strong style="font-size:13.5px;color:var(--ink);">Ontologia Médica (MeSH + PrimeKG)</strong>
              <span class="pill pill-green">266 Conceitos</span>
            </div>
            <p style="font-size:11.3px;color:var(--ink-soft);margin-top:5px;line-height:1.4;">Dicionário oficial da Biblioteca Nacional de Medicina + <strong>36 regras</strong> de exames confirmatórios e alertas de remédios.</p>
          </div>
          <div class="card" style="border-left:4px solid var(--amber);flex:1;display:flex;flex-direction:column;justify-content:center;" data-click="3">
            <div style="display:flex;justify-content:space-between;align-items:center;">
              <strong style="font-size:13.5px;color:var(--ink);">Segunda Fonte — Casos Cabot (Harvard)</strong>
              <span class="pill pill-amber">78 Casos</span>
            </div>
            <p style="font-size:11.3px;color:var(--ink-soft);margin-top:5px;line-height:1.4;">Base complementar do repositório da disciplina com vocabulário bem diferente para testar generalização.</p>
          </div>
        </div>
      </div>

      <div class="uni-footer-left">{footer_left}</div>
      <div class="uni-footer-date">{footer_date}</div>
      <div class="uni-footer-page">4</div>
    </section>

    <!-- ==================== SLIDE 5: COMO FUNCIONA POR DENTRO ==================== -->
    <section class="slide" data-title="Como Funciona por Dentro?" data-sub="O caminho de um texto médico bruto até uma resposta segura, em 5 passos" data-notes="Explicar o pipeline inteiro de forma simples, mostrando onde entra cada conteúdo visto em sala.">
      {logo_light}
      <div class="uni-title a-left" style="--d:60ms;">Como Funciona por Dentro? (5 Passos Simples)</div>
      <div class="uni-subtitle a-left" style="--d:120ms;">Cada aula recente da disciplina virou uma engrenagem prática do nosso sistema</div>
      <div class="uni-accent-bar"></div>

      <div class="body-indented" style="display:flex;flex-direction:column;justify-content:center;gap:14px;">
        <div class="flow-grid">
          <div class="flow-step" data-click="1">
            <div class="flow-num">1</div>
            <h4>Achar os Termos</h4>
            <p>Um modelo especialista em saúde identifica sintomas, exames, doses e doenças no texto.</p>
            <span class="flow-tag">Reconhecimento (NER)</span>
          </div>
          <div class="flow-step" data-click="2">
            <div class="flow-num">2</div>
            <h4>Fatiar Frases Longas</h4>
            <p>Um modelo local quebra parágrafos densos em fatos curtos, separando o que é <strong>negado</strong>.</p>
            <span class="flow-tag">Breaking Sentences</span>
          </div>
          <div class="flow-step" data-click="3">
            <div class="flow-num">3</div>
            <h4>Ligar Causa e Efeito</h4>
            <p>Ajuste fino leve (LoRA: mexe em só 1,3% dos pesos) descobre qual remédio trata qual doença.</p>
            <span class="flow-tag">Ajuste Leve (LoRA)</span>
          </div>
          <div class="flow-step" data-click="4">
            <div class="flow-num">4</div>
            <h4>Montar o Mapa</h4>
            <p>Conecta os achados ao dicionário médico padrão e organiza tudo na linha do tempo do paciente.</p>
            <span class="flow-tag">Grafo + Linha do Tempo</span>
          </div>
          <div class="flow-step" data-click="5">
            <div class="flow-num">5</div>
            <h4>Usar na Prática</h4>
            <p>Alimenta o apoio ao diagnóstico e o Paciente Virtual sem deixar a IA inventar fatos.</p>
            <span class="flow-tag">Aplicação Clínica</span>
          </div>
        </div>

        <div class="card-subtle" data-click="6" style="border-left:4px solid var(--ink);display:flex;justify-content:space-between;align-items:center;gap:16px;">
          <div style="font-size:12px;color:#334155;line-height:1.45;">
            <strong>Orquestração automática e local:</strong> leitura no processador (CPU) enquanto a placa de vídeo (GPU) fica 100% dedicada aos modelos locais (Ollama).
          </div>
          <span class="pill pill-green">100% Local &amp; Auditável</span>
        </div>
      </div>

      <div class="uni-footer-left">{footer_left}</div>
      <div class="uni-footer-date">{footer_date}</div>
      <div class="uni-footer-page">5</div>
    </section>

    <!-- ==================== SLIDE 6: GRAFO EM 3 CAMADAS + LINHA DO TEMPO (3B1B SVG!) ==================== -->
    <section class="slide" data-title="Grafo em 3 Camadas & Linha do Tempo" data-sub="Como traçamos a jornada cronológica do paciente ligada ao conhecimento médico" data-notes="Animação estilo 3b1b: avance nos 3 cliques para desenhar camada por camada — primeiro os achados do paciente, depois a ligação ao Livro de Medicina, e por fim a Linha do Tempo do Paciente.">
      {logo_light}
      <div class="uni-title a-left" style="--d:60ms;">Grafo em 3 Camadas &amp; Linha do Tempo do Paciente</div>
      <div class="uni-subtitle a-left" style="--d:120ms;">Cada clique acende uma camada: o paciente, o livro de medicina e a ordem cronológica</div>
      <div class="uni-accent-bar"></div>

      <div class="body-indented" style="display:grid;grid-template-columns:0.76fr 1.24fr;gap:15px;align-items:center;">
        <div style="display:flex;flex-direction:column;gap:10px;">
          <div class="card" style="border-left:4px solid #0284C7;" data-click="1">
            <div style="font-size:12px;font-weight:800;color:#0369A1;">1. A História Deste Paciente</div>
            <p style="font-size:10.8px;color:var(--ink-soft);margin-top:3px;line-height:1.38;">Registra sintomas, valores de exames e remédios, marcando o que foi <strong>confirmado</strong> ou <strong>negado</strong>.</p>
          </div>
          <div class="card" style="border-left:4px solid #16A34A;" data-click="2">
            <div style="font-size:12px;font-weight:800;color:#15803D;">2. O Livro de Medicina</div>
            <p style="font-size:10.8px;color:var(--ink-soft);margin-top:3px;line-height:1.38;">Conecta cada termo ao conceito oficial (MeSH), exames confirmatórios e alertas de remédios.</p>
          </div>
          <div class="card" style="border-left:4px solid var(--uni-red);" data-click="3">
            <div style="font-size:12px;font-weight:800;color:var(--uni-red);">3. A Linha do Tempo do Paciente</div>
            <p style="font-size:10.8px;color:var(--ink-soft);margin-top:3px;line-height:1.38;">Traça a evolução cronológica (Admissão → Exames → Cirurgia → Recuperação).</p>
          </div>
        </div>

        <div class="manim-canvas" style="height:372px;padding:10px;">
          <span class="manim-badge">Animação Interativa 3b1b · 3 Cliques</span>
          <svg viewBox="0 0 490 345" width="100%" height="100%">
            <defs>
              <marker id="arr-cyan" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0,1 L9,5 L0,9 Z" fill="#38BDF8"/></marker>
              <marker id="arr-red" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,1 L9,5 L0,9 Z" fill="#F87171"/></marker>
            </defs>

            <g data-click="2">
              <rect x="14" y="16" width="462" height="84" rx="10" fill="rgba(16,185,129,0.08)" stroke="#10B981" stroke-dasharray="5 4" stroke-width="1.2"/>
              <text x="26" y="34" fill="#34D399" font-size="10.5" font-weight="800">CAMADA 2 · LIVRO DE MEDICINA (ONTOLOGIA MeSH)</text>
              <polygon points="118,52 192,52 204,70 192,88 118,88 106,70" fill="#065F46" stroke="#34D399" stroke-width="1.6"/>
              <text x="155" y="74" text-anchor="middle" fill="#FFFFFF" font-size="10.5" font-weight="700">Cisto Mucinoso</text>
              <polygon points="292,52 396,52 408,70 396,88 292,88 280,70" fill="#065F46" stroke="#34D399" stroke-width="1.6"/>
              <text x="344" y="74" text-anchor="middle" fill="#FFFFFF" font-size="10.5" font-weight="700">Marcador CEA Alto</text>
              <line x1="155" y1="146" x2="155" y2="90" stroke="#34D399" stroke-width="1.8" class="m-draw m-flow"/>
              <line x1="312" y1="146" x2="338" y2="90" stroke="#34D399" stroke-width="1.8" class="m-draw m-flow"/>
              <text x="242" y="116" text-anchor="middle" fill="#6EE7B7" font-size="9.5" font-weight="700">INSTANCE_OF (Ancoragem)</text>
            </g>

            <g data-click="1">
              <rect x="14" y="126" width="462" height="92" rx="10" fill="rgba(56,189,248,0.08)" stroke="#38BDF8" stroke-width="1.2"/>
              <text x="26" y="144" fill="#7DD3FC" font-size="10.5" font-weight="800">CAMADA 1 · FATOS DESTE PACIENTE</text>
              <rect x="28" y="154" width="102" height="44" rx="8" fill="#1E3A8A" stroke="#60A5FA" stroke-width="1.5"/>
              <text x="79" y="173" text-anchor="middle" fill="#FFFFFF" font-size="10.5" font-weight="700">Paciente</text>
              <text x="79" y="188" text-anchor="middle" fill="#93C5FD" font-size="9">PMC5137649</text>
              <rect x="150" y="154" width="104" height="44" rx="8" fill="#92400E" stroke="#FBBF24" stroke-width="1.5"/>
              <text x="202" y="173" text-anchor="middle" fill="#FFFFFF" font-size="10.5" font-weight="700">Dor Abdominal</text>
              <text x="202" y="188" text-anchor="middle" fill="#FDE68A" font-size="9">✓ CONFIRMADO</text>
              <rect x="274" y="154" width="96" height="44" rx="8" fill="#0E7490" stroke="#22D3EE" stroke-width="1.5"/>
              <text x="322" y="173" text-anchor="middle" fill="#FFFFFF" font-size="10.5" font-weight="700">CEA 12.476</text>
              <text x="322" y="188" text-anchor="middle" fill="#A5F3FC" font-size="9">ng/ml (Exame)</text>
              <rect x="386" y="154" width="80" height="44" rx="8" fill="#881337" stroke="#FB7185" stroke-width="1.5"/>
              <text x="426" y="173" text-anchor="middle" fill="#FFFFFF" font-size="10.5" font-weight="700">Câncer</text>
              <text x="426" y="188" text-anchor="middle" fill="#FDA4AF" font-size="9">✗ NEGADO</text>
              <line x1="130" y1="176" x2="148" y2="176" stroke="#38BDF8" stroke-width="2" marker-end="url(#arr-cyan)" class="m-draw"/>
              <line x1="254" y1="176" x2="272" y2="176" stroke="#38BDF8" stroke-width="2" marker-end="url(#arr-cyan)" class="m-draw"/>
            </g>

            <g data-click="3">
              <rect x="14" y="240" width="462" height="92" rx="10" fill="rgba(218,37,29,0.09)" stroke="#F87171" stroke-width="1.3"/>
              <text x="26" y="258" fill="#FCA5A5" font-size="10.5" font-weight="800">CAMADA 3 · LINHA DO TEMPO DO PACIENTE (ORDEM CAUSAL)</text>
              <line x1="48" y1="292" x2="442" y2="292" stroke="#F87171" stroke-width="3" marker-end="url(#arr-red)" class="m-draw"/>
              <circle cx="62" cy="292" r="7" fill="#DA251D" stroke="#FFFFFF" stroke-width="2" class="m-pulse"/>
              <text x="62" y="278" text-anchor="middle" fill="#FCA5A5" font-size="9.5" font-weight="700">Dia 0</text>
              <text x="62" y="314" text-anchor="middle" fill="#F8FAFC" font-size="10" font-weight="700">Admissão</text>
              <circle cx="178" cy="292" r="7" fill="#0284C7" stroke="#FFFFFF" stroke-width="2" class="m-pulse"/>
              <text x="178" y="278" text-anchor="middle" fill="#7DD3FC" font-size="9.5" font-weight="700">Dia 2</text>
              <text x="178" y="314" text-anchor="middle" fill="#F8FAFC" font-size="10" font-weight="700">Biópsia + CEA</text>
              <circle cx="298" cy="292" r="7" fill="#8B5CF6" stroke="#FFFFFF" stroke-width="2" class="m-pulse"/>
              <text x="298" y="278" text-anchor="middle" fill="#C4B5FD" font-size="9.5" font-weight="700">Dia 5</text>
              <text x="298" y="314" text-anchor="middle" fill="#F8FAFC" font-size="10" font-weight="700">Cirurgia</text>
              <circle cx="412" cy="292" r="7" fill="#10B981" stroke="#FFFFFF" stroke-width="2" class="m-pulse"/>
              <text x="412" y="278" text-anchor="middle" fill="#6EE7B7" font-size="9.5" font-weight="700">Dia 12</text>
              <text x="412" y="314" text-anchor="middle" fill="#F8FAFC" font-size="10" font-weight="700">Recuperação</text>
            </g>
          </svg>
        </div>
      </div>

      <div class="uni-footer-left">{footer_left}</div>
      <div class="uni-footer-date">{footer_date}</div>
      <div class="uni-footer-page">6</div>
    </section>

    <!-- ==================== SLIDE 7: MAPA DE SIGNIFICADO (3B1B NUMBERPLANE MORPH!) ==================== -->
    <section class="slide" data-title="Mapa de Significado (Embeddings)" data-sub="Animação 3b1b: veja os casos se separarem ao trocar o modelo genérico pelo biomédico" data-notes="No estado inicial, todos os pontos ficam amontoados no canto superior direito (DistilBERT 0,046). No clique, eles deslizam suavemente para 3 grupos bem definidos (PubMedBERT 0,539 — 11,7x melhor)!">
      {logo_light}
      <div class="uni-title a-left" style="--d:60ms;">Por Que o Modelo Genérico Confunde Doenças?</div>
      <div class="uni-subtitle a-left" style="--d:120ms;">Experimento da aula de 16/11: clique para ver os casos se separarem no mapa de significado</div>
      <div class="uni-accent-bar"></div>

      <div class="body-indented" style="display:grid;grid-template-columns:1.18fr 0.82fr;gap:16px;align-items:center;">
        <div id="embStage" class="manim-canvas" style="height:372px;padding:10px;">
          <span id="embBadge" class="manim-badge">Estado 1: DistilBERT Genérico (Spread 0.046)</span>
          <svg viewBox="0 0 460 340" width="100%" height="100%">
            <g stroke="#1E293B" stroke-width="1">
              <line x1="40" y1="20" x2="40" y2="310"/><line x1="115" y1="20" x2="115" y2="310"/>
              <line x1="190" y1="20" x2="190" y2="310"/><line x1="265" y1="20" x2="265" y2="310"/>
              <line x1="340" y1="20" x2="340" y2="310"/><line x1="415" y1="20" x2="415" y2="310"/>
              <line x1="30" y1="55" x2="440" y2="55"/><line x1="30" y1="115" x2="440" y2="115"/>
              <line x1="30" y1="175" x2="440" y2="175"/><line x1="30" y1="235" x2="440" y2="235"/>
              <line x1="30" y1="295" x2="440" y2="295"/>
            </g>
            <line x1="30" y1="295" x2="440" y2="295" stroke="#475569" stroke-width="1.8"/>
            <line x1="40" y1="20" x2="40" y2="310" stroke="#475569" stroke-width="1.8"/>
            <text x="435" y="314" text-anchor="end" fill="#64748B" font-size="10">Dimensão Semântica 1</text>
            <text x="48" y="32" fill="#64748B" font-size="10">Dimensão Semântica 2</text>

            <g class="emb-halo">
              <circle cx="122" cy="108" r="52" fill="rgba(248,113,113,0.12)" stroke="#F87171" stroke-dasharray="5 4" stroke-width="1.6"/>
              <text x="122" y="48" text-anchor="middle" fill="#FCA5A5" font-size="11" font-weight="800">Pancreatite</text>
              <circle cx="352" cy="112" r="52" fill="rgba(56,189,248,0.12)" stroke="#38BDF8" stroke-dasharray="5 4" stroke-width="1.6"/>
              <text x="352" y="52" text-anchor="middle" fill="#7DD3FC" font-size="11" font-weight="800">Endocardite</text>
              <circle cx="240" cy="242" r="52" fill="rgba(52,211,153,0.12)" stroke="#34D399" stroke-dasharray="5 4" stroke-width="1.6"/>
              <text x="240" y="308" text-anchor="middle" fill="#6EE7B7" font-size="11" font-weight="800">Tuberculose</text>
            </g>

            <circle class="emb-dot" data-x0="318" data-y0="84" data-x1="104" data-y1="96" cx="318" cy="84" r="7.5" fill="#EF4444" stroke="#FFF" stroke-width="1.5"/>
            <circle class="emb-dot" data-x0="334" data-y0="96" data-x1="138" data-y1="92" cx="334" cy="96" r="7.5" fill="#EF4444" stroke="#FFF" stroke-width="1.5"/>
            <circle class="emb-dot" data-x0="308" data-y0="104" data-x1="114" data-y1="126" cx="308" cy="104" r="7.5" fill="#EF4444" stroke="#FFF" stroke-width="1.5"/>
            <circle class="emb-dot" data-x0="326" data-y0="112" data-x1="142" data-y1="120" cx="326" cy="112" r="7.5" fill="#EF4444" stroke="#FFF" stroke-width="1.5"/>

            <circle class="emb-dot" data-x0="342" data-y0="78" data-x1="334" data-y1="96" cx="342" cy="78" r="7.5" fill="#38BDF8" stroke="#FFF" stroke-width="1.5"/>
            <circle class="emb-dot" data-x0="352" data-y0="98" data-x1="368" data-y1="98" cx="352" cy="98" r="7.5" fill="#38BDF8" stroke="#FFF" stroke-width="1.5"/>
            <circle class="emb-dot" data-x0="324" data-y0="90" data-x1="340" data-y1="128" cx="324" cy="90" r="7.5" fill="#38BDF8" stroke="#FFF" stroke-width="1.5"/>
            <circle class="emb-dot" data-x0="340" data-y0="114" data-x1="370" data-y1="126" cx="340" cy="114" r="7.5" fill="#38BDF8" stroke="#FFF" stroke-width="1.5"/>

            <circle class="emb-dot" data-x0="314" data-y0="94" data-x1="222" data-y1="230" cx="314" cy="94" r="7.5" fill="#10B981" stroke="#FFF" stroke-width="1.5"/>
            <circle class="emb-dot" data-x0="330" data-y0="82" data-x1="258" data-y1="228" cx="330" cy="82" r="7.5" fill="#10B981" stroke="#FFF" stroke-width="1.5"/>
            <circle class="emb-dot" data-x0="346" data-y0="108" data-x1="228" data-y1="258" cx="346" cy="108" r="7.5" fill="#10B981" stroke="#FFF" stroke-width="1.5"/>
            <circle class="emb-dot" data-x0="318" data-y0="118" data-x1="256" data-y1="256" cx="318" cy="118" r="7.5" fill="#10B981" stroke="#FFF" stroke-width="1.5"/>
          </svg>
        </div>

        <div style="display:flex;flex-direction:column;gap:11px;">
          <div class="card" style="border-left:4px solid #DC2626;">
            <div style="font-size:12px;font-weight:800;color:#B91C1C;">Antes: Modelo Genérico (DistilBERT)</div>
            <p style="font-size:11px;color:var(--ink-soft);margin-top:4px;line-height:1.4;">Espreme todas as doenças no mesmo canto (separação de apenas <strong>{emb['DistilBERT_MLM_CLS']['discriminative_spread']}</strong>). Tudo parece parecido.</p>
          </div>
          <div class="card" style="border-left:4px solid #16A34A;" data-click="1" data-trigger="emb-separate">
            <div style="font-size:12px;font-weight:800;color:#15803D;">Depois: PubMedBERT Biomédico</div>
            <p style="font-size:11px;color:var(--ink-soft);margin-top:4px;line-height:1.4;">Separação salta para <strong>{emb['PubMedBERT_Contrastive_Mean']['discriminative_spread']} (11,7× maior!)</strong>. Cada doença forma seu próprio território no mapa.</p>
          </div>
          <button type="button" onclick="event.stopPropagation(); toggleEmbDemo();" style="background:#0F172A;color:#FFFFFF;border:none;border-radius:9px;padding:10px 12px;font-size:11.5px;font-weight:700;cursor:pointer;">
            ↻ Repetir Animação (Genérico ↔ Biomédico)
          </button>
        </div>
      </div>

      <div class="uni-footer-left">{footer_left}</div>
      <div class="uni-footer-date">{footer_date}</div>
      <div class="uni-footer-page">7</div>
    </section>

    <!-- ==================== SLIDE 8: PROVA 1 — NER + MATRIZES VIVAS LORA ==================== -->
    <section class="slide" data-title="Prova 1: Ler Como um Médico & LoRA" data-sub="Animação 3b1b: como o Ajuste Fino Leve (LoRA) mexe em só 1,31% dos pesos" data-notes="Explicar o salto no NER (27,9% para 81,6%) e mostrar a animação de matrizes do LoRA: o bloco gigante fica congelado, só duas tirinhas finas são treinadas.">
      {logo_light}
      <div class="uni-title a-left" style="--d:60ms;">Prova 1: Gabarito Médico &amp; Ajuste Fino Leve (LoRA)</div>
      <div class="uni-subtitle a-left" style="--d:120ms;">40 casos inéditos anotados por especialistas · 81,6% em termos e 96,1% nas conexões</div>
      <div class="uni-accent-bar"></div>

      <div class="body-indented" style="display:grid;grid-template-columns:0.86fr 1.14fr;gap:15px;align-items:center;">
        <div style="display:flex;flex-direction:column;gap:11px;">
          <div class="card a-up" style="--d:100ms;">
            <div style="font-size:10.5px;font-weight:800;color:var(--muted);text-transform:uppercase;margin-bottom:8px;">Achar Termos Clínicos (NER)</div>
            <div class="bar-row">
              <div class="bar-head"><span>Projeto 1 (Regras)</span><span>{ner_p1:.1f}%</span></div>
              <div class="bar-bg"><div class="bar-fill" data-bar-w="34%" style="background:#94A3B8;">{ner_p1:.1f}%</div></div>
            </div>
            <div class="bar-row" style="margin-bottom:0;">
              <div class="bar-head"><span>Projeto 3 (BioNER)</span><span style="color:#15803D;">{ner_p3:.1f}%</span></div>
              <div class="bar-bg"><div class="bar-fill" data-bar-w="94%" style="background:#16A34A;">+{ner_p3 - ner_p1:.1f} pp</div></div>
            </div>
          </div>

          <div class="kpi-card blue a-up" style="--d:180ms;">
            <div style="font-size:10px;font-weight:700;color:var(--muted);text-transform:uppercase;">Ligar Termos (Ajuste Leve LoRA)</div>
            <div class="kpi-val">{lora_wf1:.1f}%</div>
            <div class="kpi-desc">Acerto ponderado (Weighted-F1) marcando <code>[E1]</code> e <code>[E2]</code> na frase.</div>
          </div>

          <div class="card-subtle" data-click="2" style="font-size:10.4px;color:var(--ink-soft);line-height:1.38;">
            <strong>Honestidade científica:</strong> Excelente em <code>MODIFY</code> (87,5%) e <code>NONE</code> (99,0%). Apenas a classe rara "Idêntico" (39 exemplos) não convergiu.
          </div>
        </div>

        <div class="manim-canvas" style="height:370px;padding:12px;">
          <span class="manim-badge">Animação 3b1b · Como o LoRA Funciona</span>
          <svg viewBox="0 0 460 340" width="100%" height="100%">
            <text x="18" y="34" fill="#94A3B8" font-size="11" font-weight="700">ENTRADA COM MARCADORES DE POSIÇÃO (CORRIGE BUG DO P2):</text>
            <rect x="18" y="44" width="424" height="34" rx="7" fill="#1E293B" stroke="#475569"/>
            <text x="230" y="65" text-anchor="middle" fill="#E2E8F0" font-size="11.2">
              Prescribed <tspan fill="#FCA5A5" font-weight="800">[E1] amlodipine [/E1]</tspan> for <tspan fill="#7DD3FC" font-weight="800">[E2] hypertension [/E2]</tspan>
            </text>

            <rect x="30" y="108" width="136" height="148" rx="8" fill="#1E293B" stroke="#64748B" stroke-width="2"/>
            <g stroke="#334155" stroke-width="0.8">
              <line x1="57" y1="108" x2="57" y2="256"/><line x1="84" y1="108" x2="84" y2="256"/><line x1="111" y1="108" x2="111" y2="256"/><line x1="138" y1="108" x2="138" y2="256"/>
              <line x1="30" y1="138" x2="166" y2="138"/><line x1="30" y1="168" x2="166" y2="168"/><line x1="30" y1="198" x2="166" y2="198"/><line x1="30" y1="228" x2="166" y2="228"/>
            </g>
            <text x="98" y="176" text-anchor="middle" fill="#CBD5E1" font-size="13" font-weight="800">Modelo Base</text>
            <text x="98" y="195" text-anchor="middle" fill="#94A3B8" font-size="10.5" font-weight="700">67,8M pesos</text>
            <text x="98" y="213" text-anchor="middle" fill="#FBBF24" font-size="10" font-weight="800">98,7% CONGELADO</text>

            <g data-click="1">
              <text x="190" y="190" text-anchor="middle" fill="#FFFFFF" font-size="24" font-weight="800">+</text>
              <rect x="216" y="114" width="26" height="136" rx="5" fill="rgba(218,37,29,0.35)" stroke="#F87171" stroke-width="2" class="m-pulse"/>
              <text x="229" y="186" text-anchor="middle" fill="#FFFFFF" font-size="12" font-weight="800">A</text>
              <text x="256" y="188" text-anchor="middle" fill="#94A3B8" font-size="16" font-weight="800">×</text>
              <rect x="272" y="168" width="140" height="28" rx="5" fill="rgba(2,132,199,0.35)" stroke="#38BDF8" stroke-width="2" class="m-pulse"/>
              <text x="342" y="186" text-anchor="middle" fill="#FFFFFF" font-size="12" font-weight="800">B (posto r = 8)</text>
              <text x="322" y="132" text-anchor="middle" fill="#86EFAC" font-size="11.5" font-weight="800">Só 1,31% treinável!</text>
              <text x="322" y="148" text-anchor="middle" fill="#CBD5E1" font-size="10">(887 mil pesos — ajusta só o foco)</text>
              <path d="M 98 258 L 98 286 L 230 286" fill="none" stroke="#64748B" stroke-width="2" class="m-draw"/>
              <path d="M 342 198 L 342 286 L 230 286" fill="none" stroke="#34D399" stroke-width="2.2" class="m-draw m-flow"/>
              <rect x="116" y="294" width="228" height="32" rx="8" fill="#065F46" stroke="#34D399" stroke-width="1.8"/>
              <text x="230" y="314" text-anchor="middle" fill="#FFFFFF" font-size="11.5" font-weight="800">Saída: TREATS · Confiança 96,1%</text>
            </g>
          </svg>
        </div>
      </div>

      <div class="uni-footer-left">{footer_left}</div>
      <div class="uni-footer-date">{footer_date}</div>
      <div class="uni-footer-page">8</div>
    </section>

    <!-- ==================== SLIDE 9: EVOLUÇÃO NOS 56 CASOS ==================== -->
    <section class="slide" data-title="Evolução P1 × P2 × P3 nos 56 Casos" data-sub="Mais riqueza clínica capturada — e por que a precisão macro parece baixa" data-notes="Mostrar o gráfico real e explicar claramente por que o P3 extrai muito mais detalhes do que os rótulos genéricos do PubMed.">
      {logo_light}
      <div class="uni-title a-left" style="--d:60ms;">Na Prática: Evolução P1 × P2 × P3 nos 56 Casos</div>
      <div class="uni-subtitle a-left" style="--d:120ms;">Comparação direta usando exatamente o mesmo conjunto longitudinal das entregas anteriores</div>
      <div class="uni-accent-bar"></div>

      <div class="body-indented" style="display:grid;grid-template-columns:1.35fr 0.85fr;gap:16px;align-items:center;">
        <div class="shot-box a-up" style="--d:140ms;height:372px;">
          <img src="images/chart_01_generational_and_lora.png" alt="Gráfico Evolução P1 P2 P3 e LoRA" />
        </div>

        <div style="display:flex;flex-direction:column;gap:11px;">
          <div class="card" style="border-left:4px solid var(--green);" data-click="1">
            <div style="font-size:12px;font-weight:800;color:#15803D;">Cobertura Médica Subiu</div>
            <p style="font-size:11.2px;color:var(--ink-soft);margin-top:4px;line-height:1.4;">Recuperação dos temas oficiais da Biblioteca Nacional de Medicina (MeSH) subiu de <strong>40,3%</strong> (P1) para <strong>{p1_mesh['p3_neuro_symbolic_56']['recall_pct']}%</strong> (P3).</p>
          </div>
          <div class="card" style="border-left:4px solid var(--blue);" data-click="2">
            <div style="font-size:12px;font-weight:800;color:#0369A1;">Grafo Muito Mais Rico</div>
            <p style="font-size:11.2px;color:var(--ink-soft);margin-top:4px;line-height:1.4;">Saltamos de 1.607 nós (P1) para <strong>{p1_mesh['p3_neuro_symbolic_56']['nodes']:,} nós</strong> e <strong>{p1_mesh['p3_neuro_symbolic_56']['edges']:,} conexões</strong> nos mesmos 56 casos.</p>
          </div>
          <div class="card-subtle" data-click="3">
            <div style="font-size:11.5px;font-weight:800;color:var(--uni-red);">Por que a precisão macro é {p1_mesh['p3_neuro_symbolic_56']['precision_pct']}%?</div>
            <p style="font-size:10.6px;color:var(--ink-soft);margin-top:3px;line-height:1.38;">O catálogo do PubMed lista só 5 a 10 palavras amplas por artigo; nosso sistema extrai ~70 detalhes clínicos reais por paciente.</p>
          </div>
        </div>
      </div>

      <div class="uni-footer-left">{footer_left}</div>
      <div class="uni-footer-date">{footer_date}</div>
      <div class="uni-footer-page">9</div>
    </section>

    <!-- ==================== SLIDE 10: PROVA 2 — BREAKING SENTENCES (3B1B + BAR RACE!) ==================== -->
    <section class="slide" data-title="Prova 2: Fatiar Frases Complexas" data-sub="Animação 3b1b + Corrida de Modelos Locais (0.6B até 9B)" data-notes="No clique 1, a frase médica real se desdobra em fatos CONFIRMADO e NEGADO. No clique 2, a corrida de barras animada mostra por que o Qwen2.5-7B com exemplos venceu até modelos que 'pensam demais'.">
      {logo_light}
      <div class="uni-title a-left" style="--d:60ms;">Prova 2: Fatiar Frases Médicas Complexas</div>
      <div class="uni-subtitle a-left" style="--d:120ms;">Quebrando parágrafos cheios de números e negações — e o torneio de modelos locais</div>
      <div class="uni-accent-bar"></div>

      <div class="body-indented" style="display:grid;grid-template-columns:1.05fr 0.95fr;gap:15px;align-items:center;">
        <!-- 3b1b Circumscribe Morph -->
        <div class="manim-canvas" style="height:368px;padding:12px;">
          <span class="manim-badge">Animação 3b1b · Circumscribe + Extração</span>
          <svg viewBox="0 0 430 336" width="100%" height="100%">
            <text x="14" y="34" fill="#94A3B8" font-size="10.5" font-weight="700">FRASE REAL DO PRONTUÁRIO (PMC5137649):</text>
            <rect x="14" y="46" width="402" height="62" rx="9" fill="#1E293B" stroke="#475569"/>
            <text x="24" y="72" fill="#E2E8F0" font-size="12">Biópsia mostrou <tspan fill="#FDA4AF" font-weight="800">sem evidência de câncer</tspan>, mas</text>
            <text x="24" y="94" fill="#E2E8F0" font-size="12">revelou <tspan fill="#6EE7B7" font-weight="800">mucina extracelular</tspan> e <tspan fill="#7DD3FC" font-weight="800">CEA 12.476,5 ng/ml</tspan>.</text>

            <g data-click="1">
              <rect x="115" y="56" width="150" height="22" rx="4" fill="none" stroke="#F87171" stroke-width="2" class="m-draw"/>
              <rect x="65" y="79" width="124" height="22" rx="4" fill="none" stroke="#34D399" stroke-width="2" class="m-draw"/>
              <rect x="202" y="79" width="132" height="22" rx="4" fill="none" stroke="#38BDF8" stroke-width="2" class="m-draw"/>

              <path d="M 190 108 C 190 148, 75 142, 75 186" fill="none" stroke="#F87171" stroke-width="2.2" class="m-draw"/>
              <path d="M 125 108 C 125 148, 214 142, 214 186" fill="none" stroke="#34D399" stroke-width="2.2" class="m-draw"/>
              <path d="M 270 108 C 270 148, 354 142, 354 186" fill="none" stroke="#38BDF8" stroke-width="2.2" class="m-draw"/>

              <rect x="14" y="190" width="122" height="72" rx="9" fill="#881337" stroke="#FB7185" stroke-width="1.6"/>
              <text x="75" y="220" text-anchor="middle" fill="#FFFFFF" font-size="12.5" font-weight="800">✗ Câncer</text>
              <text x="75" y="242" text-anchor="middle" fill="#FDA4AF" font-size="10" font-weight="700">NEGADO (NegEx)</text>

              <rect x="152" y="190" width="124" height="72" rx="9" fill="#065F46" stroke="#34D399" stroke-width="1.6"/>
              <text x="214" y="220" text-anchor="middle" fill="#FFFFFF" font-size="12.5" font-weight="800">✓ Mucina</text>
              <text x="214" y="242" text-anchor="middle" fill="#A7F3D0" font-size="10" font-weight="700">CONFIRMADO</text>

              <rect x="292" y="190" width="124" height="72" rx="9" fill="#0C4A6E" stroke="#38BDF8" stroke-width="1.6"/>
              <text x="354" y="220" text-anchor="middle" fill="#FFFFFF" font-size="12" font-weight="800">✓ CEA 12.476,5</text>
              <text x="354" y="242" text-anchor="middle" fill="#BAE6FD" font-size="10" font-weight="700">ng/ml · Exame</text>

              <text x="215" y="302" text-anchor="middle" fill="#94A3B8" font-size="10.5">Cada fato vira um nó limpo e auditável no Grafo de Conhecimento</text>
            </g>
          </svg>
        </div>

        <!-- Animated Bar Race -->
        <div class="card" style="height:368px;display:flex;flex-direction:column;justify-content:space-between;" data-click="2">
          <div>
            <span class="pill pill-green">Torneio Local · Acerto Atômico (F1)</span>
            <div style="margin-top:14px;">
              <div class="bar-row">
                <div class="bar-head"><span>Regras Fixas (Projeto 1)</span><span>{bs_b0:.1f}%</span></div>
                <div class="bar-bg"><div class="bar-fill" data-bar-w="44%" style="background:#94A3B8;">{bs_b0:.1f}%</div></div>
              </div>
              <div class="bar-row">
                <div class="bar-head"><span>Qwen 7B "Pensando Demais" (CoT)</span><span>{bs_b4:.1f}%</span></div>
                <div class="bar-bg"><div class="bar-fill" data-bar-w="62%" style="background:#F59E0B;">{bs_b4:.1f}%</div></div>
              </div>
              <div class="bar-row">
                <div class="bar-head"><span>DeepSeek-R1 8B (&lt;think&gt;)</span><span>{bs_b5:.1f}%</span></div>
                <div class="bar-bg"><div class="bar-fill" data-bar-w="84%" style="background:#6366F1;">{bs_b5:.1f}%</div></div>
              </div>
              <div class="bar-row">
                <div class="bar-head"><span>Qwen 3.5-9B (Few-Shot)</span><span>{bs_b6:.1f}%</span></div>
                <div class="bar-bg"><div class="bar-fill" data-bar-w="90%" style="background:#0284C7;">{bs_b6:.1f}%</div></div>
              </div>
              <div class="bar-row" style="margin-bottom:0;">
                <div class="bar-head"><span>★ Qwen 2.5-7B com Exemplos (Campeão)</span><span style="color:#15803D;">{bs_b3:.1f}%</span></div>
                <div class="bar-bg"><div class="bar-fill" data-bar-w="100%" style="background:#16A34A;">{bs_b3:.1f}% · NegEx 97,5%</div></div>
              </div>
            </div>
          </div>

          <div class="card-subtle" style="border-left:4px solid var(--green);font-size:10.8px;color:var(--ink-soft);line-height:1.4;">
            <strong>Descoberta:</strong> Exemplos claros (<strong>{bs_win['avg_latency_sec']:.1f}s</strong>) venceram modelos de raciocínio longo que divagavam e quebravam o formato JSON.
          </div>
        </div>
      </div>

      <div class="uni-footer-left">{footer_left}</div>
      <div class="uni-footer-date">{footer_date}</div>
      <div class="uni-footer-page">10</div>
    </section>

    <!-- ==================== SLIDE 11: PROVA 3 — GENERALIZAÇÃO EM SEGUNDA FONTE ==================== -->
    <section class="slide" data-title="Prova 3: Generalização em Segunda Fonte" data-sub="Testando o extrator na base complementar de Harvard (Cabot) com vocabulário diferente" data-notes="Mostrar o salto de generalização na segunda fonte exigida pelo professor: quando o vocabulário médico muda, regras fixas travam e nosso modelo com pontes ontológicas mantém a leitura intacta.">
      {logo_light}
      <div class="uni-title a-left" style="--d:60ms;">Prova 3: Generalização em Segunda Fonte de Dados</div>
      <div class="uni-subtitle a-left" style="--d:120ms;">Quando o estilo e o vocabulário médico mudam (78 casos Cabot / Harvard), quem sobrevive?</div>
      <div class="uni-accent-bar"></div>

      <div class="body-indented" style="display:grid;grid-template-columns:1fr 1fr;gap:16px;align-items:center;">
        <div class="card" style="height:356px;display:flex;flex-direction:column;justify-content:space-between;">
          <div>
            <span class="pill pill-green">Média de Termos Extraídos por Caso</span>
            <div style="font-size:46px;font-weight:800;color:#15803D;margin:14px 0 4px;line-height:1;">+{p3_dia['relative_entity_gain_1906_pct']}%</div>
            <p style="font-size:12px;color:var(--ink-soft);margin-bottom:18px;">Ganho real na segunda fonte frente às regras fixas do Projeto 1:</p>

            <div class="bar-row">
              <div class="bar-head"><span>Projeto 1 (Regras Rígidas)</span><span style="color:#B91C1C;">{p3_dia['historical_1906']['p1_gazetteer_avg_entities_per_case']} termos/caso</span></div>
              <div class="bar-bg"><div class="bar-fill" data-bar-w="18%" style="background:#DC2626;">7,97</div></div>
            </div>
            <div class="bar-row" style="margin-bottom:0;">
              <div class="bar-head"><span>Projeto 3 (BioNER + Pontes)</span><span style="color:#15803D;">{p3_dia['historical_1906']['p3_neuro_symbolic_full_avg_entities_per_case']} termos/caso</span></div>
              <div class="bar-bg"><div class="bar-fill" data-bar-w="100%" style="background:#16A34A;">49,88 (6,3× mais!)</div></div>
            </div>
          </div>
          <div class="card-subtle" style="font-size:10.8px;color:var(--ink-soft);">
            Cumpre o requisito de <strong>segunda fonte complementar</strong> com prova quantitativa de robustez fora do domínio original.
          </div>
        </div>

        <div class="manim-canvas" style="height:356px;padding:18px;display:flex;flex-direction:column;justify-content:space-between;">
          <div>
            <span class="pill pill-slate">23 Pontes de Vocabulário Ativadas</span>
            <p style="font-size:12px;color:#CBD5E1;margin:12px 0 16px;line-height:1.45;">
              Nosso sistema traduz automaticamente termos antigos ou regionais da segunda fonte para o dicionário médico padrão (MeSH):
            </p>
            <div style="display:flex;flex-direction:column;gap:10px;">
              <div data-click="1" style="background:rgba(255,255,255,0.06);border:1px solid rgba(56,189,248,0.3);border-radius:9px;padding:10px 14px;display:flex;justify-content:space-between;align-items:center;">
                <span style="color:#FCA5A5;font-family:monospace;font-size:12.5px;">"albumen"</span>
                <span style="color:#38BDF8;font-weight:800;">──▶</span>
                <strong style="color:#6EE7B7;font-size:12.5px;">Albuminúria (27 casos)</strong>
              </div>
              <div data-click="2" style="background:rgba(255,255,255,0.06);border:1px solid rgba(56,189,248,0.3);border-radius:9px;padding:10px 14px;display:flex;justify-content:space-between;align-items:center;">
                <span style="color:#FCA5A5;font-family:monospace;font-size:12.5px;">"phthisis"</span>
                <span style="color:#38BDF8;font-weight:800;">──▶</span>
                <strong style="color:#6EE7B7;font-size:12.5px;">Tuberculose (5 casos)</strong>
              </div>
              <div data-click="3" style="background:rgba(255,255,255,0.06);border:1px solid rgba(56,189,248,0.3);border-radius:9px;padding:10px 14px;display:flex;justify-content:space-between;align-items:center;">
                <span style="color:#FCA5A5;font-family:monospace;font-size:12.5px;">"morphia" / "dropsy"</span>
                <span style="color:#38BDF8;font-weight:800;">──▶</span>
                <strong style="color:#6EE7B7;font-size:12.5px;">Morfina / Edema</strong>
              </div>
            </div>
          </div>
        </div>
      </div>

      <div class="uni-footer-left">{footer_left}</div>
      <div class="uni-footer-date">{footer_date}</div>
      <div class="uni-footer-page">11</div>
    </section>

    <!-- ==================== SLIDE 12: QUOTE HERO (CALM OBSIDIAN) ==================== -->
    <section class="slide dark" data-title="Por Que o Grafo Muda Tudo" data-sub="A diferença entre uma IA que chuta e uma IA que prova" data-notes="Pausa dramática antes de mostrar a Prova 4 e a aplicação prática. Ler a frase com calma.">
      <svg style="position:absolute;inset:0;pointer-events:none;" width="960" height="540" viewBox="0 0 960 540">
        <circle cx="150" cy="110" r="190" fill="none" stroke="#38BDF8" stroke-width="1" opacity="0.14" class="spin-slow" stroke-dasharray="12 10" />
        <circle cx="820" cy="430" r="170" fill="none" stroke="#DA251D" stroke-width="1" opacity="0.18" class="spin-rev" stroke-dasharray="8 8" />
      </svg>
      {logo_dark}

      <div style="position:absolute;left:90px;right:90px;top:155px;text-align:center;">
        <div class="pill pill-slate a-pop" style="--d:60ms;">O Grande Diferencial do Projeto 3</div>
        <h2 class="a-up" style="--d:160ms;font-size:35px;font-weight:800;line-height:1.22;color:#FFFFFF;margin-top:22px;letter-spacing:-0.02em;">
          “Sem o grafo, o modelo de linguagem <span style="color:#F87171;">chuta com confiança</span>.<br/>
          Com o grafo, ele mostra o caminho da prova — e <span style="color:#34D399;">nunca inventa um sintoma</span>.”
        </h2>
        <p class="a-up" data-click="1" style="--d:280ms;font-size:15px;color:#94A3B8;margin-top:26px;">
          Vamos ver isso provado na prática: <strong style="color:#FFFFFF;">Diagnóstico Mascarado</strong> e <strong style="color:#FFFFFF;">Paciente Virtual</strong>.
        </p>
      </div>

      <div class="uni-footer-left">{footer_left}</div>
      <div class="uni-footer-date">{footer_date}</div>
      <div class="uni-footer-page">12</div>
    </section>

    <!-- ==================== SLIDE 13: PROVA 4 — GRAPHRAG & ESCUDO 3B1B ==================== -->
    <section class="slide" data-title="Prova 4: Na Prática Clínica" data-sub="Diagnóstico com doença escondida (62,5%) e Paciente Virtual com escudo anti-alucinação (100%)" data-notes="Explicar os dois testes práticos mostrando os mini-diagramas 3b1b: feixe de prova no diagnóstico e escudo bloqueando alucinação no Paciente Virtual.">
      {logo_light}
      <div class="uni-title a-left" style="--d:60ms;">Prova 4: Apoio ao Diagnóstico &amp; Paciente Virtual</div>
      <div class="uni-subtitle a-left" style="--d:120ms;">Testando na prática se o mapa de conhecimento realmente ajuda médicos e estudantes</div>
      <div class="uni-accent-bar"></div>

      <div class="body-indented" style="display:grid;grid-template-columns:1fr 1fr;gap:15px;align-items:stretch;">
        <div class="card" style="border-top:4px solid var(--blue);display:flex;flex-direction:column;justify-content:space-between;" data-click="1">
          <div>
            <span class="pill pill-blue">Teste 1 · Diagnóstico Escondido (24 Casos)</span>
            <div class="manim-canvas" style="height:82px;margin:10px 0;">
              <svg viewBox="0 0 380 80" width="100%" height="100%">
                <rect x="12" y="22" width="84" height="36" rx="7" fill="#1E3A8A" stroke="#60A5FA"/>
                <text x="54" y="44" text-anchor="middle" fill="#FFF" font-size="10.5" font-weight="700">Sintomas</text>
                <rect x="136" y="22" width="96" height="36" rx="7" fill="#065F46" stroke="#34D399"/>
                <text x="184" y="44" text-anchor="middle" fill="#FFF" font-size="10.5" font-weight="700">Grafo + T-Box</text>
                <rect x="272" y="22" width="96" height="36" rx="7" fill="#0C4A6E" stroke="#38BDF8"/>
                <text x="320" y="44" text-anchor="middle" fill="#FFF" font-size="10.5" font-weight="800">Top-5: 62,5%</text>
                <line x1="96" y1="40" x2="134" y2="40" stroke="#38BDF8" stroke-width="2.5" class="m-flow"/>
                <line x1="232" y1="40" x2="270" y2="40" stroke="#34D399" stroke-width="2.5" class="m-flow"/>
              </svg>
            </div>
            <div class="bar-row">
              <div class="bar-head"><span>Busca só por texto solto (Text-RAG)</span><span style="color:#B91C1C;">{p4_diag['text_rag']['hit_at_5']*100:.1f}%</span></div>
              <div class="bar-bg"><div class="bar-fill" data-bar-w="22%" style="background:#DC2626;">12,5%</div></div>
            </div>
            <div class="bar-row">
              <div class="bar-head"><span>IA sozinha de memória (Zero-Shot)</span><span style="color:#B45309;">{p4_diag['zero_shot_llm']['hit_at_5']*100:.1f}%</span></div>
              <div class="bar-bg"><div class="bar-fill" data-bar-w="54%" style="background:#D97706;">33,3%</div></div>
            </div>
            <div class="bar-row" style="margin-bottom:0;">
              <div class="bar-head"><span>Nossa busca no Grafo (GraphRAG P3)</span><span style="color:#15803D;">{p4_diag['graphrag']['hit_at_5']*100:.1f}%</span></div>
              <div class="bar-bg"><div class="bar-fill" data-bar-w="100%" style="background:#16A34A;">62,5% (5× melhor!)</div></div>
            </div>
          </div>
          <div style="font-size:10.5px;color:#0369A1;background:#F0F9FF;padding:7px 10px;border-radius:7px;margin-top:8px;">
            <strong>Bônus clínico:</strong> sugere exames confirmatórios e alertas de contraindicação.
          </div>
        </div>

        <div class="card" style="border-top:4px solid var(--green);display:flex;flex-direction:column;justify-content:space-between;" data-click="2">
          <div>
            <span class="pill pill-green">Teste 2 · Paciente Virtual (6 Armadilhas)</span>
            <div class="manim-canvas" style="height:82px;margin:10px 0;">
              <svg viewBox="0 0 380 80" width="100%" height="100%">
                <rect x="12" y="22" width="96" height="36" rx="7" fill="#334155" stroke="#94A3B8"/>
                <text x="60" y="44" text-anchor="middle" fill="#FFF" font-size="10">Pergunta-Armadilha</text>
                <path d="M184 14 L208 22 L208 42 C208 56 184 66 184 66 C184 66 160 56 160 42 L160 22 Z" fill="rgba(16,185,129,0.22)" stroke="#34D399" stroke-width="2" class="m-pulse"/>
                <text x="184" y="44" text-anchor="middle" fill="#86EFAC" font-size="9.5" font-weight="800">KG</text>
                <line x1="108" y1="34" x2="158" y2="34" stroke="#F87171" stroke-width="2" stroke-dasharray="4 3"/>
                <text x="134" y="26" text-anchor="middle" fill="#FCA5A5" font-size="8.5" font-weight="700">✗ Alucinar</text>
                <line x1="210" y1="42" x2="262" y2="42" stroke="#34D399" stroke-width="2.5" class="m-flow"/>
                <rect x="264" y="22" width="104" height="36" rx="7" fill="#065F46" stroke="#34D399"/>
                <text x="316" y="44" text-anchor="middle" fill="#FFF" font-size="10.5" font-weight="800">100% Fiel</text>
              </svg>
            </div>
            <div style="display:grid;grid-template-columns:1fr 1fr;gap:10px;margin:10px 0;">
              <div style="background:#FEF2F2;border:1px solid #FECACA;border-radius:8px;padding:11px;text-align:center;">
                <div style="font-size:10px;font-weight:700;color:#991B1B;">IA LIVRE (SEM GRAFO)</div>
                <div style="font-size:28px;font-weight:800;color:#DC2626;margin:3px 0;">{p4_vp['ungrounded_faithfulness_rate']*100:.1f}%</div>
                <div style="font-size:9.8px;color:#7F1D1D;">Alucinou 1 em cada 3 vezes</div>
              </div>
              <div style="background:#ECFDF5;border:1px solid #A7F3D0;border-radius:8px;padding:11px;text-align:center;">
                <div style="font-size:10px;font-weight:700;color:#166534;">PACIENTE P3 (COM GRAFO)</div>
                <div style="font-size:28px;font-weight:800;color:#15803D;margin:3px 0;">{p4_vp['subgraph_grounded_faithfulness_rate']*100:.0f}%</div>
                <div style="font-size:9.8px;color:#14532D;">Zero alucinação · Zero spoiler</div>
              </div>
            </div>
          </div>
          <div style="font-size:10.5px;color:#166534;background:#F0FDF4;padding:7px 10px;border-radius:7px;display:flex;align-items:center;justify-content:space-between;gap:8px;">
            <span><strong>Na prática:</strong> Nega fielmente sintomas ausentes no prontuário e nunca dá spoiler do diagnóstico.</span>
            <span style="display:inline-flex;align-items:center;gap:5px;font-size:9.5px;color:#0F172A;background:#FFF;padding:2px 6px;border-radius:5px;border:1px solid #CBD5E1;flex-shrink:0;">
              <img src="images/qr_code_github.png" alt="QR" style="width:16px;height:16px;display:inline-block;" /> GitHub
            </span>
          </div>
        </div>
      </div>

      <div class="uni-footer-left">{footer_left}</div>
      <div class="uni-footer-date">{footer_date}</div>
      <div class="uni-footer-page">13</div>
    </section>

    <!-- ==================== SLIDE 14: APLICAÇÃO AO VIVO (BROWSER-FRAMED) ==================== -->
    <section class="slide" data-title="A Aplicação Ao Vivo" data-sub="Ferramenta web interativa com 4 abas, grafo animado 3b1b e Ollama automático" data-notes="Mostrar as telas reais da aplicação que vamos demonstrar ao vivo logo em seguida.">
      {logo_light}
      <div class="uni-title a-left" style="--d:60ms;">Nossa Aplicação: Ferramenta Web Interativa</div>
      <div class="uni-subtitle a-left" style="--d:120ms;">Grafo animado 3b1b + modelos locais ligados automaticamente em 1 clique</div>
      <div class="uni-accent-bar"></div>

      <div class="body-indented" style="display:flex;flex-direction:column;gap:12px;">
        <div class="grid-2" style="gap:14px;height:268px;">
          <div class="browser-frame a-up" style="--d:140ms;">
            <div class="browser-bar">
              <span class="b-dot" style="background:#EF4444;"></span><span class="b-dot" style="background:#F59E0B;"></span><span class="b-dot" style="background:#10B981;"></span>
              <span class="browser-url">http://127.0.0.1:8000 · Aba 1: Grafo 3b1b &amp; Breaking Sentences</span>
            </div>
            <img src="images/webapp_tab1_extractor.png" alt="Tela 1 Extrator e Grafo Interativo" />
          </div>
          <div class="browser-frame a-up" style="--d:220ms;">
            <div class="browser-bar">
              <span class="b-dot" style="background:#EF4444;"></span><span class="b-dot" style="background:#F59E0B;"></span><span class="b-dot" style="background:#10B981;"></span>
              <span class="browser-url">http://127.0.0.1:8000 · Aba 2: Apoio ao Diagnóstico (GraphRAG)</span>
            </div>
            <img src="images/webapp_tab2_graphrag.png" alt="Tela 2 Diagnóstico Assistido" />
          </div>
        </div>

        <div class="grid-3" style="gap:12px;">
          <div class="card-subtle" data-click="1">
            <div style="font-size:12px;font-weight:800;color:var(--uni-red);">Grafo Vivo Estilo 3b1b</div>
            <p style="font-size:10.5px;color:var(--ink-soft);margin-top:3px;">Botões para animar a construção em 4 passos, traçar a Linha do Tempo e usar Holofote por clique.</p>
          </div>
          <div class="card-subtle" data-click="2">
            <div style="font-size:12px;font-weight:800;color:var(--blue);">Auto-Ollama em 1 Clique</div>
            <p style="font-size:10.5px;color:var(--ink-soft);margin-top:3px;"><code>start_demo.py</code> sobe os modelos locais e sincroniza tudo automaticamente.</p>
          </div>
          <div class="card-subtle" data-click="3">
            <div style="font-size:12px;font-weight:800;color:var(--green);">Paciente Virtual + Painel</div>
            <p style="font-size:10.5px;color:var(--ink-soft);margin-top:3px;">Abas 3 e 4 prontas para entrevistas-armadilha e auditoria de todas as provas.</p>
          </div>
        </div>
      </div>

      <div class="uni-footer-left">{footer_left}</div>
      <div class="uni-footer-date">{footer_date}</div>
      <div class="uni-footer-page">14</div>
    </section>

    <!-- ==================== SLIDE 15: OS NÚMEROS FINAIS & HONESTIDADE ==================== -->
    <section class="slide" data-title="Resumo em Números & Limitações" data-sub="O que conquistamos — e onde ainda podemos melhorar" data-notes="Consolidar os 6 grandes números com animação e fechar com transparência sobre as 3 limitações que observamos na prática.">
      {logo_light}
      <div class="uni-title a-left" style="--d:60ms;">Os Números Finais &amp; O Que Ainda Pode Melhorar</div>
      <div class="uni-subtitle a-left" style="--d:120ms;">Resultados comprovados nas 4 provas + transparência sobre os limites encontrados</div>
      <div class="uni-accent-bar"></div>

      <div class="body-indented" style="display:flex;flex-direction:column;justify-content:center;gap:12px;">
        <div class="kpi-grid">
          <div class="kpi-card a-up" style="--d:80ms;">
            <div class="kpi-val"><span class="countup" data-to="98641" data-decimals="0" data-sep=".">98.641</span></div>
            <div class="kpi-title">Prontuários Indexados</div>
            <div class="kpi-desc">Base completa pesquisável + {scale['deep_kg_cases_extracted']} grafos profundos.</div>
          </div>
          <div class="kpi-card green a-up" style="--d:150ms;">
            <div class="kpi-val"><span class="countup" data-to="81.6" data-decimals="1" data-suffix="%">81.6%</span></div>
            <div class="kpi-title">Acerto de Termos Clínicos</div>
            <div class="kpi-desc">Salto de +53,7 pontos sobre as regras do P1.</div>
          </div>
          <div class="kpi-card green a-up" style="--d:220ms;">
            <div class="kpi-val"><span class="countup" data-to="96.1" data-decimals="1" data-suffix="%">96.1%</span></div>
            <div class="kpi-title">Conexões com Ajuste Leve</div>
            <div class="kpi-desc">Mexendo em apenas 1,31% dos pesos do modelo.</div>
          </div>
          <div class="kpi-card blue a-up" style="--d:290ms;">
            <div class="kpi-val">+<span class="countup" data-to="525.8" data-decimals="1" data-suffix="%">525.8%</span></div>
            <div class="kpi-title">Generalização na 2ª Fonte</div>
            <div class="kpi-desc">De 7,97 para 49,88 termos/caso na base Cabot.</div>
          </div>
          <div class="kpi-card blue a-up" style="--d:360ms;">
            <div class="kpi-val"><span class="countup" data-to="62.5" data-decimals="1" data-suffix="%">62.5%</span></div>
            <div class="kpi-title">Acerto no Top-5 Diagnóstico</div>
            <div class="kpi-desc">5× acima da busca textual tradicional (12,5%).</div>
          </div>
          <div class="kpi-card green a-up" style="--d:430ms;">
            <div class="kpi-val"><span class="countup" data-to="100" data-decimals="0" data-suffix="%">100%</span></div>
            <div class="kpi-title">Fidelidade Paciente Virtual</div>
            <div class="kpi-desc">Zero sintomas inventados (vs. 66,7% sem o grafo).</div>
          </div>
        </div>

        <div class="card-subtle" data-click="1" style="border-left:4px solid var(--amber);display:grid;grid-template-columns:repeat(3,1fr);gap:12px;padding:11px 14px;">
          <div>
            <div style="font-size:11px;font-weight:800;color:#92400E;">1. Casos Muito Raros</div>
            <p style="font-size:10.3px;color:var(--ink-soft);margin-top:2px;">Apenas 39 exemplos da relação "Idêntico" impediram o modelo leve de aprender essa classe.</p>
          </div>
          <div>
            <div style="font-size:11px;font-weight:800;color:#92400E;">2. Tempo em Frases Longas</div>
            <p style="font-size:10.3px;color:var(--ink-soft);margin-top:2px;">Quebrar frases com modelos de 7B leva ~1–4s; melhor acionar só em trechos complexos.</p>
          </div>
          <div>
            <div style="font-size:11px;font-weight:800;color:#92400E;">3. Hardware Local</div>
            <p style="font-size:10.3px;color:var(--ink-soft);margin-top:2px;">Dividimos leitura na CPU e geração na GPU para garantir estabilidade total sem travar memória.</p>
          </div>
        </div>
      </div>

      <div class="uni-footer-left">{footer_left}</div>
      <div class="uni-footer-date">{footer_date}</div>
      <div class="uni-footer-page">15</div>
    </section>

    <!-- ==================== SLIDE 16: ENCERRAMENTO (CALM OBSIDIAN + OFFICIAL UNICAMP LOGO) ==================== -->
    <section class="slide dark" data-title="Conclusão & Demonstração" data-sub="Três lições que ficam — e demonstração ao vivo" data-notes="Fechar com clareza, agradecer ao Prof. André Santanchè e à turma, e passar direto para o Workbench aberto ao vivo.">
      <svg style="position:absolute;inset:0;pointer-events:none;" width="960" height="540" viewBox="0 0 960 540">
        <circle cx="880" cy="110" r="195" fill="none" stroke="#38BDF8" stroke-width="1.2" opacity="0.16" class="spin-slow" stroke-dasharray="12 10" />
        <circle cx="880" cy="110" r="130" fill="none" stroke="#DA251D" stroke-width="1" opacity="0.22" />
      </svg>

      {logo_dark}
      <div class="uni-title a-left" style="--d:60ms;">Três Lições Que Ficam</div>
      <div class="uni-subtitle a-left" style="--d:120ms;">O que aprendemos construindo um sistema clínico real no IC-UNICAMP</div>
      <div class="uni-accent-bar"></div>

      <div class="body-indented" style="display:flex;flex-direction:column;justify-content:center;gap:16px;">
        <div class="grid-3" style="gap:15px;">
          <div data-click="1" style="background:rgba(255,255,255,0.05);border:1px solid rgba(255,255,255,0.12);border-top:3px solid #DA251D;border-radius:11px;padding:17px;">
            <div style="font-size:22px;font-weight:800;color:#F87171;margin-bottom:6px;">01</div>
            <h3 style="font-size:15px;font-weight:700;color:#FFFFFF;margin-bottom:7px;">Especialização Vence Força Bruta</h3>
            <p style="font-size:11.6px;line-height:1.46;color:#CBD5E1;">Modelos treinados para saúde + ajuste fino leve em 1,3% dos pesos superam modelos genéricos muito maiores.</p>
          </div>
          <div data-click="2" style="background:rgba(255,255,255,0.05);border:1px solid rgba(255,255,255,0.12);border-top:3px solid #10B981;border-radius:11px;padding:17px;">
            <div style="font-size:22px;font-weight:800;color:#34D399;margin-bottom:6px;">02</div>
            <h3 style="font-size:15px;font-weight:700;color:#FFFFFF;margin-bottom:7px;">Exemplos Claros &gt; Pensar Demais</h3>
            <p style="font-size:11.6px;line-height:1.46;color:#CBD5E1;">Na quebra de frases clínicas, um modelo 7B com bons exemplos bateu modelos de raciocínio longo com 97,5% de acerto nas negações.</p>
          </div>
          <div data-click="3" style="background:rgba(255,255,255,0.05);border:1px solid rgba(255,255,255,0.12);border-top:3px solid #38BDF8;border-radius:11px;padding:17px;">
            <div style="font-size:22px;font-weight:800;color:#38BDF8;margin-bottom:6px;">03</div>
            <h3 style="font-size:15px;font-weight:700;color:#FFFFFF;margin-bottom:7px;">O Grafo É o Cinto de Segurança</h3>
            <p style="font-size:11.6px;line-height:1.46;color:#CBD5E1;">Unir IA com mapa de conhecimento quintuplicou o acerto diagnóstico e zerou alucinações no Paciente Virtual.</p>
          </div>
        </div>

        <div data-click="4" style="background:rgba(255,255,255,0.06);border:1px solid rgba(255,255,255,0.18);border-radius:12px;padding:12px 18px;display:flex;align-items:center;justify-content:space-between;gap:16px;">
          <div style="display:flex;align-items:center;gap:15px;">
            <div style="background:#FFFFFF;padding:5px;border-radius:9px;box-shadow:0 4px 14px rgba(0,0,0,0.4);flex-shrink:0;">
              <img src="images/qr_code_github.png" alt="QR Code Repositório" style="width:68px;height:68px;display:block;border-radius:4px;" />
            </div>
            <div>
              <div style="font-size:14px;font-weight:700;color:#FFFFFF;">Obrigado! Vamos ver o sistema funcionando ao vivo?</div>
              <div style="font-size:11.2px;color:#94A3B8;margin-top:3px;">Repositório: <a href="https://github.com/pucheranni/Natural_Languages_Processing_MC8962026s2" target="_blank" style="color:#38BDF8;text-decoration:none;"><code style="color:#38BDF8;">github.com/pucheranni/Natural_Languages_Processing_MC8962026s2</code></a></div>
              <div style="font-size:10px;color:#64748B;margin-top:2px;">Escaneie o QR Code com o celular para acessar o código, dados e testes (7/7 OK)</div>
            </div>
          </div>
          <div style="display:flex;flex-direction:column;align-items:flex-end;gap:5px;">
            <span class="pill pill-red" style="font-weight:700;">IC-UNICAMP · MC896</span>
            <span style="font-size:10px;color:#34D399;font-weight:600;">● Repositório Público</span>
          </div>
        </div>
      </div>

      <div class="uni-footer-left">{footer_left}</div>
      <div class="uni-footer-date">{footer_date}</div>
      <div class="uni-footer-page">16</div>
    </section>

    <div id="progress-bar" style="width:6.25%;"></div>
  </div>
</div>

<!-- Presenter HUD Controls -->
<div id="hud-nav" title="Teclado: Setas / Espaço / O (Visão Geral) / N (Roteiro) / F (Tela Cheia)">
  <button id="btn-prev" type="button">◀</button>
  <span id="hud-counter">1 / 16</span>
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
    <button id="btn-ov-close" type="button" style="background:#DA251D;color:#FFFFFF;border:none;border-radius:6px;padding:8px 16px;font-weight:700;cursor:pointer;">Fechar (Esc)</button>
  </div>
  <div class="ov-grid" id="ov-grid"></div>
</div>

<script>
let embSeparated = false;
function setEmbState(sep) {{
  embSeparated = sep;
  const stage = document.getElementById("embStage");
  const badge = document.getElementById("embBadge");
  if (!stage) return;
  stage.classList.toggle("emb-separated", sep);
  stage.querySelectorAll(".emb-dot").forEach((dot) => {{
    dot.setAttribute("cx", dot.getAttribute(sep ? "data-x1" : "data-x0"));
    dot.setAttribute("cy", dot.getAttribute(sep ? "data-y1" : "data-y0"));
  }});
  if (badge) {{
    badge.textContent = sep
      ? "Estado 2: PubMedBERT Biomédico (Spread 0.539 — 11,7× maior!)"
      : "Estado 1: DistilBERT Genérico (Spread 0.046 — tudo amontoado)";
    badge.style.color = sep ? "#6EE7B7" : "#FCA5A5";
  }}
}}
function toggleEmbDemo() {{ setEmbState(!embSeparated); }}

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

  function animateBarsIn(slide) {{
    slide.querySelectorAll(".bar-fill[data-bar-w]").forEach((bar) => {{
      const parentClick = bar.closest("[data-click]");
      const shouldShow = !parentClick || parentClick.classList.contains("revealed");
      bar.style.width = shouldShow ? bar.getAttribute("data-bar-w") : "0%";
    }});
  }}

  function applyClicks(slide) {{
    slide.querySelectorAll("[data-click]").forEach((el) => {{
      const n = parseInt(el.getAttribute("data-click"), 10) || 0;
      const rev = n <= currentClick;
      el.classList.toggle("revealed", rev);
      if (el.getAttribute("data-trigger") === "emb-separate") {{
        setEmbState(rev);
      }}
    }});
    animateBarsIn(slide);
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
    const nextIdx = Math.max(0, Math.min(totalSlides - 1, idx));
    slides.forEach((s, i) => {{
      s.classList.toggle("prev-out", i < nextIdx);
      s.classList.toggle("active", i === nextIdx);
      if (i !== nextIdx) {{
        s.querySelectorAll(".bar-fill[data-bar-w]").forEach((b) => (b.style.width = "0%"));
      }}
    }});
    current = nextIdx;
    const activeSlide = slides[current];
    currentClick = revealAll ? maxClicksForSlide(activeSlide) : 0;
    applyClicks(activeSlide);
    setTimeout(() => animateBarsIn(activeSlide), 140);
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

  // Ensure bars render at full width during PDF print
  window.addEventListener("beforeprint", () => {{
    document.querySelectorAll(".bar-fill[data-bar-w]").forEach((b) => (b.style.width = b.getAttribute("data-bar-w")));
    setEmbState(true);
  }});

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
    out_path = slides_dir / "apresentacao_p3_storytelling.html"
    out_path.write_text(full_html, encoding="utf-8")
    print(f"  -> Keynote IC-UNICAMP Clean & Dinâmico (16 slides) salvo em {out_path}")
    return out_path
