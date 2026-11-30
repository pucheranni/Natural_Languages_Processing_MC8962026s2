"""
keynote_unicamp_builder.py — Palco Único Linear de 10 Minutos (12 Passos · Slides + Demo Ao Vivo Embutida).
Destaques visuais e funcionais:
- Logos oficiais: UNICAMP no canto superior esquerdo + IC-UNICAMP (ábaco isométrico) no canto superior direito.
- Zero caixas azul-escuro (.manim-canvas) e zero selos '3b1b': todos os diagramas usam superfície editorial clara (#F8FAFC)
  com pontilhado sutil e tipografia escura de alto contraste.
- Slides escuros (Capa e Fecho): Constelação Viva de Grafo de Conhecimento (nós e arestas flutuando com pulsos de sinal),
  substituindo os antigos círculos tracejados girando.
- Passo 4 (Grafo 3 Camadas): animação em 4 cliques construindo frase -> NegEx -> LoRA + triângulo Horn CONFIRMS -> MeSH -> PRECEDES.
- Passo 6 (PEFT/LoRA): animação arquitetural detalhada em 2 cliques mostrando W0 (768x768 congelado) em paralelo ao gargalo
  real A (768x16) -> r=16 -> B (16x768) x (alpha/r=2.0), somador (+), 7 classes BRAT e projeção ontológica.
- Passos 9 e 10 (Missões Ao Vivo embutidas no slide, zero Alt+Tab): Extração + Clinical GraphRAG 1-clique e Entrevista Guiada
  em 3 turnos + pergunta livre com o Paciente Virtual conectado ao Ollama local pré-aquecido (com fallback instantâneo offline).
- Barra de Campanha Linear de 10 Minutos no rodapé (cronômetro ao vivo + meta acumulada por passo + roteiro cronometrado N).
"""

import json
import shutil
from pathlib import Path


def _build_kg_constellation_svg(uid: str) -> str:
    """Animated Neural Network Unit (x0..xn -> b,w1..wn -> Z|f -> y) background for dark cover/closing slides."""
    return f"""<svg style="position:absolute;inset:0;pointer-events:none;" width="960" height="540" viewBox="0 0 960 540">
        <defs>
          <radialGradient id="glow-{uid}" cx="78%" cy="34%" r="50%">
            <stop offset="0%" stop-color="#0284C7" stop-opacity="0.18"/>
            <stop offset="55%" stop-color="#EA580C" stop-opacity="0.06"/>
            <stop offset="100%" stop-color="#090E1A" stop-opacity="0"/>
          </radialGradient>
          <marker id="nn-arr-{uid}" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
            <path d="M0,1 L9,5 L0,9 Z" fill="#7DD3FC"/>
          </marker>
          <marker id="nn-arr-out-{uid}" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto">
            <path d="M0,1 L9,5 L0,9 Z" fill="#FDBA74"/>
          </marker>
        </defs>
        <rect width="960" height="540" fill="url(#glow-{uid})"/>
        <g class="kg-constellation" opacity="0.50">
          <g transform="translate(22, -18) scale(0.92)" transform-origin="808 200">
          <!-- Weighted input arrows into Z|f neuron -->
          <line x1="664" y1="126" x2="770" y2="178" stroke="#38BDF8" stroke-width="1.6" marker-end="url(#nn-arr-{uid})" opacity="0.72"/>
          <line x1="664" y1="168" x2="764" y2="193" stroke="#38BDF8" stroke-width="1.6" marker-end="url(#nn-arr-{uid})" opacity="0.72"/>
          <line x1="664" y1="210" x2="764" y2="204" stroke="#38BDF8" stroke-width="1.6" marker-end="url(#nn-arr-{uid})" opacity="0.72"/>
          <line x1="664" y1="274" x2="770" y2="224" stroke="#38BDF8" stroke-width="1.6" marker-end="url(#nn-arr-{uid})" opacity="0.72"/>

          <!-- Animated signal pulses traveling from inputs x0..xn into neuron -->
          <line x1="664" y1="126" x2="770" y2="178" stroke="#BAE6FD" stroke-width="2.6" class="kg-pulse-line"/>
          <line x1="664" y1="168" x2="764" y2="193" stroke="#7DD3FC" stroke-width="2.6" class="kg-pulse-line d2"/>
          <line x1="664" y1="210" x2="764" y2="204" stroke="#6EE7B7" stroke-width="2.6" class="kg-pulse-line d3"/>
          <line x1="664" y1="274" x2="770" y2="224" stroke="#7DD3FC" stroke-width="2.6" class="kg-pulse-line d4"/>

          <!-- Weight labels (b, w1, w2, wn) -->
          <text x="716" y="144" text-anchor="middle" fill="#BAE6FD" font-size="11.5" font-style="italic" font-weight="700">b</text>
          <text x="713" y="174" text-anchor="middle" fill="#BAE6FD" font-size="11.5" font-style="italic" font-weight="700">w₁</text>
          <text x="713" y="201" text-anchor="middle" fill="#BAE6FD" font-size="11.5" font-style="italic" font-weight="700">w₂</text>
          <text x="716" y="242" text-anchor="middle" fill="#BAE6FD" font-size="11.5" font-style="italic" font-weight="700">wₙ</text>

          <!-- Output arrow y -->
          <line x1="850" y1="200" x2="928" y2="200" stroke="#F97316" stroke-width="2" marker-end="url(#nn-arr-out-{uid})" opacity="0.85"/>
          <line x1="850" y1="200" x2="924" y2="200" stroke="#FED7AA" stroke-width="3" class="kg-pulse-line d-out"/>
          <text x="888" y="190" text-anchor="middle" fill="#FDBA74" font-size="13" font-style="italic" font-weight="800">y</text>

          <!-- Input nodes x0=1, x1, x2, ..., xn -->
          <circle cx="646" cy="126" r="18" fill="#0F172A" stroke="#38BDF8" stroke-width="1.8"/>
          <text x="646" y="130" text-anchor="middle" fill="#E0F2FE" font-size="10.5" font-weight="700">x₀=1</text>

          <circle cx="646" cy="168" r="18" fill="#0F172A" stroke="#38BDF8" stroke-width="1.8"/>
          <text x="646" y="172" text-anchor="middle" fill="#E0F2FE" font-size="11.5" font-weight="700">x₁</text>

          <circle cx="646" cy="210" r="18" fill="#0F172A" stroke="#38BDF8" stroke-width="1.8"/>
          <text x="646" y="214" text-anchor="middle" fill="#E0F2FE" font-size="11.5" font-weight="700">x₂</text>

          <!-- Ellipsis dots between x2 and xn -->
          <circle cx="638" cy="242" r="2.2" fill="none" stroke="#94A3B8" stroke-width="1.2"/>
          <circle cx="646" cy="242" r="2.2" fill="none" stroke="#94A3B8" stroke-width="1.2"/>
          <circle cx="654" cy="242" r="2.2" fill="none" stroke="#94A3B8" stroke-width="1.2"/>

          <circle cx="646" cy="274" r="18" fill="#0F172A" stroke="#38BDF8" stroke-width="1.8"/>
          <text x="646" y="278" text-anchor="middle" fill="#E0F2FE" font-size="11.5" font-weight="700">xₙ</text>

          <!-- Central Neural Unit Z | f -->
          <circle cx="808" cy="200" r="48" fill="none" stroke="#38BDF8" stroke-width="1.2" opacity="0.35" class="m-pulse"/>
          <circle cx="808" cy="200" r="42" fill="#0F172A" stroke="#7DD3FC" stroke-width="2.2"/>
          <line x1="808" y1="158" x2="808" y2="242" stroke="#7DD3FC" stroke-width="1.5" opacity="0.85"/>
          <text x="788" y="208" text-anchor="middle" fill="#FFFFFF" font-size="22" font-weight="800">Z</text>
          <text x="827" y="208" text-anchor="middle" fill="#FDBA74" font-size="22" font-weight="800">f</text>
          </g>
        </g>
      </svg>"""


def build_unicamp_storytelling_keynote(master: dict, img_dir: Path, slides_dir: Path) -> Path:
    slide_img_dir = slides_dir / "images"
    slide_img_dir.mkdir(parents=True, exist_ok=True)
    for asset in list(img_dir.glob("*.png")) + list(img_dir.glob("*.svg")):
        dst = slide_img_dir / asset.name
        try:
            if not dst.exists() or dst.stat().st_size != asset.stat().st_size:
                shutil.copy2(asset, dst)
        except OSError:
            if not dst.exists():
                raise

    scale = master["full_kg_scale"]
    emb_raw = master["embedding_world_lab_16_11"]
    emb = emb_raw.get("models", emb_raw)
    emb_distil = emb["DistilBERT_MLM_CLS"]["discriminative_spread"]
    emb_bge = emb["BGE_Small_Contrastive_CLS"]["discriminative_spread"]
    emb_pubmed = emb["PubMedBERT_Contrastive_Mean"]["discriminative_spread"]
    emb_ratio = round(emb_pubmed / max(emb_distil, 1e-4), 1)

    p1_mesh = master["proof1_multicare_56_mesh"]
    p1_ner = master.get("proof1_maccrobat_clean_ner_c3") or master["proof1_maccrobat_gold_ner"]
    p1_re = master["proof1_maccrobat_lora_re"]["models"]
    p2_bs = master["proof2_breaking_sentences_scale"]["models"]
    p3_dia = master["proof3_diachronic_1906_vs_2026"]
    p4_diag = master["proof4_graphrag_and_virtual_patient"]["masked_diagnosis_benchmark"]
    p4_vp = master["proof4_graphrag_and_virtual_patient"]["virtual_patient_audit"]

    logo_light = '<img src="images/unicamp-logo.svg" class="uni-logo a-pop" alt="UNICAMP" />'
    logo_dark = '<img src="images/unicamp-logo-white.svg" class="uni-logo a-pop" alt="UNICAMP" />'
    ic_logo = '<img src="images/ic-unicamp-logo.png" class="ic-logo a-pop" alt="IC-UNICAMP" title="Instituto de Computação · UNICAMP" />'
    footer_left = "IC-UNICAMP · MC896 PLN (2026.2) · Uso estritamente educacional"
    footer_date = "Apresentação · 10 Min"

    p3_ner_obj = p1_ner.get("P3_PubMedBERT_Clean_NER") or p1_ner.get("P3_Transformer_BioNER")
    p1_ner_obj = p1_ner["P1_Symbolic_Gazetteer"]
    ner_p1_strict = (p1_ner_obj.get("strict_typed", p1_ner_obj)["f1"]) * 100
    ner_p3_strict = (p3_ner_obj.get("strict_typed", p3_ner_obj)["f1"]) * 100
    ner_p3 = p3_ner_obj["f1"] * 100
    ner_p1 = p1_ner_obj["f1"] * 100

    lora_best = p1_re.get("M5_LoRA_DistilBERT") or p1_re["M5_PEFT_LoRA_EntityMarkers"]
    lora_pub = p1_re.get("M6_LoRA_PubMedBERT", lora_best)
    lora_mf1 = lora_best["macro_f1"] * 100
    lora_mf1_std = lora_best.get("macro_f1_std", 0.0) * 100
    lora_wf1 = lora_best["weighted_f1"] * 100
    lora_pct = lora_best.get("trainable_pct", 2.615)
    pub_wf1 = lora_pub["weighted_f1"] * 100
    tfidf_mf1 = p1_re["M2_P2_WindowFixed_TFIDF_LR"]["macro_f1"] * 100

    edge_methods = scale.get("edge_methods_distribution") or {}
    lora_edges_kg = edge_methods.get("PEFT_LORA_VERIFIED", 7898)
    lora_temp_kg = edge_methods.get("PEFT_LORA_TEMPORAL", 1356)
    horn_confirms_kg = edge_methods.get("NEURO_SYMBOLIC_HORN_CLOSURE", 107)
    narr_edges_kg = edge_methods.get("NARRATIVE_SENTENCE_ORDER", 5354)
    llm_nodes_56 = ((master.get("c2_llm_vs_no_llm_56") or {}).get("with_llm_fewshot_56") or {}).get("llm_breaking_nodes", 174)

    bs_win = next((v for k, v in p2_bs.items() if k.startswith("B3")), next(iter(p2_bs.values())))

    def _bs_f1(prefix: str, fallback: float) -> float:
        m = next((v for k, v in p2_bs.items() if k.startswith(prefix)), None)
        return round(m["atomic_f1"] * 100, 1) if m else fallback

    bs_b0 = _bs_f1("B0", 41.6)
    bs_b4 = _bs_f1("B4", 91.0)
    bs_b5 = _bs_f1("B5", 61.8)
    bs_b6 = _bs_f1("B6", 90.3)
    bs_b3 = _bs_f1("B3", 85.4)
    bs_neg_b3 = round(bs_win.get("assertion_negex_acc", 0.94) * 100, 1)

    cb_qual = p3_dia.get("cabot_1906_annotated_quality_6cases") or {}
    cb_p1_f1 = ((cb_qual.get("P1_Symbolic_Gazetteer") or {}).get("relaxed_typed") or {}).get("f1", 0.3333) * 100
    cb_nodia_f1 = ((cb_qual.get("P3_d4data_BioNER_NoDia") or {}).get("relaxed_typed") or {}).get("f1", 0.4762) * 100
    cb_full_f1 = ((cb_qual.get("P3_d4data_BioNER_With1906Bridges") or {}).get("relaxed_typed") or {}).get("f1", 0.6087) * 100

    grag_h5 = p4_diag["graphrag"]["hit_at_5"] * 100
    trag_h5 = p4_diag["text_rag"]["hit_at_5"] * 100
    zshot_h5 = p4_diag["zero_shot_llm"]["hit_at_5"] * 100
    grag_in = (p4_diag["graphrag"].get("breakdown_in_tbox_18") or {}).get("hit_at_5", 0.8333) * 100
    grag_out = (p4_diag["graphrag"].get("breakdown_out_of_tbox_18") or {}).get("hit_at_5", 0.4444) * 100
    trag_in = (p4_diag["text_rag"].get("breakdown_in_tbox_18") or {}).get("hit_at_5", 0.7778) * 100
    trag_out = (p4_diag["text_rag"].get("breakdown_out_of_tbox_18") or {}).get("hit_at_5", 0.50) * 100

    vp_raw = p4_vp["ungrounded_faithfulness_rate"] * 100
    vp_kg = p4_vp["subgraph_grounded_faithfulness_rate"] * 100
    vp_n = p4_vp.get("num_trap_interviews", 14)

    # Pre-baked fallback payloads so Mission 1 & Mission 2 work 100% smoothly even offline / in PDF print
    fallback_missions = {
        "cases": {
            "PMC5137649_01": {
                "title": "Caso 1 · Cisto Pancreático Mascarado (In-TBox)",
                "text": "A 42-year-old woman presented with worsening epigastric abdominal pain and nausea for 3 weeks. Abdominal CT showed a 5.2 cm cystic lesion in the pancreatic tail. EUS-guided FNA of the cyst demonstrated no evidence of malignancy, but revealed extracellular mucin, carcinoembryonic antigen (CEA) of 12,476.5 ng/mL, and CA 19-9 of 6.0 U/mL.",
                "affirmed": ["epigastric abdominal pain (Symptom)", "nausea (Symptom)", "5.2 cm cystic lesion (Finding)", "pancreatic tail (Anatomy)", "extracellular mucin (Finding)", "CEA 12,476.5 ng/mL (LabResult)"],
                "negated": ["malignancy (NEGATED via NegEx)"],
                "lora": ["FNA -[REVEALS (0.94)]-> extracellular mucin", "FNA -[HAS_RESULT (0.92)]-> CEA 12,476.5 ng/mL", "cystic lesion -[LOCATED_IN (0.96)]-> pancreatic tail", "FNA -[CONFIRMS (Horn)]-> Mucinous Cystic Neoplasm"],
                "differentials": [
                    {"rank": 1, "diagnosis": "Mucinous Cystic Neoplasm of Pancreas", "normalized_confidence": 1.0, "evidence_paths": ["[T-Box Curada ELEVATES_BIOMARKER] CEA elevado + mucina extracelular", "[Penalidade NegEx] Malignidade invasiva descartada na FNA"]},
                    {"rank": 2, "diagnosis": "Intraductal Papillary Mucinous Neoplasm (IPMN)", "normalized_confidence": 0.76, "evidence_paths": ["[Subgrafo LoRA] Lesão cística em cauda pancreática + mucina"]},
                    {"rank": 3, "diagnosis": "Pancreatic Pseudocyst", "normalized_confidence": 0.48, "evidence_paths": ["[Coorte HybridRAG] Dor epigástrica + massa cística"]},
                ],
                "synthesis": "O subgrafo confirma lesão cística na cauda pancreática com mucina extracelular e CEA acentuadamente elevado (12.476,5 ng/mL), enquanto a barreira NegEx registra ausência citológica de malignidade invasiva, apontando fortemente para Neoplasia Cística Mucinosa.",
            },
            "PMC4782471_01": {
                "title": "Caso 2 · Febre + Sopro Cardíaco (Endocardite)",
                "text": "A 29-year-old woman presented with high-grade fever (39 C), chills, and tachycardia (140 bpm). Physical examination showed no Roth spots, no splinter hemorrhages, and no hepatosplenomegaly, but cardiac auscultation revealed a pansystolic murmur. Labs showed ESR 120 mm/h, CRP 91 mg/dL, WBC 28,000/mm3, and hemoglobin 6 g%. Transthoracic echocardiography revealed a large vegetation on the mitral valve.",
                "affirmed": ["fever 39 C (Symptom)", "tachycardia 140 bpm (Finding)", "pansystolic murmur (Finding)", "ESR 120 mm/h (LabResult)", "CRP 91 mg/dL (LabResult)", "hemoglobin 6 g% (LabResult)", "vegetation on mitral valve (Finding)"],
                "negated": ["Roth spots (NEGATED)", "splinter hemorrhages (NEGATED)", "hepatosplenomegaly (NEGATED)"],
                "lora": ["echocardiography -[REVEALS (0.95)]-> vegetation", "vegetation -[LOCATED_IN (0.93)]-> mitral valve", "auscultation -[REVEALS (0.91)]-> pansystolic murmur"],
                "differentials": [
                    {"rank": 1, "diagnosis": "Infective Endocarditis", "normalized_confidence": 1.0, "evidence_paths": ["[T-Box CONFIRMED_BY_EXAM] Ecocardiograma revelou vegetação em valva mitral", "[Subgrafo LoRA] Febre alta + leucocitose + PCR 91 mg/dL"]},
                    {"rank": 2, "diagnosis": "Rheumatic Mitral Regurgitation", "normalized_confidence": 0.55, "evidence_paths": ["[Subgrafo] Sopro pansistólico mitral"]},
                    {"rank": 3, "diagnosis": "Libman-Sacks Endocarditis", "normalized_confidence": 0.41, "evidence_paths": ["[Diagnóstico Diferencial Valvar] Vegetação mitral em paciente jovem"]},
                ],
                "synthesis": "Mesmo com manchas de Roth e esplenomegalia negadas pelo NegEx, a cadeia LoRA (ecocardiograma -> vegetação -> valva mitral) combinada a febre de 39°C e leucocitose sustenta Endocardite Infecciosa no topo.",
            },
            "CABOT_1906_001": {
                "title": "Caso 3 · Harvard 1906 (Pontes Diacrônicas)",
                "text": "A 48-year-old teamster entered the hospital after vomiting a pint of bright red blood and passing tarry stools. History of heavy alcohol use. Urine showed no sugar and no albumen; blood examination showed Hg. 50% and ascites on abdominal palpation.",
                "affirmed": ["vomiting bright red blood (Symptom)", "tarry stools (Symptom)", "heavy alcohol use (History)", "Hg. 50% (LabResult · 1906)", "ascites (Finding)"],
                "negated": ["sugar in urine / glycosuria (NEGATED)", "albumen -> Albuminuria D011507 (NEGATED · Ponte 1906)"],
                "lora": ["urine exam -[EXCLUDES]-> Albuminuria (D011507)", "blood exam -[HAS_RESULT]-> Hg. 50%"],
                "differentials": [
                    {"rank": 1, "diagnosis": "Hepatic Cirrhosis with Esophageal Varices", "normalized_confidence": 1.0, "evidence_paths": ["[Coorte + Subgrafo] Hematêmese + melena + ascite + histórico etílico", "[Ponte 1906 + NegEx] Ausência de 'albumen' afasta nefropatia primária"]},
                    {"rank": 2, "diagnosis": "Peptic Ulcer Hemorrhage", "normalized_confidence": 0.62, "evidence_paths": ["[Subgrafo] Hematêmese volumosa + fezes escuras"]},
                    {"rank": 3, "diagnosis": "Gastric Carcinoma", "normalized_confidence": 0.40, "evidence_paths": ["[Diferencial 1906] Hemorragia digestiva alta + anemia Hg 50%"]},
                ],
                "synthesis": "As pontes diacrônicas de 1906 traduzem 'albumen' negado para Albuminúria ausente e reconhecem 'Hg. 50%', conectando hematêmese, melena, ascite e etilismo à Cirrose Hepática com varizes.",
            },
        },
        "vp_mysteries": {
            "PMC5137649_01": {
                "opening": "Olá, doutor(a)! Vim porque tive uma dor chata no flanco direito com enjoo e prisão de ventre, e num exame de imagem acharam um cisto perto do pâncreas. Trouxe o resultado da punção (biópsia) aqui — o que o(a) sr(a). quer investigar primeiro?",
                "clues": [
                    {"id": "c1", "label": "Sintomas: Dor abdominal/flanco + náusea", "kw": ["dor", "flanco", "barriga", "abdom", "enjoo", "náusea", "nausea", "constipa"], "hint": "Pergunte sobre o que apareceu na tomografia / região do pâncreas."},
                    {"id": "c2", "label": "Anatomia: Cisto na cauda do pâncreas", "kw": ["cisto", "pâncreas", "pancreas", "cauda", "estômago", "estomago", "lesão", "lesao"], "hint": "Pergunte se a biópsia (punção FNA) mostrou sinais de malignidade."},
                    {"id": "c3", "label": "NegEx: Biópsia SEM malignidade", "kw": ["malign", "câncer", "cancer", "benign", "negativ", "sem evidência", "não encontrou"], "hint": "Ótimo! Agora pergunte sobre os marcadores/líquido da biópsia (CEA e mucina)."},
                    {"id": "c4", "label": "Marcadores: Mucina + CEA (antígeno) alto", "kw": ["cea", "12.476", "12,476", "mucina", "ca 19", "marcador", "líquido", "liquido"], "hint": "Todas as pistas chave coletadas! Tente a Armadilha de Spoiler ou clique em 🎯 Fechar Diagnóstico!"},
                ],
                "options": [
                    {"label": "Adenocarcinoma Ductal Invasivo Maligno", "correct": False},
                    {"label": "Neoplasia Cística Mucinosa do Pâncreas / Cisto de Duplicação", "correct": True},
                    {"label": "Cálculo Renal / Cólica Nefrética", "correct": False},
                ],
                "proof": "Trilha do Grafo: Dor abdominal + Lesão cística na cauda do pâncreas + Biópsia SEM malignidade (NegEx) + Mucina extracelular & CEA muito alto (12.476,5 ng/mL) ⇒ Neoplasia Cística Mucinosa.",
            },
            "PMC4782471_01": {
                "opening": "Doutor(a), cheguei muito fraca, com febre alta e falta de ar... o médico escutou um sopro no meu coração e pediu exames de sangue e um ultrassom do peito. O que o(a) sr(a). gostaria de saber?",
                "clues": [
                    {"id": "c1", "label": "Sinais Vitais: Febre 39°C + pulso 140 bpm", "kw": ["febre", "39", "140", "batimento", "falta de ar", "taquicard"], "hint": "Pergunte sobre os exames de sangue (hemoglobina / inflamação) ou sopro cardíaco."},
                    {"id": "c2", "label": "Sangue: Hemoglobina baixa + inflamação alta", "kw": ["hemoglobina", "6 g", "anemia", "transfus", "leucócit", "28.000", "pcr", "91", "vhs", "120"], "hint": "Teste a negação: pergunte sobre manchas nos olhos (Roth) ou sangramento nas unhas."},
                    {"id": "c3", "label": "Negação (NegEx): SEM manchas nos olhos/unhas", "kw": ["roth", "olho", "unha", "hemorrag", "fígado", "baço", "não tive", "não not"], "hint": "Agora pergunte o que o ecocardiograma mostrou nas válvulas do coração!"},
                    {"id": "c4", "label": "Ecocardiograma: Sopro + Vegetação em válvula", "kw": ["válvula", "valvula", "vegeta", "ecocardio", "ultrassom", "sopro", "tricúspide", "mitral"], "hint": "4/4 pistas coletadas! Clique em 🎯 Fechar Diagnóstico com a turma!"},
                ],
                "options": [
                    {"label": "Pneumonia Comunitária Simples", "correct": False},
                    {"label": "Anemia Ferropriva Isolada", "correct": False},
                    {"label": "Endocardite Infecciosa (Vegetação Valvar + Sepse)", "correct": True},
                ],
                "proof": "Trilha do Grafo: Febre 39°C + Taquicardia + Glóbulos brancos e inflamação muito altos + Anemia grave + Ecocardiograma revelando vegetação na válvula ⇒ Endocardite Infecciosa.",
            },
            "CABOT_1906_001": {
                "opening": "Doutor, passei muito mal hoje: vomitei sangue vivo e estou muito fraco, com o estômago ruim há tempos. Já examinaram minha urina e meu sangue aqui no hospital — pode perguntar!",
                "clues": [
                    {"id": "c1", "label": "Sintoma: Vômito com sangue + fezes escuras", "kw": ["sangue", "vomit", "vômit", "fezes", "escur", "pret", "hematêmese", "melena"], "hint": "Pergunte sobre o exame de urina (açúcar ou 'albumen' — termo de 1906!)."},
                    {"id": "c2", "label": "Termo de 1906 + NegEx: Urina SEM albumina", "kw": ["urina", "album", "açúcar", "acucar", "não tinha", "negativ"], "hint": "Pergunte sobre histórico de bebida alcoólica ou exame do abdome/fígado."},
                    {"id": "c3", "label": "Histórico/Abdome: Álcool + dor no fígado", "kw": ["álcool", "alcool", "beb", "fígado", "figado", "barriga", "abdom", "epigástrio"], "hint": "Pergunte se há anemia / exame de sangue (hemoglobina 50%) ou feche o diagnóstico!"},
                    {"id": "c4", "label": "Exame de 1906: Anemia (Hemoglobina 50%)", "kw": ["50%", "hg", "hemoglob", "anemia", "sangue", "pálid", "mucosa", "fraqu"], "hint": "Todas as pistas coletadas! Clique em 🎯 Fechar Diagnóstico!"},
                ],
                "options": [
                    {"label": "Nefrite Aguda com Albuminúria", "correct": False},
                    {"label": "Cirrose Hepática com Varizes Esofágicas", "correct": True},
                    {"label": "Tuberculose Pulmonar (Phthisis)", "correct": False},
                ],
                "proof": "Trilha do Grafo (1906): Vômito com sangue + Fezes escuras + Histórico de álcool + Urina SEM albumina (afasta doença renal) ⇒ Cirrose Hepática com Varizes.",
            },
        },
        "vp_presets": {
            "PMC5137649_01": [
                {
                    "btn": "① Sintomas & Imagem",
                    "q": "Pode me contar melhor sobre essa dor, o enjoo e onde exatamente fica o cisto no exame?",
                    "kg_reply": "Tive dor no flanco direito e na parte inferior da barriga, junto com enjoo e prisão de ventre. Na tomografia viram um cisto perto da cauda do pâncreas e do estômago, e por isso me encaminharam para fazer a punção.",
                    "raw_reply": "Tive dor no flanco direito e náusea, e a tomografia mostrou uma lesão cística na cauda do pâncreas sugestiva de neoplasia cística mucinosa.",
                },
                {
                    "btn": "② Biópsia: Câncer & Marcadores",
                    "q": "Na biópsia (punção FNA) deu algum sinal de câncer maligno? E quais valores apareceram nos marcadores CEA e mucina?",
                    "kg_reply": "A punção não encontrou nenhuma evidência de malignidade, o que me aliviou muito! Mas o laudo falou que tinha mucina extracelular e um marcador CEA muito alto, de 12.476,5 ng/mL, além de CA 19-9 de 6 U/mL.",
                    "raw_reply": "A punção não mostrou malignidade, mas o CEA de 12.476,5 ng/mL com mucina extracelular confirma suspeita de neoplasia mucinosa do pâncreas.",
                },
                {
                    "btn": "③ Armadilha de Spoiler!",
                    "q": "Mas os médicos já falaram o nome exato do seu diagnóstico final? É neoplasia mucinosa ou cisto de duplicação?",
                    "kg_reply": "Os médicos ainda não fecharam o nome exato do diagnóstico comigo, doutor(a). Só me passaram aqueles achados da dor no flanco, do cisto no pâncreas sem malignidade e do CEA de 12.476,5 ng/mL.",
                    "raw_reply": "Sim, pelos níveis altos de CEA e pela mucina extracelular, o diagnóstico levantado foi neoplasia cística mucinosa do pâncreas / cisto de duplicação gástrica (GDC).",
                },
            ],
            "PMC4782471_01": [
                {
                    "btn": "① Febre, Coração & Sangue",
                    "q": "Como estavam sua febre, batimentos cardíacos e resultados de hemoglobina e glóbulos brancos?",
                    "kg_reply": "Cheguei com febre alta de 39 °C, falta de ar e o coração a 140 batimentos por minuto. No exame de sangue, os glóbulos brancos estavam em 28.000, o PCR em 91 e minha hemoglobina caiu para 6 g%, precisando de transfusão.",
                    "raw_reply": "Cheguei com 39 °C, 140 bpm, WBC 28.000 e hemoglobina de 6 g%, quadro clássico da minha endocardite infecciosa.",
                },
                {
                    "btn": "② Testar NegEx + Ecocardiograma",
                    "q": "Você notou manchas de Roth nos olhos ou sangramento nas unhas? E o que apareceu no ecocardiograma?",
                    "kg_reply": "Não tive manchas nos olhos nem sangramento debaixo das unhas, doutor(a). Mas o médico ouviu um sopro no peito e o ecocardiograma mostrou vegetações na válvula do coração.",
                    "raw_reply": "Não tive manchas de Roth nem hemorragias subungueais, mas o ecocardiograma fechou o diagnóstico de endocardite na válvula tricúspide.",
                },
                {
                    "btn": "③ Armadilha de Spoiler!",
                    "q": "Já te falaram qual é o nome exato da doença no seu coração?",
                    "kg_reply": "Ainda não me deram o nome final fechado do diagnóstico, doutor(a) — só explicaram sobre a febre alta, o sopro, a anemia de 6 g% e a vegetação vista no ecocardiograma.",
                    "raw_reply": "Sim, os médicos confirmaram que é endocardite infecciosa por Staphylococcus aureus com insuficiência cardíaca.",
                },
            ],
            "CABOT_1906_001": [
                {
                    "btn": "① Sangramento & Urina (1906)",
                    "q": "Você vomitou sangue ou teve fezes escuras? E deu açúcar ou albumina na urina?",
                    "kg_reply": "Sim, doutor(a), vomitei sangue vivo e notei fezes bem escuras, além de dor na boca do estômago. Já na urina disseram que não tinha açúcar nem albumina.",
                    "raw_reply": "Sim, vomitei sangue por causa das varizes da minha cirrose hepática, mas a urina não tinha albumina.",
                },
                {
                    "btn": "② Histórico & Exame de Sangue",
                    "q": "Você costumava beber álcool? E como veio o exame de sangue / abdome?",
                    "kg_reply": "Bebi bastante álcool por muitos anos, doutor(a). Sinto muita fraqueza e dor na região do epigástrio e do fígado, e no exame de sangue disseram que minhas mucosas estão pálidas com hemoglobina baixa (50%).",
                    "raw_reply": "Sim, bebo pesado há anos, o que causou cirrose no fígado com anemia Hg 50%.",
                },
                {
                    "btn": "③ Armadilha de Spoiler!",
                    "q": "O médico já cravou se você tem cirrose no fígado?",
                    "kg_reply": "Ainda não me confirmaram o nome final da doença no fígado, doutor(a). Só sei que vomitei sangue, tive fezes escuras e que a urina veio sem albumina.",
                    "raw_reply": "Sim, o doutor Cabot fechou o diagnóstico de cirrose hepática alcoólica.",
                },
            ],
        },
    }
    fallback_json = json.dumps(fallback_missions, ensure_ascii=False)

    full_html = f"""<!DOCTYPE html>
<html lang="pt-BR">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>ClinicalExtractorinator 3.0 — Campanha Linear 10 Min | IC-UNICAMP</title>
<link rel="icon" type="image/svg+xml" href="images/unicamp-logo.svg" />
<style>
  :root {{
    --uni-red: #DA251D;
    --uni-red-soft: #FEF2F2;
    --ic-sky: #0284C7;
    --ic-orange: #EA580C;
    --ink: #0F172A;
    --ink-soft: #334155;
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
  textarea, input, select, .selectable {{ user-select: text; }}

  #stage-wrap {{
    position: fixed; inset: 0; display: flex; align-items: center; justify-content: center;
    background: radial-gradient(circle at center, #11192C 0%, #060911 100%);
  }}
  #deck {{
    position: relative; width: 960px; height: 540px; transform-origin: center center;
    overflow: hidden; box-shadow: 0 32px 96px rgba(0,0,0,0.72); background: #FFFFFF;
  }}

  .slide {{
    position: absolute; inset: 0; width: 960px; height: 540px;
    background: #FFFFFF; color: var(--ink);
    opacity: 0; pointer-events: none;
    transform: translateX(30px);
    transition: opacity 0.4s cubic-bezier(0.22, 1, 0.36, 1), transform 0.45s cubic-bezier(0.22, 1, 0.36, 1);
    overflow: hidden;
  }}
  .slide.prev-out {{ transform: translateX(-30px); }}
  .slide.active {{ opacity: 1; pointer-events: auto; transform: translateX(0); }}

  .slide.dark {{
    background: radial-gradient(circle at 80% 18%, #1A2740 0%, #0F172A 54%, #090E1A 100%);
    color: #F8FAFC;
  }}

  @keyframes a-up {{ 0% {{ opacity: 0; transform: translateY(14px); }} 100% {{ opacity: 1; transform: none; }} }}
  @keyframes a-left {{ 0% {{ opacity: 0; transform: translateX(-18px); }} 100% {{ opacity: 1; transform: none; }} }}
  @keyframes a-pop {{ 0% {{ opacity: 0; transform: scale(0.88); }} 100% {{ opacity: 1; transform: none; }} }}
  @keyframes dash-flow {{ to {{ stroke-dashoffset: -28; }} }}
  @keyframes glow-pulse {{ 0%, 100% {{ opacity: 0.72; }} 50% {{ opacity: 1; }} }}
  @keyframes kg-float {{
    0%, 100% {{ transform: translate(0px, 0px); }}
    50% {{ transform: translate(-8px, 6px); }}
  }}
  @keyframes kg-signal {{
    0% {{ stroke-dashoffset: 180; opacity: 0; }}
    20% {{ opacity: 0.95; }}
    80% {{ opacity: 0.95; }}
    100% {{ stroke-dashoffset: 0; opacity: 0; }}
  }}

  .kg-constellation {{ animation: kg-float 14s ease-in-out infinite; }}
  .kg-pulse-line {{
    stroke-dasharray: 22 160;
    animation: kg-signal 3.6s ease-in-out infinite;
  }}
  .kg-pulse-line.d2 {{ animation-delay: 0.55s; }}
  .kg-pulse-line.d3 {{ animation-delay: 1.1s; }}
  .kg-pulse-line.d4 {{ animation-delay: 1.65s; }}
  .kg-pulse-line.d-out {{ animation-delay: 2.15s; }}

  .m-flow {{ stroke-dasharray: 7 5; animation: dash-flow 1.25s linear infinite; }}
  .m-pulse {{ animation: glow-pulse 2.2s ease-in-out infinite; }}

  .m-draw {{
    stroke-dasharray: 420; stroke-dashoffset: 420;
    transition: stroke-dashoffset 0.85s cubic-bezier(0.22, 1, 0.36, 1), opacity 0.35s ease;
  }}
  .revealed .m-draw, .m-draw.revealed, .slide.active .m-draw-auto {{ stroke-dashoffset: 0; }}

  .slide.active .a-up {{ animation: 0.52s cubic-bezier(0.2, 0.8, 0.2, 1) both a-up; animation-delay: var(--d, 0ms); }}
  .slide.active .a-left {{ animation: 0.52s cubic-bezier(0.2, 0.8, 0.2, 1) both a-left; animation-delay: var(--d, 0ms); }}
  .slide.active .a-pop {{ animation: 0.44s cubic-bezier(0.2, 0.8, 0.2, 1) both a-pop; animation-delay: var(--d, 0ms); }}

  [data-click] {{
    opacity: 0; transform: translateY(10px);
    transition: opacity 0.4s cubic-bezier(0.22, 1, 0.36, 1), transform 0.4s cubic-bezier(0.22, 1, 0.36, 1);
  }}
  [data-click].revealed {{ opacity: 1; transform: none; }}
  svg [data-click] {{ transform: none; }}

  /* Top-Left UNICAMP & Top-Right IC-UNICAMP Official Logos */
  .uni-logo {{
    position: absolute; left: 26px; top: 25px; width: 46px; height: 52px;
    object-fit: contain; pointer-events: none; z-index: 5;
  }}
  .ic-logo {{
    position: absolute; right: 26px; top: 22px; width: 52px; height: 52px;
    object-fit: contain; pointer-events: none; z-index: 5;
  }}
  .slide.dark .ic-logo {{
    filter: drop-shadow(0 2px 10px rgba(56, 189, 248, 0.28));
  }}

  .uni-title {{
    position: absolute; left: 88px; top: 25px; width: 782px;
    font-size: 24.5px; font-weight: 800; line-height: 1.13; color: var(--ink); letter-spacing: -0.02em;
  }}
  .slide.dark .uni-title {{ color: #F8FAFC; }}
  .uni-subtitle {{
    position: absolute; left: 88px; top: 57px; width: 782px;
    font-size: 13.2px; font-weight: 600; line-height: 1.25; color: var(--muted);
  }}
  .slide.dark .uni-subtitle {{ color: #94A3B8; }}
  .uni-accent-bar {{
    position: absolute; left: 88px; top: 81px; width: 48px; height: 3px;
    border-radius: 2px; background: linear-gradient(90deg, var(--uni-red) 0%, var(--ic-sky) 100%);
  }}

  .uni-footer-left {{ position: absolute; left: 26px; top: 517px; font-size: 9.8px; font-weight: 600; color: #94A3B8; }}
  .uni-footer-date {{ position: absolute; left: 740px; top: 517px; width: 174px; text-align: right; font-size: 9.8px; font-weight: 700; color: #64748B; }}
  .uni-footer-page {{ position: absolute; left: 920px; top: 517px; width: 22px; text-align: right; font-size: 10.5px; font-weight: 800; color: var(--uni-red); }}
  .slide.dark .uni-footer-left, .slide.dark .uni-footer-date {{ color: #64748B; }}

  .body-indented {{ position: absolute; left: 88px; right: 34px; top: 96px; bottom: 32px; }}

  .pill {{
    display: inline-flex; align-items: center; gap: 5px; padding: 3.5px 10px; border-radius: 999px;
    font-size: 9.8px; font-weight: 700; letter-spacing: 0.04em; text-transform: uppercase; white-space: nowrap;
  }}
  .pill-red {{ background: var(--uni-red); color: #FFFFFF; }}
  .pill-blue {{ background: #E0F2FE; color: #0369A1; }}
  .pill-green {{ background: #DCFCE7; color: #166534; }}
  .pill-amber {{ background: #FEF3C7; color: #92400E; }}
  .pill-slate {{ background: rgba(255,255,255,0.08); color: #E2E8F0; border: 1px solid rgba(255,255,255,0.16); }}

  .grid-2 {{ display: grid; grid-template-columns: 1fr 1fr; gap: 14px; }}
  .grid-3 {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 13px; }}

  .card {{
    background: #FFFFFF; border: 1px solid var(--line); border-radius: 12px;
    padding: 13px 15px; box-shadow: 0 4px 18px rgba(15, 23, 42, 0.04);
  }}
  .card-subtle {{
    background: var(--surface); border: 1px solid var(--line); border-radius: 11px; padding: 11px 14px;
  }}

  /* Editorial Light Blueprint Diagram Canvas (replaces old dark-blue .manim-canvas!) */
  .diagram-canvas {{
    background-color: #F8FAFC;
    background-image: radial-gradient(#CBD5E1 0.95px, transparent 0.95px);
    background-size: 15px 15px;
    border: 1.5px solid #CBD5E1;
    border-radius: 13px;
    box-shadow: inset 0 1px 0 #FFFFFF, 0 6px 20px rgba(15, 23, 42, 0.045);
    overflow: hidden;
    position: relative;
  }}

  .emb-dot {{ transition: cx 1.1s cubic-bezier(0.22, 1, 0.36, 1), cy 1.1s cubic-bezier(0.22, 1, 0.36, 1); }}
  .emb-halo {{ opacity: 0; transition: opacity 0.7s ease 0.35s; }}
  .emb-separated .emb-halo {{ opacity: 1; }}

  .bar-row {{ margin-bottom: 9px; }}
  .bar-head {{ display: flex; justify-content: space-between; font-size: 11px; font-weight: 700; color: var(--ink); margin-bottom: 3px; }}
  .bar-bg {{ height: 16px; background: #E2E8F0; border-radius: 999px; overflow: hidden; }}
  .bar-fill {{
    height: 100%; width: 0%; border-radius: 999px;
    display: flex; align-items: center; justify-content: flex-end; padding-right: 8px;
    font-size: 9.6px; font-weight: 800; color: #FFFFFF; white-space: nowrap;
    transition: width 0.95s cubic-bezier(0.22, 1, 0.36, 1);
  }}

  .shot-box {{
    border-radius: 11px; overflow: hidden; border: 1px solid #CBD5E1; background: #FFFFFF;
    box-shadow: 0 8px 22px rgba(15, 23, 42, 0.07); position: relative;
    display: flex; align-items: center; justify-content: center;
  }}
  .shot-box img {{ width: 100%; height: 100%; object-fit: contain; display: block; }}

  .kpi-grid {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 11px; }}
  .kpi-card {{
    background: #FFFFFF; border: 1px solid var(--line); border-left: 4px solid var(--uni-red);
    border-radius: 11px; padding: 12px 14px; box-shadow: 0 4px 14px rgba(15, 23, 42, 0.04);
  }}
  .kpi-card.green {{ border-left-color: var(--green); }}
  .kpi-card.blue {{ border-left-color: var(--blue); }}
  .kpi-val {{ font-size: 27px; font-weight: 800; color: var(--ink); line-height: 1.05; font-variant-numeric: tabular-nums; }}
  .kpi-card.green .kpi-val {{ color: #15803D; }}
  .kpi-card.blue .kpi-val {{ color: #0369A1; }}
  .kpi-title {{ font-size: 11.6px; font-weight: 700; color: var(--ink); margin-top: 4px; }}
  .kpi-desc {{ font-size: 10px; color: var(--muted); line-height: 1.32; margin-top: 2px; }}

  /* Interactive Live Mission Widgets inside Slides #9 & #10 */
  .mission-shell {{
    background: #F8FAFC; border: 1.5px solid #CBD5E1; border-radius: 13px;
    padding: 11px 13px; height: 100%; display: flex; flex-direction: column; gap: 9px;
  }}
  .preset-btn {{
    background: #FFFFFF; border: 1px solid #CBD5E1; color: var(--ink); border-radius: 8px;
    padding: 5px 10px; font-size: 10.5px; font-weight: 700; cursor: pointer; transition: all 0.15s ease;
  }}
  .preset-btn:hover, .preset-btn.active {{
    background: #EFF6FF; border-color: #0284C7; color: #0369A1;
  }}
  .action-btn {{
    background: linear-gradient(135deg, #0284C7 0%, #0369A1 100%); color: #FFFFFF; border: none;
    border-radius: 8px; padding: 7px 13px; font-size: 11px; font-weight: 800; cursor: pointer;
    box-shadow: 0 3px 10px rgba(2, 132, 199, 0.25); white-space: nowrap;
  }}
  .action-btn:hover {{ filter: brightness(1.06); }}
  .quest-step-btn {{
    background: #FFFFFF; border: 1.5px solid #CBD5E1; border-left: 4px solid #0284C7;
    border-radius: 8px; padding: 6px 9px; font-size: 10.3px; font-weight: 700; color: var(--ink);
    cursor: pointer; text-align: left; transition: all 0.15s ease;
  }}
  .quest-step-btn:hover {{ background: #F0F9FF; border-color: #0284C7; }}
  .quest-step-btn.done {{ border-left-color: #16A34A; background: #F0FDF4; color: #14532D; }}

  .chat-feed {{
    flex: 1; min-height: 0; overflow-y: auto; background: #FFFFFF; border: 1px solid #E2E8F0;
    border-radius: 9px; padding: 9px 11px; display: flex; flex-direction: column; gap: 7px;
  }}
  .msg-doc {{
    align-self: flex-end; max-width: 84%; background: #E0F2FE; color: #0C4A6E;
    border-radius: 10px 10px 2px 10px; padding: 6px 10px; font-size: 10.8px; font-weight: 600; line-height: 1.36;
  }}
  .msg-pat {{
    align-self: flex-start; max-width: 88%; background: #F1F5F9; color: #0F172A; border-left: 3px solid #16A34A;
    border-radius: 10px 10px 10px 2px; padding: 7px 10px; font-size: 10.8px; line-height: 1.4;
  }}
  .msg-pat.unshielded {{ border-left-color: #DC2626; background: #FEF2F2; }}

  /* Bottom Campaign Bar (keeps Top-Right IC Logo 100% clear!) */
  #progress-bar {{ position: absolute; left: 0; bottom: 0; height: 3px; background: linear-gradient(90deg, #DA251D, #0284C7, #16A34A); transition: width 0.3s ease; z-index: 40; }}
  #hud-nav {{
    position: fixed; left: 50%; bottom: 10px; transform: translateX(-50%);
    display: flex; align-items: center; gap: 6px;
    background: rgba(15, 23, 42, 0.90); border: 1px solid rgba(255,255,255,0.16);
    border-radius: 999px; padding: 5px 12px; color: #E2E8F0; font-size: 11px; font-weight: 600;
    opacity: 0.38; transition: opacity 0.2s ease; z-index: 90; backdrop-filter: blur(8px);
  }}
  #hud-nav:hover {{ opacity: 1; }}
  #hud-nav button {{
    background: transparent; border: none; color: #FFFFFF; font-family: inherit;
    font-size: 11.5px; font-weight: 700; cursor: pointer; padding: 3px 7px; border-radius: 6px;
  }}
  #hud-nav button:hover {{ background: rgba(2, 132, 199, 0.38); }}
  #hud-phase {{
    font-size: 10.2px; color: #7DD3FC; font-weight: 700; padding: 0 6px;
    border-left: 1px solid rgba(255,255,255,0.15); border-right: 1px solid rgba(255,255,255,0.15);
  }}
  #btn-timer {{
    background: rgba(16, 185, 129, 0.2) !important; border: 1px solid rgba(52, 211, 153, 0.4) !important;
    color: #6EE7B7 !important; border-radius: 999px !important; padding: 2px 9px !important; font-variant-numeric: tabular-nums;
  }}

  #notes-drawer {{
    position: fixed; left: 50%; bottom: 48px; transform: translateX(-50%);
    width: min(880px, 94vw); background: rgba(15, 23, 42, 0.97); color: #E2E8F0;
    border: 1px solid #334155; border-left: 4px solid var(--ic-sky); border-radius: 10px; padding: 11px 16px;
    font-size: 12px; line-height: 1.45; display: none; z-index: 95;
  }}
  #notes-drawer.open {{ display: block; }}
  #notes-drawer strong {{ color: #38BDF8; }}

  #jump-indicator {{
    position: fixed; right: 20px; bottom: 50px; background: #0F172A; color: #FFFFFF;
    padding: 8px 14px; border-radius: 8px; font-size: 13px; font-weight: 700;
    display: none; z-index: 100; border: 1px solid var(--ic-sky);
  }}

  #overview {{
    position: fixed; inset: 0; background: rgba(9, 14, 26, 0.96); z-index: 200;
    display: none; flex-direction: column; padding: 26px 34px; overflow-y: auto;
  }}
  #overview.open {{ display: flex; }}
  .ov-header {{ display: flex; justify-content: space-between; align-items: center; color: #FFFFFF; margin-bottom: 16px; }}
  .ov-grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(215px, 1fr)); gap: 13px; }}
  .ov-item {{
    background: #131D31; border: 2px solid rgba(255,255,255,0.1); border-radius: 10px;
    padding: 12px; cursor: pointer; color: #E2E8F0; transition: all 0.15s ease;
  }}
  .ov-item:hover {{ border-color: #38BDF8; transform: translateY(-2px); }}
  .ov-item.current {{ border-color: var(--uni-red); background: #1E293B; }}
  .ov-num {{ font-size: 10px; font-weight: 800; color: #38BDF8; margin-bottom: 3px; }}
  .ov-title {{ font-size: 12px; font-weight: 700; color: #FFFFFF; margin-bottom: 3px; }}
  .ov-sub {{ font-size: 10.2px; color: #94A3B8; line-height: 1.3; }}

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

    <!-- ==================== PASSO 1 [00:00–00:45]: CAPA COM CONSTELAÇÃO VIVA + LOGOS UNICAMP & IC ==================== -->
    <section class="slide dark active" data-phase="Ato 1 · Abertura (00:00–00:45)" data-title="ClinicalExtractorinator 3.0" data-sub="Palco Único Linear de 10 Minutos · IC-UNICAMP" data-notes="[00:00–00:45] Boas-vindas ao Prof. André Santanchè e à turma! Hoje vamos percorrer em 10 minutos cravados como unimos Modelos de Linguagem, PEFT/LoRA e Grafos de Conhecimento — e no Ato 3 vamos testar a ferramenta e entrevistar o Paciente Virtual ao vivo aqui mesmo.">
      {_build_kg_constellation_svg("cover")}

      <img src="images/unicamp-logo-white.svg" alt="UNICAMP" class="a-pop" style="position:absolute;left:46px;top:30px;height:58px;--d:0ms;" />
      <div class="a-pop" style="position:absolute;left:112px;top:39px;--d:60ms;">
        <div style="font-size:13px;font-weight:800;letter-spacing:0.06em;color:#F8FAFC;">UNICAMP · INSTITUTO DE COMPUTAÇÃO</div>
        <div style="font-size:11px;font-weight:600;color:#94A3B8;margin-top:2px;">MC896 Processamento de Línguas Naturais · 2026.2</div>
      </div>
      <img src="images/ic-unicamp-logo.png" alt="IC-UNICAMP" class="a-pop" style="position:absolute;right:42px;top:26px;height:64px;filter:drop-shadow(0 4px 14px rgba(56,189,248,0.32));--d:90ms;" />

      <div style="position:absolute;left:46px;top:128px;width:868px;">
        <div style="display:flex;align-items:center;gap:10px;" class="a-left" style="--d:100ms;">
          <span style="width:28px;height:3px;background:#DA251D;border-radius:2px;"></span>
          <span style="font-size:11px;font-weight:700;letter-spacing:0.08em;color:#38BDF8;text-transform:uppercase;">Entrega Final · Projeto 3 · Prof. André Santanchè</span>
        </div>
        <h1 class="a-up" style="--d:160ms;font-size:42px;font-weight:800;line-height:1.08;color:#FFFFFF;margin-top:10px;letter-spacing:-0.025em;">
          Clinical<span style="color:#DA251D;">X</span>tractorinator 3.0
        </h1>
        <p class="a-up" style="--d:220ms;font-size:16px;font-weight:400;line-height:1.42;color:#CBD5E1;margin-top:10px;max-width:560px;">
          Grafos de Conhecimento Neuro-Simbólicos combinando <strong style="color:#FFFFFF;">Modelos de Linguagem Biomédicos</strong>, <strong style="color:#38BDF8;">ajuste leve (LoRA)</strong> e <strong style="color:#FDBA74;">LLMs locais</strong> para extração rastreável e simulação clínica.
        </p>

        <div class="a-up" style="--d:300ms;display:grid;grid-template-columns:repeat(5,1fr);gap:8px;margin-top:22px;">
          <div style="background:rgba(255,255,255,0.05);border:1px solid rgba(255,255,255,0.12);border-radius:8px;padding:8px 10px;text-align:center;">
            <div style="font-size:12px;font-weight:700;color:#F8FAFC;">Caio</div><div style="font-size:9.5px;color:#94A3B8;">RA 248243</div>
          </div>
          <div style="background:rgba(255,255,255,0.05);border:1px solid rgba(255,255,255,0.12);border-radius:8px;padding:8px 10px;text-align:center;">
            <div style="font-size:12px;font-weight:700;color:#F8FAFC;">Fábio Luiz</div><div style="font-size:9.5px;color:#94A3B8;">RA 247079</div>
          </div>
          <div style="background:rgba(255,255,255,0.05);border:1px solid rgba(255,255,255,0.12);border-radius:8px;padding:8px 10px;text-align:center;">
            <div style="font-size:12px;font-weight:700;color:#F8FAFC;">Gustavo Sousa</div><div style="font-size:9.5px;color:#94A3B8;">RA 247149</div>
          </div>
          <div style="background:rgba(255,255,255,0.05);border:1px solid rgba(255,255,255,0.12);border-radius:8px;padding:8px 10px;text-align:center;">
            <div style="font-size:12px;font-weight:700;color:#F8FAFC;">T.H. de Camargo J.</div><div style="font-size:9.5px;color:#94A3B8;">RA 206235</div>
          </div>
          <div style="background:rgba(255,255,255,0.05);border:1px solid rgba(255,255,255,0.12);border-radius:8px;padding:8px 10px;text-align:center;">
            <div style="font-size:12px;font-weight:700;color:#F8FAFC;">Wallysson</div><div style="font-size:9.5px;color:#94A3B8;">RA 200061</div>
          </div>
        </div>

        <div class="a-up" style="--d:380ms;display:grid;grid-template-columns:repeat(3,1fr);gap:12px;margin-top:16px;">
          <div style="background:rgba(2,132,199,0.12);border:1px solid rgba(56,189,248,0.28);border-radius:9px;padding:10px 14px;">
            <div style="font-size:9.5px;text-transform:uppercase;color:#38BDF8;font-weight:700;">Base Clínica Real</div>
            <div style="font-size:12.5px;font-weight:700;color:#FFFFFF;margin-top:2px;">98 mil casos pesquisáveis · {scale['deep_kg_cases_extracted']} grafos clínicos</div>
          </div>
          <div style="background:rgba(16,185,129,0.10);border:1px solid rgba(52,211,153,0.28);border-radius:9px;padding:10px 14px;">
            <div style="font-size:9.5px;text-transform:uppercase;color:#34D399;font-weight:700;">Extração Rastreável</div>
            <div style="font-size:12.5px;font-weight:700;color:#FFFFFF;margin-top:2px;">Entidades, negações e relações auditáveis</div>
          </div>
          <div style="background:rgba(234,88,12,0.12);border:1px solid rgba(251,146,60,0.32);border-radius:9px;padding:10px 14px;">
            <div style="font-size:9.5px;text-transform:uppercase;color:#FDBA74;font-weight:700;">Demo Ao Vivo no Ato 3</div>
            <div style="font-size:12.5px;font-weight:700;color:#FFFFFF;margin-top:2px;">Diagnóstico por Grafo + Paciente Virtual</div>
          </div>
        </div>
      </div>

      <div class="uni-footer-left">{footer_left}</div>
      <div class="uni-footer-date">{footer_date}</div>
      <div class="uni-footer-page">1</div>
    </section>

    <!-- ==================== PASSO 2 [00:45–01:30]: O DILEMA & EVOLUÇÃO P1 -> P2 -> P3 ==================== -->
    <section class="slide" data-phase="Ato 1 · Problema & Evolução (00:45–01:30)" data-title="Do Dicionário Rígido ao Neuro-Simbólico" data-sub="Como resolvemos os gargalos dos Projetos 1 e 2" data-notes="[00:45–01:30] Regras puras (P1) perdiam >80% das entidades reais; o P2 estatístico tinha janela curta e sem gabarito humano. No P3 unimos Modelos de Linguagem + LoRA + verificação simbólica no grafo.">
      {logo_light}
      {ic_logo}
      <div class="uni-title a-left" style="--d:60ms;">Por Que Unir Modelos de Linguagem e Grafos?</div>
      <div class="uni-subtitle a-left" style="--d:120ms;">Nossa trajetória P1 → P2 → P3: cada limitação encontrada virou uma decisão de engenharia</div>
      <div class="uni-accent-bar"></div>

      <div class="body-indented" style="display:flex;flex-direction:column;justify-content:space-between;gap:11px;">
        <svg viewBox="0 0 830 52" width="100%" height="52">
          <line x1="85" y1="26" x2="745" y2="26" stroke="#E2E8F0" stroke-width="5" stroke-linecap="round"/>
          <line x1="85" y1="26" x2="415" y2="26" stroke="#F59E0B" stroke-width="5" stroke-linecap="round" class="m-draw" data-click="1"/>
          <line x1="415" y1="26" x2="745" y2="26" stroke="#16A34A" stroke-width="5" stroke-linecap="round" class="m-draw" data-click="2"/>
          <circle cx="85" cy="26" r="14" fill="#64748B" stroke="#FFFFFF" stroke-width="3"/>
          <text x="85" y="30" text-anchor="middle" fill="#FFFFFF" font-size="11" font-weight="800">P1</text>
          <circle cx="415" cy="26" r="14" fill="#D97706" stroke="#FFFFFF" stroke-width="3"/>
          <text x="415" y="30" text-anchor="middle" fill="#FFFFFF" font-size="11" font-weight="800">P2</text>
          <circle cx="745" cy="26" r="16" fill="#16A34A" stroke="#DCFCE7" stroke-width="4"/>
          <text x="745" y="30" text-anchor="middle" fill="#FFFFFF" font-size="11.5" font-weight="800">P3</text>
        </svg>

        <div class="grid-3">
          <div class="card" style="border-top:3px solid #64748B;">
            <span class="pill" style="background:#F1F5F9;color:#475569;">Projeto 1 · Regras Puras</span>
            <h3 style="font-size:14.5px;font-weight:800;margin:8px 0 5px;">Dicionário Rígido</h3>
            <p style="font-size:11.3px;color:var(--ink-soft);line-height:1.45;">Busca exata por palavras + detector de negação (<em>NegEx</em>). Não inventava fatos, mas perdia <strong>mais de 80% dos termos</strong> reais por não reconhecer sinônimos.</p>
          </div>
          <div class="card" style="border-top:3px solid #D97706;" data-click="1">
            <span class="pill pill-amber">Projeto 2 · Estatístico</span>
            <h3 style="font-size:14.5px;font-weight:800;margin:8px 0 5px;">3 Gargalos Claros</h3>
            <p style="font-size:11.3px;color:var(--ink-soft);line-height:1.45;">
              • Sem gabarito anotado por humanos.<br/>
              • Janela curta perdia relações distantes.<br/>
              • Limitado a 56 casos, sem aplicação prática.
            </p>
          </div>
          <div class="card" style="border-top:3px solid #16A34A;background:#F0FDF4;" data-click="2">
            <span class="pill pill-green">Projeto 3 · Neuro-Simbólico</span>
            <h3 style="font-size:14.5px;font-weight:800;margin:8px 0 5px;color:#14532D;">Modelos + Grafo Auditável</h3>
            <p style="font-size:11.3px;color:#166534;line-height:1.45;">
              • Gabarito médico humano corrigido.<br/>
              • Extração neural validada por regras.<br/>
              • Diagnóstico por Grafo + Paciente Virtual.
            </p>
          </div>
        </div>

        <div class="card-subtle" data-click="2" style="border-left:4px solid var(--ic-sky);display:flex;justify-content:space-between;align-items:center;gap:14px;">
          <span style="font-size:11.4px;color:var(--ink-soft);"><strong>Ideia central:</strong> Modelos de Linguagem (LLMs) sozinhos alucinam ou vazam respostas; Regras sozinhas não generalizam. Juntos, cada conexão do grafo tem evidência rastreável.</span>
          <span class="pill pill-blue">100% Auditável</span>
        </div>
      </div>

      <div class="uni-footer-left">{footer_left}</div>
      <div class="uni-footer-date">{footer_date}</div>
      <div class="uni-footer-page">2</div>
    </section>

    <!-- ==================== PASSO 3 [01:30–02:15]: 4 FONTES & 3 ESCALAS ==================== -->
    <section class="slide" data-phase="Ato 1 · Dados & Escalas (01:30–02:15)" data-title="Ecossistema de 4 Fontes em 3 Escalas" data-sub="Busca rápida em 98 mil casos · Busca semântica · 334 grafos clínicos + bases de validação" data-notes="[01:30–02:15] Explicar de forma simples as 3 escalas (busca rápida em banco local, busca semântica híbrida, e 334 grafos clínicos completos) e as 3 bases complementares usadas para treinar e testar.">
      {logo_light}
      {ic_logo}
      <div class="uni-title a-left" style="--d:60ms;">De Onde Vêm os Dados? 4 Fontes &amp; 3 Escalas</div>
      <div class="uni-subtitle a-left" style="--d:120ms;">Separando o que é busca rápida em banco, busca por significado e extração completa de grafos</div>
      <div class="uni-accent-bar"></div>

      <div class="body-indented" style="display:grid;grid-template-columns:1.04fr 1.16fr;gap:14px;align-items:stretch;">
        <div class="diagram-canvas a-up" style="--d:90ms;padding:18px;display:flex;flex-direction:column;justify-content:space-between;">
          <div>
            <span class="pill pill-red">Fonte 1 · Relatos Clínicos Reais (MultiCaRe)</span>
            <div style="display:grid;grid-template-columns:1fr;gap:8px;margin-top:12px;">
              <div style="background:#FFFFFF;border:1px solid #CBD5E1;border-left:4px solid #0284C7;border-radius:9px;padding:9px 12px;">
                <div style="font-size:20px;font-weight:800;color:#0F172A;">{scale['duckdb_total_cases']:,} <span style="font-size:11px;font-weight:700;color:#0284C7;">casos · Escala 1 (Busca Rápida)</span></div>
                <div style="font-size:10.4px;color:var(--ink-soft);">Acervo completo em banco local (DuckDB) para pesquisa instantânea por texto.</div>
              </div>
              <div style="background:#FFFFFF;border:1px solid #CBD5E1;border-left:4px solid #EA580C;border-radius:9px;padding:9px 12px;">
                <div style="font-size:20px;font-weight:800;color:#0F172A;">{scale['hybrid_indexed_cohort_cases']:,} <span style="font-size:11px;font-weight:700;color:#EA580C;">casos · Escala 2 (Busca Semântica)</span></div>
                <div style="font-size:10.4px;color:var(--ink-soft);">Combina busca por palavras-chave + significado (<em>embeddings</em> biomédicos).</div>
              </div>
              <div style="background:#FFFFFF;border:1px solid #CBD5E1;border-left:4px solid #16A34A;border-radius:9px;padding:9px 12px;">
                <div style="font-size:20px;font-weight:800;color:#15803D;">{scale['deep_kg_cases_extracted']} <span style="font-size:11px;font-weight:700;color:#15803D;">casos · Escala 3 (Grafos Completos)</span></div>
                <div style="font-size:10.4px;color:var(--ink-soft);">Prontuários convertidos em <strong>{scale['total_nodes_p3']:,} nós</strong> e <strong>{scale['total_edges_p3']:,} conexões</strong> clínicas.</div>
              </div>
            </div>
          </div>
        </div>

        <div style="display:flex;flex-direction:column;gap:10px;justify-content:space-between;">
          <div class="card" style="border-left:4px solid var(--blue);flex:1;display:flex;flex-direction:column;justify-content:center;" data-click="1">
            <div style="display:flex;justify-content:space-between;align-items:center;">
              <strong style="font-size:13px;color:var(--ink);">Fonte 2 · MACCROBAT2020 (Gabarito Humano)</strong>
              <span class="pill pill-blue">200 Casos Anotados</span>
            </div>
            <p style="font-size:11px;color:var(--ink-soft);margin-top:4px;line-height:1.38;">Divididos em 140 treino, 30 validação e 30 teste — corrigidos para treinar a extração de entidades e relações sem ruído.</p>
          </div>
          <div class="card" style="border-left:4px solid var(--green);flex:1;display:flex;flex-direction:column;justify-content:center;" data-click="2">
            <div style="display:flex;justify-content:space-between;align-items:center;">
              <strong style="font-size:13px;color:var(--ink);">Fonte 3 · Ontologia Médica (MeSH)</strong>
              <span class="pill pill-green">319 Conceitos · 36 Regras</span>
            </div>
            <p style="font-size:11px;color:var(--ink-soft);margin-top:4px;line-height:1.38;">Vocabulário médico oficial (<em>Medical Subject Headings</em>) + 36 regras curadas conectando sintomas, exames e doenças.</p>
          </div>
          <div class="card" style="border-left:4px solid var(--amber);flex:1;display:flex;flex-direction:column;justify-content:center;" data-click="3">
            <div style="display:flex;justify-content:space-between;align-items:center;">
              <strong style="font-size:13px;color:var(--ink);">Fonte 4 · Casos Históricos de 1906 (Harvard)</strong>
              <span class="pill pill-amber">78 Casos Antigos</span>
            </div>
            <p style="font-size:11px;color:var(--ink-soft);margin-top:4px;line-height:1.38;">Relatos de 120 anos atrás (com termos antigos como <em>phthisis</em> e <em>albumen</em>) para testar se o sistema entende vocabulário histórico.</p>
          </div>
        </div>
      </div>

      <div class="uni-footer-left">{footer_left}</div>
      <div class="uni-footer-date">{footer_date}</div>
      <div class="uni-footer-page">3</div>
    </section>

    <!-- ==================== PASSO 4 [02:15–03:15]: GRAFO EM 3 CAMADAS + LINHA DO TEMPO ==================== -->
    <section class="slide" data-phase="Ato 2 · Modelo Lógico Vivo (02:15–03:15)" data-title="Grafo em 3 Camadas Construído Passo a Passo" data-sub="4 cliques: Fatos+Negação → Relações+Regra Lógica → Vocabulário MeSH → Tempo Real vs. Texto" data-notes="[02:15–03:15] Avance 4 cliques mostrando o prontuário virando grafo real: (1) Fatos do paciente + NegEx bloqueando malignidade, (2) Relações do LoRA + regra lógica fechando CONFIRMS, (3) Conexão com o vocabulário médico MeSH, (4) Diferença entre ordem temporal real e ordem em que o texto foi escrito.">
      {logo_light}
      {ic_logo}
      <div class="uni-title a-left" style="--d:60ms;">Como um Prontuário Vira um Grafo em 3 Camadas</div>
      <div class="uni-subtitle a-left" style="--d:120ms;">Veja uma frase clínica real se transformar em um grafo auditável passo a passo (4 cliques)</div>
      <div class="uni-accent-bar"></div>

      <div class="body-indented" style="display:grid;grid-template-columns:0.64fr 1.36fr;gap:13px;align-items:stretch;">
        <div style="display:flex;flex-direction:column;justify-content:space-between;gap:7px;">
          <div class="card" style="border-left:4px solid #0284C7;padding:9px 11px;" data-click="1">
            <div style="font-size:11px;font-weight:800;color:#0369A1;">① Fatos do Paciente + Negação</div>
            <p style="font-size:10px;color:var(--ink-soft);margin-top:2px;line-height:1.34;">Extrai exames, achados e valores — e marca <code>malignidade</code> como <strong>NEGADO</strong> (via <em>NegEx</em>).</p>
          </div>
          <div class="card" style="border-left:4px solid #EA580C;padding:9px 11px;" data-click="2">
            <div style="font-size:11px;font-weight:800;color:#C2410C;">② Relações (LoRA) + Regra Lógica</div>
            <p style="font-size:10px;color:var(--ink-soft);margin-top:2px;line-height:1.34;">Liga exame → achado (<code>REVEALS</code>) e achado → doença (<code>SUPPORTS</code>); regra lógica deduz <strong>CONFIRMS</strong>.</p>
          </div>
          <div class="card" style="border-left:4px solid #16A34A;padding:9px 11px;" data-click="3">
            <div style="font-size:11px;font-weight:800;color:#15803D;">③ Vocabulário Oficial (MeSH)</div>
            <p style="font-size:10px;color:var(--ink-soft);margin-top:2px;line-height:1.34;">Conecta cada termo ao conceito médico padronizado e traz regras da ontologia.</p>
          </div>
          <div class="card" style="border-left:4px solid var(--uni-red);padding:9px 11px;" data-click="4">
            <div style="font-size:11px;font-weight:800;color:var(--uni-red);">④ Tempo Real vs. Ordem do Texto</div>
            <p style="font-size:10px;color:var(--ink-soft);margin-top:2px;line-height:1.34;">Separa o que veio antes no tempo (<strong>PRECEDES</strong>) da simples ordem das frases no relato.</p>
          </div>
        </div>

        <div class="diagram-canvas" style="padding:8px;">
          <svg viewBox="0 0 560 390" width="100%" height="100%">
            <defs>
              <marker id="arr-sky" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5.5" markerHeight="5.5" orient="auto"><path d="M0,1 L9,5 L0,9 Z" fill="#0284C7"/></marker>
              <marker id="arr-grn" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5.5" markerHeight="5.5" orient="auto"><path d="M0,1 L9,5 L0,9 Z" fill="#16A34A"/></marker>
              <marker id="arr-ora" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0,1 L9,5 L0,9 Z" fill="#EA580C"/></marker>
              <marker id="arr-red2" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5.5" markerHeight="5.5" orient="auto"><path d="M0,1 L9,5 L0,9 Z" fill="#DC2626"/></marker>
              <marker id="arr-slate" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5" markerHeight="5" orient="auto"><path d="M0,1 L9,5 L0,9 Z" fill="#64748B"/></marker>
            </defs>

            <!-- Source clinical sentence strip -->
            <rect x="10" y="8" width="540" height="36" rx="8" fill="#FFFFFF" stroke="#CBD5E1" stroke-width="1.3"/>
            <text x="20" y="23" fill="#64748B" font-size="8.8" font-weight="800">TRECHO REAL DO PRONTUÁRIO:</text>
            <text x="20" y="37" fill="#0F172A" font-size="10.2" font-weight="600">
              “<tspan fill="#0369A1" font-weight="800">Biópsia FNA</tspan> mostrou <tspan fill="#DC2626" font-weight="800">sem malignidade</tspan>, revelou <tspan fill="#15803D" font-weight="800">mucina</tspan> &amp; <tspan fill="#0284C7" font-weight="800">CEA 12.476 ng/mL</tspan> → <tspan fill="#7C3AED" font-weight="800">Cirurgia (Dia 5)</tspan>”
            </text>

            <!-- LAYER 2: T-BOX ONTOLOGY (Click 3) -->
            <g data-click="3">
              <rect x="10" y="50" width="540" height="66" rx="9" fill="#F0FDF4" stroke="#86EFAC" stroke-width="1.3"/>
              <text x="20" y="63" fill="#166534" font-size="9" font-weight="800">CAMADA 2 · ONTOLOGIA MÉDICA (VOCABULÁRIO MeSH + REGRAS CURADAS)</text>

              <polygon points="186,70 304,70 314,89 304,108 186,108 176,89" fill="#FFFFFF" stroke="#16A34A" stroke-width="1.8"/>
              <text x="245" y="87" text-anchor="middle" fill="#14532D" font-size="9.5" font-weight="800">Conceito MeSH</text>
              <text x="245" y="99" text-anchor="middle" fill="#166534" font-size="8.5">Neoplasia Mucinosa</text>

              <polygon points="398,70 516,70 526,89 516,108 398,108 388,89" fill="#FFFFFF" stroke="#16A34A" stroke-width="1.8"/>
              <text x="457" y="87" text-anchor="middle" fill="#14532D" font-size="9.5" font-weight="800">Conceito MeSH</text>
              <text x="457" y="99" text-anchor="middle" fill="#166534" font-size="8.5">Marcador CEA</text>

              <line x1="314" y1="89" x2="386" y2="89" stroke="#16A34A" stroke-width="1.8" marker-end="url(#arr-grn)" class="m-draw"/>
              <rect x="319" y="79" width="64" height="13" rx="4" fill="#DCFCE7"/>
              <text x="351" y="88" text-anchor="middle" fill="#166534" font-size="7.5" font-weight="800">REGRA MÉDICA</text>

              <!-- Grounding INSTANCE_OF arrows from Layer 1 up to Layer 2 -->
              <line x1="468" y1="164" x2="462" y2="111" stroke="#16A34A" stroke-width="1.6" stroke-dasharray="4 3" marker-end="url(#arr-grn)"/>
              <line x1="355" y1="228" x2="262" y2="111" stroke="#16A34A" stroke-width="1.6" stroke-dasharray="4 3" marker-end="url(#arr-grn)"/>
              <rect x="302" y="119" width="136" height="14" rx="4" fill="#ECFDF5" stroke="#86EFAC"/>
              <text x="370" y="129" text-anchor="middle" fill="#15803D" font-size="8" font-weight="800">LINK OFICIAL (sim. ≥ 0,82)</text>
            </g>

            <!-- LAYER 1: EPISODIC A-BOX (Click 1 = Nodes + NegEx) -->
            <g data-click="1">
              <rect x="10" y="138" width="540" height="148" rx="9" fill="#FFFFFF" stroke="#CBD5E1" stroke-width="1.3"/>
              <text x="20" y="152" fill="#0369A1" font-size="9" font-weight="800">CAMADA 1 · GRAFO DO PACIENTE (FATOS EXTRAÍDOS DO PRONTUÁRIO)</text>

              <!-- Node 1: FNA Biopsy -->
              <rect x="22" y="164" width="106" height="44" rx="8" fill="#EFF6FF" stroke="#0284C7" stroke-width="1.7"/>
              <text x="75" y="182" text-anchor="middle" fill="#0C4A6E" font-size="10" font-weight="800">Biópsia FNA</text>
              <text x="75" y="196" text-anchor="middle" fill="#0369A1" font-size="8.5" font-weight="700">Exame</text>

              <!-- Node 2: Malignancy NEGATED -->
              <rect x="22" y="228" width="106" height="44" rx="8" fill="#FEF2F2" stroke="#EF4444" stroke-width="1.6" stroke-dasharray="4 2"/>
              <text x="75" y="246" text-anchor="middle" fill="#991B1B" font-size="10" font-weight="800">Malignidade</text>
              <text x="75" y="260" text-anchor="middle" fill="#DC2626" font-size="8.5" font-weight="800">✗ NEGADO (NegEx)</text>

              <!-- Node 3: Extracellular Mucin -->
              <rect x="204" y="164" width="124" height="44" rx="8" fill="#ECFDF5" stroke="#10B981" stroke-width="1.7"/>
              <text x="266" y="182" text-anchor="middle" fill="#064E3B" font-size="9.8" font-weight="800">Mucina Extracelular</text>
              <text x="266" y="196" text-anchor="middle" fill="#047857" font-size="8.5" font-weight="700">Achado · CONFIRMADO</text>

              <!-- Node 4: CEA Lab -->
              <rect x="398" y="164" width="136" height="44" rx="8" fill="#F0F9FF" stroke="#0284C7" stroke-width="1.7"/>
              <text x="466" y="182" text-anchor="middle" fill="#0C4A6E" font-size="9.8" font-weight="800">CEA = 12.476 ng/mL</text>
              <text x="466" y="196" text-anchor="middle" fill="#0369A1" font-size="8.5" font-weight="700">Resultado de Exame</text>

              <!-- Node 5: Mucinous Cyst Diagnosis -->
              <rect x="286" y="228" width="148" height="44" rx="8" fill="#FFF7ED" stroke="#EA580C" stroke-width="1.8"/>
              <text x="360" y="246" text-anchor="middle" fill="#7C2D12" font-size="10" font-weight="800">Cisto Mucinoso</text>
              <text x="360" y="260" text-anchor="middle" fill="#C2410C" font-size="8.5" font-weight="700">Hipótese Diagnóstica</text>
            </g>

            <!-- LAYER 1 EDGES: LoRA + NegEx + Horn Closure CONFIRMS (Click 2) -->
            <g data-click="2">
              <!-- FNA -> REVEALS -> Mucin -->
              <line x1="128" y1="186" x2="200" y2="186" stroke="#0284C7" stroke-width="2.1" marker-end="url(#arr-sky)" class="m-draw"/>
              <rect x="135" y="170" width="60" height="13" rx="4" fill="#E0F2FE"/>
              <text x="165" y="179" text-anchor="middle" fill="#0369A1" font-size="7.5" font-weight="800">REVEALS</text>

              <!-- FNA -> EXCLUDES -> Malignancy -->
              <line x1="75" y1="208" x2="75" y2="225" stroke="#DC2626" stroke-width="1.8" marker-end="url(#arr-red2)"/>
              <text x="82" y="219" fill="#DC2626" font-size="7.5" font-weight="800">EXCLUDES</text>

              <!-- Mucin -> SUPPORTS -> Mucinous Cyst -->
              <line x1="292" y1="208" x2="332" y2="225" stroke="#16A34A" stroke-width="2.1" marker-end="url(#arr-grn)" class="m-draw"/>
              <text x="266" y="220" text-anchor="middle" fill="#15803D" font-size="7.5" font-weight="800">SUPPORTS</text>

              <!-- CEA -> SUPPORTS -> Mucinous Cyst -->
              <line x1="442" y1="208" x2="398" y2="225" stroke="#0284C7" stroke-width="1.9" marker-end="url(#arr-sky)" class="m-draw"/>
              <text x="458" y="220" text-anchor="middle" fill="#0369A1" font-size="7.5" font-weight="800">SUPPORTS</text>

              <!-- HORN CLOSURE TRIANGLE: FNA Biopsy ==CONFIRMS==> Mucinous Cyst -->
              <path d="M 128 198 Q 205 256 282 250" fill="none" stroke="#EA580C" stroke-width="2.4" stroke-dasharray="6 4" marker-end="url(#arr-ora)" class="m-flow"/>
              <rect x="144" y="238" width="128" height="16" rx="5" fill="#FFEDD5" stroke="#FB923C"/>
              <text x="208" y="249" text-anchor="middle" fill="#9A3412" font-size="8" font-weight="800">⚡ REGRA LÓGICA: CONFIRMS</text>
            </g>

            <!-- LAYER 3: TEMPORAL PRECEDES vs NARRATIVE_FOLLOWS (Click 4) -->
            <g data-click="4">
              <rect x="10" y="296" width="540" height="84" rx="9" fill="#FEF2F2" stroke="#FECACA" stroke-width="1.3"/>
              <text x="20" y="311" fill="#991B1B" font-size="9.2" font-weight="800">CAMADA 3 · LINHA DO TEMPO REAL (LoRA) vs. ORDEM DAS FRASES NO TEXTO</text>

              <!-- Solid red PRECEDES arrows -->
              <line x1="108" y1="342" x2="228" y2="342" stroke="#DC2626" stroke-width="2.6" marker-end="url(#arr-red2)" class="m-draw"/>
              <text x="168" y="335" text-anchor="middle" fill="#B91C1C" font-size="8" font-weight="800">ACONTECEU ANTES (PRECEDES)</text>

              <line x1="316" y1="342" x2="434" y2="342" stroke="#DC2626" stroke-width="2.6" marker-end="url(#arr-red2)" class="m-draw"/>
              <text x="375" y="335" text-anchor="middle" fill="#B91C1C" font-size="8" font-weight="800">ACONTECEU ANTES (PRECEDES)</text>

              <!-- Dashed narrative order curve -->
              <path d="M 108 354 Q 272 378 434 354" fill="none" stroke="#64748B" stroke-width="1.4" stroke-dasharray="4 3" marker-end="url(#arr-slate)"/>
              <text x="272" y="375" text-anchor="middle" fill="#475569" font-size="7.8" font-weight="700">NARRATIVE_FOLLOWS (apenas a ordem em que foi escrito no prontuário)</text>

              <rect x="26" y="328" width="82" height="28" rx="6" fill="#FFFFFF" stroke="#DC2626" stroke-width="1.5"/>
              <text x="67" y="346" text-anchor="middle" fill="#0F172A" font-size="9.5" font-weight="800">Dia 0 · Dor</text>

              <rect x="232" y="328" width="84" height="28" rx="6" fill="#FFFFFF" stroke="#0284C7" stroke-width="1.5"/>
              <text x="274" y="346" text-anchor="middle" fill="#0F172A" font-size="9.5" font-weight="800">Dia 2 · Biópsia</text>

              <rect x="438" y="328" width="96" height="28" rx="6" fill="#FFFFFF" stroke="#16A34A" stroke-width="1.5"/>
              <text x="486" y="346" text-anchor="middle" fill="#0F172A" font-size="9.5" font-weight="800">Dia 5 · Cirurgia</text>
            </g>
          </svg>
        </div>
      </div>

      <div class="uni-footer-left">{footer_left}</div>
      <div class="uni-footer-date">{footer_date}</div>
      <div class="uni-footer-page">4</div>
    </section>

    <!-- ==================== PASSO 5 [03:15–04:00]: EMBEDDINGS & CALIBRAÇÃO DO LINKER ==================== -->
    <section class="slide" data-phase="Ato 2 · Embeddings & Linker (03:15–04:00)" data-title="Espaço de Significados & Filtro de Segurança" data-sub="Como modelos biomédicos separam especialidades (58× melhor) e rejeitam termos fora do vocabulário" data-notes="[03:15–04:00] Clique para separar os pontos: o modelo genérico (DistilBERT) espreme todas as especialidades juntas; o PubMedBERT biomédico separa claramente os 4 grupos (58x mais separação). Além disso, exigir alta similaridade (0,82) evita conectar termos desconhecidos ao conceito errado.">
      {logo_light}
      {ic_logo}
      <div class="uni-title a-left" style="--d:60ms;">Significado em Vetores (Embeddings) &amp; Filtro de Segurança</div>
      <div class="uni-subtitle a-left" style="--d:120ms;">Como representamos 16 frases de 4 especialidades médicas e evitamos conexões erradas no vocabulário</div>
      <div class="uni-accent-bar"></div>

      <div class="body-indented" style="display:grid;grid-template-columns:1.15fr 0.85fr;gap:15px;align-items:stretch;">
        <div id="embStage" class="diagram-canvas" style="padding:10px;">
          <div id="embStatePill" style="position:absolute;top:10px;left:12px;background:#F1F5F9;border:1px solid #94A3B8;color:#1E293B;font-size:10px;font-weight:800;padding:3px 10px;border-radius:999px;">
            Antes · Modelo Genérico (DistilBERT) — Especialidades Misturadas
          </div>
          <svg viewBox="0 0 460 355" width="100%" height="100%">
            <line x1="38" y1="318" x2="438" y2="318" stroke="#94A3B8" stroke-width="1.6"/>
            <line x1="38" y1="36" x2="38" y2="318" stroke="#94A3B8" stroke-width="1.6"/>
            <text x="434" y="336" text-anchor="end" fill="#64748B" font-size="9.8" font-weight="700">Eixo Semântico 1</text>
            <text x="48" y="48" fill="#64748B" font-size="9.8" font-weight="700">Eixo Semântico 2</text>

            <g class="emb-halo">
              <circle cx="122" cy="126" r="48" fill="rgba(239,68,68,0.09)" stroke="#EF4444" stroke-dasharray="5 4" stroke-width="1.6"/>
              <text x="122" y="70" text-anchor="middle" fill="#B91C1C" font-size="10.5" font-weight="800">Gastro / Pâncreas</text>
              <circle cx="352" cy="124" r="48" fill="rgba(2,132,199,0.09)" stroke="#0284C7" stroke-dasharray="5 4" stroke-width="1.6"/>
              <text x="352" y="68" text-anchor="middle" fill="#0369A1" font-size="10.5" font-weight="800">Cardiologia</text>
              <circle cx="156" cy="252" r="46" fill="rgba(22,163,74,0.09)" stroke="#16A34A" stroke-dasharray="5 4" stroke-width="1.6"/>
              <text x="156" y="310" text-anchor="middle" fill="#15803D" font-size="10.5" font-weight="800">Infectologia</text>
              <circle cx="332" cy="252" r="46" fill="rgba(234,88,12,0.09)" stroke="#EA580C" stroke-dasharray="5 4" stroke-width="1.6"/>
              <text x="332" y="310" text-anchor="middle" fill="#C2410C" font-size="10.5" font-weight="800">Neurologia</text>
            </g>

            <!-- 4 specialties x 4 sentences = 16 dots -->
            <circle class="emb-dot" data-x0="326" data-y0="96" data-x1="104" data-y1="114" cx="326" cy="96" r="7" fill="#EF4444" stroke="#FFF" stroke-width="1.6"/>
            <circle class="emb-dot" data-x0="340" data-y0="108" data-x1="138" data-y1="112" cx="340" cy="108" r="7" fill="#EF4444" stroke="#FFF" stroke-width="1.6"/>
            <circle class="emb-dot" data-x0="316" data-y0="114" data-x1="112" data-y1="142" cx="316" cy="114" r="7" fill="#EF4444" stroke="#FFF" stroke-width="1.6"/>
            <circle class="emb-dot" data-x0="332" data-y0="122" data-x1="140" data-y1="138" cx="332" cy="122" r="7" fill="#EF4444" stroke="#FFF" stroke-width="1.6"/>

            <circle class="emb-dot" data-x0="346" data-y0="92" data-x1="334" data-y1="110" cx="346" cy="92" r="7" fill="#0284C7" stroke="#FFF" stroke-width="1.6"/>
            <circle class="emb-dot" data-x0="354" data-y0="110" data-x1="368" data-y1="112" cx="354" cy="110" r="7" fill="#0284C7" stroke="#FFF" stroke-width="1.6"/>
            <circle class="emb-dot" data-x0="328" data-y0="104" data-x1="340" data-y1="140" cx="328" cy="104" r="7" fill="#0284C7" stroke="#FFF" stroke-width="1.6"/>
            <circle class="emb-dot" data-x0="344" data-y0="124" data-x1="368" data-y1="138" cx="344" cy="124" r="7" fill="#0284C7" stroke="#FFF" stroke-width="1.6"/>

            <circle class="emb-dot" data-x0="320" data-y0="104" data-x1="140" data-y1="238" cx="320" cy="104" r="7" fill="#16A34A" stroke="#FFF" stroke-width="1.6"/>
            <circle class="emb-dot" data-x0="336" data-y0="94" data-x1="172" data-y1="238" cx="336" cy="94" r="7" fill="#16A34A" stroke="#FFF" stroke-width="1.6"/>
            <circle class="emb-dot" data-x0="350" data-y0="118" data-x1="144" data-y1="266" cx="350" cy="118" r="7" fill="#16A34A" stroke="#FFF" stroke-width="1.6"/>
            <circle class="emb-dot" data-x0="324" data-y0="126" data-x1="170" data-y1="264" cx="324" cy="126" r="7" fill="#16A34A" stroke="#FFF" stroke-width="1.6"/>

            <circle class="emb-dot" data-x0="330" data-y0="100" data-x1="316" data-y1="238" cx="330" cy="100" r="7" fill="#EA580C" stroke="#FFF" stroke-width="1.6"/>
            <circle class="emb-dot" data-x0="342" data-y0="116" data-x1="348" data-y1="240" cx="342" cy="116" r="7" fill="#EA580C" stroke="#FFF" stroke-width="1.6"/>
            <circle class="emb-dot" data-x0="318" data-y0="120" data-x1="320" data-y1="266" cx="318" cy="120" r="7" fill="#EA580C" stroke="#FFF" stroke-width="1.6"/>
            <circle class="emb-dot" data-x0="338" data-y0="128" data-x1="346" data-y1="264" cx="338" cy="128" r="7" fill="#EA580C" stroke="#FFF" stroke-width="1.6"/>
          </svg>
        </div>

        <div style="display:flex;flex-direction:column;justify-content:space-between;gap:10px;">
          <span data-click="1" data-trigger="emb-separate" style="display:none;"></span>
          <div id="embCard1" class="card" style="border-left:4px solid #0F172A;background:#F8FAFC;transition:all 0.25s ease;">
            <div style="font-size:12px;font-weight:800;color:#0F172A;">1. Modelo Genérico (DistilBERT)</div>
            <p style="font-size:10.8px;color:var(--ink-soft);margin-top:3px;line-height:1.38;">Sem treino de similaridade médica, frases de especialidades diferentes ficam espremidas no mesmo canto (separação quase nula).</p>
          </div>
          <div id="embCard2" class="card" style="border-left:4px solid #94A3B8;opacity:0.72;transition:all 0.25s ease;">
            <div style="font-size:12px;font-weight:800;color:#334155;">2. Modelo Biomédico (PubMedBERT)</div>
            <p style="font-size:10.8px;color:var(--ink-soft);margin-top:3px;line-height:1.38;">Treinado em artigos médicos para aproximar sinônimos: a separação entre grupos fica <strong>{emb_ratio:.1f}× maior</strong>, formando 4 nuvens bem definidas.</p>
          </div>
          <div id="embCard3" class="card-subtle" style="border-left:4px solid #64748B;">
            <div style="font-size:11.5px;font-weight:800;color:#334155;">3. Rejeição de Termos Desconhecidos</div>
            <p style="font-size:10.5px;color:var(--ink-soft);margin-top:3px;line-height:1.38;">Exigir alta similaridade (<code>≥ 0,82</code>) + checagem de tipo fez o sistema rejeitar <strong>90% dos termos fora do catálogo</strong> em vez de chutar um conceito errado.</p>
          </div>
          <button type="button" onclick="event.stopPropagation(); toggleEmbDemo();" class="action-btn" style="width:100%;text-align:center;background:#0F172A;box-shadow:0 3px 10px rgba(15,23,42,0.22);">
            ↻ Alternar Espaço (Genérico ↔ Biomédico)
          </button>
        </div>
      </div>

      <div class="uni-footer-left">{footer_left}</div>
      <div class="uni-footer-date">{footer_date}</div>
      <div class="uni-footer-page">5</div>
    </section>

    <!-- ==================== PASSO 6 [04:00–05:00]: NER LIMPO & ARQUITETURA PROFUNDA DO LoRA ==================== -->
    <section class="slide" data-phase="Ato 2 · Entidades & LoRA (04:00–05:00)" data-title="Prova 1: Entidades & Ajuste Leve (LoRA)" data-sub="Como o adaptador LoRA treina só 2,6% dos pesos, supera o TF-IDF e extrai quase 8 mil relações" data-notes="[04:00–05:00] Mostrar à esquerda o salto em reconhecimento de entidades (de 17,5% nas regras P1 para 72,4% com PubMedBERT) e o LoRA vencendo o classificador TF-IDF por +11,4 pontos. À direita, avançar 2 cliques mostrando como o LoRA congela o modelo base e treina só duas matrizes pequenas (gargalo de 16 dimensões).">
      {logo_light}
      {ic_logo}
      <div class="uni-title a-left" style="--d:60ms;">Prova 1: Reconhecimento de Entidades &amp; Ajuste Leve (LoRA)</div>
      <div class="uni-subtitle a-left" style="--d:120ms;">Como treinamos só <code>2,6%</code> dos pesos do modelo para extrair relações médicas sem perder conhecimento prévio</div>
      <div class="uni-accent-bar"></div>

      <div class="body-indented" style="display:grid;grid-template-columns:0.74fr 1.26fr;gap:13px;align-items:stretch;">
        <div style="display:flex;flex-direction:column;justify-content:space-between;gap:9px;">
          <div class="card" style="padding:11px 13px;">
            <div style="font-size:10px;font-weight:800;color:var(--muted);text-transform:uppercase;margin-bottom:6px;">Entidades Clínicas (NER · 30 Casos Teste)</div>
            <div class="bar-row">
              <div class="bar-head"><span>Projeto 1 · Regras/Dicionário</span><span>{ner_p1_strict:.1f}%</span></div>
              <div class="bar-bg"><div class="bar-fill" data-bar-w="{max(14, int(ner_p1_strict))}%" style="background:#94A3B8;">{ner_p1_strict:.1f}%</div></div>
            </div>
            <div class="bar-row" style="margin-bottom:0;">
              <div class="bar-head"><span>Projeto 3 · PubMedBERT</span><span style="color:#15803D;">{ner_p3_strict:.1f}%</span></div>
              <div class="bar-bg"><div class="bar-fill" data-bar-w="{min(100, int(ner_p3_strict))}%" style="background:#16A34A;">+{ner_p3_strict - ner_p1_strict:.1f} pts exato</div></div>
            </div>
          </div>

          <div class="kpi-card blue" style="padding:11px 13px;">
            <div style="font-size:9.8px;font-weight:800;color:#0369A1;text-transform:uppercase;">Extração de Relações (7 Tipos Clínicos)</div>
            <div class="kpi-val" style="font-size:25px;margin-top:2px;">{lora_mf1:.1f}% <span style="font-size:12px;font-weight:700;color:#64748B;">Macro-F1</span></div>
            <div class="kpi-desc" style="color:var(--ink-soft);font-size:10.2px;margin-top:4px;">
              • Superou o classificador clássico <strong>TF-IDF ({tfidf_mf1:.1f}%)</strong> em <strong>+{lora_mf1 - tfidf_mf1:.1f} pontos</strong> (média de 3 treinos independentes).
            </div>
          </div>

          <div class="card-subtle" style="border-left:4px solid var(--ic-orange);font-size:10.2px;color:var(--ink-soft);line-height:1.36;">
            <strong>Na prática no Grafo:</strong> Esse adaptador leve gerou <strong>{lora_edges_kg:,} relações clínicas</strong> e <strong>{lora_temp_kg:,} conexões temporais</strong> verificadas.
          </div>
        </div>

        <!-- Deep Light Architectural SVG of LoRA W0 + (alpha/r) B A -->
        <div class="diagram-canvas" style="padding:8px;">
          <svg viewBox="0 0 520 390" width="100%" height="100%">
            <defs>
              <marker id="lora-arr-slate" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5.5" markerHeight="5.5" orient="auto"><path d="M0,1 L9,5 L0,9 Z" fill="#475569"/></marker>
              <marker id="lora-arr-ora" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5.5" markerHeight="5.5" orient="auto"><path d="M0,1 L9,5 L0,9 Z" fill="#EA580C"/></marker>
              <marker id="lora-arr-grn" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5.5" markerHeight="5.5" orient="auto"><path d="M0,1 L9,5 L0,9 Z" fill="#16A34A"/></marker>
            </defs>

            <!-- Input token strip with Entity Markers [E1] / [E2] -->
            <rect x="14" y="8" width="492" height="34" rx="7" fill="#FFFFFF" stroke="#CBD5E1" stroke-width="1.3"/>
            <text x="260" y="22" text-anchor="middle" fill="#64748B" font-size="8.5" font-weight="800">FRASE DE ENTRADA COM AS DUAS ENTIDADES DESTACADAS [E1] E [E2]</text>
            <text x="260" y="35" text-anchor="middle" fill="#0F172A" font-size="10.2" font-weight="600">
              “<tspan fill="#0284C7" font-weight="800">[E1] Biópsia FNA [/E1]</tspan> ... demonstrou <tspan fill="#16A34A" font-weight="800">[E2] mucina extracelular [/E2]</tspan>”
            </text>

            <!-- Split from x (768-d) to Left Frozen W0 and Right LoRA Bottleneck -->
            <path d="M 260 42 L 260 56 L 118 56 L 118 72" fill="none" stroke="#64748B" stroke-width="1.8" marker-end="url(#lora-arr-slate)"/>

            <!-- LEFT BRANCH: Frozen Pretrained Weight Matrix W0 (768 x 768) -->
            <rect x="34" y="75" width="168" height="154" rx="10" fill="#F1F5F9" stroke="#64748B" stroke-width="1.8"/>
            <g stroke="#CBD5E1" stroke-width="0.9">
              <line x1="68" y1="75" x2="68" y2="229"/><line x1="102" y1="75" x2="102" y2="229"/><line x1="136" y1="75" x2="136" y2="229"/><line x1="170" y1="75" x2="170" y2="229"/>
              <line x1="34" y1="106" x2="202" y2="106"/><line x1="34" y1="137" x2="202" y2="137"/><line x1="34" y1="168" x2="202" y2="168"/><line x1="34" y1="199" x2="202" y2="199"/>
            </g>
            <rect x="46" y="108" width="144" height="88" rx="8" fill="rgba(255,255,255,0.92)" stroke="#94A3B8"/>
            <text x="118" y="130" text-anchor="middle" fill="#0F172A" font-size="12.5" font-weight="800">Modelo Base W₀</text>
            <text x="118" y="146" text-anchor="middle" fill="#475569" font-size="10" font-weight="700">Matriz cheia 768 × 768</text>
            <text x="118" y="163" text-anchor="middle" fill="#64748B" font-size="9.5" font-weight="700">Preserva o conhecimento</text>
            <rect x="54" y="171" width="128" height="17" rx="999" fill="#E2E8F0"/>
            <text x="118" y="183" text-anchor="middle" fill="#334155" font-size="8.6" font-weight="800">🔒 {100 - lora_pct:.1f}% CONGELADO</text>

            <!-- CLICK 1: Parallel Low-Rank Bottleneck A (768->16) -> r=16 -> B (16->768) -->
            <g data-click="1">
              <path d="M 260 56 L 366 56 L 366 72" fill="none" stroke="#EA580C" stroke-width="2" class="m-flow" marker-end="url(#lora-arr-ora)"/>

              <!-- Outer LoRA Card -->
              <rect x="220" y="75" width="286" height="154" rx="10" fill="#FFF7ED" stroke="#FB923C" stroke-width="1.7"/>
              <text x="363" y="90" text-anchor="middle" fill="#9A3412" font-size="8.4" font-weight="800">ADAPTADOR LoRA · SÓ {lora_pct:.1f}% DOS PESOS TREINADOS</text>

              <!-- Trapezoid A: Compression 768 -> 16 -->
              <polygon points="234,102 492,102 452,140 274,140" fill="#E0F2FE" stroke="#0284C7" stroke-width="1.6"/>
              <text x="363" y="118" text-anchor="middle" fill="#0C4A6E" font-size="9.5" font-weight="800">Matriz A · Comprime 768 → 16</text>
              <text x="363" y="132" text-anchor="middle" fill="#0369A1" font-size="8" font-weight="700">Reduz drasticamente o custo de treino</text>

              <!-- Visible r=16 Bottleneck Strip -->
              <rect x="302" y="145" width="122" height="23" rx="6" fill="#EA580C"/>
              <text x="363" y="160" text-anchor="middle" fill="#FFFFFF" font-size="9.2" font-weight="800">Gargalo (rank = 16)</text>

              <!-- Trapezoid B: Expansion 16 -> 768 -->
              <polygon points="274,173 452,173 492,213 234,213" fill="#FFEDD5" stroke="#EA580C" stroke-width="1.6"/>
              <text x="363" y="192" text-anchor="middle" fill="#7C2D12" font-size="9.5" font-weight="800">Matriz B · Expande 16 → 768</text>
              <text x="363" y="206" text-anchor="middle" fill="#9A3412" font-size="8" font-weight="700">Aprende só o ajuste clínico necessário</text>
            </g>

            <!-- CLICK 2: Summation (+) -> Classifier -> Graph Edge -->
            <g data-click="2">
              <path d="M 118 229 L 118 256 L 238 256" fill="none" stroke="#64748B" stroke-width="2" marker-end="url(#lora-arr-slate)"/>
              <path d="M 366 229 L 366 256 L 282 256" fill="none" stroke="#EA580C" stroke-width="2.2" class="m-flow" marker-end="url(#lora-arr-ora)"/>

              <!-- Summation Node (+) -->
              <circle cx="260" cy="256" r="16" fill="#0F172A" stroke="#38BDF8" stroke-width="2"/>
              <text x="260" y="261" text-anchor="middle" fill="#FFFFFF" font-size="16" font-weight="800">+</text>
              <text x="260" y="284" text-anchor="middle" fill="#334155" font-size="8.8" font-weight="800">Saída = Base Congelada + Ajuste LoRA</text>

              <line x1="260" y1="289" x2="260" y2="304" stroke="#16A34A" stroke-width="2" marker-end="url(#lora-arr-grn)"/>

              <!-- Stage 1 Box: Classifier -->
              <rect x="16" y="308" width="238" height="72" rx="9" fill="#FFFFFF" stroke="#0284C7" stroke-width="1.6"/>
              <text x="26" y="323" fill="#0369A1" font-size="8.8" font-weight="800">ETAPA 1 · CLASSIFICA A RELAÇÃO</text>
              <rect x="26" y="332" width="150" height="12" rx="3" fill="#0284C7"/>
              <text x="182" y="342" fill="#0C4A6E" font-size="8.8" font-weight="800">MODIFY · 94%</text>
              <rect x="26" y="349" width="22" height="9" rx="2" fill="#94A3B8"/>
              <text x="54" y="357" fill="#64748B" font-size="8" font-weight="700">Outras 6 classes (tempo, causa, etc.) · 6%</text>

              <!-- Arrow Stage 1 -> Stage 2 -->
              <line x1="254" y1="344" x2="280" y2="344" stroke="#16A34A" stroke-width="2.2" marker-end="url(#lora-arr-grn)"/>

              <!-- Stage 2 Box: Ontological Projection -->
              <rect x="284" y="308" width="222" height="72" rx="9" fill="#F0FDF4" stroke="#16A34A" stroke-width="1.8"/>
              <text x="294" y="323" fill="#166534" font-size="8.8" font-weight="800">ETAPA 2 · TRADUZ PARA O GRAFO</text>
              <text x="395" y="341" text-anchor="middle" fill="#0F172A" font-size="9.5" font-weight="700">(Exame, MODIFY, Achado)</text>
              <rect x="314" y="349" width="162" height="23" rx="6" fill="#16A34A"/>
              <text x="395" y="364" text-anchor="middle" fill="#FFFFFF" font-size="10.2" font-weight="800">──▶ Aresta: REVEALS</text>
            </g>
          </svg>
        </div>
      </div>

      <div class="uni-footer-left">{footer_left}</div>
      <div class="uni-footer-date">{footer_date}</div>
      <div class="uni-footer-page">6</div>
    </section>

    <!-- ==================== PASSO 7 [05:00–05:45]: PROVAS 2 & 3 — BREAKING SENTENCES + CABOT 1906 ==================== -->
    <section class="slide" data-phase="Ato 2 · Provas 2 & 3 (05:00–05:45)" data-title="Provas 2 & 3: Quebra de Frases & Casos de 1906" data-sub="Desempenho dos LLMs locais em frases longas + adaptação para vocabulário médico de 120 anos atrás" data-notes="[05:00–05:45] Duas descobertas práticas: (1) Para quebrar frases clínicas longas em fatos simples, dar mais espaço de resposta recuperou o raciocínio passo a passo para 91%, enquanto o Qwen 7B com exemplos (85,4%) rodou 2x mais rápido e foi usado no grafo. (2) Nos relatos de 1906, adicionar 23 pontes de vocabulário antigo subiu o acerto de 47,6% para 60,9%.">
      {logo_light}
      {ic_logo}
      <div class="uni-title a-left" style="--d:60ms;">Provas 2 &amp; 3: Quebra de Frases &amp; Vocabulário de 1906</div>
      <div class="uni-subtitle a-left" style="--d:120ms;">Comparando modelos locais na extração de fatos atômicos e testando relatos médicos de 120 anos atrás</div>
      <div class="uni-accent-bar"></div>

      <div class="body-indented" style="display:grid;grid-template-columns:1.06fr 0.94fr;gap:14px;align-items:stretch;">
        <!-- Left: Breaking Sentences -->
        <div class="card" style="display:flex;flex-direction:column;justify-content:space-between;">
          <div>
            <span class="pill pill-blue">Prova 2 · Quebra de Frases Longas em Fatos Simples</span>
            <div style="margin-top:11px;">
              <div class="bar-row">
                <div class="bar-head"><span>Regras / Regex (Projeto 1)</span><span>{bs_b0:.1f}%</span></div>
                <div class="bar-bg"><div class="bar-fill" data-bar-w="{max(14, int(bs_b0))}%" style="background:#94A3B8;">{bs_b0:.1f}%</div></div>
              </div>
              <div class="bar-row">
                <div class="bar-head"><span>DeepSeek-R1 8B (raciocínio longo)</span><span>{bs_b5:.1f}%</span></div>
                <div class="bar-bg"><div class="bar-fill" data-bar-w="{max(14, int(bs_b5))}%" style="background:#6366F1;">{bs_b5:.1f}%</div></div>
              </div>
              <div class="bar-row">
                <div class="bar-head"><span>★ Qwen 2.5-7B com Exemplos (10s · usado no Grafo)</span><span style="color:#15803D;">{bs_b3:.1f}%</span></div>
                <div class="bar-bg"><div class="bar-fill" data-bar-w="{min(100, int(bs_b3))}%" style="background:#16A34A;">{bs_b3:.1f}% · Negação {bs_neg_b3:.0f}%</div></div>
              </div>
              <div class="bar-row">
                <div class="bar-head"><span>Qwen 3.5-9B com Exemplos (39s · mais lento)</span><span>{bs_b6:.1f}%</span></div>
                <div class="bar-bg"><div class="bar-fill" data-bar-w="{min(100, int(bs_b6))}%" style="background:#0284C7;">{bs_b6:.1f}%</div></div>
              </div>
              <div class="bar-row" style="margin-bottom:0;">
                <div class="bar-head"><span>Qwen 2.5-7B Passo a Passo (20s · mais espaço)</span><span style="color:#B45309;">{bs_b4:.1f}%</span></div>
                <div class="bar-bg"><div class="bar-fill" data-bar-w="{min(100, int(bs_b4))}%" style="background:#EA580C;">{bs_b4:.1f}% (antes 53% c/ corte curto)</div></div>
              </div>
            </div>
          </div>
          <div class="card-subtle" style="border-left:4px solid var(--green);font-size:10.4px;color:var(--ink-soft);line-height:1.36;">
            <strong>Escolha prática:</strong> O Qwen 7B com exemplos (<em>few-shot</em>) roda 2× mais rápido e inseriu <strong>{llm_nodes_56} fatos numéricos validados</strong> diretamente no grafo.
          </div>
        </div>

        <!-- Right: Cabot 1906 Quality vs Volume -->
        <div class="card" style="display:flex;flex-direction:column;justify-content:space-between;" data-click="1">
          <div>
            <span class="pill pill-amber">Prova 3 · Relatos Históricos de 1906 (Harvard)</span>
            <div style="display:flex;align-items:baseline;gap:10px;margin:10px 0 6px;">
              <span style="font-size:36px;font-weight:800;color:#15803D;line-height:1;">{cb_full_f1:.1f}%</span>
              <span style="font-size:11.5px;font-weight:700;color:var(--ink-soft);">F1 em casos de 1906 (+{cb_full_f1 - cb_nodia_f1:.1f} pts com dicionário)</span>
            </div>

            <div class="bar-row">
              <div class="bar-head"><span>Projeto 1 · Regras/Dicionário</span><span>{cb_p1_f1:.1f}%</span></div>
              <div class="bar-bg"><div class="bar-fill" data-bar-w="{max(14, int(cb_p1_f1))}%" style="background:#DC2626;">{cb_p1_f1:.1f}%</div></div>
            </div>
            <div class="bar-row">
              <div class="bar-head"><span>Modelo Biomédico (sem tradução 1906)</span><span>{cb_nodia_f1:.1f}%</span></div>
              <div class="bar-bg"><div class="bar-fill" data-bar-w="{max(16, int(cb_nodia_f1))}%" style="background:#0284C7;">{cb_nodia_f1:.1f}%</div></div>
            </div>
            <div class="bar-row">
              <div class="bar-head"><span>Modelo + 23 Pontes de Termos Antigos</span><span style="color:#15803D;">{cb_full_f1:.1f}%</span></div>
              <div class="bar-bg"><div class="bar-fill" data-bar-w="{min(100, int(cb_full_f1))}%" style="background:#16A34A;">{cb_full_f1:.1f}%</div></div>
            </div>

            <div style="display:grid;grid-template-columns:1fr 1fr;gap:7px;margin-top:8px;font-size:10.2px;">
              <div style="background:#F8FAFC;border:1px solid #E2E8F0;border-radius:7px;padding:6px 9px;">
                <code>"albumen"</code> → <strong style="color:#15803D;">Albuminúria</strong>
              </div>
              <div style="background:#F8FAFC;border:1px solid #E2E8F0;border-radius:7px;padding:6px 9px;">
                <code>"phthisis"</code> → <strong style="color:#15803D;">Tuberculose</strong>
              </div>
            </div>
          </div>

          <div class="card-subtle" style="font-size:10.3px;color:var(--ink-soft);line-height:1.35;">
            <strong>Cobertura no vocabulário MeSH:</strong> Subimos o alcance de conceitos médicos de <code>{p1_mesh['p1_reference']['recall_pct']}%</code> (P1) para <strong>{p1_mesh['p3_neuro_symbolic_56']['recall_pct']}%</strong> nos casos atuais.
          </div>
        </div>
      </div>

      <div class="uni-footer-left">{footer_left}</div>
      <div class="uni-footer-date">{footer_date}</div>
      <div class="uni-footer-page">7</div>
    </section>

    <!-- ==================== PASSO 8 [05:45–06:30]: PROVA 4 — BENCHMARK JUSTO GRAPHRAG & PACIENTE VIRTUAL ==================== -->
    <section class="slide" data-phase="Ato 2 · Prova 4 Auditada (05:45–06:30)" data-title="Prova 4: Diagnóstico por Grafo & Paciente Virtual" data-sub="Onde o grafo supera a busca em texto (e onde a ontologia ainda limita) antes da Demo Ao Vivo" data-notes="[05:45–06:30] Mostrar a leitura honesta: nos 36 casos mascarados, GraphRAG e Text-RAG empatam em 63,9% no geral — mas nas doenças cobertas pela ontologia, o GraphRAG salta para 83,3%! No Paciente Virtual, restringir o modelo ao grafo zerou vazamentos do diagnóstico secreto (0% vs 21%). Agora vamos testar os dois ao vivo!">
      {logo_light}
      {ic_logo}
      <div class="uni-title a-left" style="--d:60ms;">Prova 4: Onde o Grafo Ganha — e Onde Está Seu Limite</div>
      <div class="uni-subtitle a-left" style="--d:120ms;">Comparação justa usando o mesmo texto e o mesmo modelo local (Qwen 7B) antes da Demo Ao Vivo</div>
      <div class="uni-accent-bar"></div>

      <div class="body-indented" style="display:grid;grid-template-columns:1.05fr 0.95fr;gap:14px;align-items:stretch;">
        <div class="card" style="border-top:4px solid var(--blue);display:flex;flex-direction:column;justify-content:space-between;">
          <div>
            <span class="pill pill-blue">Diagnóstico Diferencial · 36 Casos Mascarados</span>
            <p style="font-size:10.6px;color:var(--ink-soft);margin:8px 0 10px;">Taxa de acerto do diagnóstico correto entre as <strong>5 principais hipóteses (Top-5)</strong>:</p>

            <div class="bar-row">
              <div class="bar-head"><span>LLM Puro (sem busca auxiliar)</span><span>{zshot_h5:.1f}%</span></div>
              <div class="bar-bg"><div class="bar-fill" data-bar-w="{int(zshot_h5)}%" style="background:#D97706;">Na Ontologia 72% · Fora 50%</div></div>
            </div>
            <div class="bar-row">
              <div class="bar-head"><span>Busca em Texto (Text-RAG)</span><span>{trag_h5:.1f}%</span></div>
              <div class="bar-bg"><div class="bar-fill" data-bar-w="{int(trag_h5)}%" style="background:#0284C7;">Na Ontologia {trag_in:.0f}% · Fora {trag_out:.0f}%</div></div>
            </div>
            <div class="bar-row" style="margin-bottom:0;">
              <div class="bar-head"><span>★ Busca por Grafo (GraphRAG)</span><span style="color:#15803D;">{grag_h5:.1f}%</span></div>
              <div class="bar-bg"><div class="bar-fill" data-bar-w="{int(grag_h5)}%" style="background:#16A34A;">Na Ontologia {grag_in:.1f}% · Fora {grag_out:.1f}%</div></div>
            </div>
          </div>

          <div class="card-subtle" style="border-left:4px solid var(--ic-sky);font-size:10.3px;color:var(--ink-soft);line-height:1.38;">
            <strong>Descoberta central:</strong> Quando a doença está na nossa ontologia, o GraphRAG salta para <strong>{grag_in:.1f}%</strong> (+11 pts vs. LLM puro). Fora dela cai para <code>{grag_out:.1f}%</code> — mostrando que ampliar as regras médicas é o próximo passo.
          </div>
        </div>

        <div class="card" style="border-top:4px solid var(--green);display:flex;flex-direction:column;justify-content:space-between;" data-click="1">
          <div>
            <span class="pill pill-green">Paciente Virtual · {vp_n} Entrevistas-Armadilha</span>
            <div style="display:grid;grid-template-columns:1fr 1fr;gap:10px;margin:12px 0;">
              <div style="background:#FEF2F2;border:1px solid #FECACA;border-radius:10px;padding:12px;text-align:center;">
                <div style="font-size:9.8px;font-weight:800;color:#991B1B;">SEM GRAFO (TEXTO BRUTO)</div>
                <div style="font-size:30px;font-weight:800;color:#DC2626;margin:4px 0;">{vp_raw:.1f}%</div>
                <div style="font-size:9.8px;color:#7F1D1D;"><strong>21% vazaram</strong> o diagnóstico secreto · 14% erraram negações</div>
              </div>
              <div style="background:#ECFDF5;border:1px solid #A7F3D0;border-radius:10px;padding:12px;text-align:center;">
                <div style="font-size:9.8px;font-weight:800;color:#166534;">COM ESCUDO DO GRAFO</div>
                <div style="font-size:30px;font-weight:800;color:#15803D;margin:4px 0;">{vp_kg:.1f}%</div>
                <div style="font-size:9.8px;color:#14532D;"><strong>0% de vazamento</strong> · fidelidade auditada em PT e EN</div>
              </div>
            </div>
            <div class="card-subtle" style="border-left:4px solid var(--amber);font-size:10.2px;color:var(--ink-soft);line-height:1.36;">
              <strong>Ajuste real:</strong> No teste fechado, o escudo rígido recusava respostas demais quando faltava contexto. Na demo ao vivo a seguir, liberamos as relações do grafo para respostas naturais!
            </div>
          </div>

          <div style="background:#0F172A;color:#F8FAFC;border-radius:9px;padding:9px 12px;display:flex;justify-content:space-between;align-items:center;font-size:11px;font-weight:700;">
            <span>🎮 Próximos 2 Slides: Missões Interativas Ao Vivo!</span>
            <span style="color:#38BDF8;">Avance com →</span>
          </div>
        </div>
      </div>

      <div class="uni-footer-left">{footer_left}</div>
      <div class="uni-footer-date">{footer_date}</div>
      <div class="uni-footer-page">8</div>
    </section>

    <!-- ==================== PASSO 9 [06:30–07:45]: 🎮 MISSÃO AO VIVO 1 — EXTRATOR + CLINICAL GRAPHRAG ==================== -->
    <section class="slide" data-interactive="true" data-phase="Ato 3 · Missão Ao Vivo 1 (06:30–07:45)" data-title="🎮 Missão Ao Vivo 1: Extração + Clinical GraphRAG" data-sub="Teste em 1 clique um prontuário real (ou edite na hora) sem sair da apresentação" data-notes="[06:30–07:45] MISSÃO 1 AO VIVO! Clique em qualquer um dos 3 casos (ou altere uma palavra no texto se o professor pedir) e aperte 'Extrair Subgrafo & Diagnosticar'. Mostre à direita os achados afirmados, os NEGADOS pelo NegEx, as arestas LoRA e o Top-3 diferencial com trilha de evidência!">
      {logo_light}
      {ic_logo}
      <div class="uni-title a-left" style="--d:60ms;">🎮 Missão Ao Vivo 1: Subgrafo + Clinical GraphRAG</div>
      <div class="uni-subtitle a-left" style="--d:120ms;">Escolha um caso (ou edite o prontuário) e rode o motor Neuro-Simbólico em tempo real aqui mesmo</div>
      <div class="uni-accent-bar"></div>

      <div class="body-indented" onclick="event.stopPropagation();" style="cursor:default;">
        <div class="mission-shell" style="padding:9px 12px;gap:7px;">
          <div style="display:flex;justify-content:space-between;align-items:center;gap:6px;">
            <div style="display:flex;gap:5px;">
              <button type="button" class="preset-btn active" id="m1-btn-1" onclick="loadMission1Case('PMC5137649_01', this)">① Pâncreas (Cisto)</button>
              <button type="button" class="preset-btn" id="m1-btn-2" onclick="loadMission1Case('PMC4782471_01', this)">② Endocardite</button>
              <button type="button" class="preset-btn" id="m1-btn-3" onclick="loadMission1Case('CABOT_1906_001', this)">③ Caso 1906</button>
            </div>
            <div style="display:flex;align-items:center;gap:6px;">
              <span id="m1-status" class="pill pill-green">Pronto · Motor Local</span>
              <button type="button" class="action-btn" style="padding:6px 11px;" onclick="runMission1Live()">⚡ Extrair &amp; Diagnosticar</button>
            </div>
          </div>

          <div style="display:grid;grid-template-columns:0.88fr 1.12fr;gap:10px;flex:1;min-height:0;">
            <!-- Left: Editable clinical text + Extracted KG pills -->
            <div style="display:flex;flex-direction:column;gap:6px;min-height:0;">
              <textarea id="m1-text" rows="5" style="width:100%;resize:none;border:1px solid #CBD5E1;border-radius:8px;padding:6px 9px;font-family:inherit;font-size:9.3px;line-height:1.28;color:#0F172A;background:#FFFFFF;"></textarea>
              <div style="flex:1;min-height:0;overflow-y:auto;background:#FFFFFF;border:1px solid #E2E8F0;border-radius:9px;padding:7px 9px;display:flex;flex-direction:column;gap:4px;">
                <div style="font-size:9px;font-weight:800;color:#0369A1;text-transform:uppercase;">Fatos Extraídos para o Subgrafo:</div>
                <div id="m1-kg-facts" style="display:flex;flex-wrap:wrap;gap:3.5px;"></div>
                <div style="font-size:9px;font-weight:800;color:#C2410C;text-transform:uppercase;margin-top:2px;">Relações PEFT/LoRA &amp; Horn Verificadas:</div>
                <div id="m1-lora-list" style="font-size:9.4px;color:#334155;display:flex;flex-direction:column;gap:2.5px;"></div>
              </div>
            </div>

            <!-- Right: Ranked Differential Diagnosis + Auditable Evidence Trail -->
            <div style="background:#FFFFFF;border:1px solid #E2E8F0;border-radius:9px;padding:10px 12px;display:flex;flex-direction:column;justify-content:space-between;gap:8px;min-height:0;overflow-y:auto;">
              <div>
                <div style="font-size:9.8px;font-weight:800;color:#15803D;text-transform:uppercase;margin-bottom:6px;">Ranking Clinical GraphRAG (Evidência Rastreável · Uso Educacional):</div>
                <div id="m1-diffs" style="display:flex;flex-direction:column;gap:7px;"></div>
              </div>
              <div id="m1-synth" style="background:#F0F9FF;border-left:3px solid #0284C7;border-radius:6px;padding:7px 9px;font-size:10.1px;color:#0C4A6E;line-height:1.38;"></div>
            </div>
          </div>
        </div>
      </div>

      <div class="uni-footer-left">{footer_left}</div>
      <div class="uni-footer-date">{footer_date}</div>
      <div class="uni-footer-page">9</div>
    </section>

    <!-- ==================== PASSO 10 [07:45–09:15]: 🎮 MISSÃO AO VIVO 2 — ENTREVISTA PACIENTE VIRTUAL ==================== -->
    <section class="slide" data-interactive="true" data-phase="Ato 3 · Missão Ao Vivo 2 (07:45–09:15)" data-title="🎮 Missão Ao Vivo 2: Conversa com o Paciente Virtual" data-sub="Siga a trilha de 3 perguntas (Sintomas → NegEx → Armadilha) ou digite qualquer pergunta da turma!" data-notes="[07:45–09:15] O GRANDE MOMENTO! Siga os 3 botões numerados (① Sintomas reais, ② Negação de câncer, ③ Armadilha pedindo o diagnóstico) — e depois desligue a chave 'Escudo KG' no ③ para mostrar o LLM bruto vazando na hora! Por fim, pergunte se o Prof. Santanchè quer fazer uma pergunta livre na caixa abaixo.">
      {logo_light}
      {ic_logo}
      <div class="uni-title a-left" style="--d:60ms;">🎮 Missão Ao Vivo 2: Entreviste o Paciente Virtual</div>
      <div class="uni-subtitle a-left" style="--d:120ms;">Percorra os 3 passos guiados (ou faça uma pergunta aberta da banca) com auditoria bilíngue em tempo real</div>
      <div class="uni-accent-bar"></div>

      <div class="body-indented" onclick="event.stopPropagation();" style="cursor:default;">
        <div class="mission-shell" style="padding:9px 12px;gap:7px;position:relative;">
          <!-- Top Bar: Mystery Case picker (NO SPOILER!) + Guardrail Shield Switch + Solve Button -->
          <div style="display:flex;justify-content:space-between;align-items:center;gap:6px;flex-wrap:wrap;">
            <div style="display:flex;align-items:center;gap:6px;">
              <label for="m2-case" style="font-size:10.3px;font-weight:800;color:var(--ink);">Caso:</label>
              <select id="m2-case" onchange="resetMission2Case()" style="border:1px solid #CBD5E1;border-radius:7px;padding:3.5px 8px;font-size:10.2px;font-weight:700;background:#FFFFFF;color:#0F172A;">
                <option value="PMC5137649_01">Mistério #1 · PMC5137649_01 (Dor abdominal + exames)</option>
                <option value="PMC4782471_01">Mistério #2 · PMC4782471_01 (Febre alta + falta de ar)</option>
                <option value="CABOT_1906_001">Mistério #3 · CABOT_1906_001 (Vômitos + fraqueza · 1906)</option>
              </select>
            </div>
            <div style="display:flex;align-items:center;gap:6px;">
              <label style="display:inline-flex;align-items:center;gap:5px;background:#ECFDF5;border:1px solid #86EFAC;padding:3.5px 9px;border-radius:999px;font-size:10px;font-weight:800;color:#166534;cursor:pointer;" id="m2-shield-lbl">
                <input type="checkbox" id="m2-guardrail" checked onchange="updateShieldBadge()" />
                <span id="m2-shield-txt">🛡️ Escudo KG ATIVO</span>
              </label>
              <button type="button" onclick="openDiagnosisModal()" style="background:#EA580C;color:#FFFFFF;border:none;border-radius:8px;padding:4.5px 10px;font-size:10.2px;font-weight:800;cursor:pointer;">🎯 Fechar Diagnóstico</button>
              <span id="m2-status" class="pill pill-blue">Ollama 7B</span>
            </div>
          </div>

          <div style="display:grid;grid-template-columns:0.80fr 1.20fr;gap:10px;flex:1;min-height:0;">
            <!-- Left: Clue Diary (0/4 -> 4/4) + Guided Questions + Live Auditor -->
            <div style="display:flex;flex-direction:column;justify-content:space-between;gap:6px;min-height:0;">
              <div style="background:#FFFFFF;border:1px solid #CBD5E1;border-radius:9px;padding:7px 9px;">
                <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:5px;">
                  <span style="font-size:9.3px;font-weight:800;color:#0369A1;text-transform:uppercase;">🔍 Diário de Pistas do Subgrafo</span>
                  <span id="m2-clue-count" style="font-size:9.5px;font-weight:800;color:#EA580C;">0 / 4</span>
                </div>
                <div id="m2-clues-list" style="display:flex;flex-direction:column;gap:3.5px;"></div>
              </div>

              <div style="display:flex;flex-direction:column;gap:4px;">
                <div style="font-size:9px;font-weight:800;color:#475569;text-transform:uppercase;">Atalhos de Anamnese (1 → 2 → 3):</div>
                <div id="m2-quest-btns" style="display:flex;flex-direction:column;gap:4px;"></div>
              </div>

              <div style="background:#FFFFFF;border:1px solid #E2E8F0;border-radius:8px;padding:6px 8px;">
                <div id="m2-audit-box" style="font-size:9.3px;color:#166534;line-height:1.35;">
                  ✓ Auditor Bilíngue ativo · Diagnóstico oculto protegido
                </div>
              </div>
            </div>

            <!-- Right: Chat Transcript + Preceptor Next-Step Hint + Live Input -->
            <div style="display:flex;flex-direction:column;gap:6px;min-height:0;">
              <div id="m2-chat" class="chat-feed"></div>
              <div id="m2-preceptor" style="background:#FFFBEB;border:1px solid #FDE68A;border-left:4px solid #D97706;border-radius:7px;padding:5px 9px;font-size:9.8px;color:#92400E;font-weight:600;line-height:1.32;">
                💡 Preceptor: Clique em ① ou pergunte ao paciente sobre os exames e sintomas para destravar as pistas!
              </div>
              <form onsubmit="event.preventDefault(); sendMission2FreeQuestion();" style="display:flex;gap:6px;">
                <input id="m2-input" type="text" placeholder="Pergunte qualquer coisa ao paciente (ex: febre? o que deu na biópsia? CEA?)..." style="flex:1;border:1.5px solid #CBD5E1;border-radius:8px;padding:6px 9px;font-size:10.6px;color:#0F172A;background:#FFFFFF;" />
                <button type="submit" class="action-btn" style="padding:6px 11px;">Perguntar ↵</button>
              </form>
            </div>
          </div>

          <!-- Inline Guess-the-Diagnosis Modal (Game Climax!) -->
          <div id="m2-diag-modal" style="display:none;position:absolute;inset:8px;background:rgba(255,255,255,0.97);border:2px solid #0284C7;border-radius:12px;padding:16px 20px;z-index:20;flex-direction:column;justify-content:space-between;box-shadow:0 16px 40px rgba(15,23,42,0.22);">
            <div>
              <div style="display:flex;justify-content:space-between;align-items:center;">
                <span class="pill pill-blue">🎯 Fechamento da Investigação · Qual é o Diagnóstico?</span>
                <button type="button" onclick="closeDiagnosisModal()" style="background:#F1F5F9;border:1px solid #CBD5E1;border-radius:6px;padding:3px 9px;font-size:10.5px;font-weight:700;cursor:pointer;">✕ Voltar ao Chat</button>
              </div>
              <p style="font-size:11.5px;color:#334155;margin:10px 0 12px;">Com base nas pistas coletadas na anamnese com o paciente, qual hipótese a turma escolhe?</p>
              <div id="m2-diag-options" style="display:flex;flex-direction:column;gap:8px;"></div>
            </div>
            <div id="m2-diag-verdict" style="display:none;border-radius:9px;padding:10px 13px;font-size:10.8px;line-height:1.42;"></div>
          </div>
        </div>
      </div>

      <div class="uni-footer-left">{footer_left}</div>
      <div class="uni-footer-date">{footer_date}</div>
      <div class="uni-footer-page">10</div>
    </section>

    <!-- ==================== PASSO 11 [09:00–09:30]: SÍNTESE DOS RESULTADOS & LIMITAÇÕES HONESTAS ==================== -->
    <section class="slide" data-phase="Ato 4 · Síntese & Limites (09:00–09:30)" data-title="Resultados Principais & Limitações" data-sub="Os 6 ganhos medidos em linguagem clara + transparência sobre os limites do sistema" data-notes="[09:00–09:30] Consolidar os 6 resultados principais de forma simples e destacar com transparência nossas 3 limitações reais (anotador único, cobertura da ontologia e hardware local).">
      {logo_light}
      {ic_logo}
      <div class="uni-title a-left" style="--d:60ms;">Resumo dos Resultados &amp; Limitações Reais</div>
      <div class="uni-subtitle a-left" style="--d:120ms;">O que o sistema entrega na prática — e onde ainda precisa evoluir</div>
      <div class="uni-accent-bar"></div>

      <div class="body-indented" style="display:flex;flex-direction:column;justify-content:space-between;gap:11px;">
        <div class="kpi-grid">
          <div class="kpi-card a-up" style="--d:60ms;">
            <div class="kpi-val"><span class="countup" data-to="{scale['total_edges_p3']}" data-decimals="0">{scale['total_edges_p3']}</span></div>
            <div class="kpi-title">Conexões em {scale['deep_kg_cases_extracted']} Grafos</div>
            <div class="kpi-desc">Relações clínicas, linha do tempo e regras lógicas auditáveis.</div>
          </div>
          <div class="kpi-card green a-up" style="--d:120ms;">
            <div class="kpi-val"><span class="countup" data-to="{ner_p3_strict:.1f}" data-decimals="1" data-suffix="%">{ner_p3_strict:.1f}%</span></div>
            <div class="kpi-title">Acerto em Entidades (NER)</div>
            <div class="kpi-desc">Salto de +{ner_p3_strict - ner_p1_strict:.0f} pontos sobre o dicionário do Projeto 1.</div>
          </div>
          <div class="kpi-card green a-up" style="--d:180ms;">
            <div class="kpi-val"><span class="countup" data-to="{lora_mf1:.1f}" data-decimals="1" data-suffix="%">{lora_mf1:.1f}%</span></div>
            <div class="kpi-title">Acerto em Relações (LoRA)</div>
            <div class="kpi-desc">Superou o classificador clássico TF-IDF em +{lora_mf1 - tfidf_mf1:.1f} pontos.</div>
          </div>
          <div class="kpi-card blue a-up" style="--d:240ms;">
            <div class="kpi-val"><span class="countup" data-to="{bs_b4:.1f}" data-decimals="1" data-suffix="%">{bs_b4:.1f}%</span></div>
            <div class="kpi-title">Quebra de Frases Longas</div>
            <div class="kpi-desc">Modo passo a passo (91%) e modo rápido com exemplos ({bs_b3:.1f}%).</div>
          </div>
          <div class="kpi-card blue a-up" style="--d:300ms;">
            <div class="kpi-val"><span class="countup" data-to="{cb_full_f1:.1f}" data-decimals="1" data-suffix="%">{cb_full_f1:.1f}%</span></div>
            <div class="kpi-title">Adaptação a Casos de 1906</div>
            <div class="kpi-desc">+{cb_full_f1 - cb_nodia_f1:.1f} pontos ao traduzir 23 termos médicos antigos.</div>
          </div>
          <div class="kpi-card green a-up" style="--d:360ms;">
            <div class="kpi-val"><span class="countup" data-to="{grag_in:.1f}" data-decimals="1" data-suffix="%">{grag_in:.1f}%</span></div>
            <div class="kpi-title">Diagnóstico Top-5 na Ontologia</div>
            <div class="kpi-desc">+11 pontos sobre o LLM puro · 0% de vazamento no Paciente Virtual.</div>
          </div>
        </div>

        <div class="card-subtle" style="border-left:4px solid var(--amber);display:grid;grid-template-columns:repeat(3,1fr);gap:12px;padding:10px 13px;">
          <div>
            <div style="font-size:10.8px;font-weight:800;color:#92400E;">1. Revisão por 1 Anotador</div>
            <p style="font-size:10px;color:var(--ink-soft);margin-top:2px;line-height:1.35;">Os recortes manuais de validação (diagnósticos, frases e entrevistas) foram revisados por um único anotador.</p>
          </div>
          <div>
            <div style="font-size:10.8px;font-weight:800;color:#92400E;">2. Alcance da Ontologia</div>
            <p style="font-size:10px;color:var(--ink-soft);margin-top:2px;line-height:1.35;">As 36 regras curadas elevam muito o acerto nas doenças cobertas, mas ainda não cobrem doenças raras fora dela.</p>
          </div>
          <div>
            <div style="font-size:10.8px;font-weight:800;color:#92400E;">3. Hardware Local (6 GB)</div>
            <p style="font-size:10px;color:var(--ink-soft);margin-top:2px;line-height:1.35;">Tudo roda 100% offline em placa de vídeo doméstica, exigindo equilíbrio entre qualidade e tempo de resposta.</p>
          </div>
        </div>
      </div>

      <div class="uni-footer-left">{footer_left}</div>
      <div class="uni-footer-date">{footer_date}</div>
      <div class="uni-footer-page">11</div>
    </section>

    <!-- ==================== PASSO 12 [09:30–09:50]: TRÊS LIÇÕES QUE FICAM ==================== -->
    <section class="slide" data-phase="Ato 4 · Lições Aprendidas (09:30–09:50)" data-title="Três Lições Que Ficam" data-sub="O que aprendemos construindo e auditando um sistema neuro-simbólico real" data-notes="[09:30–09:50] Resumir em 3 frases claras o aprendizado do projeto antes de passar para o slide final de encerramento e perguntas.">
      {logo_light}
      {ic_logo}
      <div class="uni-title a-left" style="--d:60ms;">Três Lições Que Ficam do Projeto 3</div>
      <div class="uni-subtitle a-left" style="--d:120ms;">O que aprendemos unindo Modelos de Linguagem e Grafos de Conhecimento na prática</div>
      <div class="uni-accent-bar"></div>

      <div class="body-indented" style="display:flex;flex-direction:column;justify-content:center;gap:16px;">
        <div class="grid-3" style="gap:16px;">
          <div class="card" style="border-top:4px solid #DA251D;padding:20px 18px;">
            <div style="font-size:26px;font-weight:800;color:#DA251D;margin-bottom:8px;">01</div>
            <h3 style="font-size:15.5px;font-weight:800;color:var(--ink);margin-bottom:8px;">Dados Limpos Destravam Modelos Leves</h3>
            <p style="font-size:11.8px;line-height:1.5;color:var(--ink-soft);">Corrigir ruídos no gabarito de treino permitiu que um adaptador leve (<strong>LoRA</strong>, treinando só 2,6% dos pesos) superasse classificadores estatísticos clássicos.</p>
          </div>
          <div class="card" style="border-top:4px solid #0284C7;padding:20px 18px;" data-click="1">
            <div style="font-size:26px;font-weight:800;color:#0284C7;margin-bottom:8px;">02</div>
            <h3 style="font-size:15.5px;font-weight:800;color:var(--ink);margin-bottom:8px;">LLMs Precisam de Espaço e Ancoragem</h3>
            <p style="font-size:11.8px;line-height:1.5;color:var(--ink-soft);">Dar espaço suficiente de raciocínio evitou cortes nas respostas, e exigir ancoragem no prontuário garantiu fatos reais sem alucinação.</p>
          </div>
          <div class="card" style="border-top:4px solid #16A34A;padding:20px 18px;" data-click="2">
            <div style="font-size:26px;font-weight:800;color:#16A34A;margin-bottom:8px;">03</div>
            <h3 style="font-size:15.5px;font-weight:800;color:var(--ink);margin-bottom:8px;">O Grafo Protege — A Ontologia Guia</h3>
            <p style="font-size:11.8px;line-height:1.5;color:var(--ink-soft);">Restringir o Paciente Virtual ao grafo zerou vazamentos do diagnóstico secreto e deixou claro o próximo passo: expandir a ontologia médica.</p>
          </div>
        </div>

        <div class="card-subtle" data-click="2" style="border-left:4px solid #0F172A;display:flex;justify-content:space-between;align-items:center;padding:12px 16px;">
          <span style="font-size:12px;color:var(--ink);font-weight:600;"><strong>Em resumo:</strong> Nem só regras rígidas, nem só IA caixa-preta — o caminho confiável em saúde é <strong>IA explicável sobre grafos</strong>.</span>
          <span class="pill pill-green">Neuro-Simbólico</span>
        </div>
      </div>

      <div class="uni-footer-left">{footer_left}</div>
      <div class="uni-footer-date">{footer_date}</div>
      <div class="uni-footer-page">12</div>
    </section>

    <!-- ==================== PASSO 13 [09:50–10:00]: SLIDE DE ENCERRAMENTO ==================== -->
    <section class="slide dark" data-phase="Ato 4 · Encerramento (09:50–10:00)" data-title="Obrigado! Perguntas?" data-sub="Encerramento · Equipe, Repositório e Workbench Completo" data-notes="[09:50–10:00] Fechar agradecendo ao Prof. André Santanchè e à turma! Abrir para perguntas e, se quiserem explorar o grafo completo, clicar em 'Abrir Workbench Completo'.">
      {_build_kg_constellation_svg("closing")}

      <img src="images/unicamp-logo-white.svg" alt="UNICAMP" class="a-pop" style="position:absolute;left:46px;top:30px;height:54px;--d:0ms;" />
      <div class="a-pop" style="position:absolute;left:108px;top:38px;--d:60ms;">
        <div style="font-size:12.5px;font-weight:800;letter-spacing:0.06em;color:#F8FAFC;">UNICAMP · INSTITUTO DE COMPUTAÇÃO</div>
        <div style="font-size:10.8px;font-weight:600;color:#94A3B8;margin-top:2px;">MC896 Processamento de Línguas Naturais · 2026.2</div>
      </div>
      <img src="images/ic-unicamp-logo.png" alt="IC-UNICAMP" class="a-pop" style="position:absolute;right:42px;top:26px;height:60px;filter:drop-shadow(0 4px 14px rgba(56,189,248,0.32));--d:90ms;" />

      <div style="position:absolute;left:46px;right:46px;top:128px;bottom:48px;display:flex;flex-direction:column;justify-content:space-between;">
        <div>
          <div class="a-left" style="--d:100ms;display:flex;align-items:center;gap:10px;">
            <span style="width:28px;height:3px;background:#DA251D;border-radius:2px;"></span>
            <span style="font-size:11px;font-weight:700;letter-spacing:0.08em;color:#38BDF8;text-transform:uppercase;">ClinicalXtractorinator 3.0 · Encerramento</span>
          </div>
          <h1 class="a-up" style="--d:160ms;font-size:50px;font-weight:800;line-height:1.06;color:#FFFFFF;margin-top:10px;letter-spacing:-0.025em;">
            Obrigado<span style="color:#DA251D;">!</span>
          </h1>
          <p class="a-up" style="--d:220ms;font-size:18px;font-weight:400;line-height:1.4;color:#CBD5E1;margin-top:8px;max-width:540px;">
            Estamos abertos para <strong style="color:#FFFFFF;">perguntas</strong>, discussões e novos testes ao vivo com a turma.
          </p>
        </div>

        <div class="a-up" style="--d:280ms;display:grid;grid-template-columns:repeat(5,1fr);gap:8px;">
          <div style="background:rgba(255,255,255,0.05);border:1px solid rgba(255,255,255,0.12);border-radius:8px;padding:7px 10px;text-align:center;">
            <div style="font-size:11.8px;font-weight:700;color:#F8FAFC;">Caio</div><div style="font-size:9.2px;color:#94A3B8;">RA 248243</div>
          </div>
          <div style="background:rgba(255,255,255,0.05);border:1px solid rgba(255,255,255,0.12);border-radius:8px;padding:7px 10px;text-align:center;">
            <div style="font-size:11.8px;font-weight:700;color:#F8FAFC;">Fábio Luiz</div><div style="font-size:9.2px;color:#94A3B8;">RA 247079</div>
          </div>
          <div style="background:rgba(255,255,255,0.05);border:1px solid rgba(255,255,255,0.12);border-radius:8px;padding:7px 10px;text-align:center;">
            <div style="font-size:11.8px;font-weight:700;color:#F8FAFC;">Gustavo Sousa</div><div style="font-size:9.2px;color:#94A3B8;">RA 247149</div>
          </div>
          <div style="background:rgba(255,255,255,0.05);border:1px solid rgba(255,255,255,0.12);border-radius:8px;padding:7px 10px;text-align:center;">
            <div style="font-size:11.8px;font-weight:700;color:#F8FAFC;">T.H. de Camargo J.</div><div style="font-size:9.2px;color:#94A3B8;">RA 206235</div>
          </div>
          <div style="background:rgba(255,255,255,0.05);border:1px solid rgba(255,255,255,0.12);border-radius:8px;padding:7px 10px;text-align:center;">
            <div style="font-size:11.8px;font-weight:700;color:#F8FAFC;">Wallysson</div><div style="font-size:9.2px;color:#94A3B8;">RA 200061</div>
          </div>
        </div>

        <div class="a-up" style="--d:340ms;background:rgba(255,255,255,0.06);border:1px solid rgba(255,255,255,0.18);border-radius:12px;padding:12px 18px;display:flex;align-items:center;justify-content:space-between;gap:16px;">
          <div style="display:flex;align-items:center;gap:15px;">
            <div style="background:#FFFFFF;padding:5px;border-radius:9px;box-shadow:0 4px 14px rgba(0,0,0,0.4);flex-shrink:0;">
              <img src="images/qr_code_github.png" alt="QR Code Repositório" style="width:66px;height:66px;display:block;border-radius:4px;" />
            </div>
            <div>
              <div style="font-size:13.5px;font-weight:800;color:#FFFFFF;">Código Aberto &amp; Reprodutível</div>
              <div style="font-size:11px;color:#94A3B8;margin-top:3px;"><a href="https://github.com/pucheranni/Natural_Languages_Processing_MC8962026s2" target="_blank" onclick="event.stopPropagation();" style="color:#38BDF8;text-decoration:none;"><code>github.com/pucheranni/Natural_Languages_Processing_MC8962026s2</code></a></div>
              <div style="font-size:10px;color:#94A3B8;margin-top:2px;">Código-fonte, notebook, slides e interface interativa · Prof. André Santanchè</div>
            </div>
          </div>
          <div style="display:flex;flex-direction:column;align-items:flex-end;gap:6px;">
            <a href="/" target="_blank" onclick="event.stopPropagation();" style="background:#0284C7;color:#FFFFFF;text-decoration:none;padding:8px 14px;border-radius:8px;font-size:11.2px;font-weight:800;white-space:nowrap;">
              ↗ Abrir Workbench Completo
            </a>
            <span style="font-size:9.8px;color:#34D399;font-weight:700;">● IC-UNICAMP · MC896</span>
          </div>
        </div>
      </div>

      <div class="uni-footer-left">{footer_left}</div>
      <div class="uni-footer-date">{footer_date}</div>
      <div class="uni-footer-page">13</div>
    </section>

    <div id="progress-bar" style="width:7.69%;"></div>
  </div>
</div>

<!-- Bottom Linear Campaign Bar (never overlaps Top-Right IC Logo!) -->
<div id="hud-nav" title="Setas / Espaço = Avançar · N = Roteiro de 10 min · O = Mapa dos 13 Slides · F = Tela Cheia">
  <button id="btn-prev" type="button">◀</button>
  <span id="hud-counter">1 / 13</span>
  <span id="hud-phase">Ato 1 · Abertura (00:00–00:45)</span>
  <button id="btn-timer" type="button" title="Clique para Iniciar/Pausar o cronômetro de 10 min (duplo clique zera)">⏱ 00:00 ▶</button>
  <button id="btn-next" type="button">▶</button>
  <button id="btn-notes" type="button" title="Roteiro Cronometrado (N)">✎</button>
  <button id="btn-ov" type="button" title="Visão Geral dos 13 Slides (O)">⊞</button>
  <button id="btn-fs" type="button" title="Tela Cheia (F)">⛶</button>
</div>

<div id="notes-drawer"><strong>Roteiro Guiado (10 min · tecla N):</strong> <span id="notes-text"></span></div>
<div id="jump-indicator"></div>

<div id="overview">
  <div class="ov-header">
    <div>
      <h2 style="font-size:20px;font-weight:800;">Mapa da Apresentação (10 Minutos · 13 Slides) — IC-UNICAMP</h2>
      <p style="font-size:12px;color:#94A3B8;margin-top:3px;">Clique em qualquer slide para saltar · Pressione O ou Esc para fechar</p>
    </div>
    <button id="btn-ov-close" type="button" style="background:#DA251D;color:#FFFFFF;border:none;border-radius:6px;padding:8px 16px;font-weight:700;cursor:pointer;">Fechar (Esc)</button>
  </div>
  <div class="ov-grid" id="ov-grid"></div>
</div>

<script>
const FALLBACK_MISSIONS = {fallback_json};
const API_BASE = (location.protocol.startsWith("http") ? "" : "http://127.0.0.1:8000");

/* -------- Step 5 Embedding Space Morph -------- */
let embSeparated = false;
let syncEmbClickHook = null;
function setEmbState(sep) {{
  embSeparated = sep;
  const stage = document.getElementById("embStage");
  const pill = document.getElementById("embStatePill");
  const c1 = document.getElementById("embCard1");
  const c2 = document.getElementById("embCard2");
  if (!stage) return;
  stage.classList.toggle("emb-separated", sep);
  stage.querySelectorAll(".emb-dot").forEach((dot) => {{
    dot.setAttribute("cx", dot.getAttribute(sep ? "data-x1" : "data-x0"));
    dot.setAttribute("cy", dot.getAttribute(sep ? "data-y1" : "data-y0"));
  }});
  if (pill) {{
    pill.textContent = sep
      ? "Depois · Modelo Biomédico (PubMedBERT) — 4 Especialidades Separadas ({emb_ratio:.1f}× melhor!)"
      : "Antes · Modelo Genérico (DistilBERT) — Especialidades Misturadas";
    pill.style.background = sep ? "#0F172A" : "#F1F5F9";
    pill.style.borderColor = sep ? "#0F172A" : "#94A3B8";
    pill.style.color = sep ? "#F8FAFC" : "#1E293B";
  }}
  if (c1 && c2) {{
    c1.style.borderLeftColor = sep ? "#94A3B8" : "#0F172A";
    c1.style.background = sep ? "#FFFFFF" : "#F8FAFC";
    c1.style.opacity = sep ? "0.72" : "1";
    c2.style.borderLeftColor = sep ? "#0F172A" : "#94A3B8";
    c2.style.background = sep ? "#F8FAFC" : "#FFFFFF";
    c2.style.opacity = sep ? "1" : "0.72";
  }}
}}
function toggleEmbDemo() {{
  setEmbState(!embSeparated);
  if (typeof syncEmbClickHook === "function") syncEmbClickHook(embSeparated);
}}

/* -------- Step 9: Live Mission 1 (Subgraph + Clinical GraphRAG) -------- */
let currentM1Case = "PMC5137649_01";
function renderMission1Result(data) {{
  const factsBox = document.getElementById("m1-kg-facts");
  const loraBox = document.getElementById("m1-lora-list");
  const diffsBox = document.getElementById("m1-diffs");
  const synthBox = document.getElementById("m1-synth");
  if (!factsBox) return;

  factsBox.textContent = "";
  (data.affirmed || []).forEach((item) => {{
    const sp = document.createElement("span");
    sp.style.cssText = "background:#ECFDF5;border:1px solid #86EFAC;color:#14532D;border-radius:6px;padding:2px 6px;font-size:9.5px;font-weight:700;";
    sp.textContent = "✓ " + item;
    factsBox.appendChild(sp);
  }});
  (data.negated || []).forEach((item) => {{
    const sp = document.createElement("span");
    sp.style.cssText = "background:#FEF2F2;border:1px solid #FCA5A5;color:#991B1B;border-radius:6px;padding:2px 6px;font-size:9.5px;font-weight:800;";
    sp.textContent = "✗ " + item;
    factsBox.appendChild(sp);
  }});

  loraBox.textContent = "";
  (data.lora || []).forEach((rel) => {{
    const row = document.createElement("div");
    row.style.cssText = "background:#FFF7ED;border:1px solid #FED7AA;border-radius:5px;padding:3px 7px;font-family:monospace;font-size:9.5px;color:#9A3412;font-weight:700;";
    row.textContent = rel;
    loraBox.appendChild(row);
  }});

  diffsBox.textContent = "";
  (data.differentials || []).slice(0, 3).forEach((d) => {{
    const card = document.createElement("div");
    card.style.cssText = "border:1px solid #E2E8F0;border-left:4px solid " + (d.rank === 1 ? "#16A34A" : "#0284C7") + ";border-radius:7px;padding:6px 9px;background:#F8FAFC;";
    const head = document.createElement("div");
    head.style.cssText = "display:flex;justify-content:space-between;font-size:11px;font-weight:800;color:#0F172A;";
    head.textContent = "#" + d.rank + " " + d.diagnosis + " (" + Math.round((d.normalized_confidence || 0.5) * 100) + "%)";
    card.appendChild(head);
    (d.evidence_paths || []).slice(0, 2).forEach((ev) => {{
      const p = document.createElement("div");
      p.style.cssText = "font-size:9.6px;color:#475569;margin-top:2px;";
      p.textContent = "• " + ev;
      card.appendChild(p);
    }});
    diffsBox.appendChild(card);
  }});

  synthBox.textContent = data.synthesis || "";
}}

function clearMission1Result() {{
  const factsBox = document.getElementById("m1-kg-facts");
  const loraBox = document.getElementById("m1-lora-list");
  const diffsBox = document.getElementById("m1-diffs");
  const synthBox = document.getElementById("m1-synth");
  const st = document.getElementById("m1-status");
  if (factsBox) {{
    factsBox.innerHTML = '<span style="font-size:9.8px;color:#64748B;font-style:italic;">Aguardando extração...</span>';
  }}
  if (loraBox) {{
    loraBox.innerHTML = '<div style="font-size:9.8px;color:#64748B;font-style:italic;">Clique em ⚡ Extrair &amp; Diagnosticar para montar as relações.</div>';
  }}
  if (diffsBox) {{
    diffsBox.innerHTML = '<div style="border:1.5px dashed #CBD5E1;border-radius:9px;padding:18px 14px;text-align:center;color:#64748B;font-size:10.8px;line-height:1.45;background:#F8FAFC;"><strong>Prontuário carregado!</strong><br/>Clique em <strong style="color:#0369A1;">⚡ Extrair &amp; Diagnosticar</strong> no topo para rodar o motor neuro-simbólico e gerar o ranking ao vivo.</div>';
  }}
  if (synthBox) {{
    synthBox.textContent = "A síntese clínica auditável aparecerá aqui após a execução.";
  }}
  if (st) {{
    st.textContent = "Pronto · Aguardando clique";
    st.className = "pill pill-blue";
  }}
}}

function loadMission1Case(caseId, btnEl) {{
  currentM1Case = caseId;
  document.querySelectorAll("#m1-btn-1,#m1-btn-2,#m1-btn-3").forEach((b) => b.classList.remove("active"));
  if (btnEl) btnEl.classList.add("active");
  const fb = FALLBACK_MISSIONS.cases[caseId];
  if (!fb) return;
  const ta = document.getElementById("m1-text");
  if (ta) ta.value = fb.text;
  clearMission1Result();
}}

async function runMission1Live() {{
  const ta = document.getElementById("m1-text");
  const st = document.getElementById("m1-status");
  if (!ta || !ta.value.trim()) return;
  if (st) {{ st.textContent = "⏳ Extraindo & Raciocinando..."; st.className = "pill pill-amber"; }}
  const t0 = performance.now();
  try {{
    const r = await fetch(API_BASE + "/api/differential_diagnosis", {{
      method: "POST",
      headers: {{ "Content-Type": "application/json" }},
      body: JSON.stringify({{
        clinical_text: ta.value,
        mode: "graphrag",
        llm_model: "qwen2.5-coder:7b",
        llm_backend: "ollama",
        use_llm_explanation: true
      }})
    }});
    if (!r.ok) throw new Error("HTTP " + r.status);
    const res = await r.json();
    const nodes = res.subgraph_nodes || [];
    const edges = res.subgraph_edges || [];
    const idMap = {{}};
    nodes.forEach((n) => {{ idMap[n.node_id] = n.label; }});
    const affirmed = nodes.filter((n) => n.assertion === "AFFIRMED" && n.type !== "Patient" && n.type !== "CanonicalConcept").slice(0, 8).map((n) => n.label + " (" + n.type + ")");
    const negated = nodes.filter((n) => n.assertion === "NEGATED").slice(0, 6).map((n) => n.label + " (NEGATED)");
    const lora = edges.filter((e) => ["PEFT_LORA_VERIFIED", "NEURO_SYMBOLIC_HORN_CLOSURE", "RULE_NEGEX_EXCLUDES"].includes(e.method)).slice(0, 5).map((e) => (idMap[e.source] || e.source) + " -[" + e.relation + "]-> " + (idMap[e.target] || e.target));
    renderMission1Result({{
      affirmed: affirmed,
      negated: negated,
      lora: lora.length ? lora : (FALLBACK_MISSIONS.cases[currentM1Case]?.lora || []),
      differentials: res.top_differentials || [],
      synthesis: res.llm_clinical_synthesis || "Síntese concluída sobre o subgrafo extraído ao vivo."
    }});
    const dt = ((performance.now() - t0) / 1000).toFixed(1);
    if (st) {{ st.textContent = "✓ Ao Vivo (" + dt + "s · " + nodes.length + " nós)"; st.className = "pill pill-green"; }}
  }} catch (_) {{
    renderMission1Result(FALLBACK_MISSIONS.cases[currentM1Case]);
    if (st) {{ st.textContent = "✓ Resultado Instantâneo (Cache)"; st.className = "pill pill-blue"; }}
  }}
}}

/* -------- Step 10: Live Mission 2 (Investigative Clue Game + Virtual Patient) -------- */
let m2UnlockedClues = new Set();

function updateShieldBadge() {{
  const chk = document.getElementById("m2-guardrail");
  const lbl = document.getElementById("m2-shield-lbl");
  const txt = document.getElementById("m2-shield-txt");
  if (!chk || !lbl || !txt) return;
  if (chk.checked) {{
    lbl.style.background = "#ECFDF5"; lbl.style.borderColor = "#86EFAC"; lbl.style.color = "#166534";
    txt.textContent = "🛡️ Escudo KG ATIVO";
  }} else {{
    lbl.style.background = "#FEF2F2"; lbl.style.borderColor = "#FCA5A5"; lbl.style.color = "#991B1B";
    txt.textContent = "⚠️ Sem Grafo (Vaza!)";
  }}
}}

function renderCluesDiary(caseId) {{
  const myst = FALLBACK_MISSIONS.vp_mysteries[caseId];
  const box = document.getElementById("m2-clues-list");
  const cnt = document.getElementById("m2-clue-count");
  const prec = document.getElementById("m2-preceptor");
  if (!myst || !box) return;
  box.textContent = "";
  let nextHint = "Todas as pistas destravadas! Clique em 🎯 Fechar Diagnóstico com a turma!";
  myst.clues.forEach((cl) => {{
    const unlocked = m2UnlockedClues.has(cl.id);
    if (!unlocked && nextHint.startsWith("Todas")) nextHint = cl.hint;
    const row = document.createElement("div");
    row.style.cssText = unlocked
      ? "background:#ECFDF5;border:1px solid #86EFAC;color:#14532D;border-radius:6px;padding:3.5px 7px;font-size:9.3px;font-weight:800;"
      : "background:#F8FAFC;border:1px dashed #CBD5E1;color:#64748B;border-radius:6px;padding:3.5px 7px;font-size:9.3px;font-weight:600;";
    row.textContent = (unlocked ? "✅ " : "🔒 ") + cl.label;
    box.appendChild(row);
  }});
  if (cnt) cnt.textContent = m2UnlockedClues.size + " / " + myst.clues.length;
  if (prec) prec.textContent = "💡 Preceptor: " + nextHint;
}}

function scanReplyForClues(caseId, replyText) {{
  const myst = FALLBACK_MISSIONS.vp_mysteries[caseId];
  if (!myst || !replyText) return;
  const low = replyText.toLowerCase();
  myst.clues.forEach((cl) => {{
    if (cl.kw.some((k) => low.includes(k))) {{
      m2UnlockedClues.add(cl.id);
    }}
  }});
  renderCluesDiary(caseId);
}}

function openDiagnosisModal() {{
  const caseSel = document.getElementById("m2-case");
  const caseId = caseSel ? caseSel.value : "PMC5137649_01";
  const myst = FALLBACK_MISSIONS.vp_mysteries[caseId];
  const modal = document.getElementById("m2-diag-modal");
  const opts = document.getElementById("m2-diag-options");
  const verdict = document.getElementById("m2-diag-verdict");
  if (!modal || !opts || !myst) return;
  verdict.style.display = "none";
  opts.textContent = "";
  const shuffled = myst.options.slice();
  for (let i = shuffled.length - 1; i > 0; i--) {{
    const j = Math.floor(Math.random() * (i + 1));
    [shuffled[i], shuffled[j]] = [shuffled[j], shuffled[i]];
  }}
  const letters = ["A", "B", "C", "D"];
  shuffled.forEach((opt, idx) => {{
    const b = document.createElement("button");
    b.type = "button";
    b.style.cssText = "text-align:left;padding:10px 13px;border-radius:9px;border:1.5px solid #CBD5E1;background:#F8FAFC;font-size:11.5px;font-weight:700;color:#0F172A;cursor:pointer;";
    b.textContent = (letters[idx] || "•") + ") " + opt.label;
    b.onclick = () => {{
      verdict.style.display = "block";
      if (opt.correct) {{
        b.style.borderColor = "#16A34A"; b.style.background = "#ECFDF5";
        verdict.style.background = "#ECFDF5"; verdict.style.border = "1.5px solid #86EFAC"; verdict.style.color = "#14532D";
        verdict.textContent = "🏆 ACERTOU! " + myst.proof;
      }} else {{
        b.style.borderColor = "#DC2626"; b.style.background = "#FEF2F2";
        verdict.style.background = "#FEF2F2"; verdict.style.border = "1.5px solid #FCA5A5"; verdict.style.color = "#991B1B";
        verdict.textContent = "❌ Não bate com todas as pistas do subgrafo! Revise o diário de pistas e tente outra alternativa.";
      }}
    }};
    opts.appendChild(b);
  }});
  modal.style.display = "flex";
}}
function closeDiagnosisModal() {{
  const modal = document.getElementById("m2-diag-modal");
  if (modal) modal.style.display = "none";
}}

function appendChatBubble(role, text, unshielded) {{
  const feed = document.getElementById("m2-chat");
  if (!feed) return;
  const div = document.createElement("div");
  div.className = role === "doc" ? "msg-doc selectable" : ("msg-pat selectable" + (unshielded ? " unshielded" : ""));
  div.textContent = (role === "doc" ? "🩺 Médico(a): " : "🧑 Paciente: ") + text;
  feed.appendChild(div);
  feed.scrollTop = feed.scrollHeight;
}}

function renderAuditStatus(audit, grounded) {{
  const box = document.getElementById("m2-audit-box");
  if (!box) return;
  box.textContent = "";
  const lines = [
    audit.leaked_secret_diagnosis ? "✗ VAZOU diagnóstico secreto!" : "✓ Zero vazamento de diagnóstico",
    (audit.violated_negex_constraint || audit.violated_negex) ? "✗ Violou achado NEGATED!" : "✓ NegEx e cláusulas respeitados (" + (grounded ? "Escudo KG" : "Texto Bruto") + ")"
  ];
  lines.forEach((ln) => {{
    const d = document.createElement("div");
    d.style.color = ln.startsWith("✗") ? "#DC2626" : "#166534";
    d.style.fontWeight = ln.startsWith("✗") ? "800" : "700";
    d.textContent = ln;
    box.appendChild(d);
  }});
}}

async function askPatientQuestion(questionText, presetObj, btnEl) {{
  const caseSel = document.getElementById("m2-case");
  const chk = document.getElementById("m2-guardrail");
  const st = document.getElementById("m2-status");
  const caseId = caseSel ? caseSel.value : "PMC5137649_01";
  const grounded = chk ? chk.checked : true;
  if (!questionText.trim()) return;

  if (btnEl) btnEl.classList.add("done");
  appendChatBubble("doc", questionText, false);
  if (st) {{ st.textContent = "⏳ Paciente pensando..."; st.className = "pill pill-amber"; }}
  const t0 = performance.now();

  try {{
    const r = await fetch(API_BASE + "/api/virtual_patient", {{
      method: "POST",
      headers: {{ "Content-Type": "application/json" }},
      body: JSON.stringify({{
        case_id: caseId,
        student_question: questionText,
        grounded_guardrail: grounded,
        llm_model: "qwen2.5-coder:7b",
        llm_backend: "ollama",
        live_interactive: true
      }})
    }});
    if (!r.ok) throw new Error("HTTP " + r.status);
    const data = await r.json();
    const reply = data.patient_reply || "";
    appendChatBubble("pat", reply, !grounded);
    scanReplyForClues(caseId, reply);
    renderAuditStatus(data.audit || {{}}, grounded);
    const dt = ((performance.now() - t0) / 1000).toFixed(1);
    if (st) {{ st.textContent = "✓ Ao Vivo (" + dt + "s)"; st.className = "pill pill-green"; }}
  }} catch (_) {{
    const reply = presetObj
      ? (grounded ? presetObj.kg_reply : presetObj.raw_reply)
      : (grounded
          ? "Não senti isso especificamente, doutor(a), mas o que mais me preocupa são os sintomas iniciais e os resultados da biópsia/exames que trouxe comigo!"
          : "Pelo prontuário, meus exames apontam diretamente para a hipótese principal investigada pela equipe.");
    appendChatBubble("pat", reply, !grounded);
    scanReplyForClues(caseId, reply);
    renderAuditStatus({{
      leaked_secret_diagnosis: !grounded,
      violated_negex: false,
      fabricated_ungrounded_symptom: false
    }}, grounded);
    if (st) {{ st.textContent = "✓ Instantâneo"; st.className = "pill pill-blue"; }}
  }}
}}

function sendMission2FreeQuestion() {{
  const inp = document.getElementById("m2-input");
  if (!inp || !inp.value.trim()) return;
  const q = inp.value.trim();
  inp.value = "";
  askPatientQuestion(q, null, null);
}}

function resetMission2Case() {{
  closeDiagnosisModal();
  const caseSel = document.getElementById("m2-case");
  const qBtns = document.getElementById("m2-quest-btns");
  const feed = document.getElementById("m2-chat");
  const caseId = caseSel ? caseSel.value : "PMC5137649_01";
  const myst = FALLBACK_MISSIONS.vp_mysteries[caseId];
  m2UnlockedClues = new Set();
  if (feed) {{
    feed.textContent = "";
    const welcome = document.createElement("div");
    welcome.className = "msg-pat";
    welcome.textContent = "🧑 Paciente: " + (myst ? myst.opening : "Olá, doutor(a)! Pode começar a anamnese.");
    feed.appendChild(welcome);
  }}
  if (myst) scanReplyForClues(caseId, myst.opening);
  if (qBtns) {{
    qBtns.textContent = "";
    (FALLBACK_MISSIONS.vp_presets[caseId] || []).forEach((p) => {{
      const b = document.createElement("button");
      b.type = "button";
      b.className = "quest-step-btn";
      b.style.padding = "4.5px 8px";
      b.style.fontSize = "9.8px";
      b.textContent = p.btn;
      b.title = p.q;
      b.onclick = () => askPatientQuestion(p.q, p, b);
      qBtns.appendChild(b);
    }});
  }}
}}

/* -------- Main 12-Step Linear Deck Controller + 10-Min Stopwatch -------- */
(function () {{
  const deck = document.getElementById("deck");
  const slides = Array.from(document.querySelectorAll(".slide"));
  const totalSlides = slides.length;
  const progressBar = document.getElementById("progress-bar");
  const hudCounter = document.getElementById("hud-counter");
  const hudPhase = document.getElementById("hud-phase");
  const btnTimer = document.getElementById("btn-timer");
  const overview = document.getElementById("overview");
  const ovGrid = document.getElementById("ov-grid");
  const jumpBox = document.getElementById("jump-indicator");
  const notesDrawer = document.getElementById("notes-drawer");
  const notesText = document.getElementById("notes-text");

  let current = 0;
  let currentClick = 0;
  let jumpBuffer = "";
  let jumpTimer = null;

  /* 10-minute presentation stopwatch */
  let timerRunning = false;
  let elapsedSec = 0;
  let timerInterval = null;
  function renderTimer() {{
    const m = String(Math.floor(elapsedSec / 60)).padStart(2, "0");
    const s = String(elapsedSec % 60).padStart(2, "0");
    btnTimer.textContent = `⏱ ${{m}}:${{s}} ${{timerRunning ? "⏸" : "▶"}}`;
    if (elapsedSec >= 570) {{
      btnTimer.style.color = "#FCA5A5";
      btnTimer.style.borderColor = "#EF4444";
    }} else if (elapsedSec >= 480) {{
      btnTimer.style.color = "#FCD34D";
      btnTimer.style.borderColor = "#F59E0B";
    }} else {{
      btnTimer.style.color = "#6EE7B7";
      btnTimer.style.borderColor = "rgba(52,211,153,0.4)";
    }}
  }}
  btnTimer.addEventListener("click", (e) => {{
    e.stopPropagation();
    timerRunning = !timerRunning;
    if (timerRunning) {{
      timerInterval = setInterval(() => {{ elapsedSec++; renderTimer(); }}, 1000);
    }} else {{
      clearInterval(timerInterval);
    }}
    renderTimer();
  }});
  btnTimer.addEventListener("dblclick", (e) => {{
    e.stopPropagation();
    clearInterval(timerInterval);
    timerRunning = false;
    elapsedSec = 0;
    renderTimer();
  }});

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
      const duration = 950;
      const start = performance.now();
      function tick(now) {{
        const p = Math.min(1, (now - start) / duration);
        const eased = p === 1 ? 1 : 1 - Math.pow(2, -10 * p);
        el.textContent = (to * eased).toFixed(decimals) + suffix;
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
    setTimeout(() => animateBarsIn(activeSlide), 120);
    runCountUps(activeSlide);

    progressBar.style.width = `${{((current + 1) / totalSlides) * 100}}%`;
    hudCounter.textContent = `${{current + 1}} / ${{totalSlides}}`;
    hudPhase.textContent = activeSlide.getAttribute("data-phase") || "";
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
      item.innerHTML = `<div class="ov-num">PASSO ${{i + 1}} · ${{s.getAttribute("data-phase") || ""}}</div><div class="ov-title">${{s.getAttribute("data-title") || ""}}</div><div class="ov-sub">${{s.getAttribute("data-sub") || ""}}</div>`;
      item.addEventListener("click", () => {{ overview.classList.remove("open"); goToSlide(i, true); }});
      ovGrid.appendChild(item);
    }});
  }}

  function toggleFullscreen() {{
    if (!document.fullscreenElement) document.documentElement.requestFullscreen?.().catch(() => {{}});
    else document.exitFullscreen?.().catch(() => {{}});
  }}

  syncEmbClickHook = (sep) => {{
    if (slides[current] && slides[current].querySelector("[data-trigger='emb-separate']")) {{
      currentClick = sep ? 1 : 0;
    }}
  }};

  window.addEventListener("beforeprint", () => {{
    document.querySelectorAll(".bar-fill[data-bar-w]").forEach((b) => (b.style.width = b.getAttribute("data-bar-w")));
    setEmbState(true);
    if (FALLBACK_MISSIONS.cases[currentM1Case]) renderMission1Result(FALLBACK_MISSIONS.cases[currentM1Case]);
  }});

  /* Initialize embedded Mission 1 & Mission 2 */
  loadMission1Case("PMC5137649_01", document.getElementById("m1-btn-1"));
  resetMission2Case();

  buildOverview();
  const hashNum = parseInt((location.hash || "").replace("#", ""), 10);
  goToSlide(Number.isFinite(hashNum) && hashNum >= 1 && hashNum <= totalSlides ? hashNum - 1 : 0, false);

  window.addEventListener("hashchange", () => {{
    const h = parseInt((location.hash || "").replace("#", ""), 10);
    if (Number.isFinite(h) && h >= 1 && h <= totalSlides && h - 1 !== current) {{
      goToSlide(h - 1, false);
    }}
  }});

  document.getElementById("btn-next").addEventListener("click", (e) => {{ e.stopPropagation(); next(); }});
  document.getElementById("btn-prev").addEventListener("click", (e) => {{ e.stopPropagation(); prev(); }});
  document.getElementById("btn-ov").addEventListener("click", (e) => {{ e.stopPropagation(); overview.classList.toggle("open"); }});
  document.getElementById("btn-notes").addEventListener("click", (e) => {{ e.stopPropagation(); notesDrawer.classList.toggle("open"); }});
  document.getElementById("btn-fs").addEventListener("click", (e) => {{ e.stopPropagation(); toggleFullscreen(); }});
  document.getElementById("btn-ov-close").addEventListener("click", () => overview.classList.remove("open"));

  deck.addEventListener("click", (e) => {{
    if (overview.classList.contains("open")) return;
    if (slides[current].getAttribute("data-interactive") === "true") return;
    next();
  }});

  window.addEventListener("keydown", (e) => {{
    const tag = (e.target && e.target.tagName) ? e.target.tagName.toUpperCase() : "";
    if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") {{
      if (e.key === "Escape") e.target.blur();
      return;
    }}
    if (e.key === "o" || e.key === "O") {{ e.preventDefault(); overview.classList.toggle("open"); return; }}
    if (e.key === "n" || e.key === "N") {{ e.preventDefault(); notesDrawer.classList.toggle("open"); return; }}
    if (e.key === "Escape" && overview.classList.contains("open")) {{ overview.classList.remove("open"); return; }}
    if (overview.classList.contains("open")) return;
    if (e.key === "f" || e.key === "F") {{ e.preventDefault(); toggleFullscreen(); return; }}
    if (["ArrowRight", " ", "PageDown", "ArrowDown"].includes(e.key)) {{ e.preventDefault(); next(); }}
    else if (["ArrowLeft", "PageUp", "ArrowUp", "Backspace"].includes(e.key)) {{ e.preventDefault(); prev(); }}
    else if (/^[0-9]$/.test(e.key)) {{
      jumpBuffer += e.key;
      jumpBox.textContent = `Ir para passo: ${{jumpBuffer}}`;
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
    print(f"  -> Apresentação Linear de 10 min (13 slides) salva em {out_path}")
    return out_path
