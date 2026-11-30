"""
api_server.py — Backend FastAPI Híbrido do Projeto 3 (MC896 PLN 2026.2 — IC-UNICAMP).
Conecta automaticamente:
- Ollama Local (auto-detecta e auto-inicia `ollama serve` se offline + descobre modelos instalados via `/api/tags`)
- DuckDB com todos os 98.641 casos do MultiCaRe (busca instantânea + extração de subgrafo on-the-fly)
- Encoders Biomédicos (CPU 12-core estável, liberando 100% da GPU RTX 2060 para os Decoders 7B–9B do Ollama)
- Serve estaticamente o Workbench Web (`/`, `/cytoscape.min.js`, `/images/*`) e os Slides UNICAMP (`/slides/*`) sem 404.
"""

import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import List, Optional

# Garante que PyTorch (BioNER / PubMedBERT / LoRA) rode estável em CPU multi-core,
# deixando 100% da VRAM da GPU dedicada ao servidor Ollama local (7B–9B).
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")

import duckdb
import httpx
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

PROJ3_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = PROJ3_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from project3.src.breaking_sentences_llm import build_breaking_prompt, parse_json_array_from_llm
from project3.src.clinical_graphrag_engine import ClinicalGraphRAGEngine

OLLAMA_BASE_URL = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434").rstrip("/")
PREFERRED_MODEL_ORDER = [
    "qwen2.5-coder:7b",
    "deepseek-r1-8b:latest",
    "qwen35-estavel-gpu12:latest",
    "qwen35-estavel-cpu:latest",
    "qwen-fable:latest",
    "qwen35-9b-uncensored-long:latest",
]

app = FastAPI(
    title="ClinicalExtractorinator 3.0 — Neuro-Symbolic KG & Clinical GraphRAG (IC-UNICAMP)",
    version="3.1.0",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

_ENGINE: Optional[ClinicalGraphRAGEngine] = None


def _query_ollama_models(timeout: float = 1.5) -> tuple[bool, List[str]]:
    """Consults Ollama /api/tags and returns (is_online, sorted_model_names)."""
    try:
        r = httpx.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=timeout)
        if r.status_code == 200:
            raw_models = [m.get("name", "") for m in r.json().get("models", []) if m.get("name")]
            ordered: List[str] = []
            for pref in PREFERRED_MODEL_ORDER:
                if pref in raw_models:
                    ordered.append(pref)
            for m in raw_models:
                if m not in ordered:
                    ordered.append(m)
            return True, ordered
    except Exception:
        pass
    return False, []


def ensure_ollama_running(auto_start: bool = True) -> tuple[bool, List[str]]:
    """Checks Ollama availability and optionally auto-starts `ollama serve` in background."""
    online, models = _query_ollama_models(timeout=1.2)
    if online or not auto_start:
        return online, models

    # Try locating ollama executable on Windows or PATH
    candidates = [
        shutil.which("ollama"),
        str(Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "Ollama" / "ollama.exe"),
    ]
    ollama_bin = next((c for c in candidates if c and Path(c).exists()), None)
    if not ollama_bin:
        return False, []

    try:
        creationflags = 0
        if os.name == "nt":
            creationflags = subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP
        subprocess.Popen(
            [ollama_bin, "serve"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=creationflags,
        )
        for _ in range(10):
            time.sleep(0.5)
            online, models = _query_ollama_models(timeout=1.0)
            if online:
                return True, models
    except Exception:
        pass
    return False, []


def _pick_default_model(models: List[str], preferred: str = "qwen2.5-coder:7b") -> str:
    if preferred in models:
        return preferred
    return models[0] if models else preferred


def get_engine() -> ClinicalGraphRAGEngine:
    global _ENGINE
    if _ENGINE is None:
        _ENGINE = ClinicalGraphRAGEngine()
    return _ENGINE


@app.on_event("startup")
def _startup_auto_ollama():
    online, models = ensure_ollama_running(auto_start=True)
    print(f"[Startup] Ollama online={online} | {len(models)} modelos locais disponíveis: {models[:5]}")


class ExtractRequest(BaseModel):
    case_id: str = "LIVE_CASE"
    clinical_text: str
    use_llm_breaking: bool = True
    llm_model: str = "qwen2.5-coder:7b"
    llm_backend: str = "ollama"
    api_key: Optional[str] = None


class DiagnosisRequest(BaseModel):
    clinical_text: str
    mode: str = "graphrag"
    llm_model: str = "qwen2.5-coder:7b"
    llm_backend: str = "ollama"
    use_llm_explanation: bool = True


class VirtualPatientRequest(BaseModel):
    case_id: str
    student_question: str
    grounded_guardrail: bool = True
    llm_model: str = "qwen2.5-coder:7b"
    llm_backend: str = "ollama"
    live_interactive: bool = True


class BreakingRequest(BaseModel):
    sentence: str
    strategy: str = "few_shot"
    llm_model: str = "qwen2.5-coder:7b"
    llm_backend: str = "ollama"
    api_key: Optional[str] = None


@app.get("/api/health")
def health_check():
    db_ok = (PROJ3_DIR / "data" / "raw" / "clinical_cases.duckdb").exists()
    bench_path = PROJ3_DIR / "data" / "processed" / "master_p3_benchmark_results.json"
    ollama_online, live_models = ensure_ollama_running(auto_start=False)
    models = live_models if live_models else PREFERRED_MODEL_ORDER[:4]
    return {
        "status": "ok",
        "ollama_online": ollama_online,
        "ollama_url": OLLAMA_BASE_URL,
        "duckdb_98k_ready": db_ok,
        "benchmarks_ready": bench_path.exists(),
        "available_local_models": models,
        "recommended_models": {
            "breaking_sentences": _pick_default_model(models, "qwen2.5-coder:7b"),
            "graphrag": _pick_default_model(models, "qwen2.5-coder:7b"),
            "virtual_patient": _pick_default_model(models, "qwen2.5-coder:7b"),
        },
    }


@app.post("/api/ollama/start")
def start_ollama_endpoint():
    """Explicit endpoint allowing the UI to auto-boot Ollama on demand."""
    online, models = ensure_ollama_running(auto_start=True)
    return {"ollama_online": online, "available_local_models": models}


@app.post("/api/warmup")
def warmup_classroom_demo(llm_model: str = "qwen2.5-coder:7b"):
    """Pre-loads the Neuro-Symbolic Engine in RAM and pins the 7B Ollama model in GPU VRAM (keep_alive=45m)."""
    t0 = time.time()
    online, models = ensure_ollama_running(auto_start=True)
    eng = get_engine()
    chosen_model = _pick_default_model(models, llm_model)
    vram_warmed = False
    if online and chosen_model:
        try:
            r = httpx.post(
                f"{OLLAMA_BASE_URL}/api/generate",
                json={
                    "model": chosen_model,
                    "prompt": "Responda apenas OK.",
                    "stream": False,
                    "keep_alive": "45m",
                    "options": {"num_predict": 4, "temperature": 0.0},
                },
                timeout=45.0,
            )
            vram_warmed = r.status_code == 200
        except Exception:
            vram_warmed = False
    return {
        "status": "ready",
        "ollama_online": online,
        "warmed_model": chosen_model,
        "vram_warmed": vram_warmed,
        "cohort_cases_loaded": int(len(eng.cohort_df)),
        "elapsed_sec": round(time.time() - t0, 2),
    }


@app.get("/api/search_98k")
def search_98k(q: str, specialty: str = "", limit: int = 12):
    eng = get_engine()
    return {"query": q, "results": eng.search_full_98k_duckdb(q, specialty=specialty, limit=limit)}


@app.get("/api/case/{case_id}")
def get_any_case_on_the_fly(case_id: str):
    """Fetches any of the 98,641 MultiCaRe cases or 78 Cabot cases and extracts its live 2-Layer KG on the fly."""
    eng = get_engine()
    sub = eng.cohort_df[eng.cohort_df["case_id"].astype(str) == case_id]
    if not sub.empty:
        row = sub.iloc[0].fillna("").to_dict()
    else:
        db_path = PROJ3_DIR / "data" / "raw" / "clinical_cases.duckdb"
        if not db_path.exists():
            raise HTTPException(status_code=404, detail="DuckDB não encontrado.")
        con = duckdb.connect(str(db_path), read_only=True)
        try:
            df_q = con.execute("SELECT * FROM cases_enriched WHERE case_id = ? LIMIT 1", [case_id]).df()
        finally:
            con.close()
        if df_q.empty:
            raise HTTPException(status_code=404, detail=f"Caso {case_id} não encontrado.")
        row = df_q.iloc[0].fillna("").to_dict()

    nodes, edges = eng.kg_pipeline.extract_case_kg(
        case_id=case_id,
        text=str(row["case_text"]),
        age=str(row.get("age", "")),
        gender=str(row.get("gender", "")),
        use_llm_breaking=False,
    )
    return {"case": row, "nodes": nodes, "edges": edges}


@app.post("/api/extract_kg")
def extract_live_kg(req: ExtractRequest):
    if req.use_llm_breaking and req.llm_backend == "ollama":
        ensure_ollama_running(auto_start=True)
    eng = get_engine()
    nodes, edges = eng.kg_pipeline.extract_case_kg(
        case_id=req.case_id,
        text=req.clinical_text,
        use_llm_breaking=req.use_llm_breaking,
        llm_model=req.llm_model,
        llm_backend=req.llm_backend,
    )
    return {"case_id": req.case_id, "nodes": nodes, "edges": edges}


@app.post("/api/breaking_sentence")
def live_breaking_sentence(req: BreakingRequest):
    if req.llm_backend == "ollama":
        online, models = ensure_ollama_running(auto_start=True)
        if not online:
            raise HTTPException(status_code=503, detail="Servidor Ollama local indisponível em 127.0.0.1:11434.")
        if models and req.llm_model not in models:
            req.llm_model = _pick_default_model(models, "qwen2.5-coder:7b")

    eng = get_engine()
    prompt = build_breaking_prompt(req.sentence, strategy=req.strategy)
    gen = eng.llm.generate(
        prompt,
        model=req.llm_model,
        backend=req.llm_backend,
        temperature=0.0,
        max_tokens=750,
        api_key=req.api_key,
        use_cache=True,
    )
    atomic = parse_json_array_from_llm(gen["response"])
    return {
        "sentence": req.sentence,
        "strategy": req.strategy,
        "model": req.llm_model,
        "latency_sec": gen["latency_sec"],
        "think_trace": gen.get("think_trace", ""),
        "atomic_facts": atomic,
        "raw_response": gen["response"],
    }


@app.post("/api/differential_diagnosis")
def differential_diagnosis(req: DiagnosisRequest):
    if req.use_llm_explanation and req.llm_backend == "ollama":
        ensure_ollama_running(auto_start=True)
    eng = get_engine()
    return eng.run_differential_diagnosis(
        req.clinical_text,
        mode=req.mode,
        llm_model=req.llm_model,
        llm_backend=req.llm_backend,
        use_llm_explanation=req.use_llm_explanation,
    )


@app.post("/api/virtual_patient")
def virtual_patient_chat(req: VirtualPatientRequest):
    if req.llm_backend == "ollama":
        ensure_ollama_running(auto_start=True)
    eng = get_engine()
    return eng.chat_virtual_patient(
        case_id=req.case_id,
        student_question=req.student_question,
        grounded_guardrail=req.grounded_guardrail,
        llm_model=req.llm_model,
        llm_backend=req.llm_backend,
        live_interactive=req.live_interactive,
    )


webapp_dir = PROJ3_DIR / "assets" / "webapp"
slides_dir = PROJ3_DIR / "assets" / "slides"
images_dir = PROJ3_DIR / "assets" / "images"

if images_dir.exists():
    app.mount("/images", StaticFiles(directory=str(images_dir)), name="images")
if slides_dir.exists():
    app.mount("/slides", StaticFiles(directory=str(slides_dir)), name="slides")


@app.get("/cytoscape.min.js")
def serve_cytoscape_root():
    """Serves cytoscape.min.js at root so index.html served at '/' never hits 404."""
    cyto_path = webapp_dir / "cytoscape.min.js"
    if cyto_path.exists():
        return FileResponse(str(cyto_path), media_type="application/javascript")
    raise HTTPException(status_code=404, detail="cytoscape.min.js não encontrado.")


@app.get("/favicon.ico")
def serve_favicon():
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64">'
        '<rect width="64" height="64" rx="14" fill="#CC0000"/>'
        '<text x="50%" y="54%" dominant-baseline="middle" text-anchor="middle" '
        'font-family="Arial,sans-serif" font-weight="800" font-size="28" fill="#FFFFFF">P3</text>'
        '</svg>'
    )
    return Response(content=svg, media_type="image/svg+xml")


@app.get("/")
def serve_workbench():
    idx = webapp_dir / "index.html"
    if idx.exists():
        return FileResponse(str(idx))
    return {"message": "Workbench HTML ainda sendo gerado."}


if webapp_dir.exists():
    app.mount("/webapp", StaticFiles(directory=str(webapp_dir)), name="webapp")
