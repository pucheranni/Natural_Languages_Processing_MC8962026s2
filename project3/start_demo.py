"""
start_demo.py — Inicializador 1-Clique da Campanha de Apresentação (10 min · IC-UNICAMP · MC896).
O que faz automaticamente antes de abrir o navegador na sala de aula:
1. Verifica se o servidor Ollama local (127.0.0.1:11434) está rodando; se não estiver, inicia em background.
2. Pré-carrega o modelo `qwen2.5-coder:7b` na VRAM da GPU (`keep_alive=45m`) para resposta instantânea (~1–2s) na conversa ao vivo.
3. Pré-carrega o motor Neuro-Simbólico (`ClinicalGraphRAGEngine`: BioNER, PubMedBERT, LoRA, 334 KGs e HybridRAG) na RAM.
4. Sobe o backend FastAPI e abre diretamente o Palco Único Linear de 10 minutos no navegador.
"""

import os
import socket
import sys
import threading
import time
import webbrowser
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")

PROJ3_DIR = Path(__file__).resolve().parent
REPO_ROOT = PROJ3_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import httpx
import uvicorn
from project3.src.api_server import (
    OLLAMA_BASE_URL,
    _pick_default_model,
    app,
    ensure_ollama_running,
    get_engine,
)


def _find_free_port(preferred: int = 8000) -> int:
    for port in range(preferred, preferred + 20):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("127.0.0.1", port))
                return port
            except OSError:
                continue
    return preferred


def _open_campaign_when_ready(port: int, open_workbench_also: bool = False):
    url_slides = f"http://127.0.0.1:{port}/slides/apresentacao_p3_storytelling.html#1"
    for _ in range(30):
        try:
            r = httpx.get(f"http://127.0.0.1:{port}/api/health", timeout=1.0)
            if r.status_code == 200:
                break
        except Exception:
            time.sleep(0.3)
    webbrowser.open(url_slides)
    if open_workbench_also:
        time.sleep(0.4)
        webbrowser.open(f"http://127.0.0.1:{port}/")


def main():
    print("=" * 76)
    print("  ClinicalExtractorinator 3.0 — MODO APRESENTACAO EM SALA (10 MIN)")
    print("  IC-UNICAMP · MC896 Processamento de Linguas Naturais · 2026.2")
    print("=" * 76)

    print("\n[1/4] Verificando / iniciando servidor Ollama local (127.0.0.1:11434)...")
    online, models = ensure_ollama_running(auto_start=True)
    chosen_model = _pick_default_model(models, "qwen2.5-coder:7b")
    if online:
        print(f"      -> Ollama ONLINE ({len(models)} modelos). Modelo ativo: {chosen_model}")
    else:
        print("      -> [AVISO] Ollama offline; a apresentacao usara os fallbacks instantaneos embutidos.")

    if online and chosen_model and "--skip-warmup" not in sys.argv:
        print(f"\n[2/4] Aquecendo '{chosen_model}' na VRAM da GPU (keep_alive=45m, zero lag ao vivo)...")
        t_gpu = time.time()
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
                timeout=60.0,
            )
            if r.status_code == 200:
                print(f"      -> GPU aquecida e modelo fixado na VRAM em {time.time() - t_gpu:.1f}s!")
            else:
                print(f"      -> [AVISO] Resposta HTTP {r.status_code} no warm-up do Ollama.")
        except Exception as exc:
            print(f"      -> [AVISO] Nao foi possivel pre-aquecer VRAM ({exc}).")
    else:
        print("\n[2/4] Warm-up de GPU ignorado.")

    if "--skip-warmup" not in sys.argv:
        print("\n[3/4] Carregando motor Neuro-Simbolico (BioNER + PubMedBERT + LoRA + 334 KGs) na RAM...")
        t_eng = time.time()
        eng = get_engine()
        print(f"      -> Motor pronto em {time.time() - t_eng:.1f}s ({len(eng.cohort_df)} casos indexados)!")
    else:
        print("\n[3/4] Pre-carga do motor ignorada.")

    port = _find_free_port(8000)
    print(f"\n[4/4] Tudo pronto! Subindo servidor em http://127.0.0.1:{port}")
    print(f"      Palco Unico (10 min): http://127.0.0.1:{port}/slides/apresentacao_p3_storytelling.html#1")
    print(f"      Workbench Completo:   http://127.0.0.1:{port}/")
    print("      (Pressione F no navegador para Tela Cheia · Ctrl+C aqui para encerrar)\n")

    if "--no-browser" not in sys.argv:
        open_both = "--both-tabs" in sys.argv
        threading.Thread(target=_open_campaign_when_ready, args=(port, open_both), daemon=True).start()

    uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning")


if __name__ == "__main__":
    main()
