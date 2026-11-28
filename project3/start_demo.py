"""
start_demo.py — Inicializador 1-Clique da Demonstração Ao Vivo do Projeto 3 (IC-UNICAMP · MC896).
O que faz automaticamente:
1. Verifica se o servidor Ollama local (127.0.0.1:11434) está rodando; se não estiver, inicia em background.
2. Lista todos os modelos locais instalados no Ollama.
3. Escolhe automaticamente uma porta livre (8000, ou 8001..8010 se a 8000 já estiver ocupada).
4. Sobe o backend FastAPI (`project3.src.api_server:app`) e abre o Workbench + Keynote UNICAMP no navegador.
"""

import os
import socket
import sys
import threading
import time
import webbrowser
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")

PROJ3_DIR = Path(__file__).resolve().parent
REPO_ROOT = PROJ3_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import uvicorn
from project3.src.api_server import app, ensure_ollama_running


def _find_free_port(preferred: int = 8000) -> int:
    for port in range(preferred, preferred + 20):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("127.0.0.1", port))
                return port
            except OSError:
                continue
    return preferred


def _open_tabs_when_ready(port: int):
    time.sleep(1.8)
    webbrowser.open(f"http://127.0.0.1:{port}/")
    time.sleep(0.5)
    webbrowser.open(f"http://127.0.0.1:{port}/slides/apresentacao_p3_storytelling.html")


def main():
    print("=" * 72)
    print(" ClinicalExtractorinator 3.0 — IC-UNICAMP · MC896 PLN 2026.2")
    print("=" * 72)
    print("[1/3] Verificando / auto-iniciando Ollama local...")
    online, models = ensure_ollama_running(auto_start=True)
    if online:
        print(f"      Ollama ONLINE com {len(models)} modelos locais:")
        for m in models[:6]:
            print(f"        - {m}")
    else:
        print("      [AVISO] Ollama não encontrado no sistema; GraphRAG e DuckDB seguem operando.")

    port = _find_free_port(8000)
    if port != 8000:
        print(f"      [INFO] Porta 8000 já está em uso — usando automaticamente http://127.0.0.1:{port}")

    print(f"[2/3] Abrindo Workbench + Slides UNICAMP no navegador em http://127.0.0.1:{port} ...")
    if "--no-browser" not in sys.argv:
        threading.Thread(target=_open_tabs_when_ready, args=(port,), daemon=True).start()

    print(f"[3/3] Iniciando servidor FastAPI na porta {port} (Ctrl+C para encerrar)...")
    uvicorn.run(app, host="127.0.0.1", port=port, log_level="info")


if __name__ == "__main__":
    main()
