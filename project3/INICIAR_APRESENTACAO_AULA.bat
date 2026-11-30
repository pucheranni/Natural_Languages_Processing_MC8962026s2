@echo off
chcp 65001 >nul
title ClinicalExtractorinator 3.0 - Apresentacao MC896 IC-UNICAMP (10 min)
cd /d "%~dp0\.."

echo ============================================================================
echo   PREPARANDO APRESENTACAO AO VIVO (10 MIN) - IC-UNICAMP / MC896
echo   Subindo Ollama + Aquecendo GPU + Carregando Grafo + Abrindo Palco Unico
echo ============================================================================
echo.

if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" -u "project3\start_demo.py" %*
) else (
    python -u "project3\start_demo.py" %*
)

if %ERRORLEVEL% neq 0 (
    echo.
    echo [ERRO] O servidor encerrou com codigo %ERRORLEVEL%. Verifique as mensagens acima.
    pause
)
