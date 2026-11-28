@echo off
title MC896 NLP - Download Completo das Videoaulas (Prof. Andre Santanche)
set "OUT_DIR=%~dp003_youtube_aulas_e_transcricoes\videos_mp4"
if not exist "%OUT_DIR%" mkdir "%OUT_DIR%"
set "URLS=https://www.youtube.com/watch?v=ssHTV73Jg1M https://www.youtube.com/watch?v=HEXEUNa9RpI https://www.youtube.com/watch?v=NKEpNpdzf1c https://www.youtube.com/watch?v=xUvwyJbSwPA https://www.youtube.com/watch?v=S41GwpTgNh8 https://www.youtube.com/watch?v=zvhRM8IHYts https://www.youtube.com/watch?v=lKWv2OmgSlw https://www.youtube.com/watch?v=Zn7gIE760AQ https://www.youtube.com/watch?v=nK_4rPjC7mE https://www.youtube.com/watch?v=9FcdrwjBoXA https://www.youtube.com/watch?v=uMgAp80JzqA https://www.youtube.com/watch?v=ezTeU8kLyRE https://www.youtube.com/watch?v=OHs6aPgFA5U https://www.youtube.com/watch?v=e7EKQv4OkS8 https://www.youtube.com/watch?v=fkzdGvlme1w"
echo [1/2] Baixando todas as 15 videoaulas de MC896 NLP 2026.2 em MP4 (pulando as ja baixadas)...
yt-dlp --js-runtimes node --ignore-errors --no-overwrites --sleep-requests 1 -f "bestvideo[height<=720][ext=mp4]+bestaudio[ext=m4a]/best[ext=mp4]/best" -o "%OUT_DIR%\%%(upload_date)s_%%(title)s.%%(ext)s" %URLS%
echo.
echo [2/2] Baixando legendas automaticas PT com pausa anti-429 (pulando as ja baixadas)...
yt-dlp --js-runtimes node --ignore-errors --no-overwrites --skip-download --write-auto-sub --sub-lang pt --sleep-subtitles 15 --sleep-requests 2 --retries 5 --retry-sleep "http:exp=5:60" -o "%OUT_DIR%\%%(upload_date)s_%%(title)s.%%(ext)s" %URLS%
echo Concluido!
pause
