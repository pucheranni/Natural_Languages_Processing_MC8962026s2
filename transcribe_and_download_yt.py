import subprocess
import re
from pathlib import Path

YT_MD_DIR = Path(r"C:\Users\gusta\Desktop\Instituto de Computação\MC896 - NLP\knowledge_base\03_youtube_aulas_e_transcricoes")
SUBS_TMP_DIR = YT_MD_DIR / "vtt_subs"
VIDEOS_DIR = YT_MD_DIR / "videos_mp4"
SUBS_TMP_DIR.mkdir(parents=True, exist_ok=True)
VIDEOS_DIR.mkdir(parents=True, exist_ok=True)


def parse_vtt_to_markdown(vtt_path: Path) -> str:
    raw = vtt_path.read_text(encoding="utf-8", errors="replace")
    lines = raw.splitlines()
    out = []
    seen = set()
    current_ts = "00:00"

    for line in lines:
        ts_match = re.match(r"^(\d{2}:\d{2}:\d{2}\.\d{3})\s+-->", line)
        if ts_match:
            current_ts = ts_match.group(1)[:8]
            continue
        if (
            not line.strip()
            or line.startswith("WEBVTT")
            or line.startswith("Kind:")
            or line.startswith("Language:")
            or "-->" in line
        ):
            continue
        clean = re.sub(r"<[^>]+>", "", line).strip()
        if clean and clean not in seen:
            seen.add(clean)
            out.append(f"- `[{current_ts}]` {clean}")
    return "\n".join(out)


def main():
    md_files = sorted([f for f in YT_MD_DIR.glob("*.md") if f.name != "00_INDICE_VIDEOS_YOUTUBE.md"])
    urls = []

    for md_file in md_files:
        text = md_file.read_text(encoding="utf-8")
        m = re.search(r"Video ID:\*\*\s*`([A-Za-z0-9_-]+)`", text)
        if not m:
            continue
        vid = m.group(1)
        url = f"https://www.youtube.com/watch?v={vid}"
        urls.append(url)

        print(f"[yt-dlp] Baixando legenda automática PT-BR de {vid} ({md_file.name})...")
        subprocess.run(
            [
                "yt-dlp",
                "--js-runtimes",
                "node",
                "--sleep-subtitles",
                "15",
                "--sleep-requests",
                "2",
                "--retries",
                "5",
                "--retry-sleep",
                "http:exp=5:60",
                "--write-auto-sub",
                "--sub-lang",
                "pt,pt-BR,en",
                "--skip-download",
                "-o",
                str(SUBS_TMP_DIR / f"{vid}.%(ext)s"),
                url,
            ],
            check=False,
            capture_output=True,
        )

        vtt_candidates = list(SUBS_TMP_DIR.glob(f"{vid}*.vtt"))
        if vtt_candidates:
            transcript_md = parse_vtt_to_markdown(vtt_candidates[0])
            if transcript_md:
                updated = re.sub(
                    r"## Transcrição / Legendas Extraídas[\s\S]*$",
                    f"## Transcrição Completa da Aula (Extraída via yt-dlp)\n\n{transcript_md}\n",
                    text,
                )
                md_file.write_text(updated, encoding="utf-8")
                print(f" -> Transcrição salva em {md_file.name} ({len(transcript_md)} bytes)")

    # Generate 1-click MP4 batch downloader for all 15 lectures
    url_str = " ".join(urls)
    bat_lines = [
        "@echo off",
        "title MC896 NLP - Download Completo das Videoaulas (Prof. Andre Santanche)",
        'set "OUT_DIR=%~dp003_youtube_aulas_e_transcricoes\\videos_mp4"',
        'if not exist "%OUT_DIR%" mkdir "%OUT_DIR%"',
        f'set "URLS={url_str}"',
        "echo [1/2] Baixando todas as 15 videoaulas de MC896 NLP 2026.2 em MP4 (pulando as ja baixadas)...",
        'yt-dlp --js-runtimes node --ignore-errors --no-overwrites --sleep-requests 1 -f "bestvideo[height<=720][ext=mp4]+bestaudio[ext=m4a]/best[ext=mp4]/best" -o "%OUT_DIR%\\%%(upload_date)s_%%(title)s.%%(ext)s" %URLS%',
        "echo.",
        "echo [2/2] Baixando legendas automaticas PT com pausa anti-429 (pulando as ja baixadas)...",
        'yt-dlp --js-runtimes node --ignore-errors --no-overwrites --skip-download --write-auto-sub --sub-lang pt --sleep-subtitles 15 --sleep-requests 2 --retries 5 --retry-sleep "http:exp=5:60" -o "%OUT_DIR%\\%%(upload_date)s_%%(title)s.%%(ext)s" %URLS%',
        "echo Concluido!",
        "pause",
    ]
    with open(YT_MD_DIR.parent / "download_videoaulas_mp4.bat", "w", encoding="ascii", newline="\r\n") as f:
        f.write("\n".join(bat_lines) + "\n")
    print("Script download_videoaulas_mp4.bat criado com sucesso!")


if __name__ == "__main__":
    main()
