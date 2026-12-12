# clipper-studio

An automated, local-first video clipping pipeline for turning long-form podcasts and horizontal videos into vertical 9:16 YouTube Shorts. Combines `yt-dlp` ingestion, `faster-whisper` transcription, FFmpeg audio/video processing, DaVinci Resolve Studio 21 timeline automation, and YouTube Data API v3 publishing—exposed both as a CLI script and an MCP server.

## Architecture

```mermaid
flowchart LR
    A[Podcast / Video URL] -->|yt-dlp| B[Raw MP4 Ingestion]
    B -->|faster-whisper| C[Word-Level Transcript & SRT/ASS]
    C -->|SceneDetect + FFmpeg| D[Vertical 9:16 Clip + -14 LUFS Audio]
    D -->|DaVinci Resolve Studio 21| E[Timeline, Framing & Fusion Captions]
    E -->|YouTube Data API v3| F[Published YouTube Short]
```

## Prerequisites

- **Python 3.10+**
- **FFmpeg & FFprobe** (on `PATH`, or configured via `FFMPEG_PATH` / `FFPROBE_PATH`)
- **yt-dlp** (on `PATH`, or configured via `YTDLP_PATH`)
- **DaVinci Resolve Studio 21** with **External Scripting** enabled (*Preferences → System → General → External scripting using → Local*)
- **Google Cloud Project** with **YouTube Data API v3** enabled and an OAuth 2.0 Desktop `client_secret.json`

## Installation

1. Clone the repository and create a virtual environment:
   ```bash
   git clone https://github.com/<your-username>/clipper-studio.git
   cd clipper-studio
   python -m venv .venv
   # Windows:
   .venv\Scripts\activate
   # macOS/Linux:
   source .venv/bin/activate
   ```

2. Install Python dependencies:
   ```bash
   pip install -r requirements.txt
   ```

3. Configure environment variables:
   ```bash
   cp .env.example .env
   ```
   Edit `.env` to match your local paths if needed.

4. Add your YouTube OAuth credentials:
   - Place your Google Cloud OAuth `client_secret.json` inside `credentials/client_secret.json`.
   - On first upload, a browser window will prompt for OAuth consent and save `credentials/token.json` (both are git-ignored).

## Usage

### 1. Automated Shorts Pipeline (DaVinci Resolve Studio 21)
Open a project in DaVinci Resolve Studio 21, then run:
```bash
python auto_shorts_studio.py ./horizontal_clips/default --limit 3
```
Use `--no-render` to build timelines without starting the render queue:
```bash
python auto_shorts_studio.py ./horizontal_clips/default --no-render
```

### 2. MCP Server (`clipper_mcp.py`)
Run the FastMCP server to expose ingestion, transcription, clipping, Resolve rescue, and YouTube upload tools to your AI coding agent:
```bash
python clipper_mcp.py
```

## License

MIT — see [LICENSE](LICENSE).
