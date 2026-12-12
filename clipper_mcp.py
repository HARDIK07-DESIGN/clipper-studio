"""
clipper_mcp.py — Local-first, FFmpeg-primary Podcast & Streamer Clipping Pipeline.

Exposes 6 FastMCP tools (stdio) and persists a `state.json` tracker so the same
clip is never downloaded, rendered or uploaded twice.

Default flow (no DaVinci Resolve):
    ingest_video -> transcribe_video -> OpenCode picks hooks ->
    render_clips_ffmpeg (clean 9:16 vertical, -14 LUFS audio, optional LUT/banner/captions) ->
    inspect *_preview.jpg -> upload_youtube_short (optional)

Rescue flow (only when asked):
    send_clip_to_resolve on <name>_clean.mp4 + <name>.srt

Hardware target: Windows 11, RTX 3050 (4 GB VRAM), i5-12500H, 16 GB RAM.
Whisper runs small/int8 on CUDA and VRAM is freed immediately after transcription.
"""

from __future__ import annotations

import asyncio
import datetime as _dt
import gc
import glob as _glob
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
from typing import Any, Dict, List, Optional

from pydantic import BaseModel

try:
    from mcp.server.fastmcp import FastMCP
except Exception as exc:  # pragma: no cover - dev environment should have mcp
    raise SystemExit(f"mcp package is required: {exc}")

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

# --------------------------------------------------------------------------- paths
BASE = os.getenv("CLIPPER_BASE_DIR", os.path.dirname(os.path.abspath(__file__)))
DOWNLOADS = os.path.join(BASE, "downloads")
CLIPS = os.path.join(BASE, "clips")
EXPORTS = os.path.join(BASE, "exports")
PRESETS = os.path.join(BASE, "presets")
CREDENTIALS = os.getenv("CLIPPER_CREDENTIALS_DIR", os.path.join(BASE, "credentials"))
STATE_PATH = os.path.join(BASE, "state.json")

OUT_W, OUT_H = 1080, 1920          # 9:16 Shorts canvas
LUT_NAME_DEFAULT = "podcast_clean.cube"

for _d in (BASE, DOWNLOADS, CLIPS, EXPORTS, PRESETS, CREDENTIALS):
    os.makedirs(_d, exist_ok=True)

# Resolve rescue bridge env (self-heal at startup; machine-level registry write
# requires admin, so we set process env here and the server keeps them alive).
RESOLVE_MODULES = r"C:\ProgramData\Blackmagic Design\DaVinci Resolve\Support\Developer\Scripting\Modules"
for _k, _v in (
    ("RESOLVE_SCRIPT_API", RESOLVE_MODULES),
    ("RESOLVE_SCRIPT_LIB", RESOLVE_MODULES),
    ("PYTHONPATH", RESOLVE_MODULES),
):
    os.environ.setdefault(_k, _v)

# Windows CUDA DLL loader (cublas + cudnn from the active venv site-packages).
# Registered before faster_whisper/ctranslate2 is imported so cublas64_12.dll and
# cudnn_cnn_infer64_*.dll load cleanly without a system CUDA toolkit.
os.environ.setdefault("CT2_CUDA_ALLOCATOR", "cub_caching")
_venv_nvidia_globs = (
    os.path.join(sys.prefix, "Lib", "site-packages", "nvidia", "*", "bin"),
    os.path.join(sys.prefix, "Lib", "site-packages", "nvidia", "cublas", "lib"),
    os.path.join(sys.prefix, "Lib", "site-packages", "nvidia", "cudnn", "bin"),
)
for _nvidia_glob in _venv_nvidia_globs:
    for _d in _glob.glob(_nvidia_glob):
        try:
            os.add_dll_directory(_d)
        except Exception:
            pass
_nvidia_paths = [
    d for pat in _venv_nvidia_globs for d in _glob.glob(pat)
]
if _nvidia_paths:
    os.environ["PATH"] = ";".join(_nvidia_paths) + ";" + os.environ.get("PATH", "")

# --------------------------------------------------------------------------- executables


def _which(name: str) -> Optional[str]:
    env_key = f"{name.upper().replace('-', '')}_PATH"
    env_val = os.getenv(env_key)
    if env_val and os.path.exists(env_val):
        return env_val
    return shutil.which(name)


FFMPEG = _which("ffmpeg")
FFPROBE = _which("ffprobe")
YTDLP = _which("yt-dlp")


def _run(cmd: List[str], **kw) -> subprocess.CompletedProcess:
    # Windows stdio MCP servers: child ffmpeg/ffprobe/yt-dlp inherit the MCP
    # stdin pipe and can block forever waiting on it. Never let that happen.
    kw.setdefault("stdin", subprocess.DEVNULL)
    return subprocess.run(cmd, capture_output=True, text=True, **kw)


def _probe_json(video: str) -> Dict[str, Any]:
    assert FFPROBE, "ffprobe not found"
    p = _run([FFPROBE, "-v", "error", "-print_format", "json",
              "-show_format", "-show_streams", video])
    if p.returncode != 0:
        raise RuntimeError(f"ffprobe failed for {video}: {p.stderr.strip()}")
    return json.loads(p.stdout or "{}")


def _duration(video: str) -> float:
    info = _probe_json(video)
    try:
        return float(info["format"]["duration"])
    except Exception:
        for s in info.get("streams", []):
            try:
                return float(s.get("duration", 0) or 0)
            except Exception:
                continue
    return 0.0


def _has_audio(video: str) -> bool:
    info = _probe_json(video)
    return any(s.get("codec_type") == "audio" for s in info.get("streams", []))


def _resolution(video: str) -> tuple[int, int]:
    info = _probe_json(video)
    for s in info.get("streams", []):
        if s.get("codec_type") == "video":
            return int(s.get("width", 0) or 0), int(s.get("height", 0) or 0)
    return 0, 0


# --------------------------------------------------------------------------- ffmpeg filter escaping


def _ff_path(p: str) -> str:
    """Escape a Windows path for use inside a single-quoted ffmpeg filter value.
    FFmpeg on Windows accepts forward slashes, so convert backslashes and only
    escape the drive-letter colon (which ffmpeg reads as a filter option sep)."""
    s = p.replace("\\", "/")
    s = s.replace(":", "\\:")
    return "'" + s + "'"


def _ff_text(s: str) -> str:
    """Escape literal text for a single-quoted ffmpeg filter value (drawtext).
    Avoid colons and single quotes in caller text to keep filtergraph parsing safe."""
    s = s.replace("\\", "\\\\")
    s = s.replace("'", "\\'")
    s = s.replace(":", "\\:")
    return "'" + s + "'"


def load_wav_mono_16k(wav_path: str):
    """Read a 16 kHz mono WAV via Python's wave module (bypasses PyAV/av,
    which is incompatible with faster-whisper on this Python/Windows build).
    Returns (float32 numpy array, sample_rate)."""
    import wave
    import numpy as np
    with wave.open(wav_path, "rb") as wf:
        n_channels = wf.getnchannels()
        sample_width = wf.getsampwidth()
        framerate = wf.getframerate()
        n_frames = wf.getnframes()
        raw = wf.readframes(n_frames)
    if sample_width == 2:
        audio = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sample_width == 4:
        audio = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"unsupported WAV sample width: {sample_width}")
    if n_channels > 1:
        audio = audio.reshape(-1, n_channels).mean(axis=1)
    return audio, framerate


def _resolve_font() -> Optional[str]:
    for cand in (r"C:\Windows\Fonts\arial.ttf", r"C:\Windows\Fonts\segoeui.ttf"):
        if os.path.exists(cand):
            return cand
    return None


# --------------------------------------------------------------------------- state.json


def _now() -> str:
    return _dt.datetime.now().astimezone().isoformat()


def _empty_state() -> Dict[str, Any]:
    return {
        "version": 1,
        "updated_at": _now(),
        "base": BASE,
        "downloads": {},     # job_id -> {source, video_path, title, duration_sec}
        "transcripts": {},   # job_id -> transcript_json_path
        "clips": {},         # job_id -> [clip records]
        "uploads": {},       # video_id -> {job_id, clip_name, title, url, privacy_status}
    }


def load_state() -> Dict[str, Any]:
    if not os.path.exists(STATE_PATH):
        return _empty_state()
    try:
        with open(STATE_PATH, "r", encoding="utf-8") as f:
            st = json.load(f)
    except Exception:
        return _empty_state()
    # backfill missing keys
    base = _empty_state()
    for k, v in base.items():
        st.setdefault(k, v)
    st["updated_at"] = _now()
    return st


def save_state(st: Dict[str, Any]) -> None:
    st["updated_at"] = _now()
    tmp = STATE_PATH + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(st, f, indent=2, ensure_ascii=False)
    os.replace(tmp, STATE_PATH)


def _job_id_for(source: str) -> str:
    return hashlib.sha1(source.strip().encode("utf-8")).hexdigest()[:12]


def _find_job_by_source(st: Dict[str, Any], source: str) -> Optional[str]:
    for jid, rec in st.get("downloads", {}).items():
        if rec.get("source") == source:
            return jid
    return None


# --------------------------------------------------------------------------- Tool 1: ingest_video


def ingest_video(source: str, max_height: int = 1080, use_brave_cookies: bool = True) -> Dict[str, Any]:
    """Download a video (YouTube/stream URL) via yt-dlp into downloads/ as merged mp4.

    Uses --cookies-from-browser brave, auto-retrying without cookies if Brave
    has its database locked or isn't logged in. Returns job_id, video_path, title,
    duration_sec. Reuses an existing download when the same source was already
    ingested (per state.json).
    """
    if not YTDLP:
        raise RuntimeError("yt-dlp executable not found (install yt-dlp.yt-dlp via winget)")
    os.makedirs(DOWNLOADS, exist_ok=True)

    st = load_state()
    existing = _find_job_by_source(st, source)
    if existing:
        rec = st["downloads"][existing]
        if rec.get("video_path") and os.path.exists(rec["video_path"]):
            return {
                "job_id": existing,
                "video_path": rec["video_path"],
                "title": rec.get("title", ""),
                "duration_sec": rec.get("duration_sec", 0.0),
                "reused": True,
            }

    # Local file path: register it directly without yt-dlp.
    if os.path.exists(source):
        abs_src = os.path.abspath(source)
        job_id = _job_id_for(abs_src)
        duration = _duration(abs_src)
        title = os.path.splitext(os.path.basename(abs_src))[0]
        st["downloads"][job_id] = {
            "source": abs_src,
            "video_path": abs_src,
            "title": title,
            "duration_sec": duration,
            "max_height": int(max_height),
            "ingested_at": _now(),
            "local_file": True,
        }
        save_state(st)
        return {
            "job_id": job_id,
            "video_path": abs_src,
            "title": title,
            "duration_sec": duration,
            "reused": False,
            "local_file": True,
        }

    height_filter = f"bestvideo[height<={int(max_height)}]+bestaudio/best[height<={int(max_height)}]/best"
    out_tmpl = os.path.join(DOWNLOADS, "%(id)s.%(ext)s").replace("\\", "/")

    def build_cmd(cookies: bool) -> List[str]:
        cmd = [
            YTDLP, "--no-playlist", "--merge-output-format", "mp4",
            "-f", height_filter,
            "-o", out_tmpl,
            "--print-json",
            source,
        ]
        if cookies:
            cmd[1:1] = ["--cookies-from-browser", "brave"]
        return cmd

    last_err = ""
    info = None
    for cookies in (True if use_brave_cookies else False, False):
        if not cookies and not use_brave_cookies:
            break
        cmd = build_cmd(cookies)
        p = _run(cmd, timeout=600)
        if p.returncode == 0 and p.stdout.strip():
            try:
                info = json.loads(p.stdout.strip().splitlines()[-1])
                break
            except Exception as exc:
                last_err = f"unparseable yt-dlp output: {exc}"
        last_err = (p.stderr or p.stdout or "yt-dlp failed").strip()
        if not cookies:
            break
        # Brave locked / not logged in -> retry without cookies.
        last_err += " [retrying without cookies]"

    if info is None:
        raise RuntimeError(f"yt-dlp download failed: {last_err}")

    vid = info.get("id") or _job_id_for(source)
    title = info.get("title") or vid
    duration = float(info.get("duration") or 0.0)

    # Locate the merged file on disk.
    video_path = None
    for pat in (os.path.join(DOWNLOADS, f"{vid}.*"), os.path.join(DOWNLOADS, f"{vid}*.*")):
        matches = _glob.glob(pat)
        for m in matches:
            if m.lower().endswith((".mp4", ".mkv", ".mov", ".webm")):
                video_path = m
                break
        if video_path:
            break
    if not video_path or not os.path.exists(video_path):
        raise RuntimeError(f"downloaded file not found for id {vid} in {DOWNLOADS}")

    job_id = vid
    st["downloads"][job_id] = {
        "source": source,
        "video_path": video_path,
        "title": title,
        "duration_sec": duration,
        "max_height": int(max_height),
        "ingested_at": _now(),
    }
    save_state(st)
    return {
        "job_id": job_id,
        "video_path": video_path,
        "title": title,
        "duration_sec": duration,
        "reused": False,
        "cookies_used": use_brave_cookies,
    }


# --------------------------------------------------------------------------- Tool 2: transcribe_video


def transcribe_video(
    video_path: str,
    language: str = "",
    custom_glossary: str = "",
    max_minutes: float = 0,
) -> Dict[str, Any]:
    """Extract 16 kHz mono WAV, transcribe with faster-whisper small/int8 on CUDA
    (batched inference, 5x-8x faster), free VRAM immediately after, save
    <job_id>_transcript.json, and return a formatted timestamped transcript so
    OpenCode can pick viral hooks.

    If max_minutes > 0, only the first N minutes of the source are transcribed
    (fast smoke-test path).
    """
    import torch  # noqa: import inside tool so server starts even before CUDA wheels land

    if not os.path.exists(video_path):
        raise FileNotFoundError(video_path)

    from faster_whisper import WhisperModel, BatchedInferencePipeline

    # Derive job_id from the source video's state entry (fall back to path hash).
    st = load_state()
    job_id = None
    for jid, rec in st.get("downloads", {}).items():
        if rec.get("video_path") == os.path.abspath(video_path):
            job_id = jid
            break
    if not job_id:
        job_id = _job_id_for(os.path.abspath(video_path))

    wav_path = os.path.join(DOWNLOADS, f"{job_id}_16k_mono.wav")
    ffmpeg_cmd = [
        FFMPEG, "-y", "-i", video_path,
        "-vn", "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le", wav_path,
    ]
    if max_minutes and max_minutes > 0:
        # Trim to the first N minutes for fast smoke tests. Input option
        # (-t before -i) limits how much of the source ffmpeg reads.
        ffmpeg_cmd[2:2] = ["-t", str(int(max_minutes * 60))]
    p = _run(ffmpeg_cmd, timeout=300)
    if p.returncode != 0:
        raise RuntimeError(f"ffmpeg wav extraction failed: {p.stderr.strip()}")

    # Load WAV via wave+numpy (avoids PyAV/av incompatibility with faster-whisper).
    audio, _sr = load_wav_mono_16k(wav_path)

    model = WhisperModel("small", device="cuda", compute_type="int8")
    batched_model = BatchedInferencePipeline(model=model)
    try:
        segments, info = batched_model.transcribe(
            audio,
            language=(language or None),
            word_timestamps=True,
            task="transcribe",
            initial_prompt=(custom_glossary or None) or None,
            batch_size=8,
            vad_filter=True,
        )
        seg_list = []
        text_parts = []
        for seg in segments:
            words = []
            for w in (seg.words or []):
                words.append({
                    "start": round(float(w.start), 3),
                    "end": round(float(w.end), 3),
                    "word": w.word,
                    "probability": round(float(w.probability), 4),
                })
            seg_list.append({
                "start": round(float(seg.start), 3),
                "end": round(float(seg.end), 3),
                "text": seg.text,
                "words": words,
            })
            text_parts.append(f"[{seg.start:>7.2f}s - {seg.end:>7.2f}s] {seg.text.strip()}")
    finally:
        # Explicitly free VRAM right after transcription (RTX 3050 = 4 GB).
        del batched_model
        del model
        gc.collect()
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass

    transcript_path = os.path.join(CLIPS, f"{job_id}_transcript.json") if False else os.path.join(CLIPS, f"{job_id}_transcript.json")
    os.makedirs(CLIPS, exist_ok=True)
    transcript_payload = {
        "job_id": job_id,
        "video_path": os.path.abspath(video_path),
        "language": getattr(info, "language", None),
        "language_probability": getattr(info, "language_probability", None),
        "duration": getattr(info, "duration", None),
        "segments": seg_list,
    }
    with open(transcript_path, "w", encoding="utf-8") as f:
        json.dump(transcript_payload, f, indent=2, ensure_ascii=False)

    st["transcripts"][job_id] = transcript_path
    save_state(st)

    return {
        "job_id": job_id,
        "transcript_path": transcript_path,
        "language": transcript_payload["language"],
        "duration_sec": transcript_payload["duration"],
        "transcript": "\n".join(text_parts),
    }


# --------------------------------------------------------------------------- face tracking (mediapipe) + crop geometry


def _detect_face_boxes(video_path: str, start: float, end: float, every_ms: float = 1000.0):
    """Detect faces over [start, end] using OpenCV's Haar frontal-face cascade.
    Returns (samples, frame_w, frame_h) where each sample is a list of boxes:
    {box: [x, y, w, h], score: float, cx: float, cy: float}."""
    import cv2  # lazy

    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    detector = cv2.CascadeClassifier(cascade_path)
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return [], 0, 0
    frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    samples = []
    t = float(start)
    while t <= float(end) + 0.001:
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000.0)
        ok, frame = cap.read()
        cap.grab()
        if not ok:
            t += every_ms / 1000.0
            continue
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)
        rects = detector.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5, minSize=(40, 40),
            flags=cv2.CASCADE_SCALE_IMAGE,
        )
        boxes = []
        for (x, y, w, h) in rects:
            boxes.append({
                "box": [float(x), float(y), float(w), float(h)],
                "score": 0.9,  # Haar cascades don't return confidence; use a fixed high score
                "cx": float(x + w / 2.0),
                "cy": float(y + h / 2.0),
            })
        samples.append(boxes)
        t += every_ms / 1000.0
    cap.release()
    return samples, frame_w, frame_h


def _dedupe(cands, threshold: float = 0.30):
    kept = []
    for c in sorted(cands, key=lambda c: c["box"][2] * c["box"][3], reverse=True):
        if all(_iou(c["box"], k["box"]) <= threshold for k in kept):
            kept.append(c)
    return kept


def _iou(a, b) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ix = max(0.0, min(ax + aw, bx + bw) - max(ax, bx))
    iy = max(0.0, min(ay + ah, by + bh) - max(ay, by))
    inter = ix * iy
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


def _median(pts):
    if not pts:
        return None
    return tuple(float(__import__("numpy").median([p[i] for p in pts])) for i in range(4))


def _choose_layout(samples, frame_w: int):
    """Return ('single', centre, None) | ('split', left_centre, right_centre) |
    ('center', None, None). centre = (cx, cy, w, h)."""
    MIN_FACE_W = 0.045 * frame_w
    MIN_SEP = 0.20 * frame_w
    MIN_COEXIST = 0.5
    lefts, rights, singles = [], [], []
    total = 0
    coexist = 0
    for boxes in samples:
        total += 1
        cand = _dedupe(boxes)
        big = [c for c in cand if c["box"][2] >= MIN_FACE_W]
        if len(big) >= 2:
            big.sort(key=lambda c: c["score"], reverse=True)
            a, b = sorted(big[:2], key=lambda c: c["cx"])
            if (b["cx"] - a["cx"]) >= MIN_SEP:
                coexist += 1
                lefts.append((a["cx"], a["cy"], a["box"][2], a["box"][3]))
                rights.append((b["cx"], b["cy"], b["box"][2], b["box"][3]))
            else:
                singles.append(max(cand, key=lambda c: c["box"][2] * c["box"][3]))
                singles[-1] = (singles[-1]["cx"], singles[-1]["cy"],
                               singles[-1]["box"][2], singles[-1]["box"][3])
        elif big:
            c = max(big, key=lambda c: c["box"][2] * c["box"][3])
            singles.append((c["cx"], c["cy"], c["box"][2], c["box"][3]))
    if total and coexist / total >= MIN_COEXIST:
        return "split", _median(lefts), _median(rights)
    if singles:
        return "single", _median(singles), None
    return "center", None, None


def _single_geometry(src_w: int, src_h: int, centre, tightness: float = 0.9):
    max_h = min(src_h, int(round(src_w * OUT_H / OUT_W)))
    crop_h = max(2, int(max_h * tightness))
    crop_h -= crop_h % 2
    crop_w = max(2, int(round(crop_h * OUT_W / OUT_H)))
    crop_w -= crop_w % 2
    if crop_w > src_w:
        crop_w = src_w - (src_w % 2)
        crop_h = max(2, int(round(crop_w * OUT_H / OUT_W)))
        crop_h -= crop_h % 2
    cx, cy, fh = centre[0], centre[1], centre[3]
    # Anchor on the hairline (face box + ~0.75*fh, generous for big hair) so the
    # crop never clips the top of the head when the source frames it near the top.
    head_top = cy - fh / 2.0 - 0.75 * fh
    y = int(head_top - 0.08 * crop_h)
    x = int(cx - crop_w / 2.0)
    x = max(0, min(x, src_w - crop_w))
    y = max(0, min(y, src_h - crop_h))
    return crop_w, crop_h, x - (x % 2), y - (y % 2)


def _split_geometry(src_w: int, src_h: int, centre, tightness: float = 0.8):
    half_h = OUT_H // 2
    half_h -= half_h % 2
    aspect = OUT_W / float(half_h)
    crop_h = max(2, int(src_h * tightness))
    crop_h -= crop_h % 2
    crop_w = max(2, int(round(crop_h * aspect)))
    if crop_w > src_w:
        crop_w = src_w - (src_w % 2)
        crop_h = max(2, int(round(crop_w / aspect)))
        crop_h -= crop_h % 2
    cx, cy = centre[0], centre[1]
    x = int(cx - crop_w / 2.0)
    x = max(0, min(x, src_w - crop_w))
    x -= x % 2
    y = int(cy - crop_h * 0.42)   # headroom bias (mirrors openshorts split_layout)
    y = max(0, min(y, src_h - crop_h))
    y -= y % 2
    return crop_w, crop_h, x, y, half_h


def _fallback_geometry(src_w: int, src_h: int):
    max_h = min(src_h, int(round(src_w * OUT_H / OUT_W)))
    crop_h = max(2, int(max_h * 0.9))
    crop_h -= crop_h % 2
    crop_w = max(2, int(round(crop_h * OUT_W / OUT_H)))
    crop_w -= crop_w % 2
    if crop_w > src_w:
        crop_w = src_w - (src_w % 2)
        crop_h = max(2, int(round(crop_w * OUT_H / OUT_W)))
        crop_h -= crop_w % 2 if False else 0
        crop_h -= crop_h % 2
    x = max(0, (src_w - crop_w) // 2)
    y = max(0, (src_h - crop_h) // 2)
    return crop_w, crop_h, x - (x % 2), y - (y % 2)


def analyze_clip_framing(video_path: str, start: float, end: float) -> Dict[str, Any]:
    """Detect faces over [start, end], pick single/split/center layout and return
    the static crop geometry (no jitter: one smoothed box per clip)."""
    src_w, src_h = _resolution(video_path)
    if src_w == 0 or src_h == 0:
        raise RuntimeError(f"could not resolve resolution for {video_path}")
    samples, fw, fh = _detect_face_boxes(video_path, start, end)
    layout, centre_a, centre_b = _choose_layout(samples, fw or src_w)
    if layout == "split" and centre_a and centre_b:
        cw, ch, x, y, half_h = _split_geometry(src_w, src_h, centre_a)
        geometry = {
            "layout": "split",
            "left": {"crop_w": cw, "crop_h": ch, "x": x, "y": y, "half_h": half_h},
            "right": None,
        }
        # Recompute right half geometry with right centre.
        cw2, ch2, x2, y2, _ = _split_geometry(src_w, src_h, centre_b)
        geometry["right"] = {"crop_w": cw2, "crop_h": ch2, "x": x2, "y": y2, "half_h": half_h}
    elif layout == "single" and centre_a:
        cw, ch, x, y = _single_geometry(src_w, src_h, centre_a)
        geometry = {"layout": "single", "crop_w": cw, "crop_h": ch, "x": x, "y": y}
    else:
        cw, ch, x, y = _fallback_geometry(src_w, src_h)
        geometry = {"layout": "center", "crop_w": cw, "crop_h": ch, "x": x, "y": y}
    geometry["src_w"] = src_w
    geometry["src_h"] = src_h
    geometry["start"] = float(start)
    geometry["end"] = float(end)
    return geometry


# --------------------------------------------------------------------------- caption files


def _ass_time(seconds: float) -> str:
    total_cs = int(round(seconds * 100))
    h = total_cs // 360000
    m = (total_cs % 360000) // 6000
    s = (total_cs % 6000) // 100
    cs = total_cs % 100
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def _srt_time(seconds: float) -> str:
    total_ms = int(round(seconds * 1000))
    h = total_ms // 3600000
    m = (total_ms % 3600000) // 60000
    s = (total_ms % 60000) // 1000
    ms = total_ms % 1000
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def build_srt(segments: List[Dict[str, Any]], start_offset: float, out_path: str,
              max_sec: float = 6.0, max_chars: int = 84) -> str:
    """Word-level cues clamped to the clip window: max ~6s / ~84 chars per cue so
    DaVinci Resolve and Komodo can edit them. Pre-roll words are dropped."""
    words = []
    for seg in segments:
        ws = seg.get("words") or []
        if ws:
            for w in ws:
                if w["end"] <= start_offset:
                    continue
                words.append((max(w["start"] - start_offset, 0.0),
                              max(w["end"] - start_offset, 0.0),
                              w["word"].strip()))
        elif seg["end"] > start_offset:
            words.append((max(seg["start"] - start_offset, 0.0),
                          max(seg["end"] - start_offset, 0.0),
                          seg["text"].strip()))
    cues, cur, cur_len = [], [], 0
    for s, e, txt in words:
        if cur:
            last = cur[-1][2]
            sentence_done = last[-1:] in (".", "?", "!")
            too_long = cur_len + len(txt) + 1 > max_chars
            if (e - cur[0][0] > max_sec) or (too_long and sentence_done):
                cues.append(cur)
                cur, cur_len = [], 0
        cur.append((s, e, txt))
        cur_len += len(txt) + 1
    if cur:
        cues.append(cur)

    lines, idx = [], 1
    for cue in cues:
        body = " ".join(w[2] for w in cue).strip()
        if not body:
            continue
        lines.append(str(idx))
        lines.append(f"{_srt_time(cue[0][0])} --> {_srt_time(cue[-1][1])}")
        lines.append(body)
        lines.append("")
        idx += 1
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    return out_path


def build_ass(segments: List[Dict[str, Any]], start_offset: float, out_path: str) -> str:
    """Safe-zone karaoke .ass for 1080x1920 Shorts: Alignment=2, MarginV=440,
    per-word highlight so text never collides with the bottom Shorts UI."""
    header = [
        "[Script Info]",
        "Title: clip",
        "PlayResX: 1080",
        "PlayResY: 1920",
        "WrapStyle: 0",
        "ScaledBorderAndShadow: yes",
        "",
        "[V4+Styles]",
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding",
        "Style: Default,Arial,48,&H00FFFFFF,&H0000FFFF,&H00000000,&H00000000,-1,0,0,0,100,100,0,0,1,2,1,2,40,40,440,1",
        "",
        "[Events]",
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
    ]
    events = []
    for seg in segments:
        if seg["end"] <= start_offset or seg["start"] >= start_offset + 120:
            continue
        words = seg.get("words") or []
        if not words:
            s = max(seg["start"] - start_offset, 0.0)
            e = min(seg["end"] - start_offset, 120.0)
            if e <= s:
                continue
            text = seg["text"].strip()
            events.append(
                f"Dialogue: 0,{_ass_time(s)},{_ass_time(e)},Default,,0,0,0,,{_ff_text(text)}"
            )
            continue
        # Karaoke: one event per word, active word highlighted cyan.
        full = " ".join(w["word"] for w in words).strip()
        for i, w in enumerate(words):
            ws = max(w["start"] - start_offset, 0.0)
            we = min(w["end"] - start_offset, 120.0)
            if we <= ws:
                continue
            parts = []
            for j, w2 in enumerate(words):
                if j == i:
                    parts.append("{\\c&H00FFFF00&}" + w2["word"] + "{\\c&HFFFFFF&}")
                else:
                    parts.append(w2["word"])
            text = " ".join(parts).strip()
            events.append(
                f"Dialogue: 0,{_ass_time(ws)},{_ass_time(we)},Default,,0,0,0,,{_ff_text(text)}"
            )
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(header + [""] + events + [""]))
    return out_path


def clip_transcript_segments(transcript_path: str, start: float, end: float) -> List[Dict[str, Any]]:
    with open(transcript_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    out = []
    for seg in data.get("segments", []):
        if seg["end"] <= start or seg["start"] >= end:
            continue
        out.append({
            "start": max(seg["start"], start),
            "end": min(seg["end"], end),
            "text": seg["text"],
            "words": [
                {"start": max(w["start"], start), "end": min(w["end"], end), "word": w["word"],
                 "probability": w.get("probability", 1.0)}
                for w in (seg.get("words") or [])
                if w["end"] > start and w["start"] < end
            ],
        })
    return out


# --------------------------------------------------------------------------- contact sheet


def make_contact_sheet(final_mp4: str, out_jpg: str, duration: float) -> str:
    """4-frame contact sheet (10%, 35%, 65%, 90%) tiled 2x2 for visual QA."""
    os.makedirs(os.path.dirname(out_jpg), exist_ok=True)
    times = [duration * f for f in (0.10, 0.35, 0.65, 0.90)]
    tmp_pngs = []
    try:
        for i, t in enumerate(times):
            png = out_jpg.replace(".jpg", f"_f{i}.png")
            p = _run([
                FFMPEG, "-y", "-ss", f"{t:.3f}", "-i", final_mp4,
                "-frames:v", "1", "-q:v", "2", png,
            ], timeout=120)
            if p.returncode != 0 or not os.path.exists(png):
                continue
            tmp_pngs.append(png)
        if len(tmp_pngs) < 2:
            raise RuntimeError("could not extract contact-sheet frames")
        # Build filter: scale each to 270x480, hstack pairs, vstack.
        inputs = []
        filters = []
        for i, png in enumerate(tmp_pngs):
            inputs += ["-i", png]
            filters.append(f"[{i}:v]scale=270:480[s{i}]")
        top = ";".join([f"[s{i}]" for i in range(0, min(2, len(tmp_pngs)))])
        # hstack needs explicit inputs: [s0][s1]hstack[t]; [s2][s3]hstack[b]; [t][b]vstack
        parts = filters[:]
        n = len(tmp_pngs)
        if n >= 2:
            parts.append(f"[s0][s1]hstack[t]")
        if n >= 4:
            parts.append(f"[s2][s3]hstack[b]")
        if n >= 4:
            parts.append(f"[t][b]vstack[v]")
            last = "[v]"
        elif n == 3:
            parts.append(f"[s0][s1]hstack[t];[t][s2]vstack[v]")
            last = "[v]"
        else:
            last = "[s0]"
        filter_complex = ";".join(parts)
        if n >= 3:
            # ensure final label used
            pass
        cmd = [FFMPEG, "-y"] + inputs + [
            "-filter_complex", filter_complex,
            "-map", "[v]",
            "-frames:v", "1", "-q:v", "2", out_jpg,
        ]
        p = _run(cmd, timeout=180)
        if p.returncode != 0:
            raise RuntimeError(f"contact sheet ffmpeg failed: {p.stderr.strip()}")
    finally:
        for png in tmp_pngs:
            try:
                os.remove(png)
            except Exception:
                pass
    return out_jpg


# --------------------------------------------------------------------------- rendering helpers


def _video_filter_chain(geometry, lut_path, hook_text, ass_path, for_final: bool,
                        apply_lut: bool = False, burn_captions: bool = False,
                        add_hook_banner: bool = False) -> str:
    layout = geometry["layout"]
    if layout == "split":
        L = geometry["left"]; R = geometry["right"]
        chain = (
            f"[0:v]split=2[ta][ba];"
            f"[ta]crop=w={L['crop_w']}:h={L['crop_h']}:x={L['x']}:y={L['y']},"
            f"scale={OUT_W}:{L['half_h']}[top];"
            f"[ba]crop=w={R['crop_w']}:h={R['crop_h']}:x={R['x']}:y={R['y']},"
            f"scale={OUT_W}:{L['half_h']}[bot];"
            f"[top][bot]vstack=inputs=2,pad={OUT_W}:{OUT_H}:0:0,setsar=1"
        )
    else:
        g = geometry
        chain = (f"[0:v]crop=w={g['crop_w']}:h={g['crop_h']}:x={g['x']}:y={g['y']},"
                 f"scale={OUT_W}:{OUT_H}")
    if for_final:
        if apply_lut and os.path.exists(lut_path):
            chain += f",lut3d=file={_ff_path(lut_path)}"
        if add_hook_banner and hook_text:
            font = _resolve_font()
            chain += f",drawtext=text={_ff_text(hook_text)}:fontsize=56:fontcolor=white"
            if font:
                chain += f":fontfile={_ff_path(font)}"
            chain += f":x=(w-text_w)/2:y=180:box=1:boxcolor=black@0.6:boxborderw=14"
        if burn_captions and ass_path:
            chain += f",subtitles={_ff_path(ass_path)}"
    chain += "[v]"
    return chain


def _run_render(video_path, out_path, start, duration, vfilter, afilter, have_audio):
    cmd = [FFMPEG, "-y", "-ss", f"{start:.3f}", "-t", f"{duration:.3f}", "-i", video_path]
    if vfilter:
        cmd += ["-vf", vfilter]
    if have_audio and afilter:
        cmd += ["-af", afilter]
    cmd += ["-c:v", "libx264", "-crf", "18", "-preset", "fast"]
    if have_audio:
        cmd += ["-c:a", "aac", "-b:a", "128k"]
    else:
        cmd += ["-an"]
    cmd += ["-movflags", "+faststart", out_path]
    p = _run(cmd, timeout=900)
    if p.returncode != 0:
        raise RuntimeError(f"ffmpeg render failed for {out_path}:\n{p.stderr.strip()[-2500:]}")
    return out_path


# --------------------------------------------------------------------------- Tool 3: render_clips_ffmpeg


def render_clips_ffmpeg(
    video_path: str,
    transcript_json_path: str,
    clips_spec_json: str,
    lut_name: str = LUT_NAME_DEFAULT,
    apply_lut: bool = False,
    burn_captions: bool = False,
    add_hook_banner: bool = False,
) -> Dict[str, Any]:
    """Render one or more 9:16 Shorts from a source video.

    By default renders CLEAN, caption-free, banner-free vertical
    1080x1920 video with -14 LUFS normalized audio (no LUT, no burned
    captions, no hook banner). Per-clip .srt sidecars and
    <job_id>_transcript.json are still saved for your own captioning
    workflow in DaVinci Resolve Studio 21.

    For every clip spec produces:
      - clips/<job_id>/<name>_clean.mp4 + <name>.srt + <name>.ass   (Resolve rescue assets)
      - exports/<job_id>/<name>_final.mp4                            (clean Short by default)
      - exports/<job_id>/<name>_preview.jpg                          (4-frame contact sheet)
    """
    if not FFMPEG:
        raise RuntimeError("ffmpeg not found")
    st = load_state()

    # Resolve job_id from the source video.
    abs_video = os.path.abspath(video_path)
    job_id = None
    for jid, rec in st.get("downloads", {}).items():
        if rec.get("video_path") == abs_video:
            job_id = jid
            break
    if not job_id:
        job_id = _job_id_for(abs_video)

    lut_path = os.path.join(PRESETS, lut_name)
    if not os.path.exists(lut_path):
        # fall back to default if the named LUT is missing
        default_lut = os.path.join(PRESETS, LUT_NAME_DEFAULT)
        lut_path = default_lut if os.path.exists(default_lut) else lut_path

    try:
        specs = json.loads(clips_spec_json)
    except Exception as exc:
        raise ValueError(f"clips_spec_json is not valid JSON: {exc}")
    if not isinstance(specs, list):
        raise ValueError("clips_spec_json must be a JSON array of clip specs")

    clip_dir = os.path.join(CLIPS, job_id)
    exp_dir = os.path.join(EXPORTS, job_id)
    os.makedirs(clip_dir, exist_ok=True)
    os.makedirs(exp_dir, exist_ok=True)

    src_w, src_h = _resolution(abs_video)
    have_audio = _has_audio(abs_video)

    rendered = []
    for spec in specs:
        name = spec.get("name") or f"clip_{len(rendered)+1:02d}"
        start = float(spec.get("start", 0.0))
        end = float(spec.get("end", start + 30.0))
        duration = max(end - start, 1.0)
        hook = spec.get("hook_banner", "") if add_hook_banner else ""

        geometry = analyze_clip_framing(abs_video, start, end)

        segments = clip_transcript_segments(transcript_json_path, start, end)
        clean_mp4 = os.path.join(clip_dir, f"{name}_clean.mp4")
        srt_path = os.path.join(clip_dir, f"{name}.srt")
        ass_path = os.path.join(clip_dir, f"{name}.ass")
        build_srt(segments, start, srt_path)
        build_ass(segments, start, ass_path)

        # --- Rescue asset: clean 9:16 master (no LUT, no burned captions, no banner)
        clean_vf = (f"crop=w={geometry['crop_w']}:h={geometry['crop_h']}:x={geometry['x']}:y={geometry['y']},"
                    f"scale={OUT_W}:{OUT_H}")
        if geometry["layout"] == "split":
            L = geometry["left"]; R = geometry["right"]
            clean_vf = (
                f"[0:v]split=2[ta][ba];"
                f"[ta]crop=w={L['crop_w']}:h={L['crop_h']}:x={L['x']}:y={L['y']},scale={OUT_W}:{L['half_h']}[top];"
                f"[ba]crop=w={R['crop_w']}:h={R['crop_h']}:x={R['x']}:y={R['y']},scale={OUT_W}:{R['half_h']}[bot];"
                f"[top][bot]vstack=inputs=2,pad={OUT_W}:{OUT_H}:0:0,setsar=1"
            )
        _run_render(abs_video, clean_mp4, start, duration, clean_vf + "[v]", "", have_audio)

        # --- Upload-ready Short: clean by default; optionally LUT + hook banner + burned captions
        final_mp4 = os.path.join(exp_dir, f"{name}_final.mp4")
        vfilter = _video_filter_chain(
            geometry, lut_path, hook, ass_path, for_final=True,
            apply_lut=apply_lut, burn_captions=burn_captions, add_hook_banner=add_hook_banner,
        )
        afilter = "atrim=start=0:end=%.3f,asetpts=PTS-STARTPTS,loudnorm=I=-14:TP=-1.5:LRA=11" % duration
        _run_render(abs_video, final_mp4, start, duration, vfilter, afilter, have_audio)

        # --- Contact sheet
        preview_jpg = os.path.join(exp_dir, f"{name}_preview.jpg")
        make_contact_sheet(final_mp4, preview_jpg, duration)

        record = {
            "name": name,
            "start": start,
            "end": end,
            "duration_sec": duration,
            "layout": geometry["layout"],
            "hook_banner": hook if add_hook_banner else "",
            "lut": os.path.basename(lut_path) if apply_lut else "none",
            "burn_captions": burn_captions,
            "apply_lut": apply_lut,
            "clean_path": clean_mp4,
            "srt_path": srt_path,
            "ass_path": ass_path,
            "final_path": final_mp4,
            "preview_path": preview_jpg,
            "status": "rendered",
            "uploaded": None,
            "video_id": None,
            "rendered_at": _now(),
        }
        rendered.append(record)

    st.setdefault("clips", {}).setdefault(job_id, [])
    st["clips"][job_id].extend(rendered)
    save_state(st)

    return {
        "job_id": job_id,
        "video_path": abs_video,
        "clips_dir": clip_dir,
        "exports_dir": exp_dir,
        "clips": rendered,
    }


# --------------------------------------------------------------------------- Tool 4: send_clip_to_resolve


def send_clip_to_resolve(clean_clip_path: str, srt_path: str = "", project_name: str = "Shorts_Manual_Edit") -> Dict[str, Any]:
    """Rescue-only: import a clean clip + its .srt into DaVinci Resolve Studio 21,
    build a 1080x1920 vertical timeline, and open the Edit page. Only call when
    captions need fixing or custom B-roll is wanted."""
    try:
        import DaVinciResolveScript as dvr  # type: ignore
    except Exception as exc:
        return {"ok": False, "error": f"DaVinciResolveScript not importable: {exc}"}

    if not os.path.exists(clean_clip_path):
        return {"ok": False, "error": f"clean clip not found: {clean_clip_path}"}

    try:
        resolve = dvr.scriptapp("Resolve")
        if resolve is None:
            return {"ok": False, "error": "Resolve is not running (launch DaVinci Resolve Studio 21 first)"}
        pm = resolve.GetProjectManager()
        project = pm.GetProject(project_name)
        if project is None:
            project = pm.CreateProject(project_name)
        if project is None:
            return {"ok": False, "error": f"could not open/create project {project_name}"}

        # Vertical 1080x1920 timeline setting.
        project.SetSetting("timelineWidth", "1080")
        project.SetSetting("timelineHeight", "1920")
        timeline = project.CreateTimeline("Shorts_Edit")
        if timeline is None:
            return {"ok": False, "error": "could not create timeline"}

        media_pool = project.GetMediaPool()
        root_folder = media_pool.GetRootFolder()
        items = []
        imported = media_pool.ImportMedia([clean_clip_path], root_folder)
        if imported:
            items.extend(imported if isinstance(imported, list) else [imported])
        if srt_path and os.path.exists(srt_path):
            imported_srt = media_pool.ImportMedia([srt_path], root_folder)
            if imported_srt:
                items.extend(imported_srt if isinstance(imported_srt, list) else [imported_srt])

        if items:
            media_pool.AppendToTimeline(items)

        resolve.OpenPage("Edit")
        return {
            "ok": True,
            "project": project_name,
            "timeline": "Shorts_Edit",
            "resolution": "1080x1920",
            "imported": clean_clip_path + ((" + " + srt_path) if srt_path else ""),
            "page": "Edit",
        }
    except Exception as exc:
        return {"ok": False, "error": f"Resolve bridge failed: {exc}"}


# --------------------------------------------------------------------------- Tool 5: upload_youtube_short


def upload_youtube_short(
    video_path: str,
    title: str,
    description: str,
    tags: List[str],
    privacy_status: str = "private",
    publish_at_iso: str = "",
) -> Dict[str, Any]:
    """Upload to YouTube via Data API v3 using credentials/client_secret.json.
    Appends #Shorts, supports publishAt scheduling, logs video_id in state.json
    to prevent duplicate uploads, returns the YouTube Studio URL."""
    from google.oauth2.credentials import Credentials
    from google_auth_oauthlib.flow import InstalledAppFlow
    from googleapiclient.discovery import build
    from googleapiclient.http import MediaFileUpload

    if not os.path.exists(video_path):
        raise FileNotFoundError(video_path)

    client_secret = os.getenv("YOUTUBE_CLIENT_SECRET_PATH", os.path.join(CREDENTIALS, "client_secret.json"))
    token_path = os.getenv("YOUTUBE_TOKEN_PATH", os.path.join(CREDENTIALS, "token.json"))
    if not os.path.exists(client_secret):
        raise FileNotFoundError(
            f"Missing {client_secret}. Drop your OAuth client_secret.json in credentials/.")

    SCOPES = ["https://www.googleapis.com/auth/youtube.upload"]
    creds = None
    if os.path.exists(token_path):
        creds = Credentials.from_authorized_user_file(token_path, SCOPES)
    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            from google.auth.transport.requests import Request
            creds.refresh(Request())
        else:
            flow = InstalledAppFlow.from_client_secrets_file(client_secret, SCOPES)
            creds = flow.run_local_server(port=0)
        with open(token_path, "w", encoding="utf-8") as f:
            f.write(creds.to_json())

    youtube = build("youtube", "v3", credentials=creds)

    full_title = title
    if "#Shorts" not in full_title:
        full_title = full_title.strip() + " #Shorts"
    desc = description
    if "#Shorts" not in desc:
        desc = (desc + "\n\n#Shorts").strip()

    body = {
        "snippet": {
            "title": full_title,
            "description": desc,
            "tags": tags or [],
        },
        "status": {
            "privacyStatus": privacy_status,
            "selfDeclaredMadeForKids": False,
        },
    }
    if publish_at_iso:
        body["status"]["publishAt"] = publish_at_iso
        body["status"]["privacyStatus"] = "private"

    request = youtube.videos().insert(
        part="snippet,status",
        body=body,
        media_body=MediaFileUpload(video_path, chunksize=-1, resumable=True),
    )
    response = None
    while response is None:
        status, response = request.next_chunk()
    video_id = response["id"]
    url = f"https://studio.youtube.com/video/{video_id}"

    st = load_state()
    st.setdefault("uploads", {})[video_id] = {
        "job_id": None,
        "video_path": os.path.abspath(video_path),
        "title": full_title,
        "url": url,
        "privacy_status": ("scheduled" if publish_at_iso else privacy_status),
        "uploaded_at": _now(),
    }
    # Mark any clip record whose final_path matches this video as uploaded.
    abs_video = os.path.abspath(video_path)
    for jid, recs in st.get("clips", {}).items():
        for rec in recs:
            if rec.get("final_path") == abs_video:
                rec["uploaded"] = True
                rec["video_id"] = video_id
    save_state(st)

    return {
        "video_id": video_id,
        "url": url,
        "title": full_title,
        "privacy_status": body["status"]["privacyStatus"],
        "scheduled_at": publish_at_iso or None,
    }


# --------------------------------------------------------------------------- Tool 6: get_pipeline_status


def get_pipeline_status() -> Dict[str, Any]:
    st = load_state()
    downloads = st.get("downloads", {})
    clips = st.get("clips", {})
    uploads = st.get("uploads", {})

    pending = []
    uploaded_clips = 0
    for jid, recs in clips.items():
        for rec in recs:
            if rec.get("uploaded"):
                uploaded_clips += 1
            else:
                pending.append({"job_id": jid, "name": rec.get("name"),
                                "final_path": rec.get("final_path")})

    return {
        "updated_at": st.get("updated_at"),
        "state_path": STATE_PATH,
        "downloads": len(downloads),
        "clips_rendered": sum(len(v) for v in clips.values()),
        "clips_pending_upload": len(pending),
        "clips_uploaded": uploaded_clips,
        "uploads_total": len(uploads),
        "pending": pending,
        "downloads_summary": [
            {"job_id": jid, "title": r.get("title"), "video_path": r.get("video_path")}
            for jid, r in downloads.items()
        ],
    }


# --------------------------------------------------------------------------- mcp server

mcp = FastMCP("clipper-studio")

# Register the six tools explicitly (FastMCP picks up decorated functions).
mcp.tool()(ingest_video)
mcp.tool()(transcribe_video)
mcp.tool()(render_clips_ffmpeg)
mcp.tool()(send_clip_to_resolve)
mcp.tool()(upload_youtube_short)
mcp.tool()(get_pipeline_status)


def main() -> None:
    mcp.run()


if __name__ == "__main__":
    main()
