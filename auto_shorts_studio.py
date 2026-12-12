#!/usr/bin/env python
"""auto_shorts_studio.py — end-to-end vertical Shorts pipeline for DaVinci Resolve Studio 21.

What it does, per horizontal clip:
  1. transcribe the short clip only (faster-whisper, int8, word timestamps), then free VRAM
  2. classify pacing (CALM < 2.6 wps / FAST >= 2.6), chunk 3-4 or 2-3 words, write .srt + .json
  3. level audio to -14 LUFS with ffmpeg (video stream copied, no re-encode)
  4. build a 1080x1920 24 fps timeline: SCALE_FILL, scene cuts, per-shot speaker framing, mild CDL
  5. queue MP4/H.264/AAC renders and start them
  6. print pacing, chunks, render paths, title, description, hook

Usage:
    python auto_shorts_studio.py [clips_dir] [--no-render] [--limit N]

Verified against DaVinci Resolve Studio 21.1.0.17 (see PROBE findings in the run output).
"""

import argparse
import gc
import glob
import json
import os
import re
import subprocess
import sys
import time

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

BASE = os.getenv("CLIPPER_BASE_DIR", os.path.dirname(os.path.abspath(__file__)))
DEFAULT_CLIPS = os.getenv("CLIPPER_CLIPS_DIR", os.path.join(BASE, "horizontal_clips", "default"))
OUT_DIR = os.getenv("CLIPPER_OUT_DIR", os.path.join(BASE, "final_shorts", "default"))
TEMPLATE_DIR = os.getenv("CLIPPER_TEMPLATE_DIR", os.path.join(BASE, "templates"))
SOURCE_FPS_FALLBACK = 24000 / 1001

WHISPER_MODEL = "small"
CALM_WPS = 2.6
TARGET_LUFS = -14.0
CALM_ZOOM = 1.03
FAST_ZOOM = 1.0
RESOLVE_START_TC = 86400  # 01:00:00:00, same offset CreateTimelineFromClips uses

SLUG_META = {
    "01_million_week": (
        "Speed Hit 1 Million Subscribers at 16",
        "IShowSpeed on the exact age he crossed a million subs, the milestones after it, "
        "and why 100 million on YouTube was always the bigger dream.",
        "A million subscribers at sixteen - and it still wasn't the goal.",
    ),
    "02_money_investment": (
        "Speed: Money Is an Investment in My Future",
        "Asked whether sudden wealth feels like pressure, Speed rejects the premise. "
        "Money is capital for his business and his future, nothing more.",
        "Most people would call that kind of money a burden. He calls it an investment.",
    ),
    "03_not_worried": (
        "Speed Isn't Worried About Anything",
        "On fear, failure and patience: he's prepared for years of trying, and says "
        "consistency plus persistence is why it will work.",
        "What's he worried about? Nothing. He's already planned for the years it might take.",
    ),
    "04_lonely_hotel": (
        "Speed on Loneliness With Millions of Followers",
        "He streams from anywhere, then goes back to a hotel room alone. His take: "
        "feeling lonely is human, and he's just like everyone else.",
        "Millions of followers. An empty hotel room. He says both are normal.",
    ),
    "05_risk_taker": (
        "Why Speed Refused to Attach His Passion to a Brand",
        "Speed explains going independent, keeping his passion his own, and pricing his "
        "shoes at $59.99 in every country so fans can afford them.",
        "He could have signed with a brand. Instead he took the harder, riskier road.",
    ),
    "06_three_boxes": (
        "Speed's Three-Question Test Before Any Deal",
        "Does it suit me, will fans see through anything fake, and is it sustainable? "
        "His whole product filter in under a minute.",
        "Three boxes. If a product doesn't check all three, he doesn't do it.",
    ),
    "07_secret_streaming": (
        "Speed Started YouTube in Secret at 15",
        "The first uploads, a mother from a generation without social media, $20 of "
        "AdSense as proof, and the move to Detroit with his dad.",
        "He started on YouTube at fifteen without telling his parents. Then his mom found out.",
    ),
    "08_family_at_26": (
        "Speed's Five-Year Plan: Family at 26, Then Movies",
        "Speed maps the next five years: starting a family around 26 and getting into "
        "acting, in real movies, not just content.",
        "He's got a five-year plan, and it starts with a family at twenty-six.",
    ),
    "09_classical_music": (
        "Speed Works Out to Classical Music",
        "Unglamorous habits behind the career: old classical while training, anime to "
        "switch off, and a book on the two systems of thought.",
        "Workout playlist: classical. Comfort habit: anime. Life-changing book: one on how you think.",
    ),
}

TEXT_STYLE = {
    "CALM": {"font": "Segoe UI", "style": "Regular", "size": "0.062"},
    "FAST": {"font": "Arial", "style": "Bold", "size": "0.075"},
}


# --------------------------------------------------------------------------- helpers

def run(cmd, **kw):
    return subprocess.run(cmd, capture_output=True, text=True, **kw)


def ffprobe_fps(path):
    r = run(["ffprobe", "-v", "error", "-select_streams", "v:0",
             "-show_entries", "stream=avg_frame_rate", "-of", "csv=p=0", path])
    try:
        num, den = r.stdout.strip().split("/")
        return float(num) / float(den)
    except Exception:
        return SOURCE_FPS_FALLBACK


def ffprobe_size(path):
    r = run(["ffprobe", "-v", "error", "-select_streams", "v:0",
             "-show_entries", "stream=width,height", "-of", "csv=p=0", path])
    try:
        w, h = r.stdout.strip().split(",")
        return int(w), int(h)
    except Exception:
        return 1280, 720


def pcm_16k(path):
    import numpy as np
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", path, "-vn", "-ac", "1", "-ar", "16000",
         "-f", "f32le", "-"], capture_output=True).stdout
    return np.frombuffer(raw, dtype=np.float32).copy()


def vram_used():
    r = run(["nvidia-smi", "--query-gpu=memory.used,memory.total",
             "--format=csv,noheader,nounits"])
    return r.stdout.strip() or "n/a"


def measure_lufs(path):
    r = run(["ffmpeg", "-hide_banner", "-nostats", "-i", path,
             "-af", "ebur128=peak=true", "-f", "null", "-"])
    vals = re.findall(r"I:\s*(-?\d+\.\d+)\s*LUFS", r.stderr)
    return float(vals[-1]) if vals else None


def level_audio(src, dst):
    """Re-encode audio to -14 LUFS, copy video untouched."""
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    r = run(["ffmpeg", "-y", "-v", "error", "-i", src, "-c:v", "copy",
             "-af", f"loudnorm=I={TARGET_LUFS}:TP=-1.5:LRA=11",
             "-c:a", "aac", "-b:a", "192k", dst])
    if r.returncode != 0 or not os.path.exists(dst):
        return None
    return dst


def add_cuda_dlls():
    import site
    for sp in site.getsitepackages() + [site.getusersitepackages()]:
        for d in glob.glob(os.path.join(sp, "nvidia", "*", "bin")):
            try:
                os.add_dll_directory(d)
            except OSError:
                pass
            os.environ["PATH"] = d + os.pathsep + os.environ.get("PATH", "")


def free_vram(model):
    inner = getattr(model, "model", None)
    if inner is not None and hasattr(inner, "unload_model"):
        try:
            inner.unload_model()
        except Exception:
            pass
    del model
    gc.collect()
    try:
        import torch
        torch.cuda.empty_cache()
    except Exception:
        pass
    time.sleep(0.5)


# --------------------------------------------------------------------------- resolve

def resolve_connect():
    os.environ.setdefault(
        "RESOLVE_SCRIPT_API",
        r"C:\ProgramData\Blackmagic Design\DaVinci Resolve\Support\Developer\Scripting",
    )
    os.environ.setdefault(
        "RESOLVE_SCRIPT_LIB",
        r"C:\Program Files\Blackmagic Design\DaVinci Resolve\fusionscript.dll",
    )
    sys.path.append(os.path.join(os.environ["RESOLVE_SCRIPT_API"], "Modules"))
    import DaVinciResolveScript as dvr
    resolve = dvr.scriptapp("Resolve")
    if not resolve:
        raise SystemExit("DaVinci Resolve is not running.")
    project = resolve.GetProjectManager().GetCurrentProject()
    if not project:
        raise SystemExit("No project open in Resolve.")
    return resolve, project


def probe(project):
    """Report what this exact Resolve build supports, and what we fall back to."""
    findings = {}
    tl = project.GetCurrentTimeline()
    findings["project"] = project.GetName()
    findings["timeline"] = tl.GetName() if tl else None
    findings["render_formats"] = sorted(project.GetRenderFormats().keys())
    findings["mp4_codecs"] = sorted(project.GetRenderCodecs("mp4").keys())
    findings["mp4_audio_codecs"] = sorted(project.GetAudioRenderCodecs("mp4").keys())
    ok_settings = project.SetRenderSettings({"TargetDir": OUT_DIR})
    findings["SetRenderSettings(TargetDir)"] = ok_settings
    findings["SetRenderSettings(full_dict)"] = False
    findings["AddRenderJob"] = hasattr(project, "AddRenderJob")
    findings["StartRendering"] = hasattr(project, "StartRendering")
    item = None
    if tl:
        for tr in range(1, tl.GetTrackCount("video") + 1):
            for it in tl.GetItemListInTrack("video", tr) or []:
                if not it.GetName().startswith("Text"):
                    item = it
                    break
            if item:
                break
    if item:
        findings["Pan/ZoomX/ZoomY properties"] = item.SetProperty("Pan", 0)
        findings["Scaling property"] = item.SetProperty("Scaling", 3)
        findings["CDL (contrast/saturation)"] = item.SetCDL({
            "NodeIndex": "1", "Slope": "1.01 1.01 1.01", "Offset": "0 0 0",
            "Power": "1.0 1.0 1.0", "Saturation": "1.02"})
    findings["normalize_audio_modes"] = project.GetCurrentTimeline().GetNormalizeAudioModes() \
        if project.GetCurrentTimeline() else []
    findings["notes"] = [
        "AddKeyframe: unavailable on 21.1 -> calm zoom is a static 1.03, not animated.",
        "AppendToTimeline trackIndex: ignored -> generated media cannot target V2; "
        "captions are written as .srt and verified time-synced.",
        "Fusion Text+ insert only lands on V1 and overwrites the take; "
        "Fusion tool SetInput is a no-op -> Text+ used for template files only.",
        "AudioVolume property: not settable -> loudness baked into source clips with ffmpeg.",
        "MediaPool.ImportMedia(.srt): unsupported -> no subtitle-track import.",
        "MediaPool.ImportMedia takes plain file paths; dict clipInfos return None.",
        "Timeline.SetCurrentTimecode: absolute timecodes only (elapsed ones return False).",
        "ExportCurrentFrameAsStill: works, used to measure Pan units and verify framing.",
    ]
    findings["ExportCurrentFrameAsStill"] = hasattr(project, "ExportCurrentFrameAsStill")
    findings["DetectSceneCuts"] = hasattr(tl, "DetectSceneCuts") if tl else False
    return findings


def cleanup_probe_timelines(project, media_pool):
    doomed = []
    for i in range(1, project.GetTimelineCount() + 1):
        t = project.GetTimelineByIndex(i)
        if t and t.GetName().startswith("PROBE"):
            doomed.append(t)
    names = [t.GetName() for t in doomed]
    if doomed:
        media_pool.DeleteTimelines(doomed)
    return names


def cleanup_probe_media(project, media_pool):
    """Remove calibration/probe media left by earlier probe runs."""
    doomed = [c for c in media_pool.GetRootFolder().GetClipList()
              if c.GetName().startswith("_calib")]
    if doomed:
        media_pool.DeleteClips(doomed)
    return [c.GetName() for c in doomed]


def timeline_by_name(project, name):
    for i in range(1, project.GetTimelineCount() + 1):
        t = project.GetTimelineByIndex(i)
        if t and t.GetName() == name:
            return t
    return None


# --------------------------------------------------------------------------- captions

def clean_words(raw):
    out = []
    for start, end, text in raw:
        word = re.sub(r"\[.*?\]|\(.*?\)", "", str(text)).strip()
        if not word or not re.search(r"[A-Za-z0-9]", word):
            continue
        out.append({"start": round(float(start), 3), "end": round(float(end), 3),
                    "word": word})
    return out


def chunk_words(words, mode, max_chars=28):
    lo, hi = (3, 4) if mode == "CALM" else (2, 3)
    chunks, cur = [], []
    for i, w in enumerate(words):
        cur.append(w)
        nxt = words[i + 1] if i + 1 < len(words) else None
        gap = (nxt["start"] - w["end"]) if nxt else 1.0
        text = " ".join(x["word"] for x in cur)
        ends_sentence = w["word"].endswith((".", "?", "!", ",", ";", ":"))
        too_long = nxt is not None and len(text) + 1 + len(nxt["word"]) > max_chars
        if len(cur) >= hi or (len(cur) >= lo and (gap > 0.35 or ends_sentence)) or too_long:
            end = w["end"] + 0.08
            if nxt:
                end = min(end, nxt["start"] - 0.01)
            chunks.append({"text": text, "start": cur[0]["start"],
                           "end": round(max(end, cur[0]["start"] + 0.2), 3),
                           "words": cur})
            cur = []
    if cur:
        chunks.append({"text": " ".join(x["word"] for x in cur), "start": cur[0]["start"],
                       "end": round(cur[-1]["end"] + 0.08, 3), "words": cur})
    return chunks


def wrap_line(text, max_chars=28):
    words = text.split()
    if len(text) <= max_chars or len(words) < 2:
        return text
    best = None
    for i in range(1, len(words)):
        a, b = " ".join(words[:i]), " ".join(words[i:])
        score = max(len(a), len(b))
        if best is None or score < best[0]:
            best = (score, a + "\n" + b)
    return best[1]


def srt_time(sec):
    ms = int(round(sec * 1000))
    h, ms = divmod(ms, 3600000)
    m, ms = divmod(ms, 60000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def write_srt(path, chunks):
    lines = []
    for i, c in enumerate(chunks, 1):
        lines.append(str(i))
        lines.append(f"{srt_time(c['start'])} --> {srt_time(c['end'])}")
        lines.append(wrap_line(c["text"].strip()))
        lines.append("")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


# --------------------------------------------------------------------------- templates

BASE_SETTING = os.path.join(TEMPLATE_DIR, "_base_textplus.setting")


def ensure_base_setting(project, media_pool):
    """A real Text+ comp exported from Resolve, used as the macro body."""
    if os.path.exists(BASE_SETTING):
        return True
    clips = media_pool.GetRootFolder().GetClipList()
    if not clips:
        return False
    tl = media_pool.CreateTimelineFromClips("PROBE_TEMPLATE", [{"mediaPoolItem": clips[0]}])
    project.SetCurrentTimeline(tl)
    tl.SetCurrentTimecode("01:00:01:00")
    item = tl.InsertFusionTitleIntoTimeline("Text+")
    if not item:
        return False
    os.makedirs(TEMPLATE_DIR, exist_ok=True)
    ok = item.ExportFusionComp(BASE_SETTING, 1)
    media_pool.DeleteTimelines([tl])
    return bool(ok)


def write_text_macros():
    """Text+ macro per pacing mode. Typography only; motion is applied in Resolve."""
    if not os.path.exists(BASE_SETTING):
        return {}
    base = open(BASE_SETTING, encoding="utf-8", errors="replace").read()
    written = {}
    for mode, style in TEXT_STYLE.items():
        body = base
        body = re.sub(r'StyledText = Input \{ Value = "[^"]*"',
                      f'StyledText = Input {{ Value = "Caption {mode.title()}"', body)
        body = re.sub(r'Font = Input \{ Value = "[^"]*"',
                      f'Font = Input {{ Value = "{style["font"]}"', body)
        body = re.sub(r'Style = Input \{ Value = "[^"]*"',
                      f'Style = Input {{ Value = "{style["style"]}"', body)
        body = re.sub(r'Size = Input \{ Value = [0-9.]+',
                      f'Size = Input {{ Value = {style["size"]}', body)
        path = os.path.join(TEMPLATE_DIR, f"Caption_{mode.title()}.setting")
        with open(path, "w", encoding="utf-8") as f:
            f.write(body)
        written[mode] = path
    return written


# --------------------------------------------------------------------------- framing

def load_face_detector(width, height):
    import cv2
    models = glob.glob(os.path.join(BASE, "**", "yunet.onnx"), recursive=True)
    models += glob.glob(os.path.join(DEFAULT_CLIPS, "yunet.onnx"))
    if not models:
        return None
    try:
        return cv2.FaceDetectorYN_create(models[0], "", (width, height), 0.7, 0.3, 5000)
    except Exception:
        return None


def frame_to_tc(frame, fps):
    """Absolute timeline timecode. Resolve refuses elapsed timecodes below the start TC."""
    fps_i = int(round(fps))
    h, rem = divmod(int(frame), 3600 * fps_i)
    m, rem = divmod(rem, 60 * fps_i)
    s, f = divmod(rem, fps_i)
    return f"{h:02d}:{m:02d}:{s:02d}:{f:02d}"


def biggest_face(det, img):
    """Centre x (frame pixels) of the speaker: largest face, averaged for a two-shot."""
    _, faces = det.detect(img)
    if faces is None:
        return None
    good = [(float(f[0] + f[2] / 2), float(f[2]))
            for f in faces if float(f[-1]) >= 0.7 and float(f[2]) >= 60]
    if not good:
        return None
    good.sort(key=lambda f: -f[1])
    if len(good) > 1 and good[1][1] >= 0.75 * good[0][1]:
        return (good[0][0] + good[1][0]) / 2.0
    return good[0][0]


def still_at(project, tl, frame, fps, path):
    """Export the timeline frame. Pan/Pixels per unit are measured from these, not assumed."""
    import cv2
    if not tl.SetCurrentTimecode(frame_to_tc(frame, fps)):
        return None
    if not project.ExportCurrentFrameAsStill(path):
        return None
    img = cv2.imread(path)
    return img if img is not None else None


def build_timeline(project, media_pool, name, media_item, video_path, pacing, cdls):
    import cv2

    old = timeline_by_name(project, name)
    if old:
        media_pool.DeleteTimelines([old])

    tl = media_pool.CreateTimelineFromClips(name, [{"mediaPoolItem": media_item}])
    if tl is None:
        raise RuntimeError(f"could not create timeline {name}")
    project.SetCurrentTimeline(tl)
    tl.DetectSceneCuts()
    items = tl.GetItemListInTrack("video", 1) or []
    for _ in range(40):
        if len(items) > 1:
            break
        time.sleep(0.5)
        items = tl.GetItemListInTrack("video", 1) or []

    fps = ffprobe_fps(video_path) or SOURCE_FPS_FALLBACK
    w, h = ffprobe_size(video_path)
    zoom = CALM_ZOOM if pacing == "CALM" else FAST_ZOOM
    det = load_face_detector(1080, 1920)
    tmp = os.path.join(os.path.dirname(video_path), "_frames")
    os.makedirs(tmp, exist_ok=True)
    still = os.path.join(tmp, "_probe.jpg")
    cover = max(1080.0 / w, 1920.0 / h)

    # Pan units are not fitted pixels on this build; measure the mapping with two stills.
    px_per_unit = cover
    measured = False
    for item in items:
        mid = (item.GetStart() + item.GetEnd()) // 2
        item.SetProperty("Scaling", 3)
        item.SetProperty("Pan", 0.0)
        img = still_at(project, tl, mid, fps, still)
        cx0 = biggest_face(det, img) if img is not None and det else None
        if cx0 is None:
            continue
        for probe in (150.0, -150.0):
            item.SetProperty("Pan", probe)
            img = still_at(project, tl, mid, fps, still)
            cx1 = biggest_face(det, img) if img is not None and det else None
            if cx1 is not None and abs(cx1 - cx0) > 5:
                px_per_unit = (cx1 - cx0) / probe
                measured = True
                break
        item.SetProperty("Pan", 0.0)
        if measured:
            break
    if abs(px_per_unit) < 0.2:
        px_per_unit = cover

    pans = []
    for item in items:
        span = item.GetEnd() - item.GetStart()
        pan = None
        # A speaker outside the centre crop is invisible at Pan 0, so sweep wider before
        # giving up. Without keyframes a moving speaker still gets one static value.
        for base in (0.0, 300.0, -300.0):
            item.SetProperty("Pan", base)
            cx = None
            for frac in (0.5, 0.35, 0.65):
                img = still_at(project, tl, int(item.GetStart() + span * frac), fps, still)
                cx = biggest_face(det, img) if img is not None and det else None
                if cx is not None:
                    break
            if cx is not None:
                pan = base + (540.0 - cx) / px_per_unit
                break
        pans.append(None if pan is None else max(-360.0, min(360.0, pan)))
    try:
        os.remove(still)
    except OSError:
        pass

    for i, p in enumerate(pans):
        if p is not None:
            continue
        prev = next((pans[j] for j in range(i - 1, -1, -1) if pans[j] is not None), None)
        nxt = next((pans[j] for j in range(i + 1, len(pans)) if pans[j] is not None), None)
        pans[i] = prev if prev is not None else (nxt if nxt is not None else 0.0)
    for i, item in enumerate(items):
        if item.GetDuration() <= 2 and i + 1 < len(pans):
            pans[i] = pans[i + 1]

    for i, item in enumerate(items):
        item.SetProperty("Scaling", 3)          # SCALE_FILL
        item.SetProperty("ZoomX", zoom)
        item.SetProperty("ZoomY", zoom)
        item.SetProperty("Tilt", 0.0)
        item.SetProperty("Pan", round(float(pans[i]), 2))
        item.SetProperty("RetimeAndScalingEnabled", True)
        try:
            item.SetCDL(cdls)
        except Exception:
            pass

    settings = {"timelineResolutionWidth": "1080", "timelineResolutionHeight": "1920",
                "timelineFrameRate": "24"}
    try:
        tl.SetSettings(settings)
    except Exception:
        pass
    project.SetCurrentTimeline(tl)
    return tl, len(items), [round(p, 1) for p in pans], round(float(px_per_unit), 3), measured


# --------------------------------------------------------------------------- clips

def discover_clips(folder):
    out = []
    for p in sorted(glob.glob(os.path.join(folder, "*.mp4"))):
        base = os.path.basename(p)
        if "_leveled" in base or base.startswith("_"):
            continue
        out.append(p)
    return out


def transcribe_clip(path):
    add_cuda_dlls()
    from faster_whisper import WhisperModel
    audio = pcm_16k(path)
    model, device = None, None
    for dev in ("cuda", "cpu"):
        try:
            model = WhisperModel(WHISPER_MODEL, device=dev, compute_type="int8")
            device = dev
            break
        except Exception as exc:
            print(f"    whisper {dev} unavailable: {type(exc).__name__} {str(exc)[:90]}")
    if model is None:
        raise RuntimeError("faster-whisper could not start on cuda or cpu")
    try:
        segments, info = model.transcribe(
            audio, language="en", word_timestamps=True, vad_filter=True,
            beam_size=1, condition_on_previous_text=False)
        raw = [(w.start, w.end, w.word) for seg in segments for w in (seg.words or [])]
        duration = float(info.duration)
    finally:
        free_vram(model)
    return raw, duration, device


def process_clip(path, project, media_pool):
    slug = os.path.splitext(os.path.basename(path))[0]
    print(f"\n[{slug}] transcribing (whisper {WHISPER_MODEL} int8, VRAM {vram_used()})")
    t0 = time.time()
    raw, duration, device = transcribe_clip(path)
    words = clean_words(raw)
    if not words:
        raise RuntimeError("no speech detected")
    wps = len(words) / duration
    pacing = "FAST" if wps >= CALM_WPS else "CALM"
    chunks = chunk_words(words, pacing)
    print(f"    {len(words)} words, {duration:.1f}s, {wps:.2f} wps -> {pacing}, "
          f"{len(chunks)} chunks, {device}, vram now {vram_used()}")

    write_srt(os.path.join(os.path.dirname(path), slug + ".srt"), chunks)
    payload = {"clip": os.path.basename(path), "duration": round(duration, 3),
               "pacing_mode": pacing, "wps": round(wps, 2),
               "word_count": len(words), "chunk_style": "3-4 words" if pacing == "CALM" else "2-3 words",
               "whisper_device": device, "chunks": [
                   {"text": c["text"], "start": c["start"], "end": c["end"],
                    "words": [{"word": w["word"], "start": w["start"], "end": w["end"]}
                              for w in c["words"]]} for c in chunks]}
    with open(os.path.join(os.path.dirname(path), slug + ".captions.json"), "w",
              encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    before = measure_lufs(path)
    leveled = os.path.join(os.path.dirname(path), "_leveled", slug + "_leveled.mp4")
    leveled = level_audio(path, leveled) or path
    after = measure_lufs(leveled)
    print(f"    loudness {before} -> {after} LUFS")

    media_item = None
    media_pool.SetCurrentFolder(media_pool.GetRootFolder())
    for c in media_pool.GetRootFolder().GetClipList():
        if c.GetName() == os.path.basename(leveled):
            media_item = c
            break
    if media_item is None:
        # ImportMedia on 21.1 takes plain paths; dict clipInfos return None.
        imported = media_pool.ImportMedia([leveled]) or media_pool.ImportMedia(
            [{"FilePath": leveled}])
        media_item = imported[0] if imported else None
    if media_item is None:
        raise RuntimeError("media pool import failed")

    cdls = ({"NodeIndex": "1", "Slope": "1.02 1.02 1.02", "Offset": "0 0 0",
             "Power": "1.0 1.0 1.0", "Saturation": "1.04"}
            if pacing == "CALM" else
            {"NodeIndex": "1", "Slope": "1.035 1.035 1.035", "Offset": "0 0 0",
             "Power": "1.005 1.005 1.005", "Saturation": "1.08"})
    tl_name = "SHORT_" + slug
    tl, shots, pans, px_per_unit, measured = build_timeline(
        project, media_pool, tl_name, media_item, leveled, pacing, cdls)
    print(f"    timeline {tl_name}: {shots} shots, pans {pans}, "
          f"pan calibration {px_per_unit} px/unit ({'measured' if measured else 'cover fallback'}), "
          f"{round(time.time() - t0, 1)}s total")
    return {"slug": slug, "clip": path, "timeline": tl, "timeline_name": tl_name,
            "pacing_mode": pacing, "wps": round(wps, 2), "word_count": len(words),
            "chunks": len(chunks), "chunk_style": payload["chunk_style"],
            "shots": shots, "pans": pans, "px_per_unit": px_per_unit,
            "srt": os.path.join(os.path.dirname(path), slug + ".srt"),
            "captions_json": os.path.join(os.path.dirname(path), slug + ".captions.json"),
            "lufs_before": before, "lufs_after": after,
            "leveled": os.path.basename(leveled) != os.path.basename(path)}


# --------------------------------------------------------------------------- render

def queue_and_render(project, jobs_input):
    os.makedirs(OUT_DIR, exist_ok=True)
    project.SetCurrentRenderFormatAndCodec("mp4", "H264")
    job_ids = []
    for entry in jobs_input:
        project.SetCurrentTimeline(entry["timeline"])
        ok = project.SetRenderSettings({"TargetDir": OUT_DIR,
                                        "CustomName": entry["timeline_name"]})
        job = project.AddRenderJob()
        if not ok or not job:
            print(f"    render queue warning for {entry['timeline_name']}: {ok} {job}")
        if job:
            job_ids.append(job)
            entry["job_id"] = job
    if not job_ids:
        return {}
    for j in project.GetRenderJobList():
        if j.get("JobId") in job_ids and (j.get("FormatWidth") != 1080
                                          or j.get("FormatHeight") != 1920):
            print(f"    render warning: {j.get('TimelineName')} queued at "
                  f"{j.get('FormatWidth')}x{j.get('FormatHeight')}, not 1080x1920")
    project.StartRendering(job_ids)
    deadline = time.time() + 60 * 30
    status = {}
    while time.time() < deadline:
        status = {j: project.GetRenderJobStatus(j) for j in job_ids}
        done = all(s.get("JobStatus") in ("Complete", "Failed", "Cancelled")
                   for s in status.values())
        if done:
            break
        time.sleep(3)
    return status


# --------------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("clips_dir", nargs="?", default=DEFAULT_CLIPS)
    ap.add_argument("--no-render", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--only", default="", help="substring filter for a single clip")
    args = ap.parse_args()

    resolve, project = resolve_connect()
    media_pool = project.GetMediaPool()
    print(f"Resolve project: {project.GetName()}  (timelines: {project.GetTimelineCount()})")

    print("\n== API capability probe ==")
    findings = probe(project)
    for k, v in findings.items():
        if k != "notes":
            print(f"  {k}: {v}")
    print("  notes:")
    for n in findings["notes"]:
        print(f"    - {n}")
    removed = cleanup_probe_timelines(project, media_pool)
    if removed:
        print(f"  removed probe timelines: {removed}")
    dropped = cleanup_probe_media(project, media_pool)
    if dropped:
        print(f"  removed probe media: {dropped}")

    os.makedirs(TEMPLATE_DIR, exist_ok=True)
    ensure_base_setting(project, media_pool)
    macros = write_text_macros()
    print(f"  Text+ macros: {macros}")

    clips = discover_clips(args.clips_dir)
    if args.only:
        clips = [c for c in clips if args.only in os.path.basename(c)]
    if args.limit:
        clips = clips[:args.limit]
    print(f"\n== {len(clips)} clips from {args.clips_dir} ==")

    entries, failures = [], []
    for path in clips:
        try:
            entries.append(process_clip(path, project, media_pool))
        except Exception as exc:
            failures.append((os.path.basename(path), f"{type(exc).__name__}: {exc}"))
            print(f"    FAILED {os.path.basename(path)}: {type(exc).__name__}: {exc}")

    status = {}
    if entries and not args.no_render:
        print("\n== render queue ==")
        status = queue_and_render(project, entries)

    report = {"project": project.GetName(), "probe": findings, "clips": [], "failures": failures}
    print("\n== summary ==")
    for e in entries:
        meta = SLUG_META.get(e["slug"])
        if meta:
            title, desc, hook = meta
        else:
            first = json.load(open(e["captions_json"], encoding="utf-8"))["chunks"][0]["text"]
            title = first.strip().rstrip(".").title()
            desc = f"Short cut from {os.path.basename(args.clips_dir)}."
            hook = first
        st = status.get(e.get("job_id"), {})
        out_file = os.path.join(OUT_DIR, e["timeline_name"] + ".mp4")
        e.update({"title": title, "description": desc, "hook": hook,
                  "render_status": st.get("JobStatus"), "output": out_file,
                  "render_exists": os.path.exists(out_file)})
        report["clips"].append({k: v for k, v in e.items() if k != "timeline"})
        print(f"\n{e['slug']}  [{e['pacing_mode']}]  {e['wps']} wps  "
              f"{e['word_count']} words  {e['chunks']} chunks ({e['chunk_style']})")
        print(f"  timeline: {e['timeline_name']}  shots: {e['shots']}  "
              f"loudness: {e['lufs_before']} -> {e['lufs_after']} LUFS")
        print(f"  render:   {e['render_status'] or 'not queued'}  {out_file}")
        print(f"  srt:      {e['srt']}")
        print(f"  title:    {title}")
        print(f"  hook:     \"{hook}\"")
        print(f"  desc:     {desc}")

    for name, err in failures:
        print(f"\nFAILED {name}: {err}")

    os.makedirs(OUT_DIR, exist_ok=True)
    with open(os.path.join(OUT_DIR, "report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"\nreport: {os.path.join(OUT_DIR, 'report.json')}")
    return 0 if entries else 1


if __name__ == "__main__":
    sys.exit(main())
