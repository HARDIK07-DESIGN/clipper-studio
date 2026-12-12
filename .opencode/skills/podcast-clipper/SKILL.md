---
name: podcast-clipper
version: 2.0.0
description: Local-first, FFmpeg-primary Podcast & Streamer Clipping Pipeline. Ingest a long video (yt-dlp + Brave cookies), transcribe with faster-whisper small/int8 on CUDA (batched inference), render clean 9:16 Shorts (OpenCV Haar face tracking, -14 LUFS loudnorm, LUT/captions/banners OFF by default), then optionally upload to YouTube. DaVinci Resolve Studio 21 is rescue-only via send_clip_to_resolve.
---

# Podcast & Streamer Clipper

Local-first clipping pipeline living at `./`, controlled end-to-end through the `clipper-studio` MCP server (`./clipper_mcp.py`) and a persistent `./state.json` tracker.

## Default flow (no DaVinci Resolve)

1. `ingest_video(source, max_height=1080, use_brave_cookies=True)`
   - Downloads via yt-dlp with `--cookies-from-browser brave`, auto-retrying without cookies if Brave locks its DB or isn't logged in.
   - Also accepts a local file path (registers it directly without yt-dlp).
   - Saves merged `.mp4` into `./downloads\`.
   - Reuses an existing download when the same `source` was already ingested (per `state.json`).
   - Returns `job_id`, `video_path`, `title`, `duration_sec`.

2. `transcribe_video(video_path, language="", custom_glossary="", max_minutes=0)`
   - Extracts 16 kHz mono WAV via FFmpeg (`wave`+numpy loader — bypasses PyAV/av incompatibility).
   - Runs faster-whisper `small`, `device="cuda"`, `compute_type="int8"`, `word_timestamps=True`, `task="transcribe"`.
   - Uses `BatchedInferencePipeline` with `batch_size=8, vad_filter=True` (5x-8x faster than non-batched).
   - Optional `language` (`"en"`, `"hi"`, auto for Hinglish); `custom_glossary` is passed as `initial_prompt`.
   - If `max_minutes > 0`, only transcribes the first N minutes (fast smoke-test path).
   - Saves `<job_id>_transcript.json`, then immediately frees VRAM (`del model; gc.collect(); torch.cuda.empty_cache()`) — RTX 3050 = 4 GB VRAM.
   - Returns formatted timestamped transcript so OpenCode can pick the strongest viral hooks.

3. OpenCode selects 5–7 high-retention clips (30–55s each, strong opening hook in first 1–3s, clean ending on a complete punchline/takeaway) across the full podcast.

4. `render_clips_ffmpeg(video_path, transcript_json_path, clips_spec_json, lut_name="podcast_clean.cube", apply_lut=False, burn_captions=False, add_hook_banner=False)`
   - `clips_spec_json`: `[{"name","start","end","hook_banner","title","description"}]`.
   - **Defaults are clean:** `apply_lut=False`, `burn_captions=False`, `add_hook_banner=False` → `*_final.mp4` is caption-free, banner-free, LUT-free vertical `1080x1920` video with `-14 LUFS` normalized audio.
   - LUT disabled by default because `podcast_clean.cube` (or FFmpeg 9.1 `lut3d`) caused a blue color shift / inverted skin tones. The LUT file exists at `./presets\podcast_clean.cube` (identity color mapping, S-curve only) and can be re-enabled with `apply_lut=True`.
   - OpenCV Haar cascade face detection (not mediapipe — mediapipe 1.3.0 tasks API is broken on this build) with median temporal smoothing → single-speaker 9:16 crop (headroom-biased, no jitter) or two-speaker top/bottom split.
   - Writes TWO outputs per clip:
     - Rescue assets: `./clips\<job_id>\<name>_clean.mp4` + `<name>.srt` + `<name>.ass` (ready for DaVinci Resolve Studio 21).
     - Upload-ready Short: `./exports\<job_id>\<name>_final.mp4` (`libx264 -crf 18 -preset fast`, `-14 LUFS loudnorm`, no LUT, no banner, no burned captions by default).
   - Generates `<name>_preview.jpg` 4-frame contact sheet (10%/35%/65%/90%) in `exports\<job_id>\` for visual QA before upload.
   - Updates `state.json`.

5. Inspect `*_preview.jpg` contact sheet (vision if available) to confirm framing and color before upload.

6. `upload_youtube_short(video_path, title, description, tags, privacy_status="private", publish_at_iso="")`
   - OAuth via `./credentials\client_secret.json` (saves `token.json` after first browser auth).
   - YouTube Data API v3 `videos().insert`; appends `#Shorts`; supports `publishAt` scheduling.
   - Logs `video_id` in `state.json` to prevent duplicate uploads; returns the YouTube Studio URL.
   - **Do not call unless explicitly asked to upload.**

## Rescue flow (only when asked)

If captions have transcription errors or you want custom B-roll, call `send_clip_to_resolve(clean_clip_path, srt_path="", project_name="Shorts_Manual_Edit")` on that clip's `*_clean.mp4` + `.srt`. It connects to DaVinci Resolve Studio 21, opens/creates `project_name`, builds a `1080x1920` vertical timeline, imports the clip + `.srt` into the Media Pool, appends to the timeline, and opens the Edit page. Do NOT render through Resolve by default.

## Hardware & VRAM rules

Windows 11, RTX 3050 (4 GB VRAM), i5-12500H, 16 GB RAM. `faster-whisper` small/int8 on CUDA only; VRAM freed immediately after transcription. FFmpeg is the default render engine; DaVinci Resolve is on-demand rescue only.

## Fixes applied

- **Blue color shift:** `apply_lut=False` by default; `podcast_clean.cube` regenerated as identity color + S-curve only (no channel shifting).
- **Burned captions/banners:** `burn_captions=False`, `add_hook_banner=False` by default; per-clip `.srt` sidecars still saved in `clips\<job_id>\` for your own captioning workflow.
- **Windows stdio deadlock:** `stdin=subprocess.DEVNULL` on all `subprocess.run()` calls.
- **CUDA DLLs:** `nvidia-cublas-cu12` + `nvidia-cudnn-cu12` installed; `CT2_CUDA_ALLOCATOR=cub_caching` + `os.add_dll_directory()` at startup.
- **PyAV/av incompatibility:** WAV loaded via Python `wave` + numpy instead of `av.open()`.
- **Mediapipe 1.3.0:** Replaced with OpenCV `CascadeClassifier` Haar frontal-face detection.
- **Cropped heads:** the single-speaker crop now anchors on the estimated hairline (face-box top − 0.75·face_h) instead of the face centre, so podcast cameras that frame the head near the top edge no longer lose the hair.
- **Unusable SRT:** `build_srt` now emits word-level cues (≤6 s / ~84 chars, split on sentence ends) clamped to the clip window, instead of one 30 s cue per Whisper segment.

## Directories

- `./downloads\` — raw merged `.mp4` sources
- `./clips\<job_id>\` — rescue assets (`*_clean.mp4`, `.srt`, `.ass`) + `<job_id>_transcript.json`
- `./exports\<job_id>\` — clean Shorts (`*_final.mp4`) + `*_preview.jpg` contact sheets
- `./presets\` — `.cube` LUTs (`podcast_clean.cube`) and `.drx` grades
- `./credentials\` — `client_secret.json` + `token.json`
- `./state.json` — download/upload/clip tracker
