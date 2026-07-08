"""
app.py
Gradio web UI and end-to-end orchestration for Hardcoded Subtitle
Extractor Pro. Run with `python app.py` (see start.sh / README.md).
"""

import os
import threading
import time
import traceback
import uuid
from typing import List, Optional

import gradio as gr
import pandas as pd

import config as cfg_module
from config import AppConfig, LANGUAGES, DETECTION_MODES, OCR_BACKENDS, CACHE_DIR, OUTPUT_DIR
import downloader
import video_processor
import frame_extractor
import subtitle_detector
import ocr_engine
import synchronizer
import subtitle_editor
import exporter
import history
from utils import get_logger, get_system_stats, format_eta

logger = get_logger("app")

EMPTY_DF = pd.DataFrame(columns=["start", "end", "text"])


# --------------------------------------------------------------------------- #
# Video source handlers
# --------------------------------------------------------------------------- #
def handle_download(url: str, cookies_file, cookies_from_browser: str):
    """Generator version: downloads run in a background thread while this
    yields periodic status updates. This keeps the HTTP/websocket connection
    alive during long downloads — a single long blocking call is what causes
    reverse proxies (e.g. Cloud Shell's Web Preview) to drop the connection
    and show 'Connection to the server was lost'."""
    if not url or not url.strip():
        yield None, "Please paste a video URL first.", None
        return

    cookies_path = None
    if cookies_file:
        cookies_path = cookies_file if isinstance(cookies_file, str) else cookies_file.name
    browser = cookies_from_browser.strip().lower() if cookies_from_browser and cookies_from_browser.strip() else None

    progress = {"status": "starting", "pct": "", "speed": "", "eta": ""}
    outcome: dict = {}

    def hook(d):
        if d.get("status") == "downloading":
            progress["status"] = "downloading"
            progress["pct"] = (d.get("_percent_str") or "").strip()
            progress["speed"] = (d.get("_speed_str") or "").strip()
            progress["eta"] = (d.get("_eta_str") or "").strip()
        elif d.get("status") == "finished":
            progress["status"] = "finalizing (merging audio/video)"

    def worker():
        try:
            outcome["result"] = downloader.VideoDownloader().download(
                url.strip(), progress_hook=hook,
                cookies_file=cookies_path, cookies_from_browser=browser,
            )
        except Exception as exc:  # noqa: BLE001 - captured for the generator to inspect
            outcome["error"] = exc

    thread = threading.Thread(target=worker, daemon=True)
    thread.start()

    yield None, "⬇️ Starting download...", None
    while thread.is_alive():
        time.sleep(1.0)
        msg = f"⬇️ {progress['status'].capitalize()}... {progress['pct']} {progress['speed']} ETA {progress['eta']}"
        yield None, msg.strip(), None
    thread.join()

    if "error" in outcome:
        exc = outcome["error"]
        if isinstance(exc, downloader.DownloadError):
            msg = downloader.USER_FACING_MESSAGES.get(exc.category, str(exc))
            yield None, f"⚠️ Download failed: {msg}", None
        else:
            logger.exception("Unexpected error during download")
            yield None, f"⚠️ Unexpected error: {exc}", None
        return

    result = outcome["result"]
    try:
        meta = video_processor.get_metadata(result.filepath)
        info_md = (
            f"**{result.title}**  \n"
            f"Duration: {meta.duration:.1f}s · {meta.width}x{meta.height} · "
            f"{meta.fps:.1f} FPS · codec: {meta.codec}"
        )
        yield result.filepath, info_md, result.filepath
    except video_processor.VideoValidationError as exc:
        yield result.filepath, f"⚠️ Downloaded, but metadata read failed: {exc}", result.filepath


def handle_upload(file):
    if file is None:
        return None, "No file uploaded.", None
    filepath = file if isinstance(file, str) else file.name
    try:
        meta = video_processor.get_metadata(filepath)
        info_md = (
            f"**{os.path.basename(filepath)}**  \n"
            f"Duration: {meta.duration:.1f}s · {meta.width}x{meta.height} · "
            f"{meta.fps:.1f} FPS · codec: {meta.codec}"
        )
        return filepath, info_md, filepath
    except video_processor.VideoValidationError as exc:
        return None, f"⚠️ {exc}", None


# --------------------------------------------------------------------------- #
# Core pipeline (generator so the UI can stream progress)
# --------------------------------------------------------------------------- #
def run_pipeline(filepath: Optional[str], language: str, ocr_backend: str,
                  confidence_pct: float, sampling_fps: float, detection_mode: str,
                  min_dur: float, max_dur: float, use_gpu: bool):
    if not filepath:
        yield ("⚠️ No video loaded. Download a URL or upload a file first.",
               EMPTY_DF, None, "")
        return

    start_time = time.time()
    cfg = AppConfig(
        language=language, ocr_backend=ocr_backend,
        confidence_threshold=confidence_pct / 100.0,
        sampling_fps=sampling_fps, detection_mode=detection_mode,
        min_subtitle_duration=min_dur, max_subtitle_duration=max_dur,
        use_gpu=use_gpu,
    )

    def status(stage: str, frac: float, extra: str = "") -> str:
        elapsed = time.time() - start_time
        eta = format_eta(elapsed, frac)
        stats = get_system_stats()
        gpu_line = f"GPU: {stats['gpu_name']}" if stats["gpu_available"] else "GPU: not detected (CPU mode)"
        return (
            f"**Stage:** {stage}  \n"
            f"Progress: {frac * 100:.0f}% · Elapsed: {elapsed:.0f}s · ETA: {eta:.0f}s  \n"
            f"CPU: {stats['cpu_percent']}% · Memory: {stats['memory_percent']}% "
            f"({stats['memory_used_mb']} MB) · {gpu_line}  \n"
            f"{extra}"
        )

    try:
        yield (status("Reading metadata", 0.02), EMPTY_DF, None, "")
        meta = video_processor.get_metadata(filepath)

        job_cache_dir = os.path.join(CACHE_DIR, uuid.uuid4().hex[:8])

        # ---- Region detection: sample a handful of frames up front ----
        yield (status("Detecting subtitle region", 0.06), EMPTY_DF, None, "")
        sample_frames = []
        fx = frame_extractor.FrameExtractor(filepath, sampling_fps=max(0.5, sampling_fps / 4))
        for i, fr in enumerate(fx.iter_frames()):
            sample_frames.append(fr.image)
            if i >= 12:
                break
        regions = subtitle_detector.resolve_regions(detection_mode, sample_frames)

        # ---- Frame extraction + OCR ----
        engine = ocr_engine.OCREngine(backend=ocr_backend, language_code=cfg.language_code(),
                                       use_gpu=use_gpu)
        frame_extractor_full = frame_extractor.FrameExtractor(filepath, sampling_fps=sampling_fps)
        estimated_frames = frame_extractor_full.estimated_sample_count(meta.duration)

        frame_results: List[synchronizer.FrameOCR] = []
        confidences: List[float] = []

        for i, fr in enumerate(frame_extractor_full.iter_frames(cache_dir=None)):
            texts = []
            confs = []
            for region in regions:
                crop = subtitle_detector.crop_frame(fr.image, region.box_frac)
                ocr_results = engine.run(crop)
                combined = engine.combined_text(ocr_results)
                if combined.text:
                    texts.append(combined.text)
                    confs.append(combined.confidence)

            merged_text = " ".join(texts)
            merged_conf = sum(confs) / len(confs) if confs else 0.0
            frame_results.append(synchronizer.FrameOCR(
                timestamp=fr.timestamp, text=merged_text, confidence=merged_conf,
            ))
            if confs:
                confidences.extend(confs)

            if i % 5 == 0 or i == estimated_frames - 1:
                frac = 0.10 + 0.75 * min(1.0, (i + 1) / max(1, estimated_frames))
                avg_conf = (sum(confidences) / len(confidences)) if confidences else 0.0
                extra = (f"Frame {i + 1}/{estimated_frames} · "
                         f"Subtitles found so far: {sum(1 for t in frame_results if t.text)} · "
                         f"Avg OCR confidence: {avg_conf * 100:.0f}%")
                yield (status(f"OCR ({engine.backend})", frac, extra), EMPTY_DF, None, "")

        # ---- Synchronization ----
        yield (status("Synchronizing timings", 0.90), EMPTY_DF, None, "")
        segments = synchronizer.build_segments(
            frame_results, language_code=cfg.language_code(),
            confidence_threshold=cfg.confidence_threshold,
            similarity_threshold=cfg.similarity_merge_threshold,
            min_duration=cfg.min_subtitle_duration, max_duration=cfg.max_subtitle_duration,
        )
        segments = synchronizer.merge_duplicate_adjacent(segments)
        rows = synchronizer.to_editor_rows(segments)
        df = pd.DataFrame(rows) if rows else EMPTY_DF.copy()

        final_msg = status("Done", 1.0, f"Generated {len(rows)} subtitle segments.")
        yield (final_msg, df, meta, "")

    except video_processor.VideoValidationError as exc:
        yield (f"⚠️ Video error: {exc}", EMPTY_DF, None, "")
    except Exception as exc:  # noqa: BLE001
        logger.exception("Pipeline failed")
        yield (f"⚠️ Processing failed: {exc}\n\n{traceback.format_exc(limit=3)}", EMPTY_DF, None, "")


# --------------------------------------------------------------------------- #
# Subtitle editor callbacks
# --------------------------------------------------------------------------- #
def _df_to_rows(df: pd.DataFrame) -> List[dict]:
    if df is None or len(df) == 0:
        return []
    return df.to_dict("records")


def _rows_to_df(rows: List[dict]) -> pd.DataFrame:
    return pd.DataFrame(rows) if rows else EMPTY_DF.copy()


def editor_merge(df: pd.DataFrame, indices_str: str):
    try:
        indices = [int(x.strip()) - 1 for x in indices_str.split(",") if x.strip() != ""]
        rows = subtitle_editor.merge_rows(_df_to_rows(df), indices)
        return _rows_to_df(rows), "Merged rows " + indices_str
    except Exception as exc:
        return df, f"⚠️ Merge failed: {exc}"


def editor_split(df: pd.DataFrame, row_index_str: str, char_index_str: str):
    try:
        idx = int(row_index_str.strip()) - 1
        char_idx = int(char_index_str.strip())
        rows = subtitle_editor.split_row(_df_to_rows(df), idx, char_idx)
        return _rows_to_df(rows), f"Split row {row_index_str}"
    except Exception as exc:
        return df, f"⚠️ Split failed: {exc}"


def editor_search_replace(df: pd.DataFrame, find: str, replace: str, use_regex: bool):
    try:
        rows = subtitle_editor.search_replace(_df_to_rows(df), find, replace, use_regex=use_regex)
        return _rows_to_df(rows), "Replaced all occurrences."
    except Exception as exc:
        return df, f"⚠️ Search/replace failed: {exc}"


def editor_delete(df: pd.DataFrame, indices_str: str):
    try:
        indices = [int(x.strip()) - 1 for x in indices_str.split(",") if x.strip() != ""]
        rows = subtitle_editor.delete_rows(_df_to_rows(df), indices)
        return _rows_to_df(rows), "Deleted rows " + indices_str
    except Exception as exc:
        return df, f"⚠️ Delete failed: {exc}"


def editor_validate(df: pd.DataFrame):
    problems = subtitle_editor.validate_rows(_df_to_rows(df))
    return "✅ No issues found." if not problems else "⚠️ " + " | ".join(problems)


# --------------------------------------------------------------------------- #
# Export + history callbacks
# --------------------------------------------------------------------------- #
def do_export(df: pd.DataFrame, formats: List[str], make_zip: bool,
              source_path: Optional[str], language: str, project_name: str):
    rows = _df_to_rows(df)
    if not rows:
        return None, "⚠️ Nothing to export yet — process a video first."

    basename = (project_name or "subtitles").strip().replace(" ", "_") or "subtitles"
    metadata = {"source": source_path, "language": language, "count": len(rows)}
    written = exporter.export_all(rows, OUTPUT_DIR, basename, formats, metadata=metadata)

    report_path = None
    if written:
        report_path = exporter.write_processing_report(
            OUTPUT_DIR, basename,
            {"source": source_path, "language": language, "formats": list(written.keys()),
             "segment_count": len(rows)},
        )

    all_paths = list(written.values())
    if make_zip and all_paths:
        zip_path = exporter.package_zip(all_paths + ([report_path] if report_path else []),
                                         OUTPUT_DIR, basename)
        all_paths.append(zip_path)

    duration = rows[-1]["end"] if rows else 0.0
    history.add_job(basename, source_path or "unknown", written, duration, language)

    return all_paths, f"✅ Exported {len(written)} format(s): {', '.join(written.keys())}"


def refresh_history():
    jobs = history.list_jobs()
    if not jobs:
        return pd.DataFrame(columns=["date", "project_name", "language", "duration", "status", "id"])
    rows = [{"date": j["date"], "project_name": j["project_name"], "language": j["language"],
             "duration": round(j["duration"], 1), "status": j["status"], "id": j["id"]} for j in jobs]
    return pd.DataFrame(rows)


def reopen_job(job_id: str):
    job = history.get_job(job_id.strip()) if job_id else None
    if not job:
        return EMPTY_DF, "⚠️ Job ID not found."
    srt_path = job["output"].get("srt")
    if not srt_path or not os.path.exists(srt_path):
        return EMPTY_DF, "⚠️ Output file for this job is missing on disk."

    # Minimal SRT re-parse for reopening into the editor.
    import re
    text = open(srt_path, encoding="utf-8").read()
    blocks = re.split(r"\n\s*\n", text.strip())
    rows = []
    ts_pat = re.compile(r"(\d\d):(\d\d):(\d\d),(\d\d\d)\s*-->\s*(\d\d):(\d\d):(\d\d),(\d\d\d)")

    def to_sec(h, m, s, ms):
        return int(h) * 3600 + int(m) * 60 + int(s) + int(ms) / 1000.0

    for block in blocks:
        lines = block.splitlines()
        for line in lines:
            m = ts_pat.search(line)
            if m:
                start = to_sec(*m.groups()[0:4])
                end = to_sec(*m.groups()[4:8])
                idx = lines.index(line)
                text_lines = lines[idx + 1:]
                rows.append({"start": start, "end": end, "text": " ".join(text_lines).strip()})
                break
    return _rows_to_df(rows), f"Reopened job {job_id} ({len(rows)} rows)."


# --------------------------------------------------------------------------- #
# Batch queue (list of URLs/files processed sequentially)
# --------------------------------------------------------------------------- #
def queue_add(queue_state: list, url: str, file):
    item = url.strip() if url and url.strip() else (file if isinstance(file, str) else (file.name if file else None))
    if not item:
        return queue_state, pd.DataFrame({"item": queue_state}) if queue_state else pd.DataFrame(columns=["item"])
    queue_state = queue_state + [item]
    return queue_state, pd.DataFrame({"item": queue_state})


def queue_clear(_queue_state: list):
    return [], pd.DataFrame(columns=["item"])


# --------------------------------------------------------------------------- #
# UI layout
# --------------------------------------------------------------------------- #
def build_ui() -> gr.Blocks:
    with gr.Blocks(title="Hardcoded Subtitle Extractor Pro") as demo:
        gr.Markdown("# 🎬 Hardcoded Subtitle Extractor Pro")
        gr.Markdown(
            "Extract burned-in subtitles from YouTube videos or local files, "
            "sync them automatically, edit, and export to SRT / VTT / TXT / JSON."
        )

        filepath_state = gr.State(None)
        queue_state = gr.State([])

        with gr.Tab("Extract"):
            with gr.Row():
                with gr.Column(scale=1):
                    gr.Markdown("### 1. Video Source")
                    url_box = gr.Textbox(label="YouTube / video URL",
                                          placeholder="https://youtube.com/watch?v=...")
                    with gr.Accordion("YouTube sign-in / cookies (fixes 'Sign in to confirm you're not a bot')", open=False):
                        gr.Markdown(
                            "YouTube often blocks downloads from cloud/datacenter IPs (Cloud Shell, "
                            "most VPS/cloud VMs) unless you pass cookies from a signed-in browser "
                            "session. Export cookies with a browser extension like 'Get cookies.txt "
                            "LOCALLY' (or `yt-dlp --cookies-from-browser chrome --cookies cookies.txt "
                            "<url>` run once locally) and upload the file here. If you're running "
                            "this app on your own machine (not a remote/cloud shell), 'Cookies from "
                            "browser' can read them directly instead."
                        )
                        cookies_file_box = gr.File(label="cookies.txt (Netscape format)", file_types=[".txt"])
                        cookies_browser_box = gr.Textbox(
                            label="...or cookies from browser (local runs only)",
                            placeholder="chrome / firefox / edge / brave / safari (leave blank if uploading a file above)",
                        )
                    download_btn = gr.Button("⬇️ Download")
                    upload_box = gr.File(label="...or upload a local video",
                                         file_types=[".mp4", ".mkv", ".avi", ".mov", ".webm", ".flv", ".ts"])
                    source_info = gr.Markdown("No video loaded yet.")
                    video_preview = gr.Video(label="Preview", interactive=False)

                    gr.Markdown("### 2. OCR Settings")
                    language_dd = gr.Dropdown(list(LANGUAGES.keys()), value="English", label="Language")
                    backend_dd = gr.Dropdown(OCR_BACKENDS, value="paddleocr", label="OCR backend")
                    confidence_slider = gr.Slider(50, 100, value=60, step=1, label="OCR confidence threshold (%)")
                    fps_slider = gr.Slider(1, 30, value=2, step=1, label="Sampling FPS")
                    mode_radio = gr.Radio(DETECTION_MODES, value="Auto", label="Subtitle detection mode")
                    with gr.Accordion("Advanced sync settings", open=False):
                        min_dur_slider = gr.Slider(0.1, 3.0, value=0.5, step=0.1, label="Min subtitle duration (s)")
                        max_dur_slider = gr.Slider(2.0, 15.0, value=7.0, step=0.5, label="Max subtitle duration (s)")
                        gpu_checkbox = gr.Checkbox(value=False, label="Use GPU (if available)")

                    process_btn = gr.Button("▶️ Process", variant="primary")

                with gr.Column(scale=1):
                    gr.Markdown("### 3. Processing")
                    status_md = gr.Markdown("Idle.")

                    gr.Markdown("### 4. Subtitle Editor")
                    editor_df = gr.Dataframe(
                        value=EMPTY_DF, headers=["start", "end", "text"],
                        datatype=["number", "number", "str"], row_count=(0, "dynamic"),
                        col_count=(3, "fixed"), interactive=True, label="Subtitles (editable)",
                    )
                    with gr.Row():
                        merge_idx = gr.Textbox(label="Merge rows (e.g. 2,3)", scale=2)
                        merge_btn = gr.Button("Merge", scale=1)
                    with gr.Row():
                        split_row_idx = gr.Textbox(label="Split row #", scale=1)
                        split_char_idx = gr.Textbox(label="Split at character #", scale=1)
                        split_btn = gr.Button("Split", scale=1)
                    with gr.Row():
                        find_box = gr.Textbox(label="Find")
                        replace_box = gr.Textbox(label="Replace")
                        regex_check = gr.Checkbox(label="Regex", value=False)
                        replace_btn = gr.Button("Replace all")
                    with gr.Row():
                        delete_idx = gr.Textbox(label="Delete rows (e.g. 4,5)", scale=2)
                        delete_btn = gr.Button("Delete", scale=1)
                        validate_btn = gr.Button("Validate", scale=1)
                    editor_msg = gr.Markdown("")

                    gr.Markdown("### 5. Export")
                    project_name_box = gr.Textbox(label="Project name", value="subtitles")
                    formats_check = gr.CheckboxGroup(["srt", "vtt", "txt", "json"], value=["srt"],
                                                       label="Export formats")
                    zip_check = gr.Checkbox(label="Package as ZIP (includes processing report)", value=False)
                    export_btn = gr.Button("💾 Export")
                    export_files = gr.File(label="Download exported files", file_count="multiple")
                    export_msg = gr.Markdown("")

            meta_state = gr.State(None)

            download_btn.click(handle_download, inputs=[url_box, cookies_file_box, cookies_browser_box],
                                outputs=[filepath_state, source_info, video_preview])
            upload_box.change(handle_upload, inputs=[upload_box],
                               outputs=[filepath_state, source_info, video_preview])

            process_btn.click(
                run_pipeline,
                inputs=[filepath_state, language_dd, backend_dd, confidence_slider, fps_slider,
                        mode_radio, min_dur_slider, max_dur_slider, gpu_checkbox],
                outputs=[status_md, editor_df, meta_state, editor_msg],
            )

            merge_btn.click(editor_merge, inputs=[editor_df, merge_idx], outputs=[editor_df, editor_msg])
            split_btn.click(editor_split, inputs=[editor_df, split_row_idx, split_char_idx],
                             outputs=[editor_df, editor_msg])
            replace_btn.click(editor_search_replace, inputs=[editor_df, find_box, replace_box, regex_check],
                               outputs=[editor_df, editor_msg])
            delete_btn.click(editor_delete, inputs=[editor_df, delete_idx], outputs=[editor_df, editor_msg])
            validate_btn.click(editor_validate, inputs=[editor_df], outputs=[editor_msg])

            export_btn.click(
                do_export,
                inputs=[editor_df, formats_check, zip_check, filepath_state, language_dd, project_name_box],
                outputs=[export_files, export_msg],
            )

        with gr.Tab("Batch queue"):
            gr.Markdown(
                "Queue multiple URLs or files, then process them one at a time. "
                "Each job uses the OCR settings configured in the Extract tab."
            )
            with gr.Row():
                batch_url = gr.Textbox(label="Add URL to queue")
                batch_file = gr.File(label="...or add a local file")
                batch_add_btn = gr.Button("Add to queue")
                batch_clear_btn = gr.Button("Clear queue")
            queue_table = gr.Dataframe(value=pd.DataFrame(columns=["item"]), label="Queue", interactive=False)

            batch_add_btn.click(queue_add, inputs=[queue_state, batch_url, batch_file],
                                 outputs=[queue_state, queue_table])
            batch_clear_btn.click(queue_clear, inputs=[queue_state], outputs=[queue_state, queue_table])
            gr.Markdown(
                "_Note: process each queued item from the Extract tab (paste the URL or "
                "select the file, then Process) — this keeps progress reporting and the "
                "editor in sync with a single active job, avoiding partial/garbled output "
                "from running multiple OCR jobs concurrently on typical hardware._"
            )

        with gr.Tab("History"):
            gr.Markdown("Previously completed jobs (stored in `output/history.json`).")
            history_table = gr.Dataframe(value=refresh_history(), interactive=False)
            with gr.Row():
                refresh_btn = gr.Button("Refresh")
                reopen_id_box = gr.Textbox(label="Job ID to reopen")
                reopen_btn = gr.Button("Reopen into editor")
            history_msg = gr.Markdown("")

            refresh_btn.click(refresh_history, outputs=[history_table])
            reopen_btn.click(reopen_job, inputs=[reopen_id_box], outputs=[editor_df, history_msg])

    return demo


if __name__ == "__main__":
    app = build_ui()
    app.queue(default_concurrency_limit=3).launch(
        server_name="0.0.0.0",
        server_port=int(os.environ.get("PORT", 7860)),
        show_error=True,
    )
