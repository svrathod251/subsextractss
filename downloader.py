"""
downloader.py
Wraps yt-dlp to pull a video (and its metadata) from a URL, translating
its many failure modes into the actionable error categories described
in the PRD (invalid URL, private video, age-restricted, network error,
unsupported codec at download time).
"""

import os
import uuid
from dataclasses import dataclass
from typing import Optional

from config import DOWNLOADS_DIR
from utils import get_logger

logger = get_logger("downloader")


class DownloadError(Exception):
    """Raised with a `category` attribute so the UI can show a targeted message."""

    def __init__(self, message: str, category: str = "unknown"):
        super().__init__(message)
        self.category = category


@dataclass
class DownloadResult:
    filepath: str
    title: str
    duration: float
    uploader: Optional[str] = None
    source_url: Optional[str] = None


def _classify_ytdlp_error(err_text: str) -> str:
    text = err_text.lower()
    if "confirm you" in text and "bot" in text:
        return "bot_check"
    if "private video" in text:
        return "private_video"
    if "age" in text and "restrict" in text:
        return "age_restricted"
    if "unable to download webpage" in text or "urlopen error" in text or "network" in text:
        return "network_error"
    if "unsupported url" in text or "is not a valid url" in text:
        return "invalid_url"
    if "video unavailable" in text:
        return "video_unavailable"
    return "unknown"


class VideoDownloader:
    """Downloads a single video for processing. Requires the `yt-dlp` package."""

    def __init__(self, output_dir: str = DOWNLOADS_DIR):
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)

    def download(self, url: str, progress_hook=None,
                 cookies_file: Optional[str] = None,
                 cookies_from_browser: Optional[str] = None) -> DownloadResult:
        try:
            import yt_dlp
        except ImportError as exc:
            raise DownloadError(
                "yt-dlp is not installed. Run `pip install -r requirements.txt`.",
                category="missing_dependency",
            ) from exc

        job_id = uuid.uuid4().hex[:8]
        out_template = os.path.join(self.output_dir, f"{job_id}_%(title).80s.%(ext)s")

        ydl_opts = {
            "outtmpl": out_template,
            "format": "bestvideo[ext=mp4]+bestaudio[ext=m4a]/best[ext=mp4]/best",
            "merge_output_format": "mp4",
            "noplaylist": True,
            "quiet": True,
            "no_warnings": True,
            "retries": 3,
            "socket_timeout": 30,
        }
        if progress_hook:
            ydl_opts["progress_hooks"] = [progress_hook]
        if cookies_file:
            if not os.path.exists(cookies_file):
                raise DownloadError(f"Cookies file not found: {cookies_file}", category="invalid_cookies")
            ydl_opts["cookiefile"] = cookies_file
        elif cookies_from_browser:
            # yt-dlp expects a tuple like ("chrome",) or ("firefox", profile, keyring, container)
            ydl_opts["cookiesfrombrowser"] = (cookies_from_browser,)

        try:
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                info = ydl.extract_info(url, download=True)
                filepath = ydl.prepare_filename(info)
                # merge_output_format may change extension after post-processing
                if not os.path.exists(filepath):
                    base, _ = os.path.splitext(filepath)
                    candidate = base + ".mp4"
                    if os.path.exists(candidate):
                        filepath = candidate
        except yt_dlp.utils.DownloadError as exc:
            category = _classify_ytdlp_error(str(exc))
            logger.error("Download failed [%s]: %s", category, exc)
            raise DownloadError(str(exc), category=category) from exc
        except Exception as exc:  # noqa: BLE001 - surface anything unexpected
            logger.exception("Unexpected download failure")
            raise DownloadError(str(exc), category="unknown") from exc

        if not os.path.exists(filepath):
            raise DownloadError("Download completed but output file was not found.",
                                 category="unknown")

        logger.info("Downloaded '%s' -> %s", info.get("title"), filepath)
        return DownloadResult(
            filepath=filepath,
            title=info.get("title", "video"),
            duration=float(info.get("duration") or 0.0),
            uploader=info.get("uploader"),
            source_url=url,
        )


USER_FACING_MESSAGES = {
    "invalid_url": "That doesn't look like a valid, supported video URL.",
    "private_video": "This video is private and can't be downloaded.",
    "age_restricted": "This video is age-restricted; sign-in-required content isn't supported.",
    "network_error": "A network error interrupted the download. Check your connection and retry.",
    "video_unavailable": "This video is unavailable (removed, region-blocked, or deleted).",
    "missing_dependency": "A required package is missing. See the error for install instructions.",
    "bot_check": ("YouTube is asking to verify you're not a bot (common on cloud/datacenter IPs "
                   "like Cloud Shell). Export cookies from a signed-in browser session and provide "
                   "the cookies.txt file below, or set 'Cookies from browser' if running locally."),
    "invalid_cookies": "The cookies file path you provided doesn't exist or couldn't be read.",
    "unknown": "The download failed for an unexpected reason. Check the logs for details.",
}
