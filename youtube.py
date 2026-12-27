"""Build timestamp links from a user-supplied YouTube URL.

Pure string handling: this project never contacts YouTube, downloads video or
scrapes captions.
"""
import re
from urllib.parse import parse_qs, urlsplit

VIDEO_ID = re.compile(r"[A-Za-z0-9_-]{11}")
HOSTS = {"youtube.com", "www.youtube.com", "m.youtube.com"}


def video_id(url):
    """Return the 11-character video id, or raise ValueError."""
    url = url.strip()
    if "://" not in url:
        url = "https://" + url
    parts = urlsplit(url)
    host = (parts.hostname or "").lower()
    candidate = ""
    if parts.scheme in {"http", "https"}:
        if host == "youtu.be":
            candidate = parts.path.strip("/").split("/")[0]
        elif host in HOSTS:
            segments = parts.path.strip("/").split("/")
            if segments == ["watch"]:
                candidate = parse_qs(parts.query).get("v", [""])[0]
            elif len(segments) == 2 and segments[0] in {"shorts", "live", "embed"}:
                candidate = segments[1]
    if not VIDEO_ID.fullmatch(candidate):
        raise ValueError("Not a recognised YouTube video URL")
    return candidate


def timestamp_link(vid, start_ms):
    if not VIDEO_ID.fullmatch(vid):
        raise ValueError("Invalid video id")
    return f"https://www.youtube.com/watch?v={vid}&t={start_ms // 1000}s"
