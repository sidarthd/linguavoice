import base64
import ipaddress
import json
import mimetypes
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from collections import defaultdict, deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
INDEX_HTML = BASE_DIR / "index.html"
JOBS_DIR = Path(tempfile.gettempdir()) / "linguavoice_jobs"
JOBS_DIR.mkdir(parents=True, exist_ok=True)

GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "").strip()
YTDLP_COOKIES_B64 = os.environ.get("YTDLP_COOKIES_B64", "").strip()
YTDLP_COOKIES = os.environ.get("YTDLP_COOKIES", "").strip()
YTDLP_PROXY = os.environ.get("YTDLP_PROXY", "").strip()
DEFAULT_MODEL = "gemini-3.5-flash-lite"
DEFAULT_TTS_MODEL = "gemini-3.8-flash-tts"
MAX_BODY_BYTES = 25 * 1024 * 1024  # 25 MB max per Gemini JSON request
MAX_VIDEO_BYTES = 150 * 1024 * 1024  # 150 MB max per source video
MAX_DUB_AUDIO_BYTES = 80 * 1024 * 1024  # 80 MB max per dubbed WAV upload
JOB_TTL_SEC = 6 * 60 * 60  # Clean up temp video jobs after 6 hours of inactivity
RATE_LIMIT_WINDOW_SEC = 60
RATE_LIMIT_MAX_REQ = 60  # requests per IP per minute

MODEL_RE = re.compile(r"^gemini-[a-zA-Z0-9._-]+$")
JOB_ID_RE = re.compile(r"^[a-f0-9]{32}$")
DURATION_RE = re.compile(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)")
_ip_hits: dict[str, deque[float]] = defaultdict(deque)


def is_rate_limited(ip: str) -> bool:
    now = time.time()
    q = _ip_hits[ip]
    cutoff = now - RATE_LIMIT_WINDOW_SEC
    while q and q[0] < cutoff:
        q.popleft()
    if len(q) >= RATE_LIMIT_MAX_REQ:
        return True
    q.append(now)
    return False


def get_ffmpeg_bin() -> str | None:
    found = shutil.which("ffmpeg")
    if found:
        return found
    try:
        import imageio_ffmpeg  # type: ignore

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


PYDEPS_DIR = Path(tempfile.gettempdir()) / "lv_pydeps"
YTDLP_ZIPAPP = PYDEPS_DIR / "yt-dlp"
YTDLP_RELEASE_URL = "https://github.com/yt-dlp/yt-dlp/releases/latest/download/yt-dlp"
_ytdlp_lock = threading.Lock()
_ytdlp_install_attempted = False
_last_ytdlp_error: str = ""


def _ytdlp_env() -> dict[str, str]:
    env = os.environ.copy()
    if PYDEPS_DIR.exists():
        existing = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = f"{PYDEPS_DIR}{os.pathsep}{existing}" if existing else str(PYDEPS_DIR)
    return env


def _probe_existing_ytdlp() -> list[str] | None:
    if YTDLP_ZIPAPP.exists() and YTDLP_ZIPAPP.stat().st_size > 100_000:
        return [sys.executable, str(YTDLP_ZIPAPP)]
    found = shutil.which("yt-dlp")
    if found:
        return [found]
    if PYDEPS_DIR.exists() and str(PYDEPS_DIR) not in sys.path:
        sys.path.insert(0, str(PYDEPS_DIR))
    try:
        import yt_dlp  # noqa: F401  # type: ignore

        return [sys.executable, "-m", "yt_dlp"]
    except Exception as err:
        global _last_ytdlp_error
        _last_ytdlp_error = f"{type(err).__name__}: {err}"
        return None


def get_ytdlp_cmd(auto_install: bool = False) -> list[str] | None:
    global _last_ytdlp_error, _ytdlp_install_attempted
    cmd = _probe_existing_ytdlp()
    if cmd:
        _last_ytdlp_error = ""
        return cmd
    if not auto_install:
        return None

    with _ytdlp_lock:
        cmd = _probe_existing_ytdlp()
        if cmd:
            _last_ytdlp_error = ""
            return cmd
        if _ytdlp_install_attempted:
            return None
        _ytdlp_install_attempted = True
        PYDEPS_DIR.mkdir(parents=True, exist_ok=True)
        errors: list[str] = []

        # 1. Try downloading official standalone pure-Python yt-dlp zipapp (zero extra deps)
        try:
            req = urllib.request.Request(YTDLP_RELEASE_URL, headers={"User-Agent": "LinguaVoice/1.1"})
            tmp_path = PYDEPS_DIR / "yt-dlp.tmp"
            with urllib.request.urlopen(req, timeout=45) as resp:
                data = resp.read()
            if len(data) < 100_000:
                raise RuntimeError(f"Unexpected small download ({len(data)} bytes)")
            tmp_path.write_bytes(data)
            try:
                os.chmod(tmp_path, 0o755)
            except OSError:
                pass
            tmp_path.replace(YTDLP_ZIPAPP)
            _last_ytdlp_error = ""
            return [sys.executable, str(YTDLP_ZIPAPP)]
        except Exception as err:
            errors.append(f"zipapp: {type(err).__name__}: {err}")

        # 2. Fallback: install via pip into writable /tmp/lv_pydeps
        try:
            proc = subprocess.run(
                [sys.executable, "-m", "pip", "install", "--no-cache-dir", "--target", str(PYDEPS_DIR), "-U", "yt-dlp"],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=120,
            )
            if proc.returncode == 0:
                cmd = _probe_existing_ytdlp()
                if cmd:
                    _last_ytdlp_error = ""
                    return cmd
            errors.append(f"pip rc={proc.returncode}: {(proc.stderr or proc.stdout or '').strip()[-200:]}")
        except Exception as err:
            errors.append(f"pip: {type(err).__name__}: {err}")

        _last_ytdlp_error = " | ".join(errors)
        return None


def cleanup_old_jobs() -> None:
    now = time.time()
    try:
        for child in JOBS_DIR.iterdir():
            if child.is_dir():
                try:
                    age = now - child.stat().st_mtime
                    if age > JOB_TTL_SEC:
                        shutil.rmtree(child, ignore_errors=True)
                except OSError:
                    pass
    except OSError:
        pass


def touch_job(job_dir: Path) -> None:
    """Keep active job directories from expiring during long dubbing sessions."""
    try:
        if job_dir.is_dir():
            os.utime(job_dir, None)
    except OSError:
        pass


def sanitize_filename(name: str, fallback: str = "video.mp4") -> str:
    base = Path(name or fallback).name
    cleaned = re.sub(r"[^a-zA-Z0-9._-]+", "_", base).strip("._")
    return cleaned[:100] if cleaned else fallback


def normalize_video_url(raw_url: str) -> str:
    cleaned = re.sub(r"[\u200b-\u200f\u202a-\u202e\ufeff]", "", raw_url or "").strip()
    cleaned = cleaned.strip("\"'`<>").strip()
    # If extra text was pasted around a URL, extract the http(s) URL
    m = re.search(r"https?://\S+", cleaned, re.IGNORECASE)
    if m:
        return m.group(0).rstrip(".,);\"'<>")
    if re.match(r"^(?:www\.)?[a-zA-Z0-9-]+(?:\.[a-zA-Z0-9-]+)+/", cleaned):
        return f"https://{cleaned}"
    return cleaned


def is_safe_public_url(raw_url: str) -> tuple[bool, str]:
    normalized = normalize_video_url(raw_url)
    parsed = urllib.parse.urlsplit(normalized)
    if parsed.scheme.lower() not in ("http", "https"):
        preview = (normalized[:60] + "…") if len(normalized) > 60 else normalized
        return False, f"Only http:// and https:// video links are supported (received: {preview!r})."
    host = parsed.hostname
    if not host:
        return False, "Invalid video URL hostname."
    if host.lower() in ("localhost", "127.0.0.1", "::1"):
        return False, "Localhost URLs are not allowed."
    try:
        infos = socket.getaddrinfo(host, None)
    except socket.gaierror:
        return False, f"Could not resolve hostname: {host}"
    for info in infos:
        ip_str = info[4][0]
        try:
            ip_obj = ipaddress.ip_address(ip_str)
        except ValueError:
            continue
        if ip_obj.is_private or ip_obj.is_loopback or ip_obj.is_link_local or ip_obj.is_reserved or ip_obj.is_multicast:
            return False, "Private or internal network URLs are not allowed."
    return True, ""


def probe_duration_sec(ffmpeg_bin: str, media_path: Path) -> float:
    proc = subprocess.run(
        [ffmpeg_bin, "-hide_banner", "-i", str(media_path)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=30,
    )
    match = DURATION_RE.search(proc.stderr or "")
    if not match:
        return 0.0
    hours, minutes, seconds = int(match.group(1)), int(match.group(2)), float(match.group(3))
    return round(hours * 3600 + minutes * 60 + seconds, 3)


def has_audio_stream(ffmpeg_bin: str, media_path: Path) -> bool:
    proc = subprocess.run(
        [ffmpeg_bin, "-hide_banner", "-i", str(media_path)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=30,
    )
    return bool(re.search(r"Stream\s+#\d+:\d+.*:\s*Audio:", proc.stderr or ""))


def extract_audio_wav(ffmpeg_bin: str, video_path: Path, wav_path: Path) -> None:
    proc = subprocess.run(
        [
            ffmpeg_bin,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(video_path),
            "-vn",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-c:a",
            "pcm_s16le",
            str(wav_path),
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=180,
    )
    if proc.returncode != 0 or not wav_path.exists():
        raise RuntimeError(proc.stderr.strip() or "Failed to extract audio from video.")


def build_atempo_chain(speed_ratio: float) -> str:
    """Build chained ffmpeg atempo filters for pitch-preserving speed adjustment."""
    ratio = max(0.25, min(4.0, float(speed_ratio)))
    filters: list[str] = []
    while ratio > 2.0:
        filters.append("atempo=2.0")
        ratio /= 2.0
    while ratio < 0.5:
        filters.append("atempo=0.5")
        ratio /= 0.5
    filters.append(f"atempo={ratio:.5f}")
    return ",".join(filters)


def probe_wav_peak_pct(wav_path: Path) -> int:
    """Measure peak amplitude (0-100%) of a PCM16 WAV file without external deps."""
    import struct
    import wave

    try:
        with wave.open(str(wav_path), "rb") as wf:
            if wf.getsampwidth() != 2:
                return 100
            max_abs = 0
            while True:
                frames = wf.readframes(16384)
                if not frames:
                    break
                count = len(frames) // 2
                if count == 0:
                    break
                samples = struct.unpack(f"<{count}h", frames[: count * 2])
                chunk_max = max(abs(s) for s in samples)
                if chunk_max > max_abs:
                    max_abs = chunk_max
            return min(100, round((max_abs / 32768.0) * 100))
    except Exception:
        return 100


def mux_dubbed_video(
    ffmpeg_bin: str,
    source_video: Path,
    dubbed_audio: Path,
    output_video: Path,
    target_duration: float,
    match_mode: str = "stretch",
) -> dict:
    source_dur = target_duration if target_duration > 0 else probe_duration_sec(ffmpeg_bin, source_video)
    dub_dur = probe_duration_sec(ffmpeg_bin, dubbed_audio)
    if source_dur <= 0:
        raise RuntimeError("Could not determine source video duration.")
    if dub_dur <= 0:
        raise RuntimeError("Could not determine dubbed audio duration.")

    dub_peak_pct = probe_wav_peak_pct(dubbed_audio)
    if dub_peak_pct == 0:
        raise RuntimeError("Uploaded dubbed audio track is completely silent.")

    speed_factor = 1.0
    filter_parts: list[str] = []
    if match_mode == "stretch":
        raw_ratio = dub_dur / source_dur
        if abs(raw_ratio - 1.0) > 0.01:
            speed_factor = max(0.25, min(4.0, raw_ratio))
            filter_parts.append(build_atempo_chain(speed_factor))
    # Resample to standard 48 kHz and pad trailing silence so every browser/QuickTime plays audio cleanly
    filter_parts.append("aresample=48000")
    filter_parts.append("apad")

    af_chain = ",".join(filter_parts)

    def run_mux(video_codec_args: list[str]) -> subprocess.CompletedProcess:
        cmd = [
            ffmpeg_bin,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(source_video),
            "-i",
            str(dubbed_audio),
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-af",
            af_chain,
            "-c:a",
            "aac",
            "-ar",
            "48000",
            "-ac",
            "2",
            "-b:a",
            "192k",
            *video_codec_args,
            "-t",
            f"{source_dur:.3f}",
            "-movflags",
            "+faststart",
            str(output_video),
        ]
        return subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=300)

    # Fast stream copy first; fall back to H.264 re-encode if container/codec rejects copy
    proc = run_mux(["-c:v", "copy"])
    if proc.returncode != 0 or not output_video.exists() or not has_audio_stream(ffmpeg_bin, output_video):
        proc = run_mux(["-c:v", "libx264", "-preset", "ultrafast", "-threads", "1", "-crf", "24", "-pix_fmt", "yuv420p"])
    if proc.returncode != 0 or not output_video.exists():
        raise RuntimeError(proc.stderr.strip() or "Failed to merge dubbed audio with video.")
    if not has_audio_stream(ffmpeg_bin, output_video):
        raise RuntimeError("Muxed MP4 is missing its audio stream.")

    final_dur = probe_duration_sec(ffmpeg_bin, output_video)
    return {
        "sourceDuration": round(source_dur, 2),
        "dubbedDuration": round(dub_dur, 2),
        "finalDuration": round(final_dur or source_dur, 2),
        "speedFactor": round(speed_factor, 3),
        "dubbedPeakPct": dub_peak_pct,
    }


def download_direct_video(url: str, dest_path: Path) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": "LinguaVoice/1.0"})
    total = 0
    filename = Path(urllib.parse.urlsplit(url).path).name or "video.mp4"
    with urllib.request.urlopen(req, timeout=60) as resp:
        ctype = (resp.headers.get("Content-Type") or "").lower()
        if "text/html" in ctype:
            raise ValueError("HTML_PAGE")
        with open(dest_path, "wb") as f:
            while True:
                chunk = resp.read(1024 * 256)
                if not chunk:
                    break
                total += len(chunk)
                if total > MAX_VIDEO_BYTES:
                    raise RuntimeError("Video exceeds the 150 MB size limit.")
                f.write(chunk)
    return sanitize_filename(filename, "video.mp4")


SECRET_COOKIES_PATHS = (Path("/etc/secrets/yt_cookies.txt"), BASE_DIR / "yt_cookies.txt")


def has_ytdlp_cookies() -> bool:
    if YTDLP_COOKIES_B64 or YTDLP_COOKIES:
        return True
    return any(p.exists() and p.is_file() and p.stat().st_size > 0 for p in SECRET_COOKIES_PATHS)


def prepare_ytdlp_cookies_file() -> Path | None:
    # 1. Prefer Render Secret File (/etc/secrets/yt_cookies.txt) — avoids env var size limits
    for secret_path in SECRET_COOKIES_PATHS:
        if secret_path.exists() and secret_path.is_file() and secret_path.stat().st_size > 0:
            try:
                PYDEPS_DIR.mkdir(parents=True, exist_ok=True)
                writable_copy = PYDEPS_DIR / "yt_cookies.txt"
                writable_copy.write_bytes(secret_path.read_bytes())
                try:
                    os.chmod(writable_copy, 0o600)
                except OSError:
                    pass
                return writable_copy
            except Exception:
                return secret_path

    # 2. Fallback to YTDLP_COOKIES_B64 or YTDLP_COOKIES env var
    if not YTDLP_COOKIES_B64 and not YTDLP_COOKIES:
        return None
    try:
        PYDEPS_DIR.mkdir(parents=True, exist_ok=True)
        cookies_path = PYDEPS_DIR / "yt_cookies.txt"
        raw_bytes = base64.b64decode(YTDLP_COOKIES_B64) if YTDLP_COOKIES_B64 else YTDLP_COOKIES.encode("utf-8")
        cookies_path.write_bytes(raw_bytes)
        try:
            os.chmod(cookies_path, 0o600)
        except OSError:
            pass
        return cookies_path
    except Exception:
        return None


def download_with_ytdlp(url: str, job_dir: Path, ffmpeg_bin: str | None) -> tuple[Path, str]:
    ytdlp_cmd = get_ytdlp_cmd(auto_install=True)
    if not ytdlp_cmd:
        detail = f" ({_last_ytdlp_error})" if _last_ytdlp_error else ""
        raise RuntimeError(f"yt-dlp is not available on the server{detail}. Direct video (.mp4/.webm) links or file uploads still work.")
    out_tpl = str(job_dir / "source.%(ext)s")
    is_youtube = bool(re.search(r"(youtube\.com|youtu\.be)", url, re.IGNORECASE))

    base_args = [
        *ytdlp_cmd,
        "--no-playlist",
        "--no-warnings",
        "--geo-bypass",
        "--max-filesize",
        "150M",
        "-f",
        "best[ext=mp4]/bestvideo[ext=mp4]+bestaudio[ext=m4a]/best",
        "--merge-output-format",
        "mp4",
        "-o",
        out_tpl,
    ]
    if ffmpeg_bin:
        base_args.extend(["--ffmpeg-location", ffmpeg_bin])
    if YTDLP_PROXY:
        base_args.extend(["--proxy", YTDLP_PROXY])
    cookies_file = prepare_ytdlp_cookies_file() if is_youtube else None
    if cookies_file:
        base_args.extend(["--cookies", str(cookies_file)])

    # Retry YouTube with alternate player clients to avoid datacenter/default-client rejections
    attempts: list[list[str]] = (
        [
            [],
            ["--extractor-args", "youtube:player_client=web_safari,web"],
            ["--extractor-args", "youtube:player_client=android_vr"],
            ["--extractor-args", "youtube:player_client=tv"],
        ]
        if is_youtube
        else [[]]
    )

    first_err = ""
    last_line = "yt-dlp failed to download this URL."
    succeeded = False
    upgraded_once = False

    def run_attempts() -> None:
        nonlocal first_err, last_line, succeeded, upgraded_once
        for extra in attempts:
            cmd = [*base_args, *extra, url]
            proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=180, env=_ytdlp_env())
            if proc.returncode == 0:
                succeeded = True
                return
            err_msg = (proc.stderr or proc.stdout or "").strip()
            if err_msg:
                line = err_msg.splitlines()[-1]
                if not first_err:
                    first_err = line
                last_line = line
                # Auto-upgrade stale yt-dlp zipapp once if YouTube extractor changed
                if (
                    not upgraded_once
                    and YTDLP_ZIPAPP.exists()
                    and re.search(r"failed to extract any player response|please report this issue|yt-dlp -U", err_msg, re.IGNORECASE)
                ):
                    upgraded_once = True
                    try:
                        subprocess.run(
                            [sys.executable, str(YTDLP_ZIPAPP), "-U"],
                            stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE,
                            text=True,
                            timeout=60,
                            env=_ytdlp_env(),
                        )
                    except Exception:
                        pass
            # Clean partial files before retrying
            for partial in job_dir.glob("source.*"):
                try:
                    partial.unlink()
                except OSError:
                    pass

    run_attempts()
    if not succeeded and upgraded_once:
        run_attempts()

    if not succeeded:
        summary_err = first_err if (first_err and first_err != last_line) else last_line
        if is_youtube and re.search(r"video unavailable|not available|sign in|bot|confirm you|failed to extract any player response", summary_err, re.IGNORECASE):
            raise RuntimeError(
                f"YouTube blocked or restricted this video from the cloud server ({summary_err}). "
                "Please download the video on your device and use 'Choose Video File' (or paste a direct .mp4 link) instead."
            )
        raise RuntimeError(f"Could not download video link: {summary_err}")
    candidates = [p for p in job_dir.glob("source.*") if p.suffix.lower() not in (".part", ".ytdl", ".wav")]
    if not candidates:
        raise RuntimeError("Downloaded video file was not found.")
    video_path = max(candidates, key=lambda p: p.stat().st_size)
    return video_path, sanitize_filename(video_path.name, "video.mp4")


class LinguaVoiceHandler(BaseHTTPRequestHandler):
    server_version = "LinguaVoice/1.1"
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args) -> None:
        print(f"[{self.log_date_time_string()}] {self.address_string()} {format % args}")

    def _send_json(self, status: int, data: dict) -> None:
        body = json.dumps(data).encode("utf-8")
        try:
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Connection", "close")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "strict-origin-when-cross-origin")
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Accel-Buffering", "no")
            self.end_headers()
            self.wfile.write(body)
            self.wfile.flush()
        except BrokenPipeError:
            pass
        finally:
            self.close_connection = True

    def _send_file(self, path: Path, content_type: str, download_name: str | None = None) -> None:
        if not path.exists() or not path.is_file():
            self._send_json(404, {"error": {"message": "File not found."}})
            return
        size = path.stat().st_size
        range_header = self.headers.get("Range")
        start, end = 0, size - 1
        status = 200
        if range_header and range_header.startswith("bytes="):
            m = re.match(r"bytes=(\d*)-(\d*)", range_header)
            if m:
                if m.group(1):
                    start = int(m.group(1))
                if m.group(2):
                    end = min(size - 1, int(m.group(2)))
                if 0 <= start <= end < size:
                    status = 206
                else:
                    self._send_json(416, {"error": {"message": "Requested range not satisfiable."}})
                    return
        length = end - start + 1
        try:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(length))
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Cache-Control", "no-store")
            if status == 206:
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            if download_name:
                safe_dl = sanitize_filename(download_name, "linguavoice-dubbed.mp4")
                self.send_header("Content-Disposition", f'attachment; filename="{safe_dl}"')
            self.end_headers()
            with open(path, "rb") as f:
                f.seek(start)
                remaining = length
                while remaining > 0:
                    chunk = f.read(min(65536, remaining))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    remaining -= len(chunk)
        except BrokenPipeError:
            pass

    def _send_index(self) -> None:
        if not INDEX_HTML.exists():
            self._send_json(404, {"error": {"message": "index.html not found."}})
            return
        body = INDEX_HTML.read_bytes()
        try:
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "strict-origin-when-cross-origin")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            self.wfile.write(body)
        except BrokenPipeError:
            pass

    def _client_ip(self) -> str:
        forwarded = self.headers.get("X-Forwarded-For", "").split(",")[0].strip()
        return forwarded or self.client_address[0]

    def _finalize_video_job(self, job_id: str, job_dir: Path, video_path: Path, filename: str) -> dict:
        ffmpeg_bin = get_ffmpeg_bin()
        if not ffmpeg_bin:
            raise RuntimeError("FFmpeg is not installed on the server. Add imageio-ffmpeg to requirements.txt and redeploy.")
        if not has_audio_stream(ffmpeg_bin, video_path):
            raise RuntimeError("This video does not contain an audio track to translate.")
        duration = probe_duration_sec(ffmpeg_bin, video_path)
        wav_path = job_dir / "source_audio.wav"
        extract_audio_wav(ffmpeg_bin, video_path, wav_path)
        meta = {
            "jobId": job_id,
            "filename": filename,
            "sourcePath": str(video_path.name),
            "duration": round(duration, 2),
        }
        (job_dir / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
        return {
            "jobId": job_id,
            "filename": filename,
            "duration": round(duration, 2),
            "audioUrl": f"/api/video/audio/{job_id}",
            "videoUrl": f"/api/video/source/{job_id}",
        }

    def do_GET(self) -> None:
        parsed = urllib.parse.urlsplit(self.path)
        path = parsed.path
        query = urllib.parse.parse_qs(parsed.query)

        if path == "/api/config":
            yt_ready = get_ytdlp_cmd() is not None
            self._send_json(
                200,
                {
                    "hasServerKey": bool(GEMINI_API_KEY),
                    "defaultModel": DEFAULT_MODEL,
                    "defaultTtsModel": DEFAULT_TTS_MODEL,
                    "videoDubbing": {
                        "ffmpeg": get_ffmpeg_bin() is not None,
                        "ytdlp": yt_ready,
                        "ytdlpError": "" if yt_ready else _last_ytdlp_error,
                        "cookiesConfigured": has_ytdlp_cookies(),
                        "proxyConfigured": bool(YTDLP_PROXY),
                        "python": sys.executable,
                    },
                },
            )
            return
        if path == "/healthz":
            self._send_json(200, {"ok": True})
            return

        if path.startswith("/api/video/source/"):
            job_id = path.rsplit("/", 1)[-1]
            if not JOB_ID_RE.match(job_id):
                self._send_json(400, {"error": {"message": "Invalid job ID."}})
                return
            job_dir = JOBS_DIR / job_id
            meta_file = job_dir / "meta.json"
            if not meta_file.exists():
                self._send_json(404, {"error": {"message": "Video job not found or expired."}})
                return
            touch_job(job_dir)
            meta = json.loads(meta_file.read_text(encoding="utf-8"))
            video_path = job_dir / meta.get("sourcePath", "source.mp4")
            ctype = mimetypes.guess_type(video_path.name)[0] or "video/mp4"
            self._send_file(video_path, ctype)
            return

        if path.startswith("/api/video/audio/"):
            job_id = path.rsplit("/", 1)[-1]
            if not JOB_ID_RE.match(job_id):
                self._send_json(400, {"error": {"message": "Invalid job ID."}})
                return
            job_dir = JOBS_DIR / job_id
            touch_job(job_dir)
            wav_path = job_dir / "source_audio.wav"
            self._send_file(wav_path, "audio/wav")
            return

        if path.startswith("/api/video/download/"):
            job_id = path.rsplit("/", 1)[-1]
            if not JOB_ID_RE.match(job_id):
                self._send_json(400, {"error": {"message": "Invalid job ID."}})
                return
            job_dir = JOBS_DIR / job_id
            out_path = job_dir / "dubbed.mp4"
            inline = query.get("inline", ["0"])[0] == "1"
            dl_name = None
            if not inline:
                meta_file = job_dir / "meta.json"
                if meta_file.exists():
                    meta = json.loads(meta_file.read_text(encoding="utf-8"))
                    stem = Path(meta.get("filename", "video.mp4")).stem
                    dl_name = f"{stem}-dubbed.mp4"
                else:
                    dl_name = "linguavoice-dubbed.mp4"
            self._send_file(out_path, "video/mp4", download_name=dl_name)
            return

        if path in ("/", "/index.html") or not path.startswith("/api/"):
            self._send_index()
            return
        self._send_json(404, {"error": {"message": "Not found."}})

    def _handle_video_upload(self) -> None:
        cleanup_old_jobs()
        if is_rate_limited(self._client_ip()):
            self._send_json(429, {"error": {"message": "Too many requests. Please wait a minute and try again."}})
            return
        try:
            content_length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            content_length = 0
        if content_length <= 0 or content_length > MAX_VIDEO_BYTES:
            self._send_json(400, {"error": {"message": "Video file must be between 1 byte and 150 MB."}})
            return

        raw_name = urllib.parse.unquote(self.headers.get("X-Filename") or "video.mp4")
        filename = sanitize_filename(raw_name, "video.mp4")
        ext = Path(filename).suffix.lower()
        if ext not in (".mp4", ".mov", ".webm", ".mkv", ".m4v", ".avi", ".ogg"):
            ext = ".mp4"

        job_id = uuid.uuid4().hex
        job_dir = JOBS_DIR / job_id
        job_dir.mkdir(parents=True, exist_ok=True)
        video_path = job_dir / f"source{ext}"
        try:
            print(f"[LinguaVoice upload] start job={job_id} file={filename} bytes={content_length}")
            remaining = content_length
            with open(video_path, "wb") as f:
                while remaining > 0:
                    chunk = self.rfile.read(min(1024 * 256, remaining))
                    if not chunk:
                        break
                    f.write(chunk)
                    remaining -= len(chunk)
            if remaining > 0:
                raise RuntimeError(f"Upload was incomplete ({remaining} bytes missing). Please retry on a stable connection.")
            result = self._finalize_video_job(job_id, job_dir, video_path, filename)
            print(f"[LinguaVoice upload] ok job={job_id} duration={result.get('duration')}")
            self._send_json(200, result)
        except Exception as err:
            print(f"[LinguaVoice upload] error job={job_id}: {err}")
            shutil.rmtree(job_dir, ignore_errors=True)
            self._send_json(500, {"error": {"message": str(err)}})

    def _handle_video_fetch(self) -> None:
        cleanup_old_jobs()
        if is_rate_limited(self._client_ip()):
            self._send_json(429, {"error": {"message": "Too many requests. Please wait a minute and try again."}})
            return
        try:
            content_length = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(min(content_length, 16384))
            req_data = json.loads(raw_body.decode("utf-8"))
        except Exception:
            self._send_json(400, {"error": {"message": "Invalid JSON body."}})
            return
        video_url = normalize_video_url(str(req_data.get("url") or ""))
        ok, reason = is_safe_public_url(video_url)
        if not ok:
            self._send_json(400, {"error": {"message": reason}})
            return

        ffmpeg_bin = get_ffmpeg_bin()
        if not ffmpeg_bin:
            self._send_json(500, {"error": {"message": "FFmpeg is not installed on the server. Add imageio-ffmpeg to requirements.txt and redeploy."}})
            return

        job_id = uuid.uuid4().hex
        job_dir = JOBS_DIR / job_id
        job_dir.mkdir(parents=True, exist_ok=True)
        try:
            url_ext = Path(urllib.parse.urlsplit(video_url).path).suffix.lower()
            is_likely_direct = url_ext in (".mp4", ".webm", ".mov", ".m4v", ".mkv", ".ogg")
            video_path = job_dir / f"source{url_ext if is_likely_direct else '.mp4'}"
            filename = "video.mp4"
            if is_likely_direct:
                try:
                    filename = download_direct_video(video_url, video_path)
                except ValueError:
                    video_path, filename = download_with_ytdlp(video_url, job_dir, ffmpeg_bin)
            else:
                video_path, filename = download_with_ytdlp(video_url, job_dir, ffmpeg_bin)

            result = self._finalize_video_job(job_id, job_dir, video_path, filename)
            self._send_json(200, result)
        except Exception as err:
            shutil.rmtree(job_dir, ignore_errors=True)
            self._send_json(500, {"error": {"message": str(err)}})

    def _handle_video_dub(self, query: dict[str, list[str]]) -> None:
        if is_rate_limited(self._client_ip()):
            self._send_json(429, {"error": {"message": "Too many requests. Please wait a minute and try again."}})
            return
        job_id = (query.get("jobId") or [""])[0].strip()
        if not JOB_ID_RE.match(job_id):
            self._send_json(400, {"error": {"message": "Invalid or missing jobId."}})
            return
        match_mode = (query.get("matchMode") or ["stretch"])[0].strip()
        if match_mode not in ("stretch", "pad"):
            match_mode = "stretch"
        try:
            target_duration = float((query.get("targetDuration") or ["0"])[0])
        except ValueError:
            target_duration = 0.0

        job_dir = JOBS_DIR / job_id
        meta_file = job_dir / "meta.json"
        if not meta_file.exists():
            self._send_json(404, {"error": {"message": "Video job not found or expired. Re-upload or reload the video link."}})
            return
        touch_job(job_dir)

        ffmpeg_bin = get_ffmpeg_bin()
        if not ffmpeg_bin:
            self._send_json(500, {"error": {"message": "FFmpeg is not installed on the server."}})
            return

        try:
            content_length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            content_length = 0
        if content_length <= 0 or content_length > MAX_DUB_AUDIO_BYTES:
            self._send_json(400, {"error": {"message": "Dubbed audio payload is invalid or too large (max 80 MB)."}})
            return

        meta = json.loads(meta_file.read_text(encoding="utf-8"))
        source_video = job_dir / meta.get("sourcePath", "source.mp4")
        dubbed_audio = job_dir / "dubbed_audio.wav"
        output_video = job_dir / "dubbed.mp4"

        try:
            remaining = content_length
            with open(dubbed_audio, "wb") as f:
                while remaining > 0:
                    chunk = self.rfile.read(min(1024 * 256, remaining))
                    if not chunk:
                        break
                    f.write(chunk)
                    remaining -= len(chunk)

            stats = mux_dubbed_video(
                ffmpeg_bin,
                source_video,
                dubbed_audio,
                output_video,
                target_duration or float(meta.get("duration") or 0),
                match_mode=match_mode,
            )
            self._send_json(
                200,
                {
                    "jobId": job_id,
                    **stats,
                    "previewUrl": f"/api/video/download/{job_id}?inline=1&t={int(time.time())}",
                    "downloadUrl": f"/api/video/download/{job_id}",
                },
            )
        except Exception as err:
            self._send_json(500, {"error": {"message": str(err)}})

    def do_POST(self) -> None:
        parsed = urllib.parse.urlsplit(self.path)
        path = parsed.path
        query = urllib.parse.parse_qs(parsed.query)

        if path == "/api/video/upload":
            self._handle_video_upload()
            return
        if path == "/api/video/fetch":
            self._handle_video_fetch()
            return
        if path == "/api/video/dub":
            self._handle_video_dub(query)
            return
        if path != "/api/gemini":
            self._send_json(404, {"error": {"message": "Not found."}})
            return

        if is_rate_limited(self._client_ip()):
            self._send_json(
                429,
                {"error": {"message": "Too many requests. Please wait a minute and try again."}},
            )
            return

        try:
            content_length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            content_length = 0

        if content_length <= 0 or content_length > MAX_BODY_BYTES:
            self._send_json(
                400,
                {"error": {"message": "Invalid or oversized request payload (max 25 MB)."}},
            )
            return

        try:
            raw_body = self.rfile.read(content_length)
            req_data = json.loads(raw_body.decode("utf-8"))
        except Exception:
            self._send_json(400, {"error": {"message": "Invalid JSON body."}})
            return

        model = str(req_data.get("model") or DEFAULT_MODEL).strip()
        payload = req_data.get("payload")
        if not MODEL_RE.match(model):
            self._send_json(400, {"error": {"message": f"Invalid model name: {model}"}})
            return
        if not isinstance(payload, dict):
            self._send_json(400, {"error": {"message": "Missing payload object."}})
            return

        override_key = (self.headers.get("X-Gemini-Key") or "").strip()
        api_key = override_key or GEMINI_API_KEY
        if not api_key:
            self._send_json(
                500,
                {
                    "error": {
                        "message": "GEMINI_API_KEY is not configured on the server. Add it in Render Environment Variables."
                    }
                },
            )
            return

        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{urllib.parse.quote(model, safe='')}:generateContent"
            f"?key={urllib.parse.quote(api_key, safe='')}"
        )
        upstream_req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        try:
            with urllib.request.urlopen(upstream_req, timeout=240) as resp:
                resp_bytes = resp.read()
                status = resp.status
                ctype = resp.headers.get("Content-Type", "application/json; charset=utf-8")
        except urllib.error.HTTPError as err:
            resp_bytes = err.read() or json.dumps({"error": {"message": str(err)}}).encode("utf-8")
            status = err.code
            ctype = err.headers.get("Content-Type", "application/json; charset=utf-8")
        except Exception as err:
            is_timeout = isinstance(err, TimeoutError) or "timed out" in str(err).lower()
            self._send_json(504 if is_timeout else 502, {"error": {"message": f"Upstream Gemini error: {err}"}})
            return

        try:
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(resp_bytes)))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(resp_bytes)
        except BrokenPipeError:
            pass


def main() -> None:
    port = int(os.environ.get("PORT", "8000"))
    server = ThreadingHTTPServer(("0.0.0.0", port), LinguaVoiceHandler)
    key_state = "configured" if GEMINI_API_KEY else "NOT set"
    ff_state = "ready" if get_ffmpeg_bin() else "missing"
    yt_state = "ready" if get_ytdlp_cmd() else "missing"
    print(f"LinguaVoice server listening on 0.0.0.0:{port} (GEMINI_API_KEY: {key_state}, ffmpeg: {ff_state}, yt-dlp: {yt_state})")
    server.serve_forever()


if __name__ == "__main__":
    main()
