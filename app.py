import json
import os
import tempfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from qc.inspector import QCError, inspect_video
from qc.srt_checker import SRTError, check_srt


ROOT = Path(__file__).resolve().parent
PROFILES = json.loads((ROOT / "qc" / "profiles.json").read_text(encoding="utf-8"))
UPLOAD_BLOCK = 1024 * 1024
PATH_BODY_LIMIT = 16 * 1024
SRT_BODY_LIMIT = 10 * 1024 * 1024


def allowed_roots():
    raw = os.environ.get("QC_ALLOWED_ROOTS", "/Volumes")
    roots = []
    for item in raw.split(os.pathsep):
        if item:
            root = Path(item).expanduser().resolve()
            if root.is_dir():
                roots.append(root)
    return roots


def validate_source_path(value):
    if not isinstance(value, str) or not value.strip():
        raise QCError("Enter a mounted NAS path.")
    requested = Path(value).expanduser()
    if not requested.is_absolute():
        raise QCError("NAS path must be absolute.")
    try:
        source = requested.resolve(strict=True)
    except (OSError, RuntimeError) as exc:
        raise QCError("NAS path does not exist or cannot be resolved.") from exc
    if not source.is_file() or not os.access(source, os.R_OK):
        raise QCError("NAS path must point to a readable file.")
    roots = allowed_roots()
    if not roots or not any(source == root or root in source.parents for root in roots):
        raise QCError("NAS path must resolve inside an allowed mounted root.")
    return source


class Handler(BaseHTTPRequestHandler):
    server_version = "LocalVideoQC/2.0"

    def do_GET(self):
        if not self._same_origin():
            self._json(403, {"error": "Cross-origin requests are not allowed."})
            return
        path = urlsplit(self.path).path
        if path == "/":
            data = (ROOT / "static" / "index.html").read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)
        elif path == "/static/hoichoi_logo.png":
            data = (ROOT / "static" / "hoichoi_logo.png").read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "image/png")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "public, max-age=3600")
            self.end_headers()
            self.wfile.write(data)
        elif path == "/api/profiles":
            self._json(200, {key: value["label"] for key, value in PROFILES.items()})
        else:
            self._json(404, {"error": "Not found."})

    def do_POST(self):
        if not self._same_origin():
            self._json(403, {"error": "Cross-origin requests are not allowed."})
            return
        if urlsplit(self.path).path == "/api/srt-qc":
            self._srt_qc(parse_qs(urlsplit(self.path).query))
            return
        if urlsplit(self.path).path != "/api/qc":
            self._json(404, {"error": "Not found."})
            return
        query = parse_qs(urlsplit(self.path).query)
        partner = query.get("partner", [""])[0]
        mode = query.get("mode", ["upload"])[0]
        if partner not in PROFILES:
            self._json(400, {"error": "Select a supported video version."})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            length = 0
        try:
            if mode == "path":
                if length <= 0 or length > PATH_BODY_LIMIT:
                    raise QCError("NAS path request is empty or too large.")
                body = self.rfile.read(length)
                if len(body) != length:
                    raise QCError("NAS path request was incomplete.")
                try:
                    payload = json.loads(body)
                except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                    raise QCError("NAS path request must be valid JSON.") from exc
                source = validate_source_path(payload.get("path"))
                reference_value = payload.get("reference_path")
                reference = validate_source_path(reference_value) if reference_value else None
                report = inspect_video(str(source), source.name, partner, PROFILES,
                                       reference_path=str(reference) if reference else None)
                if reference:
                    report["reference_filename"] = reference.name
                report["input_mode"] = "mounted_path"
                report["source_path"] = str(source)
                self._json(200, report)
            elif mode == "upload":
                if length <= 0:
                    raise QCError("Video upload is empty or missing Content-Length.")
                filename = Path(query.get("filename", ["video"])[0]).name[:255] or "video"
                reference_filename = Path(query.get("reference_filename", [""])[0]).name[:255]
                try:
                    reference_size = int(query.get("reference_size", ["0"])[0])
                except ValueError as exc:
                    raise QCError("Reference size is invalid.") from exc
                if reference_size < 0 or reference_size >= length:
                    raise QCError("Reference upload must leave a non-empty source video.")
                if reference_size and not reference_filename:
                    raise QCError("Reference upload filename is missing.")
                source_size = length - reference_size
                with tempfile.TemporaryDirectory(prefix="video-qc-") as tmp:
                    video_path = os.path.join(tmp, "upload")
                    reference_path = os.path.join(tmp, "reference") if reference_size else None
                    remaining = length
                    source_remaining = source_size
                    with open(video_path, "wb") as output:
                        reference_output = open(reference_path, "wb") if reference_path else None
                        try:
                            while remaining:
                                block = self.rfile.read(min(UPLOAD_BLOCK, remaining))
                                if not block:
                                    raise QCError("Upload ended before the complete video arrived.")
                                source_part = min(len(block), source_remaining)
                                output.write(block[:source_part])
                                source_remaining -= source_part
                                if source_part < len(block) and reference_output:
                                    reference_output.write(block[source_part:])
                                remaining -= len(block)
                        finally:
                            if reference_output:
                                reference_output.close()
                    report = inspect_video(video_path, filename, partner, PROFILES,
                                           reference_path=reference_path)
                if reference_size:
                    report["reference_filename"] = reference_filename
                report["input_mode"] = "upload"
                self._json(200, report)
            else:
                self._json(400, {"error": "Unsupported input mode."})
        except QCError as exc:
            self._json(422, {"error": str(exc)})
        except (BrokenPipeError, ConnectionResetError):
            return
        except Exception:
            self.log_error("QC request failed")
            self._json(500, {"error": "QC failed unexpectedly. Check server log."})

    def _srt_qc(self, query):
        try:
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                length = 0
            if length <= 0:
                raise SRTError("SRT upload is empty or missing Content-Length.")
            if length > SRT_BODY_LIMIT:
                self._json(413, {"error": "SRT file exceeds the 10 MB limit."})
                return
            filename = Path(query.get("filename", ["subtitles.srt"])[0]).name[:255] or "subtitles.srt"
            if Path(filename).suffix.lower() != ".srt":
                raise SRTError("Select a file with .srt extension.")
            data = self.rfile.read(length)
            if len(data) != length:
                raise SRTError("SRT upload was incomplete.")
            fps = query.get("fps", [None])[0]
            report = check_srt(data, filename, fps)
            report["input_mode"] = "upload"
            self._json(200, report)
        except SRTError as exc:
            self._json(422, {"error": str(exc)})
        except (BrokenPipeError, ConnectionResetError):
            return
        except Exception:
            self.log_error("SRT QC request failed")
            self._json(500, {"error": "SRT QC failed unexpectedly. Check server log."})

    def _same_origin(self):
        origin = self.headers.get("Origin")
        if not origin:
            return True
        port = self.server.server_port
        return origin in (f"http://localhost:{port}", f"http://127.0.0.1:{port}")

    def _json(self, status, value):
        body = json.dumps(value, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, fmt, *args):
        print(f"{self.address_string()} - {fmt % args}")


def main():
    server = ThreadingHTTPServer(("127.0.0.1", 8765), Handler)
    print("Video QC available at http://127.0.0.1:8765")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping Video QC")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
