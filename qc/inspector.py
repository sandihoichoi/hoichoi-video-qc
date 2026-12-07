import json
import os
import re
import subprocess
import tempfile


FFPROBE = os.environ.get("FFPROBE_PATH", "/opt/homebrew/bin/ffprobe")
FFMPEG = os.environ.get("FFMPEG_PATH", "/opt/homebrew/bin/ffmpeg")


class QCError(Exception):
    pass


def _run(command, timeout=36000, compact_logs=False):
    try:
        if not compact_logs:
            return subprocess.run(command, capture_output=True, text=True, timeout=timeout, check=False)
        with tempfile.TemporaryFile(mode="w+t", encoding="utf-8") as log:
            result = subprocess.run(command, stdout=subprocess.DEVNULL, stderr=log, text=True,
                                    timeout=timeout, check=False)
            log.seek(0)
            retained = []
            block_count = 0
            block_sum = 0.0
            block_min = None
            block_max = None
            crop_line = None
            for line in log:
                match = re.search(r"block mean:\s*([\d.]+)", line)
                if match:
                    value = float(match.group(1))
                    block_count += 1
                    block_sum += value
                    block_min = value if block_min is None else min(block_min, value)
                    block_max = value if block_max is None else max(block_max, value)
                    continue
                if "crop=" in line:
                    crop_line = line.strip()
                    continue
                if re.search(r"black_start:|freeze_(?:start|end):|freeze_duration:|silence_(?:start|end):|silence_duration:|Single frame detection:|Repeated Fields:|DC offset:|RMS level dB:|Peak level dB:|Integrated loudness:|LRA:|True peak:|Sample peak:|^\s*I:\s|^\s*Peak:\s|\b(?:error|invalid|failed)\b", line, re.IGNORECASE):
                    retained.append(line.rstrip())
            if crop_line:
                retained.append(crop_line)
            if block_count:
                retained.append(f"QC_BLOCK_MEAN_SUMMARY:{block_sum / block_count}:{block_min}:{block_max}:{block_count}")
            return subprocess.CompletedProcess(command, result.returncode, "", "\n".join(retained))
    except FileNotFoundError as exc:
        raise QCError(f"Required media tool not found: {command[0]}") from exc
    except subprocess.TimeoutExpired as exc:
        raise QCError("Media inspection exceeded 10 hours and was stopped.") from exc


def _fraction(value):
    if not value or value in ("0/0", "N/A"):
        return None
    try:
        numerator, denominator = value.split("/", 1)
        return float(numerator) / float(denominator)
    except (ValueError, ZeroDivisionError):
        return None


def _number(value):
    try:
        if value in (None, "N/A", ""):
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def _timecode(seconds):
    total_ms = max(0, round(float(seconds) * 1000))
    hours, remainder = divmod(total_ms, 3_600_000)
    minutes, remainder = divmod(remainder, 60_000)
    secs, millis = divmod(remainder, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}.{millis:03d}"


def _seconds(timecode):
    hours, minutes, seconds = timecode.split(":")
    return int(hours) * 3600 + int(minutes) * 60 + float(seconds)


def _candidates(stderr, duration=None, black_candidates=None):
    findings = []
    black = re.compile(r"black_start:([\d.]+)\s+black_end:([\d.]+)\s+black_duration:([\d.]+)")
    freeze = re.compile(r"freeze_(start|end):\s*([\d.]+)|freeze_duration:\s*([\d.]+)")
    for match in black.finditer(stderr):
        findings.append({"type": "Black interval candidate", "start": _timecode(match.group(1)),
                         "end": _timecode(match.group(2)), "duration_seconds": float(match.group(3)),
                         "status": "WARN", "note": "Automated candidate; may be intentional. Review picture."})
    starts = []
    for match in freeze.finditer(stderr):
        if match.group(1) == "start":
            starts.append(float(match.group(2)))
        elif match.group(1) == "end" and starts:
            start, end = starts.pop(0), float(match.group(2))
            findings.append({"type": "Freeze interval candidate", "start": _timecode(start),
                             "end": _timecode(end), "duration_seconds": round(end - start, 3),
                             "status": "WARN", "note": "Automated candidate; may be intentional. Review picture."})
    silence_intervals = []
    silence_start = None
    for line in stderr.splitlines():
        start_match = re.search(r"silence_start:\s*([\d.]+)", line)
        if start_match:
            silence_start = float(start_match.group(1))
        end_match = re.search(r"silence_end:\s*([\d.]+).*?silence_duration:\s*([\d.]+)", line)
        if end_match and silence_start is not None:
            start, end, silence_duration = silence_start, float(end_match.group(1)), float(end_match.group(2))
            silence_intervals.append((start, end))
            findings.append({"type": "Audio silence candidate", "start": _timecode(start),
                             "end": _timecode(end), "duration_seconds": silence_duration,
                             "status": "WARN", "note": "Automated candidate; may be intentional. Review audio."})
            silence_start = None
    if silence_start is not None and duration is not None and duration > silence_start:
        silence_intervals.append((silence_start, duration))
        findings.append({"type": "Audio silence candidate", "start": _timecode(silence_start),
                         "end": _timecode(duration), "duration_seconds": round(duration - silence_start, 3),
                         "status": "WARN", "note": "Silence continues to end of source; review audio."})
    black_intervals = [(float(m.group(1)), float(m.group(2))) for m in black.finditer(stderr)]
    black_intervals.extend((_seconds(item["start"]), _seconds(item["end"]))
                           for item in black_candidates or [] if item["type"] == "Black interval candidate")
    for bstart, bend in black_intervals:
        for sstart, send in silence_intervals:
            start, end = max(bstart, sstart), min(bend, send)
            if end > start:
                findings.append({"type": "Black and silence overlap candidate", "start": _timecode(start),
                                 "end": _timecode(end), "duration_seconds": round(end - start, 3),
                                 "status": "WARN", "note": "Automated coincidence candidate; review audio and picture."})
    return sorted(findings, key=lambda item: item["start"])


def _stream_metadata(stream, index):
    kind = stream.get("codec_type")
    result = {"index": index, "type": kind, "codec": stream.get("codec_name"),
              "codec_long_name": stream.get("codec_long_name"), "profile": stream.get("profile"),
              "bitrate_bps": _number(stream.get("bit_rate")),
              "bitrate_mode": stream.get("bit_rate_mode") or stream.get("tags", {}).get("bit_rate_mode"),
              "duration_seconds": _number(stream.get("duration")),
              "tags": stream.get("tags", {})}
    if kind == "video":
        rate = _fraction(stream.get("avg_frame_rate")) or _fraction(stream.get("r_frame_rate"))
        pix_fmt = stream.get("pix_fmt")
        depth = _number(stream.get("bits_per_raw_sample"))
        if depth is None and pix_fmt:
            match = re.search(r"p(\d+)(?:le|be)?$", pix_fmt)
            depth = float(match.group(1)) if match else (8 if pix_fmt.endswith("p") else None)
        frame_count = stream.get("nb_frames")
        try:
            frame_count = int(frame_count) if frame_count not in (None, "N/A") else None
        except (ValueError, TypeError):
            frame_count = None
        side_data = stream.get("side_data_list", [])
        rotation = stream.get("tags", {}).get("rotate")
        for item in side_data:
            if item.get("rotation") is not None:
                rotation = item["rotation"]
        transfer = stream.get("color_transfer")
        hdr = ("HDR" if transfer and transfer not in ("bt709", "smpte170m", "unknown") else "SDR/unspecified")
        if any(item.get("side_data_type") in ("Mastering display metadata", "Content light level metadata") for item in side_data):
            hdr = "HDR metadata present"
        result.update({"width": stream.get("width"), "height": stream.get("height"),
                       "resolution": f"{stream.get('width', '?')} × {stream.get('height', '?')}",
                       "frame_rate_fps": round(rate, 3) if rate else None,
                       "frame_rate_mode": "variable" if rate and _fraction(stream.get("r_frame_rate")) and abs(rate - _fraction(stream.get("r_frame_rate"))) > 0.01 else "constant/undetermined",
                       "frame_count": frame_count,
                       "scan_type": stream.get("field_order"), "interlaced": stream.get("field_order") not in (None, "progressive", "unknown"),
                       "pixel_format": pix_fmt, "bit_depth": depth, "rotation_degrees": _number(rotation),
                       "color_primaries": stream.get("color_primaries"), "transfer_characteristic": transfer,
                       "matrix_coefficients": stream.get("color_space"), "hdr": hdr,
                       "hdr_metadata": [item for item in side_data if "metadata" in item.get("side_data_type", "").lower()],
                       "descriptive_metadata": {k: v for k, v in stream.get("tags", {}).items()
                                                 if k.lower() in ("title", "description", "comment", "language", "handler_name")}})
    elif kind == "audio":
        result.update({"sample_rate_hz": _number(stream.get("sample_rate")), "channels": stream.get("channels"),
                       "channel_layout": stream.get("channel_layout"), "channel_count": stream.get("channels")})
    return result


def _audio_measurements(stderr):
    values = {}
    aliases = {"DC offset": "dc_offset", "RMS level dB": "rms_db", "Peak level dB": "peak_db",
               "Integrated loudness": "ebu_r128_integrated_lufs", "Loudness range": "ebu_r128_loudness_range_lu",
               "True peak": "ebu_r128_true_peak_dbfs"}
    for label, key in aliases.items():
        matches = re.findall(rf"{re.escape(label)}:\s*(-?[\d.]+|-[Ii]nf)\s*(?:dBFS|dB|LUFS|LU)?", stderr)
        if matches:
            values[key] = _number(matches[-1]) if matches[-1].lower() != "-inf" else None
    for match in re.finditer(r"lavfi\.astats\.(?:Overall\.)?(DC_offset|RMS_level|Peak_level)=(-?[\d.]+)", stderr):
        key = {"DC_offset": "dc_offset", "RMS_level": "rms_db", "Peak_level": "peak_db"}[match.group(1)]
        values[key] = _number(match.group(2))
    for label, key in (("I", "ebu_r128_integrated_lufs"), ("LRA", "ebu_r128_loudness_range_lu"),
                       ("Peak", "ebu_r128_sample_peak_dbfs"), ("True peak", "ebu_r128_true_peak_dbfs")):
        match = re.search(rf"\b{re.escape(label)}:\s*(-?[\d.]+)\s*(?:LUFS|LU|dBFS|dB)?", stderr)
        if match:
            values[key] = _number(match.group(1))
    return values


def inspect_video(path, filename, partner, profiles):
    profile = profiles.get(partner)
    if profile is None:
        raise QCError("Select a supported partner.")
    if not os.path.isfile(path) or os.path.getsize(path) == 0:
        raise QCError("Uploaded video is empty or unreadable.")

    probe = _run([FFPROBE, "-v", "error", "-show_streams", "-show_format", "-of", "json", path])
    if probe.returncode != 0:
        raise QCError("FFprobe could not read this video file.")
    try:
        metadata = json.loads(probe.stdout)
    except json.JSONDecodeError as exc:
        raise QCError("FFprobe returned invalid media metadata.") from exc
    streams = metadata.get("streams", [])
    video_stream_indices = [i for i, stream in enumerate(streams) if stream.get("codec_type") == "video"]
    if not video_stream_indices:
        raise QCError("No video stream found in the selected file.")
    primary_video_index = video_stream_indices[0]
    primary = streams[primary_video_index]
    width, height = int(primary.get("width", 0)), int(primary.get("height", 0))
    fmt = metadata.get("format", {})
    duration = _number(primary.get("duration")) or _number(fmt.get("duration"))
    streams_out = [_stream_metadata(s, i) for i, s in enumerate(streams)]
    checks, advisory, unconfigured = [], [], []
    minimum_w, minimum_h = profile["minimum_width"], profile["minimum_height"]
    if width >= minimum_w and height >= minimum_h:
        raster = profile["minimum_raster"]
        checks.append({"name": "Partner source raster", "status": "PASS", "observed": f"{width} × {height}",
                       "requirement": f"At least {minimum_w} × {minimum_h}"})
    elif profile.get("fallback_width") and width >= profile["fallback_width"] and height >= profile["fallback_height"]:
        raster = profile["fallback_raster"]
        checks.append({"name": "Partner source raster", "status": "WARN", "observed": f"{width} × {height}",
                       "requirement": "UHD preferred; HD fallback allowed", "note": "UHD unavailable; HD QC completed."})
    else:
        raster = None
        checks.append({"name": "Partner source raster", "status": "FAIL", "observed": f"{width} × {height}",
                       "requirement": f"At least {profile.get('fallback_width', minimum_w)} × {profile.get('fallback_height', minimum_h)}"})

    ext = os.path.splitext(filename)[1].lower()
    if profile.get("required_extension"):
        good = ext in [e.lower() for e in profile["required_extension"]]
        checks.append({"name": "Container/extension", "status": "PASS" if good else "FAIL", "observed": ext or "(none)",
                       "requirement": " / ".join(profile["required_extension"])})
    if profile.get("expected_video_codecs"):
        codec = primary.get("codec_name")
        expected = codec in profile["expected_video_codecs"]
        checks.append({"name": "Expected video codec", "status": "PASS" if expected else "FAIL", "observed": codec,
                       "requirement": " / ".join(profile["expected_video_codecs"])})

    video_scan = _run([FFMPEG, "-hide_banner", "-nostats", "-loglevel", "info", "-xerror", "-i", path,
                       "-map", "0:v:0", "-vf",
                       "blackdetect=d=1:pix_th=0.10,freezedetect=n=-60dB:d=2,idet,blockdetect,cropdetect=limit=0.094:round=2",
                       "-an", "-f", "null", "-"], compact_logs=True)
    checks.append({"name": "Full video decode", "status": "PASS" if video_scan.returncode == 0 else "FAIL",
                   "observed": "Video stream decoded without reported errors." if video_scan.returncode == 0 else "Decode errors reported.",
                   "requirement": "Complete video stream must be decodable.",
                   "note": video_scan.stderr.strip()[-1000:] if video_scan.returncode else "All frames in first video stream decoded."})
    video_candidates = _candidates(video_scan.stderr)
    measurements = {"black_freeze_scan_completed": video_scan.returncode == 0}
    active_region = None
    active_region_status = "NOT_CONFIGURED"
    if video_scan.returncode == 0:
        advisory.extend(video_candidates)
        idet_matches = re.findall(r"Single frame detection: TFF:\s*(\d+) BFF:\s*(\d+) Progressive:\s*(\d+) Undetermined:\s*(\d+)", video_scan.stderr)
        if idet_matches:
            tff, bff, progressive, unknown = map(int, idet_matches[-1])
            measurements["interlace_frame_counts"] = {"top_field_first": tff, "bottom_field_first": bff,
                                                       "progressive": progressive, "undetermined": unknown}
            if tff or bff:
                advisory.append({"type": "Interlaced frame candidate", "status": "WARN",
                                 "observed": f"TFF={tff}, BFF={bff}",
                                 "note": "FFmpeg idet candidate; visually review flagged material."})
        else:
            unconfigured.append({"name": "Video interlacing artifacts", "status": "NOT_CONFIGURED",
                                 "observed": "No detector summary", "requirement": "Validated detector output unavailable."})
        block_match = re.search(r"QC_BLOCK_MEAN_SUMMARY:([\d.]+):([\d.]+):([\d.]+):(\d+)", video_scan.stderr)
        if block_match:
            measurements["blockiness_metric"] = {"mean": round(float(block_match.group(1)), 4),
                                                  "minimum": float(block_match.group(2)),
                                                  "maximum": float(block_match.group(3)),
                                                  "samples": int(block_match.group(4))}
        else:
            unconfigured.append({"name": "Video blockiness", "status": "NOT_CONFIGURED",
                                 "observed": "No detector metric", "requirement": "FFmpeg blockiness metric unavailable."})
        crop_matches = re.findall(r"crop=(\d+):(\d+):(-?\d+):(-?\d+)", video_scan.stderr)
        if crop_matches:
            crop_width, crop_height, crop_x, crop_y = map(int, crop_matches[-1])
            active_region = {"width": crop_width, "height": crop_height, "x": crop_x, "y": crop_y}
            active_region_status = "MEASURED"
            if crop_width < width or crop_height < height or crop_x or crop_y:
                advisory.append({"type": "Active picture region candidate", "status": "WARN",
                                 "observed": f"{crop_width} × {crop_height} at {crop_x},{crop_y}",
                                 "note": "Cropdetect finds black-border candidates; verify framing visually."})
        else:
            unconfigured.append({"name": "Active region", "status": "NOT_CONFIGURED",
                                 "observed": "No crop result", "requirement": "Crop-detection result unavailable."})
    else:
        advisory.append({"type": "Black/freeze/interlace scan unavailable", "status": "WARN",
                         "note": video_scan.stderr.strip()[-1000:] or "FFmpeg scan failed."})

    audio_measurements = []
    audio_stream_indices = [i for i, s in enumerate(streams) if s.get("codec_type") == "audio"]
    for stream_index in audio_stream_indices:
        audio_scan = _run([FFMPEG, "-hide_banner", "-nostats", "-loglevel", "info", "-xerror", "-i", path,
                           "-map", f"0:{stream_index}", "-af",
                           "silencedetect=noise=-60dB:d=0.5,astats=metadata=1:reset=0,ebur128=peak=true",
                           "-vn", "-f", "null", "-"], compact_logs=True)
        audio_measurements.append({"stream_index": stream_index, **_audio_measurements(audio_scan.stderr)})
        measurements.setdefault("audio_scan_completed", True)
        measurements["audio_scan_completed"] = measurements["audio_scan_completed"] and audio_scan.returncode == 0
        if audio_scan.returncode == 0:
            audio_duration = _number(streams[stream_index].get("duration")) or duration
            advisory.extend(_candidates(audio_scan.stderr, audio_duration, video_candidates))
        else:
            advisory.append({"type": "Audio measurement scan unavailable", "status": "WARN",
                             "stream_index": stream_index,
                             "note": audio_scan.stderr.strip()[-1000:] or "FFmpeg scan failed."})

    rules = profile.get("content_rules", {})
    for key, label in (("watermark", "Watermark requirement"), ("clean_picture", "Clean/no-watermark picture")):
        if key in rules:
            unconfigured.append({"name": label, "status": "NOT_CONFIGURED", "observed": "Not assessed",
                                 "requirement": rules[key], "note": "Requires approved logo/reference asset and review method."})
    for name in ("PSE/photosensitive epilepsy", "Dolby Professional Loudness"):
        unconfigured.append({"name": name, "status": "NOT_CONFIGURED", "observed": "Not assessed",
                             "requirement": "Analyzer/approved specification required."})
    unconfigured.append({"name": "Emergency/test-tone patterns", "status": "NOT_CONFIGURED", "observed": "Not assessed",
                         "requirement": "Approved detection method and policy required."})
    unconfigured.append({"name": "Content variance", "status": "NOT_CONFIGURED", "observed": "Not assessed",
                         "requirement": "Approved metric and interpretation required."})

    file_info = {"filename": filename, "extension": ext, "size_bytes": os.path.getsize(path)}
    container = {"name": fmt.get("format_name"), "long_name": fmt.get("format_long_name"),
                 "duration_seconds": duration, "bitrate_bps": _number(fmt.get("bit_rate")),
                 "tags": fmt.get("tags", {})}
    measurements.update({"duration_seconds": duration,
                         "video_frame_rate_fps": streams_out[primary_video_index].get("frame_rate_fps"),
                         "audio": audio_measurements,
                         "active_region": active_region, "active_region_status": active_region_status,
                         "content_variance": None, "content_variance_status": "NOT_CONFIGURED"})
    failed = any(c["status"] == "FAIL" for c in checks)
    warned = any(c["status"] == "WARN" for c in checks)
    status = "FAIL" if failed else "HOLD" if unconfigured else "WARN" if warned else "PASS"
    return {"filename": filename, "partner": profile["label"], "profile": partner,
            "effective_raster": raster, "status": status, "file": file_info,
            "container": container, "streams": streams_out,
            "measurements": measurements, "checks": checks,
            "advisory_candidates": advisory, "not_configured_checks": unconfigured,
            "technical_metadata": {"codec": primary.get("codec_name"), "resolution": f"{width} × {height}",
                                   "duration_seconds": duration},
            "picture_candidates": [c for c in advisory if "picture" in c["type"].lower() or "black" in c["type"].lower() or "freeze" in c["type"].lower()],
            "note": "Automated source screening; advisory candidates and unconfigured checks do not certify partner compliance. Auto-fix is disabled."}
