import json
import os
import re
import statistics
import subprocess
import tempfile


FFPROBE = os.environ.get("FFPROBE_PATH", "/opt/homebrew/bin/ffprobe")
FFMPEG = os.environ.get("FFMPEG_PATH", "/opt/homebrew/bin/ffmpeg")


class QCError(Exception):
    pass


QC_MONITOR_FEATURES = [
    ("File name, extension, size", True),
    ("Video & Audio Format", True),
    ("Video & Audio duration", True),
    ("Video & Audio Codec", True),
    ("Video & Audio bitrate", True),
    ("Video Framerate", True),
    ("Video Bit-Depth", True),
    ("Video & Audio Bitrate Mode", True),
    ("Video Scan type", True),
    ("Interlacing mode", True),
    ("Video Resolutions", True),
    ("Active region", False),
    ("Framerate mode", False),
    ("Video & Audio tracks, streams", True),
    ("Audio channels", True),
    ("Descriptive metadata", False),
    ("Rotation", False),
    ("Black Video", True),
    ("Audio Silence", True),
    ("Black Silence detection for conformance", False),
    ("Freeze Frame", True),
    ("Video Interlacing artifacts", False),
    ("Video Blockiness", True),
    ("Video PSNR", True),
    ("Content Variance", False),
    ("Video HDR Levels", True),
    ("Photo-Sensitive Epilepsy (PSE) artifacts", False),
    ("Audio Levels (DC offset, RMS peak, etc.)", True),
    ("Video Peak Volume and PSNR", False),
    ("Dolby Professional Loudness", False),
    ("EBU R.128 for loudness normalization", False),
    ("Emergency Alert and Test Tone", False),
    ("Auto Fix", False),
]


def _run(command, timeout=36000, compact_logs=False, blockiness_threshold=None, audio_transient=False):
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
            block_aggregate = None
            block_time = None
            block_segment = None
            block_candidates = 0
            block_candidates_dropped = 0
            audio_frame_samples = []
            crop_line = None

            def flush_block_segment():
                nonlocal block_segment, block_candidates, block_candidates_dropped
                if block_segment is None:
                    return
                if block_candidates < 2000:
                    mean = block_segment["sum"] / block_segment["count"]
                    retained.append(
                        f"QC_BLOCK_CANDIDATE:{_timecode(block_segment['start'])}:"
                        f"{_timecode(block_segment['end'])}:{block_segment['max']}:"
                        f"{mean}:{block_segment['count']}"
                    )
                    block_candidates += 1
                else:
                    block_candidates_dropped += 1
                block_segment = None

            for line in log:
                time_match = re.search(r"pts_time:([\d.]+)", line)
                if time_match:
                    block_time = float(time_match.group(1))
                frame_score = re.search(r"lavfi\.block=([\d.]+)", line)
                if frame_score:
                    value = float(frame_score.group(1))
                    block_count += 1
                    block_sum += value
                    block_min = value if block_min is None else min(block_min, value)
                    block_max = value if block_max is None else max(block_max, value)
                    if blockiness_threshold is not None and block_time is not None and value >= blockiness_threshold:
                        if block_segment is None:
                            block_segment = {"start": block_time, "end": block_time, "sum": value, "max": value, "count": 1}
                        else:
                            block_segment["end"] = block_time
                            block_segment["sum"] += value
                            block_segment["max"] = max(block_segment["max"], value)
                            block_segment["count"] += 1
                    else:
                        flush_block_segment()
                    continue
                audio_difference = re.search(r"lavfi\.astats\.Overall\.Max_difference=([\d.]+)", line)
                if audio_difference and block_time is not None:
                    audio_frame_samples.append((block_time, float(audio_difference.group(1))))
                    continue
                match = re.search(r"block mean:\s*([\d.]+)", line)
                if match:
                    block_aggregate = float(match.group(1))
                    continue
                if "crop=" in line:
                    crop_line = line.strip()
                    continue
                if re.search(r"black_start:|freeze_(?:start|end):|freeze_duration:|silence_(?:start|end):|silence_duration:|Single frame detection:|Repeated Fields:|DC offset:|RMS level dB:|Peak level dB:|Integrated loudness:|LRA:|True peak:|Sample peak:|^\s*I:\s|^\s*Peak:\s|\b(?:error|invalid|failed)\b", line, re.IGNORECASE):
                    retained.append(line.rstrip())
            flush_block_segment()
            if crop_line:
                retained.append(crop_line)
            if block_count:
                retained.append(f"QC_BLOCK_FRAME_SUMMARY:{block_sum / block_count}:{block_min}:{block_max}:{block_count}")
            elif block_aggregate is not None:
                retained.append(f"QC_BLOCK_AGGREGATE:{block_aggregate}")
            if block_candidates_dropped:
                retained.append(f"QC_BLOCK_CANDIDATES_TRUNCATED:{block_candidates_dropped}")
            if audio_transient and audio_frame_samples:
                audio_summary, audio_transients = _audio_transient_summary(audio_frame_samples)
                if audio_summary:
                    retained.append(
                        f"QC_AUDIO_TRANSIENT_SUMMARY:{audio_summary['median_sample_difference']}:"
                        f"{audio_summary['median_absolute_deviation']}:{audio_summary['candidate_threshold']}:"
                        f"{audio_summary['sample_windows']}:{audio_summary['candidate_count']}"
                    )
                    for item in audio_transients:
                        retained.append(
                            f"QC_AUDIO_TRANSIENT_CANDIDATE:{item['start']}:{item['end']}:"
                            f"{item['peak_difference']}:{item['sample_windows']}"
                        )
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


def _audio_transient_summary(samples):
    if len(samples) < 10:
        return None, []
    values = [value for _, value in samples]
    median = statistics.median(values)
    mad = statistics.median(abs(value - median) for value in values)
    threshold = median + max(8 * mad, abs(median) * 0.1, 0.01)
    segments = []
    active = None
    for timecode, value in samples:
        if value > threshold:
            if active is None or timecode - active["end_seconds"] > 0.1:
                if active:
                    segments.append(active)
                active = {"start_seconds": timecode, "end_seconds": timecode,
                          "peak_difference": value, "sum": value, "count": 1}
            else:
                active["end_seconds"] = timecode
                active["peak_difference"] = max(active["peak_difference"], value)
                active["sum"] += value
                active["count"] += 1
        elif active:
            segments.append(active)
            active = None
    if active:
        segments.append(active)
    findings = [{"type": "Audio transient/jerk candidate", "status": "HOLD",
                 "start": _timecode(item["start_seconds"]), "end": _timecode(item["end_seconds"]),
                 "peak_difference": item["peak_difference"], "sample_windows": item["count"],
                 "observed": f"Maximum sample difference {item['peak_difference']:.1f}; relative outlier threshold {threshold:.1f}.",
                 "note": "Statistical candidate only. Clicks, impacts, and intentional transients can trigger it; listen before release."}
                for item in segments[:2000]]
    return {"median_sample_difference": median, "median_absolute_deviation": mad,
            "candidate_threshold": threshold, "sample_windows": len(samples),
            "candidate_count": len(segments)}, findings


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


def _audio_type(stream):
    channels = stream.get("channels")
    layout = (stream.get("channel_layout") or "").lower()
    if channels == 1 or layout == "mono":
        return "Mono"
    if layout.startswith("5.1"):
        return "5.1"
    if layout.startswith("7.1"):
        return "7.1"
    if channels == 2 or layout == "stereo":
        return "Stereo / 2-channel (dual-mono not assessed)"
    return f"{channels}-channel (layout unknown)" if channels else "Unknown"


def _stream_metadata(stream, index):
    kind = stream.get("codec_type")
    result = {"index": index, "type": kind, "codec": stream.get("codec_name"),
              "codec_long_name": stream.get("codec_long_name"), "profile": stream.get("profile"),
              "bitrate_bps": _number(stream.get("bit_rate")),
              "bitrate_mode": stream.get("bit_rate_mode") or stream.get("tags", {}).get("bit_rate_mode"),
              "start_time_seconds": _number(stream.get("start_time")),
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
                       "channel_layout": stream.get("channel_layout"), "channel_count": stream.get("channels"),
                       "audio_type": _audio_type(stream)})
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


def _reference_psnr(path, reference_path, source_stream, source_duration):
    if not reference_path:
        return {"status": "NOT_CONFIGURED", "observed": "No reference master selected.",
                "note": "PSNR requires a matched reference master; no Hoichoi acceptance threshold is configured."}

    reference_probe = _run([FFPROBE, "-v", "error", "-show_streams", "-show_format", "-of", "json", reference_path])
    if reference_probe.returncode != 0:
        return {"status": "NOT_CONFIGURED", "observed": "Reference master could not be probed.",
                "note": "PSNR was not calculated."}
    try:
        reference_data = json.loads(reference_probe.stdout)
    except json.JSONDecodeError:
        return {"status": "NOT_CONFIGURED", "observed": "Reference master metadata was invalid.",
                "note": "PSNR was not calculated."}

    reference_stream = next((stream for stream in reference_data.get("streams", [])
                             if stream.get("codec_type") == "video"), None)
    if reference_stream is None:
        return {"status": "NOT_CONFIGURED", "observed": "Reference master has no video stream.",
                "note": "PSNR was not calculated."}
    if (source_stream.get("width"), source_stream.get("height")) != (
            reference_stream.get("width"), reference_stream.get("height")):
        return {"status": "NOT_CONFIGURED", "observed": "Source and reference raster differ.",
                "note": "PSNR comparison requires matching width and height; scaling is not applied."}

    source_rate = _fraction(source_stream.get("avg_frame_rate")) or _fraction(source_stream.get("r_frame_rate"))
    reference_rate = _fraction(reference_stream.get("avg_frame_rate")) or _fraction(reference_stream.get("r_frame_rate"))
    if not source_rate or not reference_rate or abs(source_rate - reference_rate) > 0.001:
        return {"status": "NOT_CONFIGURED", "observed": "Source and reference frame rates do not match or are unavailable.",
                "note": "PSNR comparison requires matching frame rates; frame-rate conversion is not applied."}

    source_start = _number(source_stream.get("start_time"))
    reference_start = _number(reference_stream.get("start_time"))
    source_duration = source_duration or _number(source_stream.get("duration"))
    reference_duration = _number(reference_stream.get("duration")) or _number(reference_data.get("format", {}).get("duration"))
    tolerance = 1 / source_rate
    if source_start is None or reference_start is None or abs(source_start - reference_start) > tolerance:
        return {"status": "NOT_CONFIGURED", "observed": "Source and reference start times do not align or are unavailable.",
                "note": "PSNR comparison requires aligned picture start times."}
    if source_duration is None or reference_duration is None or abs(source_duration - reference_duration) > tolerance:
        return {"status": "NOT_CONFIGURED", "observed": "Source and reference durations do not match or are unavailable.",
                "note": "PSNR comparison requires matched duration; trimming or time-warping is not applied."}

    source_frames = source_stream.get("nb_frames")
    reference_frames = reference_stream.get("nb_frames")
    if source_frames not in (None, "N/A") and reference_frames not in (None, "N/A") and source_frames != reference_frames:
        return {"status": "NOT_CONFIGURED", "observed": "Source and reference frame counts differ.",
                "note": "PSNR comparison requires matched frame counts."}

    comparison = _run([FFMPEG, "-hide_banner", "-loglevel", "info", "-i", path, "-i", reference_path,
                       "-filter_complex",
                       "[0:v:0]setpts=PTS-STARTPTS[source];[1:v:0]setpts=PTS-STARTPTS[reference];[source][reference]psnr=shortest=1",
                       "-an", "-f", "null", "-"])
    if comparison.returncode != 0:
        return {"status": "NOT_CONFIGURED", "observed": "FFmpeg could not compare source and reference.",
                "note": "PSNR was not calculated."}
    values = re.findall(r"average:([+-]?(?:\d+(?:\.\d*)?|\.\d+|inf))", comparison.stderr, re.IGNORECASE)
    if not values:
        return {"status": "NOT_CONFIGURED", "observed": "FFmpeg did not report an average PSNR value.",
                "note": "PSNR was not calculated."}
    if values[-1].lower() in ("inf", "+inf"):
        observed = "Infinite dB (identical compared frames)."
    else:
        observed = f"{float(values[-1]):.3f} dB average PSNR."
    return {"status": "MEASURED", "observed": observed,
            "note": "Reference-based measurement only; no Hoichoi acceptance threshold is configured."}


def inspect_video(path, filename, partner, profiles, reference_path=None):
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
    audio_stream_indices = [i for i, stream in enumerate(streams) if stream.get("codec_type") == "audio"]
    audio_available = bool(audio_stream_indices)
    checks, audio_checks, advisory, unconfigured = [], [], [], []
    audio_checks.append({"name": "Audio availability", "status": "PASS" if audio_available else "FAIL",
                         "observed": f"Yes · {len(audio_stream_indices)} audio stream(s)" if audio_available else "No audio stream found.",
                         "requirement": "At least one audio stream is required.",
                         "note": "Timecode/data streams do not count as audio."})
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

    blockiness_threshold = profile.get("blockiness_threshold")
    if blockiness_threshold is not None:
        blockiness_threshold = float(blockiness_threshold)
    video_scan = _run([FFMPEG, "-hide_banner", "-nostats", "-loglevel", "info", "-xerror", "-i", path,
                       "-map", "0:v:0", "-vf",
                       "blackdetect=d=1:pix_th=0.10,freezedetect=n=-60dB:d=2,idet,blockdetect,showinfo,metadata=print:key=lavfi.block,cropdetect=limit=0.094:round=2",
                       "-an", "-f", "null", "-"], compact_logs=True, blockiness_threshold=blockiness_threshold)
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
        block_summary = re.search(r"QC_BLOCK_FRAME_SUMMARY:([\d.]+):([\d.]+):([\d.]+):(\d+)", video_scan.stderr)
        aggregate_block = re.search(r"QC_BLOCK_AGGREGATE:([\d.]+)", video_scan.stderr)
        if block_summary:
            measurements["blockiness_metric"] = {"mean": round(float(block_summary.group(1)), 4),
                                                  "minimum": float(block_summary.group(2)),
                                                  "maximum": float(block_summary.group(3)),
                                                  "samples": int(block_summary.group(4)),
                                                  "threshold": blockiness_threshold}
            block_hits = re.findall(
                r"QC_BLOCK_CANDIDATE:(\d{2}:\d{2}:\d{2}\.\d{3}):(\d{2}:\d{2}:\d{2}\.\d{3}):([\d.]+):([\d.]+):(\d+)",
                video_scan.stderr,
            )
            if blockiness_threshold is None:
                unconfigured.append({"name": "Video blockiness", "status": "NOT_CONFIGURED",
                                     "observed": f"Metric sampled across {int(block_summary.group(4))} frames; no calibrated threshold.",
                                     "requirement": "Threshold must be calibrated against known-clean and known-blocky reference clips.",
                                     "note": "Metric does not alone distinguish visible compression artifacts from natural image detail."})
            elif block_hits:
                for start_tc, end_tc, peak, mean, frames in block_hits:
                    finding = {"type": "Video blockiness candidate", "status": "HOLD",
                               "start": start_tc, "end": end_tc,
                               "duration_seconds": round(_seconds(end_tc) - _seconds(start_tc), 3),
                               "observed": f"Peak score {float(peak):.3f}; mean {float(mean):.3f}; {int(frames)} frame(s).",
                               "note": "Configured screening threshold crossed; visually review before release."}
                    advisory.append(finding)
                checks.append({"name": "Video blockiness", "status": "HOLD",
                               "observed": f"{len(block_hits)} candidate interval(s).",
                               "requirement": f"No blockiness score at or above {blockiness_threshold:g}.",
                               "note": "Review candidate intervals; detector flags require human confirmation."})
            else:
                checks.append({"name": "Video blockiness", "status": "PASS",
                               "observed": "No score crossed calibrated threshold.",
                               "requirement": f"Blockiness threshold {blockiness_threshold:g}.",
                               "note": "Screening result is not a substitute for visual review."})
        elif aggregate_block:
            measurements["blockiness_metric"] = {"aggregate_mean": float(aggregate_block.group(1)),
                                                  "threshold": blockiness_threshold,
                                                  "timecoded_scores_available": False}
            unconfigured.append({"name": "Video blockiness", "status": "NOT_CONFIGURED",
                                 "observed": "Aggregate metric only; no frame scores or timecodes.",
                                 "requirement": "Per-frame blockiness scores and a calibrated threshold are required."})
        else:
            unconfigured.append({"name": "Video blockiness", "status": "NOT_CONFIGURED",
                                 "observed": "No detector metric", "requirement": "Blockdetect did not emit a usable metric."})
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
    audio_findings = []
    av_sync = []
    video_start = streams_out[primary_video_index].get("start_time_seconds")
    video_rate = streams_out[primary_video_index].get("frame_rate_fps")
    for stream_index in audio_stream_indices:
        audio_stream = streams[stream_index]
        audio_meta = streams_out[stream_index]
        audio_checks.append({"name": f"Audio format · stream {stream_index + 1}", "status": "MEASURED",
                             "observed": f"{audio_meta.get('audio_type')} · {audio_meta.get('codec') or 'codec not reported'} · {audio_meta.get('bitrate_bps') or 'bitrate not reported'} bps",
                             "requirement": "Channel count/layout, codec, and stream bitrate.",
                             "note": "Two channels identify a stereo layout but do not prove distinct Left/Right content." if audio_meta.get("channel_count") == 2 else None})
        audio_scan = _run([FFMPEG, "-hide_banner", "-nostats", "-loglevel", "info", "-xerror", "-i", path,
                           "-map", f"0:{stream_index}", "-af",
                           "silencedetect=noise=-60dB:d=0.5,astats=metadata=1:reset=1,ametadata=print:key=lavfi.astats.Overall.Max_difference,astats=metadata=1:reset=0,ebur128=peak=true",
                           "-vn", "-f", "null", "-"], compact_logs=True, audio_transient=True)
        metric_number = r"([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)"
        transient_summary = re.search(rf"QC_AUDIO_TRANSIENT_SUMMARY:{metric_number}:{metric_number}:{metric_number}:(\d+):(\d+)", audio_scan.stderr)
        transient_lines = re.findall(rf"QC_AUDIO_TRANSIENT_CANDIDATE:(\d{{2}}:\d{{2}}:\d{{2}}\.\d{{3}}):(\d{{2}}:\d{{2}}:\d{{2}}\.\d{{3}}):{metric_number}:(\d+)", audio_scan.stderr)
        audio_metrics = _audio_measurements(audio_scan.stderr)
        if transient_summary:
            audio_metrics["transient_screen"] = {"median_sample_difference": float(transient_summary.group(1)),
                                                   "median_absolute_deviation": float(transient_summary.group(2)),
                                                   "relative_outlier_cutoff": float(transient_summary.group(3)),
                                                   "sample_windows": int(transient_summary.group(4)),
                                                   "candidate_count": int(transient_summary.group(5))}
        audio_measurements.append({"stream_index": stream_index, **audio_metrics})
        measurements.setdefault("audio_scan_completed", True)
        measurements["audio_scan_completed"] = measurements["audio_scan_completed"] and audio_scan.returncode == 0
        audio_checks.append({"name": f"Audio decode · stream {stream_index + 1}",
                             "status": "PASS" if audio_scan.returncode == 0 else "FAIL",
                             "observed": "Decoded without reported errors." if audio_scan.returncode == 0 else "Audio decode errors reported.",
                             "requirement": "Audio stream must be readable and decodable.",
                             "note": audio_scan.stderr.strip()[-1000:] if audio_scan.returncode else None})
        if audio_scan.returncode == 0:
            audio_duration = _number(audio_stream.get("duration"))
            audio_candidates = _candidates(audio_scan.stderr, audio_duration or duration, video_candidates)
            for start_tc, end_tc, peak, windows in transient_lines:
                audio_candidates.append({"type": "Audio transient/jerk candidate", "status": "HOLD",
                                         "start": start_tc, "end": end_tc,
                                         "observed": f"Peak sample difference {float(peak):.1f} across {int(windows)} audio window(s).",
                                         "note": "Relative outlier screen only. Impacts, plosives, and intentional transients can trigger; listen before release."})
            audio_findings.extend(audio_candidates)
            silence_candidates = [item for item in audio_candidates
                                  if item["type"] in ("Audio silence candidate", "Black and silence overlap candidate")]
            transient_candidates = [item for item in audio_candidates if item["type"] == "Audio transient/jerk candidate"]
            audio_checks.append({"name": f"Audio continuity · stream {stream_index + 1}",
                                 "status": "HOLD" if silence_candidates else "PASS",
                                 "observed": f"{len(silence_candidates)} silence/black-silence candidate(s)." if silence_candidates else "No silence candidate found.",
                                 "requirement": "Audio gaps require review; intentional silence can trigger candidates.",
                                 "note": "Review candidate timecodes before release." if silence_candidates else "Generic silence screen; not a complete audio-QC certification."})
            audio_checks.append({"name": f"Audio transient / jerk screen · stream {stream_index + 1}",
                                 "status": "HOLD" if transient_candidates else "MEASURED" if transient_summary else "NOT_CONFIGURED",
                                 "observed": f"{len(transient_candidates)} transient candidate(s)." if transient_candidates else "No statistical outlier found." if transient_summary else "Transient metrics unavailable.",
                                 "requirement": "Review timecoded, unusually abrupt sample changes.",
                                 "note": "Relative statistical screen only; normal impacts or plosives can trigger it." if transient_summary else "FFmpeg did not emit per-window transient metrics."})
        else:
            advisory.append({"type": "Audio measurement scan unavailable", "status": "WARN",
                             "stream_index": stream_index,
                             "note": audio_scan.stderr.strip()[-1000:] or "FFmpeg scan failed."})
        audio_start = audio_meta.get("start_time_seconds")
        audio_duration = audio_meta.get("duration_seconds")
        av_sync.append({"audio_stream_index": stream_index,
                        "video_start_seconds": video_start,
                        "audio_start_seconds": audio_start,
                        "start_offset_seconds": round(audio_start - video_start, 6) if audio_start is not None and video_start is not None else None,
                        "start_offset_frames": round((audio_start - video_start) * video_rate, 3) if audio_start is not None and video_start is not None and video_rate else None,
                        "video_duration_seconds": duration,
                        "audio_duration_seconds": audio_duration,
                        "duration_delta_seconds": round(audio_duration - duration, 3) if audio_duration is not None and duration is not None else None})

    sync_rows = [row for row in av_sync if row["start_offset_seconds"] is not None or row["duration_delta_seconds"] is not None]
    if sync_rows:
        sync_description = "; ".join(
            f"audio stream {row['audio_stream_index'] + 1}: start offset {row['start_offset_seconds']}s, duration delta {row['duration_delta_seconds']}s"
            for row in sync_rows
        )
        audio_checks.append({"name": "A/V timestamp alignment", "status": "MEASURED",
                             "observed": sync_description,
                             "requirement": "Stream start and duration offsets measured; no conformance tolerance supplied.",
                             "note": "This compares container timestamps, not dialogue-to-picture lip sync."})
    else:
        audio_checks.append({"name": "A/V timestamp alignment", "status": "NOT_CONFIGURED",
                             "observed": "Audio/video timing fields unavailable.",
                             "requirement": "Both audio and video stream timing are required."})
    unconfigured.append({"name": "Perceptual A/V lip-sync", "status": "NOT_CONFIGURED", "observed": "Not assessed",
                         "requirement": "Review dialogue synchronization at representative points.",
                         "note": "Stream timestamps and duration differences do not prove dialogue-to-picture sync."})

    rules = profile.get("content_rules", {})
    for key, label in (("watermark", "Watermark requirement"), ("clean_picture", "Clean/no-watermark picture")):
        if key in rules:
            unconfigured.append({"name": label, "status": "NOT_CONFIGURED", "observed": "Not checked",
                                 "requirement": rules[key],
                                 "note": "This check looks for the expected Hoichoi logo on, or absence of a logo from, video frames. No approved in-video reference image or matching threshold is set; the UI logo is not used as a detection reference."})
    unconfigured.extend([
        {"name": "Photosensitivity screening (PSE)", "status": "NOT_CONFIGURED", "observed": "Not checked",
         "requirement": "Find rapid flashes and patterns that may pose a risk to photosensitive viewers.",
         "note": "No approved PSE analyzer and standard-specific settings are configured. Generic FFmpeg filters are not treated as PSE certification."},
        {"name": "Dolby Professional Loudness", "status": "NOT_CONFIGURED", "observed": "Not checked",
         "requirement": "Measure loudness and true peak using Dolby’s professional method against the delivery target.",
         "note": "A licensed Dolby analyzer and title-specific target are not configured. EBU R.128 readings shown elsewhere are not a Dolby compliance result."},
        {"name": "Emergency alert / test-tone detection", "status": "NOT_CONFIGURED", "observed": "Not checked",
         "requirement": "Find emergency alert and test-tone signals in the audio.",
         "note": "No approved tone patterns, territory rules, or detection policy are configured."},
        {"name": "Content variance", "status": "NOT_CONFIGURED", "observed": "Not measured",
         "requirement": "Measure how much picture content changes across frames or scenes.",
         "note": "No validated metric or acceptance threshold is configured, so this value is not calculated."},
    ])

    file_info = {"filename": filename, "extension": ext, "size_bytes": os.path.getsize(path)}
    container = {"name": fmt.get("format_name"), "long_name": fmt.get("format_long_name"),
                 "duration_seconds": duration, "bitrate_bps": _number(fmt.get("bit_rate")),
                 "tags": fmt.get("tags", {})}
    video_summary = {"codec": primary.get("codec_name"), "bitrate_bps": _number(primary.get("bit_rate")),
                     "bitrate_mode": primary.get("bit_rate_mode") or primary.get("tags", {}).get("bit_rate_mode"),
                     "resolution": f"{width} × {height}", "frame_rate_fps": streams_out[primary_video_index].get("frame_rate_fps")}
    audio_types = [streams_out[i].get("audio_type") for i in audio_stream_indices]
    audio_summary = {"available": audio_available, "track_count": len(audio_stream_indices),
                     "audio_type": audio_types[0] if len(audio_types) == 1 else "Multiple track types" if audio_types else "None",
                     "streams": [{"index": streams_out[i]["index"], "audio_type": streams_out[i].get("audio_type"),
                                  "codec": streams_out[i].get("codec"), "bitrate_bps": streams_out[i].get("bitrate_bps"),
                                  "bitrate_mode": streams_out[i].get("bitrate_mode"),
                                  "sample_rate_hz": streams_out[i].get("sample_rate_hz"),
                                  "channels": streams_out[i].get("channel_count"),
                                  "channel_layout": streams_out[i].get("channel_layout")}
                                 for i in audio_stream_indices]}
    measurements.update({"duration_seconds": duration,
                         "video_frame_rate_fps": streams_out[primary_video_index].get("frame_rate_fps"),
                         "audio": audio_measurements, "av_sync": av_sync,
                         "active_region": active_region, "active_region_status": active_region_status,
                         "content_variance": None, "content_variance_status": "NOT_CONFIGURED"})
    psnr = _reference_psnr(path, reference_path, primary, duration)
    measurements["psnr"] = psnr
    all_checks = checks + audio_checks
    failed = any(c["status"] == "FAIL" for c in all_checks)
    held = any(c["status"] in ("HOLD", "NOT_CONFIGURED") for c in all_checks)
    warned = any(c["status"] == "WARN" for c in all_checks) or any(c.get("status") == "HOLD" for c in advisory)
    status = "FAIL" if failed else "HOLD" if held or unconfigured else "WARN" if warned else "PASS"
    failure_reasons = [
        {"name": check["name"],
         "description": f"{check.get('observed', 'Failed requirement.')}{' Required: ' + check['requirement'] if check.get('requirement') else ''}"}
        for check in all_checks if check["status"] == "FAIL"
    ]
    def monitor_item(name, value, note=None, item_status=None):
        required = dict(QC_MONITOR_FEATURES)[name]
        return {"name": name, "required": required,
                "status": item_status or ("MEASURED" if value is not None else "NOT_CONFIGURED"),
                "observed": value if value is not None else "Not measured.", "note": note}

    video_stream = streams_out[primary_video_index]
    audio_streams = [streams_out[index] for index in audio_stream_indices]
    raster_check = next(check for check in checks if check["name"] == "Partner source raster")
    blockiness_check = next((check for check in checks if check["name"] == "Video blockiness"), None)
    black_candidates = [item for item in advisory if item["type"] == "Black interval candidate"]
    silence_candidates = [item for item in audio_findings if item["type"] == "Audio silence candidate"]
    black_silence = [item for item in audio_findings if item["type"] == "Black and silence overlap candidate"]
    freeze_candidates = [item for item in advisory if item["type"] == "Freeze interval candidate"]
    interlace_candidates = [item for item in advisory if item["type"] == "Interlaced frame candidate"]
    audio_levels = [item for item in audio_measurements if any(
        key in item for key in ("dc_offset", "rms_db", "peak_db"))]
    ebu_values = [item for item in audio_measurements if any(
        key.startswith("ebu_r128_") for key in item)]
    true_peak_values = [item["ebu_r128_true_peak_dbfs"] for item in audio_measurements
                        if item.get("ebu_r128_true_peak_dbfs") is not None]
    metadata_text = lambda value: json.dumps(value, ensure_ascii=False, sort_keys=True)
    qc_monitor = [
        monitor_item("File name, extension, size", f"{filename} · {ext or '(none)'} · {os.path.getsize(path)} bytes"),
        monitor_item("Video & Audio Format", f"{fmt.get('format_name') or 'Format not reported'}; {len(video_stream_indices)} video and {len(audio_stream_indices)} audio stream(s)."),
        monitor_item("Video & Audio duration", f"Container/video: {duration if duration is not None else 'not reported'}s; audio: {metadata_text([s.get('duration_seconds') for s in audio_streams])}."),
        monitor_item("Video & Audio Codec", metadata_text([{"type": s["type"], "codec": s.get("codec")} for s in streams_out])),
        monitor_item("Video & Audio bitrate", metadata_text([{"type": s["type"], "bitrate_bps": s.get("bitrate_bps")} for s in streams_out])),
        monitor_item("Video Framerate", f"{video_stream.get('frame_rate_fps') or 'Not reported'} FPS." if video_stream.get("frame_rate_fps") else None),
        monitor_item("Video Bit-Depth", f"{video_stream.get('bit_depth')} bit." if video_stream.get("bit_depth") else None),
        monitor_item("Video & Audio Bitrate Mode", metadata_text([{"type": s["type"], "bitrate_mode": s.get("bitrate_mode")} for s in streams_out]),
                     "Bitrate mode may not be present in source metadata.",
                     "MEASURED" if any(s.get("bitrate_mode") for s in streams_out) else "NOT_CONFIGURED"),
        monitor_item("Video Scan type", video_stream.get("scan_type") or "Scan type not reported.",
                     item_status="MEASURED" if video_stream.get("scan_type") else "NOT_CONFIGURED"),
        monitor_item("Interlacing mode", metadata_text(measurements.get("interlace_frame_counts")) if measurements.get("interlace_frame_counts") else video_stream.get("scan_type"),
                     "Stream field order and FFmpeg idet results; artifact candidates require review.",
                     "MEASURED" if video_stream.get("scan_type") or measurements.get("interlace_frame_counts") else "NOT_CONFIGURED"),
        monitor_item("Video Resolutions", raster_check.get("observed"), raster_check.get("requirement"), raster_check["status"]),
        monitor_item("Active region", metadata_text(active_region) if active_region else None,
                     "Cropdetect result is a framing candidate, not a conformance decision.",
                     "MEASURED" if active_region else "NOT_CONFIGURED"),
        monitor_item("Framerate mode", video_stream.get("frame_rate_mode"), item_status="MEASURED" if video_stream.get("frame_rate_mode") else "NOT_CONFIGURED"),
        monitor_item("Video & Audio tracks, streams", metadata_text([{"index": s["index"], "type": s["type"], "codec": s.get("codec")} for s in streams_out])),
        monitor_item("Audio channels", metadata_text([{"audio_type": s.get("audio_type"), "channels": s.get("channel_count"), "layout": s.get("channel_layout")} for s in audio_streams]) if audio_streams else "No audio stream found.",
                     "At least one audio stream is required.", "MEASURED" if audio_streams else "FAIL"),
        monitor_item("Descriptive metadata", metadata_text([s.get("descriptive_metadata") for s in streams_out if s.get("descriptive_metadata")]) or "No descriptive tags reported."),
        monitor_item("Rotation", metadata_text([s.get("rotation_degrees") for s in streams_out if s["type"] == "video"]),
                     "Rotation is read from stream tags/side data; absent metadata is not interpreted as zero rotation.",
                     "MEASURED" if video_stream.get("rotation_degrees") is not None else "NOT_CONFIGURED"),
        monitor_item("Black Video", f"{len(black_candidates)} timecoded candidate(s)." if measurements["black_freeze_scan_completed"] else None,
                     "FFmpeg blackdetect candidates require visual review."),
        monitor_item("Audio Silence", f"{len(silence_candidates)} timecoded candidate(s)." if measurements.get("audio_scan_completed") else None,
                     "FFmpeg silence candidates require listening review; intentional silence may be valid.",
                     "MEASURED" if measurements.get("audio_scan_completed") else "NOT_CONFIGURED"),
        monitor_item("Black Silence detection for conformance", f"{len(black_silence)} black/silence overlap candidate(s)." if measurements.get("audio_scan_completed") and measurements["black_freeze_scan_completed"] else None,
                     "Overlap is an advisory candidate, not a conformance threshold.",
                     "MEASURED" if measurements.get("audio_scan_completed") and measurements["black_freeze_scan_completed"] else "NOT_CONFIGURED"),
        monitor_item("Freeze Frame", f"{len(freeze_candidates)} timecoded candidate(s)." if measurements["black_freeze_scan_completed"] else None,
                     "FFmpeg freezedetect candidates require visual review."),
        monitor_item("Video Interlacing artifacts", f"{len(interlace_candidates)} interlaced-frame candidate(s)." if measurements.get("interlace_frame_counts") else None,
                     "idet is a screening signal; no artifact acceptance threshold is configured.",
                     "WARN" if interlace_candidates else "MEASURED" if measurements.get("interlace_frame_counts") else "NOT_CONFIGURED"),
        monitor_item("Video Blockiness", metadata_text(measurements.get("blockiness_metric")) if measurements.get("blockiness_metric") else None,
                     "FFmpeg metric only; no calibrated Hoichoi threshold. Candidate intervals require review.",
                     blockiness_check["status"] if blockiness_check else "NOT_CONFIGURED"),
        monitor_item("Video PSNR", psnr.get("observed"), psnr.get("note"), psnr["status"]),
        monitor_item("Content Variance", "Not measured.", "No validated metric or Hoichoi threshold is configured.", "NOT_CONFIGURED"),
        monitor_item("Video HDR Levels", f"HDR classification: {video_stream.get('hdr')}; mastering metadata entries: {len(video_stream.get('hdr_metadata') or [])}.",
                     "HDR metadata is reported; peak-luminance level analysis and acceptance limits are not configured.", "NOT_CONFIGURED"),
        monitor_item("Photo-Sensitive Epilepsy (PSE) artifacts", "Not analyzed.", "No approved PSE analyzer and standard-specific settings are configured.", "NOT_CONFIGURED"),
        monitor_item("Audio Levels (DC offset, RMS peak, etc.)", metadata_text(audio_levels) if audio_levels else None,
                     "Measured values have no Hoichoi acceptance thresholds.", "MEASURED" if audio_levels else "NOT_CONFIGURED"),
        monitor_item("Video Peak Volume and PSNR", f"Audio true peak: {metadata_text(true_peak_values)} dBTP; PSNR: {psnr.get('observed')}" if true_peak_values or psnr["status"] == "MEASURED" else None,
                     "Audio true peak is measured by EBU R.128; PSNR requires aligned reference media. Neither has a configured Hoichoi pass/fail threshold.",
                     "MEASURED" if true_peak_values or psnr["status"] == "MEASURED" else "NOT_CONFIGURED"),
        monitor_item("Dolby Professional Loudness", "Not analyzed.", "No licensed Dolby analyzer and title-specific target are configured.", "NOT_CONFIGURED"),
        monitor_item("EBU R.128 for loudness normalization", metadata_text(ebu_values) if ebu_values else None,
                     "FFmpeg EBU R.128 measurements only; no Hoichoi normalization target is configured.",
                     "MEASURED" if ebu_values else "NOT_CONFIGURED"),
        monitor_item("Emergency Alert and Test Tone", "Not analyzed.", "No approved tone patterns, territory rules, or detection policy are configured.", "NOT_CONFIGURED"),
        monitor_item("Auto Fix", "Disabled; source files are never modified.", "Auto Fix is a tool feature, not a QC check.", "DISABLED"),
    ]
    return {"filename": filename, "partner": profile["label"], "profile": partner,
            "effective_raster": raster, "status": status, "failure_reasons": failure_reasons, "qc_monitor": qc_monitor, "file": file_info,
            "container": container, "streams": streams_out,
            "video_summary": video_summary, "audio_available": audio_available,
            "audio_summary": audio_summary, "audio_checks": audio_checks,
            "audio_findings": audio_findings, "av_sync": av_sync,
            "measurements": measurements, "checks": checks,
            "advisory_candidates": advisory, "not_configured_checks": unconfigured,
            "technical_metadata": {"codec": primary.get("codec_name"), "resolution": f"{width} × {height}",
                                   "duration_seconds": duration},
            "picture_candidates": [c for c in advisory if "picture" in c["type"].lower() or "black" in c["type"].lower() or "freeze" in c["type"].lower()],
            "note": "HOLD means one or more requested checks need review or could not be evaluated; it does not mean a defect was found. Automated screening and advisory candidates do not certify partner compliance. Auto-fix is disabled."}
