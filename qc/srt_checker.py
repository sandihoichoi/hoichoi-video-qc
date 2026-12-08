import html
import math
import re
from pathlib import Path


MIN_DURATION_SECONDS = 5 / 6
MAX_DURATION_SECONDS = 7.0
MAX_CHARACTERS_PER_LINE = 42
MAX_LINES_PER_CUE = 2


class SRTError(Exception):
    pass


def _timecode_seconds(value):
    match = re.fullmatch(r"(\d{2,}):(\d{2}):(\d{2})[,.](\d{3})", value)
    if not match:
        return None
    hours, minutes, seconds, milliseconds = map(int, match.groups())
    if minutes >= 60 or seconds >= 60:
        return None
    return hours * 3600 + minutes * 60 + seconds + milliseconds / 1000


def _visible_text(line):
    return html.unescape(re.sub(r"<[^>]*>", "", line))


def _manual_review_items():
    topics = [
        ("Audio synchronization", "Check timing against dialogue within 3 frames; out-time may extend up to 12 frames past speech end for reading."),
        ("Translation and language", "Check translation accuracy, spelling, grammar, foreign dialogue and language-specific conventions."),
        ("Names, brands and currency", "Check proper names, brand treatment and that currency was not converted."),
        ("Line breaks and reading", "Check grammar-aware line breaks, reading comfort and continuity across cues."),
        ("Positioning and overlap", "Check center alignment, top/bottom placement and overlap with on-screen text."),
        ("Typography and italics", "Check Arial-like styling, white color, size, and context-dependent italics."),
        ("Numbers and punctuation", "Check number/time, quotations, U.S. punctuation, ellipses and interruptions in context."),
        ("Songs and repeated dialogue", "Check rights, song conventions, repeated speech and lyric treatment."),
        ("SDH and forced narratives", "Check completeness, accuracy, formatting and precedence over background text."),
        ("Censorship and content", "Check required profanity censoring and contextual content decisions."),
    ]
    return [{"name": name, "status": "NOT_CONFIGURED", "observed": "Requires human review", "note": note}
            for name, note in topics]


def check_srt(data, filename, fps=None):
    if not isinstance(data, bytes):
        raise SRTError("SRT input must be bytes.")
    if not data:
        raise SRTError("SRT file is empty.")
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        try:
            text = data.decode("utf-16")
        except UnicodeDecodeError as exc:
            raise SRTError("SRT must be UTF-8 or UTF-16 text.") from exc
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    if fps in (None, ""):
        frame_rate = None
    else:
        try:
            frame_rate = float(fps)
        except (TypeError, ValueError) as exc:
            raise SRTError("Frame rate must be a positive number.") from exc
        if not math.isfinite(frame_rate) or frame_rate <= 0 or frame_rate > 240:
            raise SRTError("Frame rate must be greater than 0 and no more than 240 FPS.")

    checks = []
    findings = []
    cues = []
    structure_ok = True
    blocks = [block for block in re.split(r"\n\s*\n", text.strip("\n")) if block.strip()]
    if not blocks:
        raise SRTError("No subtitle cues found.")

    for ordinal, block in enumerate(blocks, start=1):
        lines = block.split("\n")
        if len(lines) < 2 or not lines[0].strip().isdigit():
            structure_ok = False
            findings.append({"cue": ordinal, "type": "Malformed cue", "severity": "FAIL",
                             "message": "Cue must start with a numeric index followed by a timestamp line."})
            continue
        cue_number = int(lines[0].strip())
        if cue_number != ordinal:
            structure_ok = False
            findings.append({"cue": cue_number, "type": "Cue numbering", "severity": "FAIL",
                             "message": f"Expected cue number {ordinal}."})
        time_match = re.fullmatch(
            r"\s*(\d{2,}:\d{2}:\d{2}[,.]\d{3})\s+-->\s+(\d{2,}:\d{2}:\d{2}[,.]\d{3})(?:\s+.*)?\s*",
            lines[1],
        )
        if not time_match:
            structure_ok = False
            findings.append({"cue": cue_number, "type": "Malformed timestamp", "severity": "FAIL",
                             "message": "Timestamp line must use HH:MM:SS,mmm --> HH:MM:SS,mmm."})
            continue
        start, end = (_timecode_seconds(value) for value in time_match.groups())
        if start is None or end is None or end <= start:
            structure_ok = False
            findings.append({"cue": cue_number, "type": "Invalid cue time", "severity": "FAIL",
                             "message": "Cue end must be later than start, with valid minute and second fields."})
            continue
        visible_lines = []
        for line in lines[2:]:
            visible = _visible_text(line)
            if visible.strip():
                visible_lines.append(visible)
        if not visible_lines:
            structure_ok = False
            findings.append({"cue": cue_number, "type": "Empty cue", "severity": "FAIL",
                             "message": "Cue has no visible subtitle text."})
        cues.append({"number": cue_number, "start_seconds": start, "end_seconds": end,
                     "duration_seconds": round(end - start, 3), "start": time_match.group(1),
                     "end": time_match.group(2), "lines": visible_lines})

    order_ok = bool(cues)
    duration_ok = bool(cues)
    line_count_ok = bool(cues)
    line_length_ok = bool(cues)
    gap_ok = frame_rate is not None and bool(cues)
    for index, cue in enumerate(cues):
        duration = cue["end_seconds"] - cue["start_seconds"]
        if duration < MIN_DURATION_SECONDS - 0.0005 or duration > MAX_DURATION_SECONDS + 1e-9:
            duration_ok = False
            findings.append({"cue": cue["number"], "start": cue["start"], "end": cue["end"],
                             "type": "Cue duration", "severity": "FAIL",
                             "message": f"Duration {duration:.3f}s is outside {MIN_DURATION_SECONDS:.3f}–{MAX_DURATION_SECONDS:.3f}s."})
        if len(cue["lines"]) > MAX_LINES_PER_CUE:
            line_count_ok = False
            findings.append({"cue": cue["number"], "start": cue["start"], "end": cue["end"],
                             "type": "Line count", "severity": "FAIL",
                             "message": f"Cue has {len(cue['lines'])} lines; maximum is 2."})
        for line_number, line in enumerate(cue["lines"], start=1):
            count = len(line)
            if count > MAX_CHARACTERS_PER_LINE:
                line_length_ok = False
                findings.append({"cue": cue["number"], "start": cue["start"], "end": cue["end"],
                                 "type": "Line length", "severity": "FAIL",
                                 "message": f"Line {line_number} has {count} Unicode code points; maximum is 42. Spaces and punctuation count; markup does not."})
            if re.match(r"^\s*-\s+", line):
                findings.append({"cue": cue["number"], "start": cue["start"], "end": cue["end"],
                                 "type": "Dual-speaker hyphen heuristic", "severity": "WARN",
                                 "message": "Possible speaker hyphen has whitespace after it; the guide requires no space."})
            if re.search(r"\b(?:[A-Za-z]\.){2,}", line):
                findings.append({"cue": cue["number"], "start": cue["start"], "end": cue["end"],
                                 "type": "Dotted acronym heuristic", "severity": "WARN",
                                 "message": "Possible acronym contains periods; review spelling."})
        if len(cue["lines"]) == 2 and all(len(line) <= MAX_CHARACTERS_PER_LINE for line in cue["lines"]):
            findings.append({"cue": cue["number"], "start": cue["start"], "end": cue["end"],
                             "type": "Line-break heuristic", "severity": "WARN",
                             "message": "Two lines used although neither exceeds the 42-character limit; review line treatment."})
        if index:
            previous = cues[index - 1]
            gap = cue["start_seconds"] - previous["end_seconds"]
            if cue["start_seconds"] < previous["start_seconds"] or gap < 0:
                order_ok = False
                if frame_rate is not None:
                    gap_ok = False
                findings.append({"cue": cue["number"], "start": cue["start"], "end": cue["end"],
                                 "type": "Cue overlap/order", "severity": "FAIL",
                                 "message": "Cues must be ordered and must not overlap."})
            elif frame_rate is not None and gap * frame_rate < 2 - 1e-9:
                gap_ok = False
                findings.append({"cue": cue["number"], "start": cue["start"], "end": cue["end"],
                                 "type": "Frame gap", "severity": "FAIL",
                                 "message": f"Gap is {gap * frame_rate:.2f} frames; minimum is 2 frames at {frame_rate:g} FPS."})

    checks.append({"name": "SRT structure and numbering", "status": "PASS" if structure_ok else "FAIL",
                   "observed": f"{len(cues)} parsed cues in {len(blocks)} blocks", "requirement": "Sequential numeric cue indexes and valid timestamps."})
    checks.append({"name": "Cue order and overlap", "status": "PASS" if order_ok else "FAIL",
                   "observed": "Cues ordered without overlap." if order_ok else "Ordering or overlap error found.",
                   "requirement": "Start must precede end; cues must be ordered and non-overlapping."})
    checks.append({"name": "Cue duration", "status": "PASS" if duration_ok else "FAIL",
                   "observed": "All parsed cues within duration range." if duration_ok else "Out-of-range cue duration found.",
                   "requirement": f"{MIN_DURATION_SECONDS:.3f}s minimum; 7.000s maximum."})
    checks.append({"name": "Minimum frame gap", "status": "PASS" if gap_ok else "FAIL" if frame_rate is not None else "NOT_CONFIGURED",
                   "observed": f"Checked at {frame_rate:g} FPS." if frame_rate else "Frame rate unavailable.",
                   "requirement": "At least two frames between adjacent cues."})
    checks.append({"name": "Maximum lines per cue", "status": "PASS" if line_count_ok else "FAIL",
                   "observed": "At most two visible lines per cue." if line_count_ok else "Cue exceeds two lines.",
                   "requirement": "Maximum two lines."})
    checks.append({"name": "Characters per line", "status": "PASS" if line_length_ok else "FAIL",
                   "observed": "All visible lines within 42 Unicode code points." if line_length_ok else "Overlong visible line found.",
                   "requirement": "Maximum 42 code points per line; spaces and punctuation included, SRT markup excluded."})

    not_configured = _manual_review_items()
    if frame_rate is None:
        not_configured.append({"name": "Two-frame gap validation", "status": "NOT_CONFIGURED",
                               "observed": "No frame rate supplied.",
                               "note": "Run video QC first or enter associated video FPS."})
    failures = any(check["status"] == "FAIL" for check in checks)
    warnings = any(item["severity"] == "WARN" for item in findings)
    status = "FAIL" if failures else "HOLD" if not_configured else "WARN" if warnings else "PASS"
    return {
        "filename": Path(filename).name,
        "extension": Path(filename).suffix.lower(),
        "size_bytes": len(data),
        "status": status,
        "fps": frame_rate,
        "cue_count": len(cues),
        "checks": checks,
        "findings": findings,
        "cues": cues,
        "manual_review": not_configured,
        "not_configured_checks": not_configured,
        "note": "Automated SRT lint cannot verify translation, audio synchronization, or picture-context requirements. Manual review remains required.",
    }
