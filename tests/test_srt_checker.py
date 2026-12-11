import http.client
import json
import sys
import threading
import unittest
import urllib.error
import urllib.parse
import urllib.request
from http.server import HTTPServer
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app import Handler, SRT_BODY_LIMIT
from qc.srt_checker import SRTError, check_srt


def make_srt(cues):
    return "\n\n".join(f"{index}\n{start} --> {end}\n{text}" for index, (start, end, text) in enumerate(cues, 1)).encode()


class SRTCheckerTests(unittest.TestCase):
    def test_valid_cues_pass_machine_checks_but_require_manual_review(self):
        data = make_srt([
            ("00:00:01,000", "00:00:01,833", "Short cue"),
            ("00:00:01,917", "00:00:08,917", "Second cue fits seven seconds"),
        ])
        report = check_srt(data, "sample.srt", 24)
        self.assertEqual(report["status"], "HOLD")
        self.assertEqual(report["cue_count"], 2)
        self.assertEqual(report["checks"][2]["status"], "PASS")
        self.assertEqual(report["checks"][3]["status"], "PASS")
        self.assertTrue(report["manual_review"])

    def test_minimum_duration_accepts_five_sixths_after_millisecond_rounding(self):
        data = make_srt([("00:00:00,000", "00:00:00,833", "A minimum-length cue")])
        report = check_srt(data, "minimum.srt", 24)
        self.assertEqual(report["checks"][2]["status"], "PASS")

    def test_duration_over_seven_seconds_fails(self):
        data = make_srt([("00:00:00,000", "00:00:07,001", "Too long")])
        report = check_srt(data, "long.srt", 24)
        self.assertEqual(report["checks"][2]["status"], "FAIL")
        self.assertEqual(report["status"], "FAIL")

    def test_two_frame_gap_depends_on_fps(self):
        data = make_srt([
            ("00:00:01,000", "00:00:02,000", "First cue"),
            ("00:00:02,070", "00:00:03,000", "Second cue"),
        ])
        self.assertEqual(check_srt(data, "gap.srt", 24)["checks"][3]["status"], "FAIL")
        report = check_srt(data, "gap.srt", 30)
        self.assertEqual(report["checks"][3]["status"], "PASS")

    def test_overlapping_cues_fail_order_and_gap(self):
        data = make_srt([
            ("00:00:01,000", "00:00:02,000", "First cue"),
            ("00:00:01,900", "00:00:03,000", "Overlapping cue"),
        ])
        report = check_srt(data, "overlap.srt", 24)
        self.assertEqual(report["checks"][1]["status"], "FAIL")
        self.assertEqual(report["checks"][3]["status"], "FAIL")

    def test_missing_fps_holds_gap_check(self):
        data = make_srt([("00:00:00,000", "00:00:01,000", "Cue")])
        report = check_srt(data, "no-fps.srt")
        self.assertEqual(report["checks"][3]["status"], "NOT_CONFIGURED")
        self.assertEqual(report["status"], "HOLD")

    def test_line_length_and_line_count_limits(self):
        exactly_42 = "x" * 42
        report = check_srt(make_srt([("00:00:00,000", "00:00:01,000", exactly_42)]), "42.srt", 24)
        self.assertEqual(report["checks"][5]["status"], "PASS")
        too_long = check_srt(make_srt([("00:00:00,000", "00:00:01,000", "x" * 43)]), "43.srt", 24)
        self.assertEqual(too_long["checks"][5]["status"], "FAIL")
        trailing_space = check_srt(make_srt([("00:00:00,000", "00:00:01,000", "x" * 42 + " ")]), "space.srt", 24)
        self.assertEqual(trailing_space["checks"][5]["status"], "FAIL")
        two_lines = check_srt(make_srt([("00:00:00,000", "00:00:01,000", "one\ntwo")]), "two-lines.srt", 24)
        self.assertEqual(two_lines["checks"][4]["status"], "PASS")
        self.assertFalse(any(item["type"] == "Line-break heuristic" for item in two_lines["findings"]))
        too_many_lines = check_srt(make_srt([("00:00:00,000", "00:00:01,000", "one\ntwo\nthree")]), "lines.srt", 24)
        self.assertEqual(too_many_lines["checks"][4]["status"], "FAIL")
        self.assertTrue(any(item["type"] == "Line count" and item["severity"] == "FAIL"
                            for item in too_many_lines["findings"]))

    def test_bad_numbering_and_malformed_timestamp_fail(self):
        data = b"2\n00:00:00,000 --> 00:00:01,000\nCue"
        report = check_srt(data, "bad.srt", 24)
        self.assertEqual(report["checks"][0]["status"], "FAIL")
        self.assertEqual(report["status"], "FAIL")

    def test_acronym_and_speaker_format_are_advisory(self):
        data = make_srt([("00:00:00,000", "00:00:01,000", "- Hello\nB.B.C. News")])
        report = check_srt(data, "heuristics.srt", 24)
        self.assertTrue(any(x["type"] == "Dotted acronym heuristic" for x in report["findings"]))
        self.assertTrue(any(x["type"] == "Dual-speaker hyphen heuristic" for x in report["findings"]))
        self.assertEqual(report["status"], "HOLD")

    def test_utf8_bom_is_accepted_and_report_names_only(self):
        data = b"\xef\xbb\xbf" + make_srt([("00:00:00,000", "00:00:01,000", "Cue")])
        report = check_srt(data, "/private/source.srt", 24)
        self.assertEqual(report["filename"], "source.srt")
        self.assertEqual(report["cue_count"], 1)

    def test_invalid_fps_and_encoding_rejected(self):
        with self.assertRaisesRegex(SRTError, "greater than 0"):
            check_srt(make_srt([("00:00:00,000", "00:00:01,000", "Cue")]), "x.srt", 0)
        with self.assertRaisesRegex(SRTError, "UTF-8 or UTF-16"):
            check_srt(b"\xff\xff\xff", "x.srt")


class SRTEndpointTests(unittest.TestCase):
    def test_srt_upload_returns_subtitle_report(self):
        server = HTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            port = server.server_port
            srt = make_srt([("00:00:00,000", "00:00:01,000", "Cue")])
            query = urllib.parse.urlencode({"filename": "test.srt", "fps": "24"})
            request = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/srt-qc?{query}",
                data=srt,
                headers={"Content-Type": "application/octet-stream", "Origin": f"http://127.0.0.1:{port}"},
                method="POST",
            )
            with urllib.request.urlopen(request, timeout=20) as response:
                report = json.load(response)
            self.assertEqual(report["input_mode"], "upload")
            self.assertEqual(report["filename"], "test.srt")
            self.assertEqual(report["fps"], 24)
            self.assertEqual(report["status"], "HOLD")
        finally:
            server.shutdown()
            thread.join()
            server.server_close()

    def test_srt_endpoint_rejects_non_srt_filename(self):
        server = HTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            port = server.server_port
            query = urllib.parse.urlencode({"filename": "captions.txt"})
            request = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/srt-qc?{query}",
                data=b"1\n00:00:00,000 --> 00:00:01,000\nCue",
                headers={"Content-Type": "application/octet-stream", "Origin": f"http://127.0.0.1:{port}"},
                method="POST",
            )
            with self.assertRaises(urllib.error.HTTPError) as error:
                urllib.request.urlopen(request, timeout=20)
            self.assertEqual(error.exception.code, 422)
            error.exception.close()
        finally:
            server.shutdown()
            thread.join()
            server.server_close()

    def test_srt_endpoint_rejects_oversized_body(self):
        server = HTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        connection = None
        try:
            port = server.server_port
            connection = http.client.HTTPConnection("127.0.0.1", port, timeout=20)
            connection.putrequest("POST", "/api/srt-qc?filename=large.srt")
            connection.putheader("Content-Length", str(SRT_BODY_LIMIT + 1))
            connection.putheader("Origin", f"http://127.0.0.1:{port}")
            connection.endheaders()
            response = connection.getresponse()
            self.assertEqual(response.status, 413)
            response.read()
        finally:
            if connection:
                connection.close()
            server.shutdown()
            thread.join()
            server.server_close()


if __name__ == "__main__":
    unittest.main()
