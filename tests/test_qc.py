import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app import validate_source_path
from qc.inspector import QCError, _candidates, inspect_video


PROFILES = json.loads((ROOT / "qc" / "profiles.json").read_text(encoding="utf-8"))


def response(value="", returncode=0, stderr=""):
    from subprocess import CompletedProcess
    return CompletedProcess(args=[], returncode=returncode, stdout=value, stderr=stderr)


def probe(width=1920, height=1080, audio=True, codec="h264"):
    video = {
        "codec_type": "video", "codec_name": codec, "profile": "High",
        "width": width, "height": height, "avg_frame_rate": "24000/1001",
        "r_frame_rate": "24000/1001", "field_order": "progressive",
        "pix_fmt": "yuv420p", "bits_per_raw_sample": "8", "bit_rate": "5000000",
        "color_primaries": "bt709", "color_transfer": "bt709", "color_space": "bt709",
        "duration": "10", "tags": {"title": "Main picture"},
    }
    streams = [video]
    if audio:
        streams.append({"codec_type": "audio", "codec_name": "aac", "sample_rate": "48000",
                        "channels": 2, "channel_layout": "stereo", "bit_rate": "192000",
                        "duration": "10", "tags": {"language": "eng"}})
    return response(json.dumps({"streams": streams,
                                "format": {"format_name": "mov,mp4,m4a,3gp,3g2,mj2",
                                           "duration": "10", "bit_rate": "5200000"}}))


class InspectorTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False)
        self.temp.write(b"video")
        self.temp.close()
        self.addCleanup(lambda: os.path.exists(self.temp.name) and os.unlink(self.temp.name))

    def inspect(self, partner="jio-tv-plus", stream=None, decode=None, scan=None, audio_scan=None, filename="test.mp4"):
        stream_response = stream or probe()
        video_response = decode if decode is not None else scan
        outputs = [stream_response, video_response or response()]
        if '"codec_type": "audio"' in stream_response.stdout:
            outputs.append(audio_scan or response())
        with patch("qc.inspector._run", side_effect=outputs):
            return inspect_video(self.temp.name, filename, partner, PROFILES)

    def test_hd_partner_hd_source_holds_for_unconfigured_watermark(self):
        result = self.inspect()
        self.assertEqual(result["status"], "HOLD")
        self.assertEqual(result["effective_raster"], "HD")
        self.assertEqual(result["checks"][0]["status"], "PASS")
        self.assertTrue(result["not_configured_checks"])
        self.assertIn("file", result)
        self.assertEqual(len(result["streams"]), 2)
        self.assertEqual(result["streams"][1]["channel_count"], 2)
        self.assertIn("audio", result["measurements"])

    def test_netflix_hd_warns_on_raster_and_holds_for_clean_picture(self):
        result = self.inspect(partner="netflix", filename="test.mov", stream=probe(codec="prores"))
        self.assertEqual(result["status"], "HOLD")
        self.assertEqual(result["effective_raster"], "HD")
        self.assertEqual(result["checks"][0]["status"], "WARN")
        self.assertEqual(result["checks"][1]["status"], "PASS")
        self.assertEqual(result["checks"][2]["status"], "PASS")

    def test_netflix_uhd_mov_prores_passes_conformance_but_holds_for_manual_rules(self):
        result = self.inspect(partner="netflix", filename="test.mov", stream=probe(3840, 2160, codec="prores"))
        self.assertEqual(result["checks"][0]["status"], "PASS")
        self.assertEqual(result["effective_raster"], "UHD")
        self.assertEqual(result["status"], "HOLD")

    def test_netflix_wrong_container_or_codec_fails(self):
        result = self.inspect(partner="netflix", stream=probe(codec="h264"))
        self.assertEqual(result["checks"][1]["status"], "FAIL")
        self.assertEqual(result["checks"][2]["status"], "FAIL")
        self.assertEqual(result["status"], "FAIL")

    def test_below_hd_source_fails_resolution(self):
        result = self.inspect(stream=probe(1280, 720))
        self.assertEqual(result["checks"][0]["status"], "FAIL")
        self.assertEqual(result["status"], "FAIL")

    def test_decode_failure_fails_qc(self):
        result = self.inspect(decode=response(returncode=1, stderr="invalid frame"))
        self.assertEqual(result["status"], "FAIL")

    def test_no_video_stream_is_rejected(self):
        with patch("qc.inspector._run", return_value=response('{"streams": []}')):
            with self.assertRaisesRegex(QCError, "No video stream"):
                inspect_video(self.temp.name, "test.mp4", "jio-tv-plus", PROFILES)

    def test_black_freeze_silence_and_overlap_are_advisory(self):
        log = ("black_start:1.0 black_end:3.0 black_duration:2.0\n"
               "[freezedetect] freeze_start:4.0 freeze_duration:2.2 freeze_end:6.2\n"
               "silence_start:2.0 silence_end:2.8 silence_duration:0.8")
        candidates = _candidates(log)
        self.assertEqual(len(candidates), 4)
        self.assertTrue(any(item["type"] == "Black and silence overlap candidate" for item in candidates))
        self.assertTrue(all(item["status"] == "WARN" for item in candidates))

    def test_terminal_audio_silence_uses_source_duration(self):
        candidates = _candidates("silence_start: 8.0", duration=10.0)
        self.assertEqual(candidates[0]["end"], "00:00:10.000")
        self.assertEqual(candidates[0]["duration_seconds"], 2.0)

    def test_audio_stats_are_measurements_and_silence_is_candidate(self):
        stderr = ("[silencedetect] silence_start:1 silence_end:2 silence_duration:1\n"
                  "[Parsed_astats] DC offset: 0.001\n[Parsed_astats] RMS level dB: -20.0\n"
                  "[Parsed_astats] Peak level dB: -1.0\nIntegrated loudness: -18.0 LUFS")
        result = self.inspect(audio_scan=response(stderr=stderr))
        self.assertEqual(result["measurements"]["audio"][0]["dc_offset"], 0.001)
        self.assertEqual(result["measurements"]["audio"][0]["rms_db"], -20.0)
        self.assertTrue(any(x["type"] == "Audio silence candidate" for x in result["advisory_candidates"]))

    def test_hoichoi_profile_is_hd_clean_picture_and_unconfigured(self):
        result = self.inspect(partner="hoichoi")
        self.assertEqual(result["partner"], "Hoichoi")
        self.assertEqual(result["status"], "HOLD")
        self.assertTrue(any(x["name"] == "Clean/no-watermark picture" for x in result["not_configured_checks"]))

    def test_amazon_and_youtube_share_one_profile(self):
        self.assertIn("amazon-youtube", PROFILES)
        self.assertNotIn("amazon-prime", PROFILES)
        self.assertNotIn("youtube", PROFILES)
        result = self.inspect(partner="amazon-youtube")
        self.assertEqual(result["partner"], "Amazon Prime Video + YouTube (shared version)")

    def test_video_decode_scan_failure_fails_qc(self):
        result = self.inspect(scan=response(returncode=1, stderr="filter unavailable"))
        self.assertEqual(result["status"], "FAIL")
        self.assertFalse(result["measurements"]["black_freeze_scan_completed"])

    def test_mounted_path_must_stay_under_allowed_root(self):
        with tempfile.TemporaryDirectory() as allowed, tempfile.TemporaryDirectory() as outside:
            inside_file = Path(allowed) / "source.mov"
            inside_file.write_bytes(b"source")
            outside_file = Path(outside) / "private.mov"
            outside_file.write_bytes(b"private")
            escape = Path(allowed) / "escape.mov"
            escape.symlink_to(outside_file)
            with patch.dict(os.environ, {"QC_ALLOWED_ROOTS": allowed}):
                self.assertEqual(validate_source_path(str(inside_file)), inside_file.resolve())
                with self.assertRaisesRegex(QCError, "allowed mounted root"):
                    validate_source_path(str(escape))
                with self.assertRaisesRegex(QCError, "allowed mounted root"):
                    validate_source_path(str(outside_file))


if __name__ == "__main__":
    unittest.main()
