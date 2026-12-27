import contextlib
import io
import json
from pathlib import Path
import time
import unittest
from unittest.mock import patch

import summarizer as s

ROOT = Path(__file__).parent


class ParserTests(unittest.TestCase):
    def test_srt_multiline_bom_crlf(self):
        raw = "\ufeff1\r\n00:01:02,345 --> 00:01:04,000\r\n<i>One</i>\r\n&amp; two\r\n"
        self.assertEqual(s.parse_transcript(raw, "srt"),
                         [s.Cue("One & two", 62345, 64000)])

    def test_webvtt_metadata_blocks_settings_and_id(self):
        raw = ("WEBVTT sample\nKind: captions\n\nNOTE ignored\nnot a cue\n\n"
               "STYLE\n::cue { color: lime }\n\nREGION\nid:top\n\n"
               "cue-a\n00:01.001 --> 00:02.123 align:start\n<v Jane>Hello</v>\n\n"
               "00:03.000 --> 00:04.000\nThere.")
        self.assertEqual(s.parse_transcript(raw, "vtt"),
                         [s.Cue("Hello", 1001, 2123), s.Cue("There.", 3000, 4000)])

    def test_many_unclosed_tags_parse_quickly(self):
        # A quadratic tag pattern needed hours for input inside the size limit.
        started = time.perf_counter()
        s.parse_transcript("0:01 " + "<" * 500_000 + "\n0:02 ok", "txt")
        self.assertLess(time.perf_counter() - started, 5)

    def test_text_does_not_invent_timestamps(self):
        self.assertEqual(s.parse_transcript("First. Second!\nThird", "txt"),
                         [s.Cue("First."), s.Cue("Second!"), s.Cue("Third")])

    def test_invalid_timestamp(self):
        for raw in ("1\n00:61:00,000 --> 00:00:01,000\nOops",
                    "1\n00:00:02,000 --> 00:00:01,000\nOops", "1\nNo time"):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                s.parse_transcript(raw, "srt")

    def test_invalid_or_empty_inputs(self):
        for raw, kind in [("", "srt"), ("WEBVTT\n", "vtt"), ("no header", "vtt"),
                          (" ", "txt"), ("text", "mp4")]:
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                s.parse_transcript(raw, kind)

    def test_out_of_order_cues_sorted(self):
        raw = ("1\n00:00:05,000 --> 00:00:06,000\nLater\n\n"
               "2\n00:00:01,000 --> 00:00:02,000\nEarlier")
        self.assertEqual([c.text for c in s.parse_transcript(raw, "srt")],
                         ["Earlier", "Later"])

    def test_fixture_equivalence(self):
        self.assertEqual(s.load_transcript(ROOT / "demo.srt"),
                         s.load_transcript(ROOT / "demo.vtt"))
        self.assertEqual([c.text for c in s.load_transcript(ROOT / "demo.txt")],
                         [c.text for c in s.load_transcript(ROOT / "demo.srt")])


class SummaryTests(unittest.TestCase):
    def test_relevance_and_source_timing(self):
        cues = [s.Cue("unrelated banana", 0, 1000),
                s.Cue("water sensor measures water", 1000, 2000),
                s.Cue("water sensor threshold", 2000, 3000),
                s.Cue("water threshold alert", 3000, 4000)]
        self.assertIn(s.summarize(cues, 1)[0], cues[1:])
        selected = s.summarize(cues, 2)
        self.assertEqual(len(selected), 2)
        self.assertTrue(all(c in cues for c in selected))
        self.assertEqual(selected, sorted(selected, key=lambda c: c.start_ms))
        self.assertEqual(s.summarize(cues, 2), selected)

    def test_duplicates_and_stopwords(self):
        self.assertEqual(s.summarize([s.Cue("the"), s.Cue("the"), s.Cue("a")], 9),
                         [s.Cue("the"), s.Cue("a")])

    def test_invalid_limit(self):
        with self.assertRaises(ValueError):
            s.summarize([s.Cue("test")], 0)

    def cli(self, args):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = s.main(args)
        return code, out.getvalue(), err.getvalue()

    def test_cli_demo_authorized_captions(self):
        code, out, err = self.cli(["--authorized-captions", str(ROOT / "demo.vtt")])
        self.assertEqual((code, err), (0, ""))
        result = json.loads(out)
        self.assertEqual(result["cue_count"], 6)
        self.assertEqual(len(result["summary"]), 3)
        source = {(s.stamp(c.start_ms), s.stamp(c.end_ms), c.text)
                  for c in s.load_transcript(ROOT / "demo.vtt")}
        self.assertTrue(all((x["start"], x["end"], x["text"]) in source
                            for x in result["summary"]))

    def test_cli_plain_text_null_timing(self):
        code, out, _ = self.cli([str(ROOT / "demo.txt"), "--bullets", "2"])
        self.assertEqual(code, 0)
        data = json.loads(out)
        self.assertEqual(data["timing"], "unavailable")
        self.assertTrue(all(c["start"] is None and c["end"] is None for c in data["summary"]))

    def test_optional_llm_failure_retains_extracts(self):
        with patch.object(s, "local_overview", side_effect=RuntimeError("dependency unavailable")):
            code, out, err = self.cli([str(ROOT / "demo.srt"), "--gguf", "missing.gguf"])
        self.assertEqual(code, 2)
        self.assertIn("dependency unavailable", err)
        result = json.loads(out)
        self.assertEqual(len(result["summary"]), 3)
        self.assertNotIn("llm_overview_unverified", result)

    def test_optional_llm_missing_import(self):
        with patch.object(Path, "is_file", return_value=True), \
                patch("builtins.__import__", side_effect=ImportError("mock missing")):
            with self.assertRaisesRegex(RuntimeError, "llama-cpp-python unavailable"):
                s.local_overview([s.Cue("test")], "model.gguf")

    def test_missing_input_no_summary(self):
        code, out, err = self.cli([str(ROOT / "absent.srt")])
        self.assertEqual(code, 2)
        self.assertEqual(out, "")
        self.assertIn("ERROR", err)


if __name__ == "__main__":
    unittest.main()
