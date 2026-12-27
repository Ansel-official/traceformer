"""语音通道（TTS/ASR）测试：mock 为主，live 用环境变量开关。"""
from __future__ import annotations

import os
import tempfile
import unittest
from unittest import mock


class TestSpeechUnit(unittest.TestCase):
    def test_empty_speak_and_missing_wav(self):
        from traceformer.speech import listen, speak
        r = speak("")
        self.assertFalse(r.ok)
        r2 = listen(os.path.join(tempfile.gettempdir(), "no_such_file_xyz.wav"))
        self.assertFalse(r2.ok)
        self.assertIn("not found", r2.get("error", ""))

    def test_ps_quote(self):
        from traceformer.speech import _ps_quote
        self.assertEqual(_ps_quote("it's $x"), "it''s `$x")

    def test_voice_channel_roundtrip_mock(self):
        from traceformer.speech import SpeechResult, VoiceChannel
        vc = VoiceChannel()
        with mock.patch("traceformer.speech.speak",
                        return_value=SpeechResult(ok=True, text="hi", wav="x.wav")), \
             mock.patch("traceformer.speech.listen",
                        return_value=SpeechResult(ok=True, text="hi", confidence=0.9)):
            r = vc.roundtrip("hi", wav_path="x.wav")
        self.assertTrue(r["say_ok"] and r["hear_ok"])
        self.assertEqual(r["heard"], "hi")
        self.assertAlmostEqual(r["confidence"], 0.9)

    def test_api_speech_routes_mock(self):
        from traceformer.api import create_app, handle
        app = create_app()
        from traceformer.speech import SpeechResult
        with mock.patch("traceformer.speech.speak",
                        return_value=SpeechResult(ok=True, text="你好", wav="a.wav")), \
             mock.patch("traceformer.speech.listen",
                        return_value=SpeechResult(ok=True, text="你好", confidence=0.8)):
            code, payload = handle(app, "POST", "/speech/say", {"text": "你好"})
            self.assertEqual(code, 200)
            self.assertTrue(payload["ok"])
            code, payload = handle(app, "POST", "/speech/hear", {"wav": "a.wav"})
            self.assertEqual(code, 200)
            self.assertEqual(payload["text"], "你好")

    @unittest.skipUnless(os.environ.get("TF_SPEECH_LIVE") == "1", "live speech test disabled")
    def test_live_roundtrip(self):
        from traceformer.speech import VoiceChannel
        vc = VoiceChannel()
        r = vc.roundtrip("你好，今天天气很好。")
        self.assertTrue(r["say_ok"])
        self.assertTrue(r["hear_ok"])
        self.assertIn("天气", r["heard"])


if __name__ == "__main__":
    unittest.main()

class TestPerceptionVoice(unittest.TestCase):
    def test_hub_has_voice(self):
        from traceformer.perception import PerceptionHub
        h = PerceptionHub()
        self.assertIsNotNone(h.voice)
        self.assertTrue(hasattr(h, "speak") and hasattr(h, "listen"))
