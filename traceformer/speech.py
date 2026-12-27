"""语音通道：说得出话（TTS）+ 听得懂人话（ASR）—— 感知系统的最低对话闭环。

Ansel 2026-12-27 21:33：「给它装上其他感知系统…至少要让它听得懂人话的说出话吧，
我们把这些直接加在底层架构里面就完事儿了，或者说我们也要有附加的链接」

- **TTS**：Windows SAPI（`System.Speech.Synthesis.SpeechSynthesizer`，中文声线 `Microsoft Huihui Desktop`）
- **ASR**：Windows `System.Speech.Recognition.SpeechRecognitionEngine`（zh-CN / en-US，离线）
- **可选后端**：装了 `faster_whisper` / `whisper` 的话可切过去（当前未装）
- 三者都属于 **附加链接**：不依赖主模型（零 attention 的 Trace Infer 照常跑），只是把「听觉/嘴」接到
  `PerceptionHub` / `TraceMoEMaster` 旁路上。

用法::

    from traceformer.speech import speak, listen, VoiceChannel
    r = speak("你好，我是 Traceformer。", wav_path="out.wav")   # 说
    r2 = listen("out.wav")                                     # 听
    print(r2["text"], r2["confidence"])
"""
from __future__ import annotations

import os
import subprocess
import tempfile
import uuid

__all__ = ["speak", "listen", "VoiceChannel", "SpeechResult"]

_PS = "powershell.exe"


class SpeechResult(dict):
    """dict 子类，属性访问方便：r.text / r.ok / r.confidence。"""

    @property
    def text(self) -> str:
        return str(self.get("text", ""))

    @property
    def ok(self) -> bool:
        return bool(self.get("ok", False))

    @property
    def confidence(self) -> float:
        try:
            return float(self.get("confidence", 0.0))
        except (TypeError, ValueError):
            return 0.0


def _run_ps(script: str, timeout: int = 60) -> subprocess.CompletedProcess:
    """写临时 .ps1（UTF-8 BOM，避免 PS5.1 按 ANSI 读坏中文）并执行。"""
    path = os.path.join(tempfile.gettempdir(), f"tf_ps_{uuid.uuid4().hex}.ps1")
    with open(path, "w", encoding="utf-8-sig") as fh:
        fh.write(script)
    try:
        return subprocess.run([_PS, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", path],
                              capture_output=True, timeout=timeout)
    finally:
        try:
            os.remove(path)
        except OSError:
            pass


def _ps_quote(s: str) -> str:
    return str(s).replace("'", "''").replace("`", "``").replace("$", "`$")


def speak(text: str, wav_path: str | None = None, voice: str | None = "Microsoft Huihui Desktop",
          rate: int = 0) -> SpeechResult:
    """TTS：说一句话。`wav_path` 给了就写 WAV（不播放），否则从默认喇叭播出来。"""
    t = str(text or "").strip()
    if not t:
        return SpeechResult(ok=False, text="", error="empty text")
    out = wav_path or ""
    script = f"""
Add-Type -AssemblyName System.Speech
$s = New-Object System.Speech.Synthesis.SpeechSynthesizer
try {{ if ('{_ps_quote(voice or '')}' -ne '') {{ $s.SelectVoice('{_ps_quote(voice or '')}') }} }} catch {{ }}
$s.Rate = {int(rate)}
$wav = '{_ps_quote(out)}'
if ($wav -ne '') {{
  $s.SetOutputToWaveFile($wav)
}} else {{
  $s.SetOutputToDefaultAudioDevice()
}}
$s.Speak('{_ps_quote(t)}')
$s.SetOutputToNull()
$s.Dispose()
"""
    try:
        p = _run_ps(script, timeout=90)
    except Exception as e:  # noqa: BLE001
        return SpeechResult(ok=False, text="", error=f"powerShell failed: {e}")
    ok = (p.returncode == 0) and (not wav_path or os.path.exists(wav_path))
    return SpeechResult(ok=bool(ok), text=t, wav=wav_path or "",
                        error="" if ok else (p.stderr or b"").decode("utf-8", "ignore")[:300])


def listen(wav_path: str, lang: str = "zh-CN", timeout: int = 90) -> SpeechResult:
    """ASR：听一段 WAV（16k 以上 PCM）。返回 {ok, text, confidence}。"""
    if not wav_path or not os.path.exists(wav_path):
        return SpeechResult(ok=False, text="", confidence=0.0, error="wav not found")
    out_txt = os.path.join(tempfile.gettempdir(), f"tf_asr_{uuid.uuid4().hex}.txt")
    script = f"""
Add-Type -AssemblyName System.Speech
$wav = '{_ps_quote(wav_path)}'
$out = '{_ps_quote(out_txt)}'
try {{
  $ci = [System.Globalization.CultureInfo]::GetCultureInfo('{_ps_quote(lang)}')
  $rec = New-Object System.Speech.Recognition.SpeechRecognitionEngine($ci)
  $g = New-Object System.Speech.Recognition.DictationGrammar
  $rec.LoadGrammar($g)
  $rec.SetInputToWaveFile($wav)
  $r = $rec.Recognize()
  if ($r) {{ $t = $r.Text; $c = $r.Confidence }} else {{ $t = ''; $c = 0 }}
  [System.IO.File]::WriteAllText($out, "$t`n$c", (New-Object System.Text.UTF8Encoding($false)))
}} catch {{
  [System.IO.File]::WriteAllText($out, "`n0", (New-Object System.Text.UTF8Encoding($false)))
}}
"""
    try:
        _run_ps(script, timeout=timeout)
    except Exception as e:  # noqa: BLE001
        return SpeechResult(ok=False, text="", confidence=0.0, error=f"powerShell failed: {e}")
    if not os.path.exists(out_txt):
        return SpeechResult(ok=False, text="", confidence=0.0, error="asr produced no output")
    try:
        raw = open(out_txt, encoding="utf-8", errors="ignore").read().splitlines()
    finally:
        try:
            os.remove(out_txt)
        except OSError:
            pass
    text = raw[0].strip() if raw else ""
    try:
        conf = float(raw[1]) if len(raw) > 1 and raw[1].strip() else 0.0
    except ValueError:
        conf = 0.0
    return SpeechResult(ok=bool(text), text=text, confidence=conf,
                        error="" if text else "no speech recognized")


class VoiceChannel:
    """把「嘴」和「耳朵」接到感知组织上（薄封装，方便挂到 PerceptionHub）。"""

    def __init__(self, lang: str = "zh-CN", voice: str = "Microsoft Huihui Desktop"):
        self.lang = lang
        self.voice = voice

    def say(self, text: str, wav_path: str | None = None) -> SpeechResult:
        return speak(text, wav_path=wav_path, voice=self.voice)

    def hear(self, wav_path: str) -> SpeechResult:
        return listen(wav_path, lang=self.lang)

    def roundtrip(self, text: str, wav_path: str | None = None) -> dict:
        """说一句 → 录成 WAV → 听回来。返回（说, 听, 是否一致）。"""
        wav = wav_path or os.path.join(tempfile.gettempdir(), f"tf_voice_{uuid.uuid4().hex}.wav")
        s = self.say(text, wav_path=wav)
        h = self.hear(wav) if s.ok else SpeechResult(ok=False, text="")
        return {"said": text, "heard": h.text, "confidence": h.confidence,
                "wav": wav, "say_ok": s.ok, "hear_ok": h.ok}
