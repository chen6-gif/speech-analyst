import json
import subprocess
import tempfile
from pathlib import Path


class WindowsSapiTTS:
    """Lightweight Windows SAPI text-to-speech wrapper."""

    def __init__(self, voice: str | None = None, rate: int = 0, volume: int = 100):
        self.voice = voice
        self.rate = max(-10, min(10, int(rate)))
        self.volume = max(0, min(100, int(volume)))

    def _run_script(self, args: list[str]) -> dict | list:
        script = r"""
param(
    [string]$Text,
    [string]$OutputPath,
    [string]$VoiceName,
    [int]$Rate = 0,
    [int]$Volume = 100,
    [switch]$ListVoices
)

Add-Type -AssemblyName System.Speech
$synth = New-Object System.Speech.Synthesis.SpeechSynthesizer

if ($ListVoices) {
    $voices = $synth.GetInstalledVoices() | ForEach-Object {
        [PSCustomObject]@{
            name = $_.VoiceInfo.Name
            culture = $_.VoiceInfo.Culture.Name
            gender = $_.VoiceInfo.Gender.ToString()
            age = $_.VoiceInfo.Age.ToString()
        }
    }
    $voices | ConvertTo-Json -Compress
    exit 0
}

if ($VoiceName -and $VoiceName.Trim().Length -gt 0) {
    $synth.SelectVoice($VoiceName)
}

$synth.Rate = [Math]::Max(-10, [Math]::Min(10, $Rate))
$synth.Volume = [Math]::Max(0, [Math]::Min(100, $Volume))

$parent = Split-Path -Parent $OutputPath
if ($parent -and -not (Test-Path $parent)) {
    New-Item -ItemType Directory -Path $parent | Out-Null
}

$synth.SetOutputToWaveFile($OutputPath)
$synth.Speak($Text)
$synth.SetOutputToNull()

[PSCustomObject]@{
    output_path = $OutputPath
    voice = $synth.Voice.Name
    rate = $synth.Rate
    volume = $synth.Volume
} | ConvertTo-Json -Compress
"""
        with tempfile.NamedTemporaryFile("w", suffix=".ps1", delete=False, encoding="utf-8-sig") as file:
            file.write(script)
            script_path = file.name

        try:
            completed = subprocess.run(
                [
                    "powershell.exe",
                    "-NoProfile",
                    "-ExecutionPolicy",
                    "RemoteSigned",
                    "-File",
                    script_path,
                    *args,
                ],
                check=False,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
        finally:
            Path(script_path).unlink(missing_ok=True)

        if completed.returncode != 0:
            raise RuntimeError((completed.stderr or completed.stdout).strip())

        output = (completed.stdout or "").strip()
        if not output:
            return {}
        return json.loads(output)

    def list_voices(self) -> list[dict]:
        result = self._run_script(["-ListVoices"])
        if isinstance(result, dict):
            return [result]
        return result

    def synthesize(self, text: str, output_path: str) -> dict:
        if not text or not text.strip():
            raise ValueError("text must not be empty.")

        output = Path(output_path).expanduser()
        output.parent.mkdir(parents=True, exist_ok=True)

        args = [
            "-Text",
            text,
            "-OutputPath",
            str(output),
            "-Rate",
            str(self.rate),
            "-Volume",
            str(self.volume),
        ]
        if self.voice:
            args.extend(["-VoiceName", self.voice])

        result = self._run_script(args)
        result["output_path"] = str(output)
        result["backend"] = "windows_sapi"
        return result
