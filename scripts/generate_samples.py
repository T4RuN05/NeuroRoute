from __future__ import annotations

import array
import os
import shutil
import subprocess
import sys
import wave
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
SAMPLES_DIR = ROOT / "data" / "samples"
NAVY = "#14263D"
INK = "#182331"
MUTED = "#536477"
BLUE = "#2878C7"
TEAL = "#26A69A"
ORANGE = "#E69A36"


def _font(size: int, *, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    windows_root = Path(os.environ.get("WINDIR", r"C:\Windows"))
    font_name = "arialbd.ttf" if bold else "arial.ttf"
    candidates = (
        windows_root / "Fonts" / font_name,
        Path("/usr/share/fonts/truetype/dejavu") / (
            "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
        ),
    )
    for candidate in candidates:
        if candidate.is_file():
            return ImageFont.truetype(str(candidate), size=size)
    return ImageFont.load_default()


def _draw_invoice(path: Path) -> None:
    image = Image.new("RGB", (1200, 850), "white")
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, 1200, 18), fill=NAVY)

    draw.text((76, 64), "NeuroCloud Infra Pvt. Ltd.", fill=NAVY, font=_font(48, bold=True))
    draw.text((78, 154), "Invoice #INV-2026-884", fill=INK, font=_font(31, bold=True))
    draw.text((78, 202), "Due Date: 15 Dec 2026", fill=MUTED, font=_font(28))
    draw.line((76, 266, 1124, 266), fill="#B7C3CE", width=3)

    draw.text((82, 298), "DESCRIPTION", fill=MUTED, font=_font(20, bold=True))
    draw.text((895, 298), "AMOUNT", fill=MUTED, font=_font(20, bold=True))
    line_items = (
        ("Vertex AI Compute: INR 14,500", "INR 14,500"),
        ("Cloud Run Mumbai: INR 1,250", "INR 1,250"),
        ("Artifact Registry: INR 450", "INR 450"),
    )
    for index, (description, amount) in enumerate(line_items):
        y = 352 + index * 72
        draw.text((82, y), description, fill=INK, font=_font(27))
        draw.text((895, y), amount, fill=INK, font=_font(27))
        draw.line((82, y + 52, 1118, y + 52), fill="#E0E5EA", width=2)

    summary = (
        ("Subtotal: INR 16,200", 596, 29, INK),
        ("GST (18%): INR 2,916", 650, 29, INK),
        ("Total Due: INR 19,116", 716, 36, NAVY),
    )
    for text, y, size, color in summary:
        draw.text((650, y), text, fill=color, font=_font(size, bold=True))
    image.save(path, format="PNG", optimize=False)


def _draw_chart(path: Path) -> None:
    image = Image.new("RGB", (1600, 900), "white")
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, 1600, 18), fill=NAVY)
    title = "NeuroRoute Tier Latency Comparison (ms)"
    title_font = _font(45, bold=True)
    title_bounds = draw.textbbox((0, 0), title, font=title_font)
    draw.text(
        ((1600 - (title_bounds[2] - title_bounds[0])) // 2, 58),
        title,
        fill=NAVY,
        font=title_font,
    )

    baseline = 790
    draw.line((160, baseline, 1440, baseline), fill=INK, width=4)
    bars = (
        ("Flash-Lite: 420 ms", 420, BLUE),
        ("3.8 Flash: 1850 ms", 1850, TEAL),
        ("4 Argon: 6400 ms", 6400, ORANGE),
    )
    centers = (370, 800, 1230)
    label_font = _font(28, bold=True)
    for (label, value, color), center in zip(bars, centers, strict=True):
        height = round(value / 6400 * 500)
        left = center - 92
        top = baseline - height
        draw.rounded_rectangle(
            (left, top, center + 92, baseline),
            radius=12,
            fill=color,
        )
        label_bounds = draw.textbbox((0, 0), label, font=label_font)
        label_width = label_bounds[2] - label_bounds[0]
        draw.text(
            (center - label_width / 2, top - 48),
            label,
            fill=INK,
            font=label_font,
        )
        draw.text(
            (center - 10, baseline + 20),
            f"{value}",
            fill=MUTED,
            font=_font(22),
        )
    image.save(path, format="PNG", optimize=False)


def _ps_quote(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def _synthesize_audio(path: Path) -> None:
    powershell = shutil.which("powershell.exe")
    if powershell is None:
        raise RuntimeError("powershell.exe is required to synthesize the WAV fixture")
    phrase = (
        "NeuroRoute alert. Daily spend reached twelve point five zero dollars and "
        "tier one latency is three hundred forty milliseconds. Confirm the current "
        "status."
    )
    command = "\n".join(
        (
            "Add-Type -AssemblyName System.Speech",
            "$synth = New-Object System.Speech.Synthesis.SpeechSynthesizer",
            "$synth.Rate = 4",
            "$englishVoice = $synth.GetInstalledVoices() | "
            "Where-Object { $_.VoiceInfo.Culture.Name -like 'en-*' } | "
            "Select-Object -First 1",
            "if ($englishVoice) { "
            "$synth.SelectVoice($englishVoice.VoiceInfo.Name) }",
            "$format = [System.Speech.AudioFormat.SpeechAudioFormatInfo]::new("
            "16000, "
            "[System.Speech.AudioFormat.AudioBitsPerSample]::Sixteen, "
            "[System.Speech.AudioFormat.AudioChannel]::Mono)",
            f"$synth.SetOutputToWaveFile({_ps_quote(str(path))}, $format)",
            f"$synth.Speak({_ps_quote(phrase)})",
            "$synth.Dispose()",
        )
    )
    completed = subprocess.run(
        [powershell, "-NoProfile", "-NonInteractive", "-Command", command],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    if completed.returncode != 0:
        raise RuntimeError(
            "System.Speech audio generation failed: "
            f"{completed.stderr.strip() or completed.stdout.strip()}"
        )


def _verify_audio(path: Path) -> tuple[float, int, int]:
    data = path.read_bytes()
    if data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        raise ValueError("Generated audio does not have RIFF/WAVE headers")
    with wave.open(str(path), "rb") as audio_file:
        channels = audio_file.getnchannels()
        sample_rate = audio_file.getframerate()
        sample_width = audio_file.getsampwidth()
        frame_count = audio_file.getnframes()
        frames = audio_file.readframes(frame_count)
    if channels != 1 or sample_rate != 16_000 or sample_width != 2:
        raise ValueError("Generated WAV must be 16 kHz, mono, 16-bit PCM")
    if not frame_count or not frames:
        raise ValueError("Generated WAV contains no audio frames")
    samples = array.array("h")
    samples.frombytes(frames)
    if sys.byteorder != "little":
        samples.byteswap()
    peak_amplitude = max(abs(sample) for sample in samples)
    if peak_amplitude < 500:
        raise ValueError("Generated WAV audio is silent or too quiet")
    duration_seconds = frame_count / sample_rate
    if not 5.0 <= duration_seconds <= 8.0:
        raise ValueError(
            f"Generated WAV duration {duration_seconds:.2f}s is outside 5-8s"
        )
    if len(data) >= 400 * 1024:
        raise ValueError("Generated WAV must be smaller than 400 KB")
    return duration_seconds, peak_amplitude, len(data)


def main() -> None:
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    invoice_path = SAMPLES_DIR / "sample_invoice.png"
    chart_path = SAMPLES_DIR / "sample_chart.png"
    audio_path = SAMPLES_DIR / "sample_audio.wav"

    _draw_invoice(invoice_path)
    _draw_chart(chart_path)
    _synthesize_audio(audio_path)
    duration, peak, audio_size = _verify_audio(audio_path)

    print(f"sample_invoice.png={invoice_path.stat().st_size} bytes")
    print(f"sample_chart.png={chart_path.stat().st_size} bytes")
    print(
        f"sample_audio.wav={audio_size} bytes duration={duration:.2f}s "
        f"sample_rate=16000 channels=1 peak_amplitude={peak}"
    )


if __name__ == "__main__":
    main()
