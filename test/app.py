import json
import sys
from pathlib import Path
import audio_analyze as aa

if len(sys.argv) < 2:
    sys.exit(f"Usage: python {sys.argv[0]} <audio_file>")

audio_path = Path(sys.argv[1])

if not audio_path.is_file():
    raise FileNotFoundError(f"Audio file not found: {audio_path}")

max_freq = aa.get_max_detected_frequency(audio_path)
quality_report = aa.get_audio_quality(audio_path, values=True)
vals = quality_report.pop("values")

print(f"File: {audio_path.name}")
print(f"Backend: {quality_report['backend']}")
print(f"Max detected frequency: {max_freq:.2f} Hz ({max_freq / 1000:.2f} kHz)\n")
print("Quality:")
print(json.dumps(quality_report, indent=2, ensure_ascii=False))