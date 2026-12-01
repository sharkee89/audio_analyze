import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import audio_analyze as aa

audio_path = Path("")

if not audio_path.exists():
    raise FileNotFoundError(f"Audio file not found: {audio_path}")

max_freq = aa.get_max_detected_frequency(audio_path)
quality_report = aa.get_audio_quality(audio_path, values=True)
vals = quality_report.pop("values")

print(f"Fajl: {audio_path.name}")
print(f"Backend: {quality_report['backend']}")
print(f"Max detected frequency: {max_freq:.2f} Hz ({max_freq / 1000:.2f} kHz)\n")
print("Quality:")
print(json.dumps(quality_report, indent=2, ensure_ascii=False))