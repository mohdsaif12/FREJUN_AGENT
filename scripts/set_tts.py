"""Switch the TTS provider in .env without hand-editing it.

    python scripts/set_tts.py inworld    # laughs/breaths, LiveKit Inference credits
    python scripts/set_tts.py cartesia   # your own Cartesia key, no non-verbals
    python scripts/set_tts.py fishaudio  # widest non-verbal set
    python scripts/set_tts.py xai
"""
import pathlib
import sys

PROFILES = {
    "cartesia": {"TTS_PROVIDER": "cartesia", "TTS_MODEL": "sonic-3"},
    "inworld": {
        "TTS_PROVIDER": "inference",
        "INFERENCE_TTS_MODEL": "inworld/inworld-tts-2-flash",
    },
    "fishaudio": {"TTS_PROVIDER": "inference", "INFERENCE_TTS_MODEL": "fishaudio/s1"},
    "xai": {"TTS_PROVIDER": "inference", "INFERENCE_TTS_MODEL": "xai/grok-3-voice"},
}

name = (sys.argv[1] if len(sys.argv) > 1 else "").lower()
if name not in PROFILES:
    sys.exit(f"pick one of: {', '.join(PROFILES)}")

env = pathlib.Path(".env")
lines = env.read_text(encoding="utf8").splitlines()
updates = dict(PROFILES[name])
out = []
for line in lines:
    key = line.split("=", 1)[0].strip() if "=" in line else ""
    if key in updates and not line.lstrip().startswith("#"):
        out.append(f"{key}={updates.pop(key)}")
    else:
        out.append(line)
for key, value in updates.items():
    out.append(f"{key}={value}")
env.write_text("\n".join(out) + "\n", encoding="utf8")
print(f"TTS profile -> {name}")
for key, value in PROFILES[name].items():
    print(f"  {key}={value}")
