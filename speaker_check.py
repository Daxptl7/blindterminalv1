#!/usr/bin/env python3
"""
speaker_check.py — check if your speaker is connected to the Pi and working.
============================================================================
Verifies hardware detection (ALSA / USB), compares against config/settings.json,
plays an offline test tone (plus optional espeak-ng voice) on the target output,
and optionally saves the working speaker_device to config/settings.json.

Examples:
    python3 speaker_check.py                   # check & test configured speaker
    python3 speaker_check.py --list            # only check connection/devices
    python3 speaker_check.py --all             # test every playback card in turn
    python3 speaker_check.py --device plughw:3,0
    python3 speaker_check.py --select plughw:3,0
"""

import argparse
import json
import math
import platform
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import wave
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
CONFIG_PATH = BASE_DIR / "config" / "settings.json"
DEFAULT_SPEAKER = "plughw:3,0"


def load_settings() -> dict:
    try:
        data = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def is_raspberry_pi() -> bool:
    model_path = Path("/proc/device-tree/model")
    if not model_path.exists():
        return False
    try:
        return "raspberry pi" in model_path.read_text(errors="ignore").lower()
    except OSError:
        return True


def parse_aplay_devices() -> tuple[list[dict], str]:
    """Return (parsed_devices, raw_aplay_output)."""
    if not shutil.which("aplay"):
        return [], ""
    try:
        proc = subprocess.run(
            ["aplay", "-l"], capture_output=True, text=True, timeout=5
        )
        raw = (proc.stdout or "").strip()
    except Exception as e:
        return [], f"Error running aplay -l: {e}"

    devices = []
    seen = set()
    pattern = re.compile(
        r"^card\s+(\d+):\s+([^\[]+)\[([^\]]+)\],\s+device\s+(\d+):\s+([^\[]+)\[([^\]]+)\]"
    )
    for line in raw.splitlines():
        m = pattern.match(line.strip())
        if not m:
            continue
        card, short_name, long_name, dev, dev_short, dev_long = m.groups()
        route = f"plughw:{card},{dev}"
        if route in seen:
            continue
        seen.add(route)
        devices.append(
            {
                "route": route,
                "card": int(card),
                "device": int(dev),
                "card_name": long_name.strip() or short_name.strip(),
                "device_name": dev_long.strip() or dev_short.strip(),
                "raw": line.strip(),
            }
        )
    return devices, raw


def read_proc_sound_cards() -> str:
    cards_path = Path("/proc/asound/cards")
    if not cards_path.exists():
        return ""
    try:
        return cards_path.read_text(encoding="utf-8", errors="ignore").strip()
    except OSError:
        return ""


def normalize_plughw(device: str | None) -> str | None:
    if not device:
        return None
    if device.startswith("hw:"):
        return "plughw:" + device.split(":", 1)[1]
    return device


def check_connection(settings: dict) -> tuple[list[dict], str | None, bool]:
    """Print hardware connection summary and return (devices, configured_speaker, connected)."""
    print("=== Speaker Connection Check ===")
    print(f"Platform : {platform.system()} ({platform.machine()})")
    if Path("/proc/device-tree/model").exists():
        try:
            model = Path("/proc/device-tree/model").read_text(errors="ignore").replace("\x00", "").strip()
            print(f"Board    : {model}")
        except OSError:
            pass

    configured = settings.get("speaker_device") or DEFAULT_SPEAKER
    earphone = settings.get("earphone_device") or settings.get("bone_device")
    print(f"Config   : speaker_device = {configured}")
    if earphone:
        print(f"           earphone_device = {earphone}")
        if normalize_plughw(configured) == normalize_plughw(earphone):
            print("  [WARN] speaker_device and earphone_device point to the same route!")

    if platform.system() != "Linux":
        print("\n[INFO] Non-Linux OS detected; ALSA (`aplay -l`) is only available on the Raspberry Pi.")
        return [], configured, False

    if not shutil.which("aplay"):
        print("\n[FAIL] `aplay` command not found. Install ALSA utilities: sudo apt install alsa-utils")
        return [], configured, False

    devices, raw = parse_aplay_devices()
    print("\nALSA playback devices (`aplay -l`):")
    if raw:
        for line in raw.splitlines():
            print(f"  {line}")
    else:
        print("  (none found)")

    cards_txt = read_proc_sound_cards()
    if not devices and cards_txt:
        print("\n/proc/asound/cards:")
        for line in cards_txt.splitlines():
            print(f"  {line}")

    if not devices:
        print("\n[FAIL] No ALSA playback cards detected on this Pi.")
        print("       Check that your USB sound card / speaker is plugged in firmly.")
        print("       Tip: run `lsusb` to check if the USB audio adapter is visible.")
        return devices, configured, False

    routes = [d["route"] for d in devices]
    norm_cfg = normalize_plughw(configured)
    if configured == "default":
        print("\n[OK] speaker_device is set to system `default`.")
        return devices, configured, True

    if norm_cfg in routes:
        match = next(d for d in devices if d["route"] == norm_cfg)
        print(f"\n[OK] Configured speaker {configured} is CONNECTED ({match['card_name']} / {match['device_name']}).")
        return devices, configured, True

    print(f"\n[WARN] Configured speaker {configured} is NOT connected / not found in `aplay -l`!")
    print("       Available playback routes: " + ", ".join(routes))
    print("       (USB card numbers can change after reboot or moving USB ports.)")
    return devices, configured, False


def build_chime_wav(path: str, sample_rate: int = 22050) -> None:
    """Create a short, clear 3-note chime WAV without external libraries."""
    notes = [(440.0, 0.22), (554.37, 0.22), (659.25, 0.35)]
    pause_samples = int(0.04 * sample_rate)
    frames = bytearray()

    for freq, dur in notes:
        total = int(dur * sample_rate)
        fade = max(1, int(0.02 * sample_rate))
        for i in range(total):
            env = 1.0
            if i < fade:
                env = i / fade
            elif i > total - fade:
                env = (total - i) / fade
            sample = int(0.55 * env * math.sin(2.0 * math.pi * freq * i / sample_rate) * 32767)
            frames.extend(struct.pack("<h", max(-32768, min(32767, sample))))
        frames.extend(b"\x00\x00" * pause_samples)

    with wave.open(path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(bytes(frames))


def check_mixer_hint(route: str) -> None:
    """Show a helpful mixer hint if amixer reports muted or 0% playback."""
    if not shutil.which("amixer") or not route.startswith(("plughw:", "hw:")):
        return
    try:
        card = route.split(":", 1)[1].split(",", 1)[0]
        proc = subprocess.run(
            ["amixer", "-c", card, "scontents"],
            capture_output=True,
            text=True,
            timeout=3,
        )
        out = proc.stdout or ""
        if "[off]" in out:
            print(f"  [HINT] Card {card} has a muted control (`[off]`). Unmute with: amixer -c {card} sset Speaker unmute  (or Master/PCM)")
    except Exception:
        pass


def play_test_audio(route: str, label: str = "") -> bool:
    """Play chime (and optional espeak-ng phrase) to `route`. Returns True if playback succeeded."""
    desc = f"{route} ({label})" if label else route
    print(f"\nTesting playback on {desc} ...")

    if platform.system() != "Linux":
        afplay = shutil.which("afplay")
        if not afplay:
            print("  [FAIL] No audio player available for test playback.")
            return False
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            wav_path = tmp.name
        try:
            build_chime_wav(wav_path)
            res = subprocess.run([afplay, wav_path], capture_output=True, text=True, timeout=10)
            if res.returncode == 0:
                print("  [OK] Test chime played via macOS `afplay` (cannot verify Pi ALSA route here).")
                return True
            print(f"  [FAIL] afplay error: {(res.stderr or '').strip()}")
            return False
        finally:
            Path(wav_path).unlink(missing_ok=True)

    aplay = shutil.which("aplay")
    if not aplay:
        print("  [FAIL] `aplay` not found.")
        return False

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        chime_path = tmp.name
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        speech_path = tmp.name

    try:
        build_chime_wav(chime_path)
        cmd = [aplay, "-q", "-D", route, chime_path]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
        if res.returncode != 0:
            err = (res.stderr or res.stdout or "unknown error").strip()
            print(f"  [FAIL] Could not play chime on {route}: {err}")
            return False
        print(f"  [OK] Chime sent to {route}.")

        espeak = shutil.which("espeak-ng") or shutil.which("espeak")
        if espeak:
            gen = subprocess.run(
                [espeak, "-w", speech_path, "Speaker test on BlindAssist. Audio is working."],
                capture_output=True,
                text=True,
                timeout=10,
            )
            if gen.returncode == 0 and Path(speech_path).stat().st_size > 44:
                sres = subprocess.run(
                    [aplay, "-q", "-D", route, speech_path],
                    capture_output=True,
                    text=True,
                    timeout=15,
                )
                if sres.returncode == 0:
                    print(f"  [OK] Spoken test phrase sent to {route}.")
        check_mixer_hint(route)
        return True
    except subprocess.TimeoutExpired:
        print(f"  [FAIL] Playback timed out on {route} (device busy or hung).")
        return False
    except Exception as e:
        print(f"  [FAIL] Playback error on {route}: {e}")
        return False
    finally:
        Path(chime_path).unlink(missing_ok=True)
        Path(speech_path).unlink(missing_ok=True)


def save_speaker_device(route: str) -> bool:
    settings = load_settings()
    if not CONFIG_PATH.exists():
        print(f"[FAIL] {CONFIG_PATH} does not exist. Create it from config/settings.example.json first.")
        return False
    earphone = settings.get("earphone_device") or settings.get("bone_device")
    if earphone and normalize_plughw(earphone) == normalize_plughw(route):
        print(f"[FAIL] Cannot set speaker_device = {route}; it matches earphone_device ({earphone}).")
        print("       BlindAssist requires separate routes for public speaker and private earphone.")
        return False
    settings["speaker_device"] = route
    try:
        CONFIG_PATH.write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
        print(f"[SAVED] speaker_device = {route} written to {CONFIG_PATH}")
        return True
    except OSError as e:
        print(f"[FAIL] Could not write {CONFIG_PATH}: {e}")
        return False


def main() -> int:
    parser = argparse.ArgumentParser(description="Check if the speaker is connected to the Pi and working.")
    parser.add_argument("--list", action="store_true", help="only check hardware connection and config, do not play audio")
    parser.add_argument("--device", metavar="ROUTE", help="test a specific ALSA route (e.g. plughw:3,0)")
    parser.add_argument("--all", action="store_true", help="test every ALSA playback device and ask which one worked")
    parser.add_argument("--select", metavar="ROUTE", help="verify ROUTE is connected and save it as speaker_device")
    parser.add_argument("--no-prompt", action="store_true", help="do not ask interactive confirmation questions")
    args = parser.parse_args()

    settings = load_settings()
    devices, configured, connected = check_connection(settings)

    if args.list:
        return 0 if (connected or platform.system() != "Linux") else 1

    if args.select:
        routes = [d["route"] for d in devices]
        if platform.system() == "Linux" and args.select != "default" and normalize_plughw(args.select) not in routes:
            print(f"\n[FAIL] {args.select} is not listed in `aplay -l`. Available: {', '.join(routes) or 'none'}")
            return 1
        return 0 if save_speaker_device(args.select) else 1

    if platform.system() != "Linux":
        if args.device:
            return 0 if play_test_audio(args.device) else 1
        print("\nRun this script on the Raspberry Pi to test ALSA speaker output.")
        return 1

    if not devices:
        return 1

    if args.device:
        ok = play_test_audio(args.device)
        if not ok:
            return 1
        if not args.no_prompt and sys.stdin.isatty():
            ans = input("Did you hear the sound from your speaker? [y/N] ").strip().lower()
            if ans not in ("y", "yes"):
                print("Speaker did not produce audible sound. Check physical power, volume knob, and `alsamixer`.")
                return 1
        return 0

    if args.all or not connected:
        if not connected and not args.all:
            print("\nConfigured speaker was not found. Testing all connected playback devices instead...")
        working = []
        for dev in devices:
            ok = play_test_audio(dev["route"], dev["card_name"])
            if not ok:
                continue
            if args.no_prompt or not sys.stdin.isatty():
                working.append(dev)
            else:
                ans = input(f"Did you hear sound from the SPEAKER on {dev['route']}? [y/N] ").strip().lower()
                if ans in ("y", "yes"):
                    working.append(dev)

        if not working:
            print("\n[FAIL] No working speaker output was confirmed.")
            print("Things to check:")
            print("  1. Is the speaker powered on and plugged into the green/headphone jack of the USB audio adapter?")
            print("  2. Run `alsamixer` and press F6 to select the USB sound card, then raise Speaker/PCM volume.")
            print("  3. Make sure you didn't plug the speaker into the pink mic jack.")
            return 1

        chosen = working[0]
        print(f"\n[OK] Working speaker found on {chosen['route']} ({chosen['card_name']}).")
        if chosen["route"] != configured and not args.no_prompt and sys.stdin.isatty():
            ans = input(f"Save speaker_device = {chosen['route']} to config/settings.json? [Y/n] ").strip().lower()
            if ans in ("", "y", "yes"):
                save_speaker_device(chosen["route"])
        return 0

    # Default mode: configured speaker is connected — test it directly.
    ok = play_test_audio(configured)
    if not ok:
        return 1

    if not args.no_prompt and sys.stdin.isatty():
        ans = input("Did you hear the sound from your speaker? [y/N] ").strip().lower()
        if ans not in ("y", "yes"):
            print("\n[WARN] ALSA accepted audio, but nothing was heard.")
            print("  - Check speaker power / cable / physical volume knob.")
            print("  - Run `python3 speaker_check.py --all` to test other sound cards (speaker may be on another card).")
            card = configured.split(":", 1)[1].split(",", 1)[0] if ":" in configured else "0"
            print(f"  - Unmute/raise volume: amixer -c {card} sset Speaker 100% unmute")
            return 1

    print("\n[PASS] Speaker is connected and working!")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\nCancelled.")
        sys.exit(130)
