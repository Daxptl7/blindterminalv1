#!/usr/bin/env python3
"""Safe Live AI preflight; networking is opt-in and never captures audio."""
import argparse
import asyncio
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from services.live_ai_service import LiveAIError, LiveAIService


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-access", action="store_true",
                        help="Explicitly check a confirmed free-tier project's Live WebSocket access")
    args = parser.parse_args()
    try:
        service = LiveAIService()
        info = service.diagnostics()
        if args.check_access:
            info["live_access_verified"] = asyncio.run(service.check_access())
        print(json.dumps(info, indent=2))
        return 0 if info["ready_for_audio_check"] else 1
    except LiveAIError as error:
        print(json.dumps({"ready_for_audio_check": False, "error": str(error)}))
        return 1
    except Exception:
        print(json.dumps({"ready_for_audio_check": False,
                          "error": "Live AI preflight could not run. Check configuration and optional dependencies."}))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
