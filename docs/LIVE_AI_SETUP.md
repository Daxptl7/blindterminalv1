# Gemini Live AI conversation

## Architecture and control decisions

`main.py` owns the existing `MorseSerial` connection. The Pico's final button is
Button 3 on GP2; its firmware emits debounced `RAW:3` edges and classifies a short
release as `WORD_SPACE` or `CONFIRM`, and a hold as `BACKSPACE`. Firmware is
unchanged. `services/live_ai_controls.py` filters that reader's messages before
normal consumers see them. It opens no serial port and creates no competing
serial consumer.

Five Button 3 presses within three seconds reserve Live AI. The final press must
be released: the handler waits for firmware classification, which can add about
half a second after the fifth release. A held fifth press does not activate it.
Another button or an expired window resets the gesture. The host additionally
rejects duplicate edges within 60ms; the firmware already debounces at 30ms.

The first four presses and their derived actions remain buffered. When the
gesture is not completed, they are replayed in their original order. This adds
the configured gesture window to ordinary Button 3 controls when the feature is
enabled. That delay is necessary to distinguish a one-, two-, or three-press
action from the requested five-press action. A hold/backspace resolves early.
Replayed shutdown confirmations retain timestamps so the original confirmation
deadline still applies. When disabled, messages pass through without this delay.

Successful activation unwinds the current mode through its existing cleanup
paths and returns to the main menu after Live AI ends; it does not resume a
partially captured question or scan. OCR processing and recordings use their
existing cancellation mechanism. Translation, gesture, and detection readers
terminate their existing workers. TTS queues are stopped before activation
feedback, and live audio opens after the ready prompt completes.

`services/live_ai_service.py` reuses the streaming audio transport from
`modules/live_translator.py` and converters from `modules/live_audio.py`, with
conversation-specific instructions and VAD. It uses one managed worker thread
and one stateful WebSocket, preserving context within that connection. Sending,
receiving, stop monitoring, and idle monitoring run concurrently. No separate
speech recognition or TTS service processes conversation turns. Microphone PCM
is converted to 16kHz, mono, signed 16-bit little-endian; 24kHz returned PCM is
converted to the selected output's supported format.

Server interruption events discard queued speech and abort the hardware playback
buffer. The microphone stays active while the model speaks, permitting barge-in.
Earphones are the default to minimize acoustic echo without muting the user.
Speaker output requires a hardware echo test and appropriate mic placement;
this implementation does not claim acoustic echo cancellation on an open speaker.

## Free-tier requirement

On **24 November 2026**, Google's official Developer API pricing lists
`gemini-3.8-live` with a free tier, and its Live API documentation lists native
audio, VAD, interruptions, and English/Hindi/Gujarati support. This is the only
model allowed by this integration; it never switches to a paid alternative,
enables billing, or retries quota exhaustion against another model.

**A free-tier model is not free usage on a billing-enabled project.** The current
user-reported project has billing enabled. For the requested free-only operation,
configure a key from a separate billing-disabled project. The app cannot infer
billing status from an API key; it requires an explicit operator attestation,
`live_ai_free_tier_confirmed: true` in settings. This is an operator check, not an automatic
billing verification. Leave it false for a billing-enabled or unknown project.
Preflight rejects startup before connecting or capturing audio in that case.
Do not set it true merely to dismiss the message.

Actual model access and free quota for the new project require the explicit
Pi-side access probe below. No live provider call was made during local testing.

## Configure without replacing existing credentials

Install the optional requirements inside the same environment used for `main.py`:

```bash
python3 -m pip install -r requirements-live-ai.txt
```

Use the existing `config/settings.json`. Merge these entries into its existing
JSON object, preserving all current keys and credentials:

```json
{
  "gemini_live_api_key": "",
  "gemini_live_model": "gemini-3.8-live",
  "live_ai_enabled": true,
  "live_ai_trigger_count": 5,
  "live_ai_trigger_window": 3,
  "live_ai_idle_timeout": 120,
  "live_ai_free_tier_confirmed": false,
  "live_ai_output": "earphone"
}
```

Put the separate free project's secret into `gemini_live_api_key`, locally.
It takes precedence for Live AI without replacing the existing `gemini_api_key`
used by OCR and other modules. If no dedicated key is configured, Live AI reuses
`gemini_api_key`, but only after the free-tier attestation passes. Keep
`live_ai_free_tier_confirmed` false for your current billing-enabled project.
Set it true only after checking that the selected key's project has billing disabled.
No `.env` file is required. Environment variables remain optional fallbacks for
missing JSON settings; JSON settings take precedence. Key lookup order is JSON
`gemini_live_api_key`, environment `GEMINI_LIVE_API_KEY`, JSON `gemini_api_key`,
then environment `GEMINI_API_KEY`/`GOOGLE_API_KEY`.
Keys and live transcripts are not printed or committed. No recordings are saved
by this service. Live conversation sends microphone audio to Google.

The feature is disabled when `live_ai_enabled` is false. If that JSON key is
absent, the optional environment fallback applies; without either it is disabled.
Gesture count
may be 5–10, the window 1–10 seconds, and idle timeout 10–900 seconds. The defaults
are five presses, three seconds, and 120 seconds of inactivity.

Audio inherits `live_input_device`/`mic_device` and the existing earphone route.
`live_ai_output: "speaker"` explicitly uses `live_output_device`/`speaker_device`.
For the tested Pi wiring, speaker is `plughw:3,0` and earphones `plughw:2,0`.
These are playback routes; verify the microphone's capture device separately.

## Pi preflight and acceptance

Configuration-only check: no network connection or microphone capture:

```bash
python3 scripts/check_live_ai.py
```

After confirming the free project and configuring its key, explicitly verify
model/project WebSocket access, with no microphone capture:

```bash
python3 scripts/check_live_ai.py --check-access
```

Then start `python3 main.py`. In the main menu or an active mode:

1. Tap and release **Button 3 five times within three seconds**.
2. Hear **"Live AI conversation activated."**
3. Wait for **"Live AI is ready. You can speak now."**
4. Converse in English, Hindi, or Gujarati; language selection is automatic.
5. Interrupt a response by speaking. Confirm the old response stops and the
   assistant follows the new question.
6. Press **Button 3 once** to end, including while connecting.
7. Hear **"Live AI conversation ended."** and confirm the main menu works.

Also verify:

- Single, double, triple, and held Button 3 actions still work after reservation
  resolves; dot/dash menu selection and shutdown confirmation still work.
- Five presses interrupt OCR, a recording, Translate, Gesture, and Object
  Detection without overlapping audio or leaving a serial consumer behind.
- One hundred twenty seconds of inactivity ends the session.
- Disconnecting internet/Pico or encountering rejected credentials, unavailable
  model, quota exhaustion, or missing audio hardware ends cleanly with a spoken
  explanation. Failed sessions do not switch models or restart automatically.
- A second activation cannot create another concurrent session.
- After termination, normal TTS, recording, speaker and earphone selection work.

Local tests simulate Pico firmware, audio streams, and SDK sessions. They verify
gesture timing/replay, no second serial reader, native PCM formats, interruption
flushing, cleanup, duplicate-session rejection, idle timeout and free-tier gating.
They do not establish Pi latency, microphone quality, acoustic echo performance,
language recognition accuracy, project quota or production acceptance.

## Official references

- [Live API overview](https://aistudio.google.com/docs/live-api)
- [Audio formats, VAD, interruptions and languages](https://aistudio.google.com/docs/live-api/capabilities)
- [Developer API pricing](https://aistudio.google.com/docs/pricing)
- [Current model](https://aistudio.google.com/docs/models/gemini-3.8-live)
