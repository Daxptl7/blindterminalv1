# Natural offline English speech

BlindAssist keeps Google TTS first when `tts_engine` is `gtts` and the active
processing policy permits cloud access. When online synthesis fails, it tries
the downloaded Piper English model, then eSpeak, then pyttsx3. A local-only
processing policy skips Google TTS entirely.

Piper only generates audio. Existing per-result speaker/earphone selection,
audio adjustments, and private playback checks still control where it plays.

## Install on the Pi

From the project directory, with the same Python environment used for `main.py`:

```bash
python3 -m pip install -r requirements-piper.txt
mkdir -p models/piper
python3 -m piper.download_voices --data-dir models/piper en_US-lessac-medium
```

The voice requires both `en_US-lessac-medium.onnx` and
`en_US-lessac-medium.onnx.json`. Download them before going offline. BlindAssist
never downloads a voice while speaking. If a download is interrupted, rerun the
download command with `--force-redownload`; a nonempty partial model can otherwise
be mistaken for a finished download. The downloader has no progress bar.

## Enable automatic fallback

The updated `modules/tts.py` detects the default English voice in `models/piper`
automatically. Installing Piper alone does not update an older copy of this
module on another device. Relative model paths are resolved from the project
directory, regardless of the shell's current directory.

Optional settings in `config/settings.json`:

```json
{
  "tts_engine": "gtts",
  "piper_enabled": true,
  "piper_model_path": "models/piper/en_US-lessac-medium.onnx"
}
```

These are individual keys to merge into the existing configuration, not a
replacement settings file. No new settings are required for the default voice.
Set `piper_enabled` to `false` to return to the previous offline synthesis chain.

This integration uses Piper for English (`en`/`eng`). Hindi and Gujarati keep
their existing language-aware eSpeak/pyttsx3 fallback. Downloading an English
model does not provide natural Hindi or Gujarati speech.

## Test offline synthesis through the app

This forces offline synthesis for this test process only. It does not change
the saved configuration or disconnect the network:

```bash
python3 - <<'PY'
from modules import tts

manager = tts._get_manager()
manager.settings["tts_engine"] = "pyttsx3"
try:
    tts.speak("This is Blind Assist using its offline voice.", block=True)
finally:
    tts.shutdown()
PY
```

The log should include `Offline English speech synthesized with Piper.`
Missing models, missing Piper, invalid generated audio, or synthesis failures
keep the existing fallback voice available. After a failed synthesis, Piper is
skipped for 30 seconds before another attempt. Restart after replacing a damaged
model to retry immediately.

Piper runs on the CPU in a child process using the application's Python
interpreter. Text goes through stdin, rather than appearing in the command
line. A private temporary directory contains generated WAV audio and is removed
after synthesis, including cancellation and failure. The child is registered
with the TTS stop mechanism, and synthesis has a 60-second timeout. Cancelled
speech does not resume through another engine.

The CLI loads the voice model for each utterance, so offline speech may start
more slowly than the standalone eSpeak voice. `tts_rate` adjusts Piper's phoneme
length relative to a rate of 180; this is an approximate speed control, not an
exact words-per-minute guarantee. ONNX Runtime GPU-discovery warnings may appear
in standalone tests on a Pi; the app captures child diagnostics and logs failure
types without logging spoken text.

For acceptance on the Pi, test the same sentence on the speaker and earphones,
then test a completed result in Confidential Mode. Hardware-free regression
tests verify fallback order, route preservation, cancellation, timeout cleanup,
and failure behavior; they do not establish audible quality or Pi latency.

## References

- [Piper CLI and model download commands](https://github.com/OHF-Voice/piper1-gpl/blob/v1.8.0/docs/CLI.md)
- [Piper voice models and model cards](https://github.com/OHF-Voice/piper1-gpl/blob/v1.8.0/docs/VOICES.md)
