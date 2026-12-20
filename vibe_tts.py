"""Synthesize speech with Mistral Voxtral TTS using the Vibe sign-in, not an API key.

Usage (Hermes command TTS provider): vibe-tts INPUT_PATH OUTPUT_PATH [MODEL] [VOICE_ID]

Reads UTF-8 text from INPUT_PATH and writes audio to OUTPUT_PATH. The audio format follows
the OUTPUT_PATH suffix (mp3, wav, opus, flac). No MISTRAL_API_KEY is read: the request is
authenticated with the Vibe platform credentials, so it rides the Vibe subscription.
"""
import asyncio
import base64
from importlib.metadata import version
import os
from pathlib import Path
import sys

SUPPORTED_VERSION = "3.2.7"
API_BASE = "https://api.mistral.ai"
DEFAULT_MODEL = "voxtral-mini-tts-3-0"
DEFAULT_VOICE = "c69964a6-ab8b-4f8a-9465-ec0925096ec8"  # Paul - Neutral
SUPPORTED_FORMATS = {"mp3", "wav", "opus", "flac", "pcm"}


async def synthesize(text, output_path, model, voice_id):
    from mistralai.client import Mistral
    from vibe.core.platform_auth import PlatformCredentialRequired
    from vibe.core.platform_auth._mistral import default_platform_credentials, resolve_snapshot

    snapshot = await resolve_snapshot(default_platform_credentials("MISTRAL_API_KEY"), API_BASE)
    if isinstance(snapshot, PlatformCredentialRequired):
        raise SystemExit(f"Mistral Vibe sign-in required ({snapshot.reason}): run vibe --setup")
    fmt = Path(output_path).suffix.lower().lstrip(".") or "mp3"
    if fmt not in SUPPORTED_FORMATS:
        raise SystemExit(f"vibe-tts cannot write .{fmt}: use one of {sorted(SUPPORTED_FORMATS)}")
    async with Mistral(api_key="", server_url=API_BASE) as client:
        result = await client.audio.speech.complete_async(
            model=model, input=text, voice_id=voice_id, response_format=fmt,
            http_headers=dict(snapshot.headers),
        )
    Path(output_path).write_bytes(base64.b64decode(result.audio_data))


def main():
    installed = version("mistral-vibe")
    if installed != SUPPORTED_VERSION:
        raise SystemExit(f"vibe-tts supports Vibe {SUPPORTED_VERSION}, not {installed}.")
    if len(sys.argv) not in (3, 4, 5):
        raise SystemExit("usage: vibe-tts INPUT_PATH OUTPUT_PATH [MODEL] [VOICE_ID]")
    # Use the Vibe sign-in, never a metered key inherited from Hermes.
    os.environ.pop("MISTRAL_API_KEY", None)
    input_path, output_path = sys.argv[1:3]
    model = sys.argv[3] if len(sys.argv) > 3 and sys.argv[3] else DEFAULT_MODEL
    voice_id = sys.argv[4] if len(sys.argv) > 4 and sys.argv[4] else DEFAULT_VOICE
    text = Path(input_path).read_text(encoding="utf-8").strip()
    if not text:
        raise SystemExit("vibe-tts got empty input text")
    asyncio.run(synthesize(text, output_path, model, voice_id))


if __name__ == "__main__":
    main()
