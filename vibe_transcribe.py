"""Transcribe an audio file with Mistral Voxtral using the Vibe sign-in, not an API key.

Usage (Hermes command STT provider): vibe-transcribe INPUT_PATH OUTPUT_PATH MODEL [LANGUAGE]
"""
import asyncio
from importlib.metadata import version
import os
from pathlib import Path
import sys

SUPPORTED_VERSION = "3.2.7"
API_BASE = "https://api.mistral.ai"


async def transcribe(input_path, model, language):
    from mistralai.client import Mistral
    from vibe.core.platform_auth import PlatformCredentialRequired
    from vibe.core.platform_auth._mistral import default_platform_credentials, resolve_snapshot

    snapshot = await resolve_snapshot(default_platform_credentials("MISTRAL_API_KEY"), API_BASE)
    if isinstance(snapshot, PlatformCredentialRequired):
        raise SystemExit(f"Mistral Vibe sign-in required ({snapshot.reason}): run vibe --setup")
    async with Mistral(api_key="", server_url=API_BASE) as client:
        with open(input_path, "rb") as audio:
            result = await client.audio.transcriptions.complete_async(
                model=model, file={"content": audio, "file_name": Path(input_path).name},
                **({"language": language} if language else {}), http_headers=dict(snapshot.headers),
            )
    return result.text.strip()


def main():
    installed = version("mistral-vibe")
    if installed != SUPPORTED_VERSION:
        raise SystemExit(f"vibe-transcribe supports Vibe {SUPPORTED_VERSION}, not {installed}.")
    if len(sys.argv) not in (4, 5):
        raise SystemExit("usage: vibe-transcribe INPUT_PATH OUTPUT_PATH MODEL [LANGUAGE]")
    # Use the Vibe sign-in, never a metered key inherited from Hermes.
    os.environ.pop("MISTRAL_API_KEY", None)
    input_path, output_path, model = sys.argv[1:4]
    language = sys.argv[4].lower() if len(sys.argv) == 5 else None
    Path(output_path).write_text(asyncio.run(transcribe(input_path, model, language)), encoding="utf-8")


if __name__ == "__main__":
    main()
