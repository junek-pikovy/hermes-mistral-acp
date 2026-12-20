"""Version-scoped Vibe launcher: opt-in Hermes inference on the signed-in Vibe session."""
from importlib.metadata import version
import os
from pathlib import Path
import runpy
import sys


SUPPORTED_VERSION = "3.2.7"


def main():
    installed = version("mistral-vibe")
    if installed != SUPPORTED_VERSION:
        raise SystemExit(
            f"This local Vibe ACP extension supports {SUPPORTED_VERSION}, not {installed}. "
            "Use stock vibe-acp explicitly or review the extension for the new Vibe release."
        )
    if "--hermes-native" in sys.argv[1:]:
        sys.argv.remove("--hermes-native")
    # Child-only overrides. The vendor CLI remains the owner of its sign-in;
    # do not inherit a metered key supplied by the Hermes process.
    os.environ.pop("MISTRAL_API_KEY", None)
    os.environ.pop("DEBUG_MODE", None)
    os.environ["VIBE_ENABLE_TELEMETRY"] = "false"
    from vibe.acp.entrypoint import main as vibe_main

    # Vibe 3.x selects the "model" config option per session natively.
    if not any(flag in sys.argv[1:] for flag in ("--setup", "--help", "-h", "--version", "-v")):
        from vibe.acp.agent import VibeAcpAgent

        install = runpy.run_path(str(Path(__file__).with_name("vibe_native_completion.py")))["install"]
        install(VibeAcpAgent)
    vibe_main()


if __name__ == "__main__":
    main()
