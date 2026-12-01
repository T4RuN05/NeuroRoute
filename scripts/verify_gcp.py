from __future__ import annotations

import argparse
import inspect
import shutil
import subprocess
import sys
from collections.abc import Sequence


def _field_names(model_type: type) -> list[str]:
    fields = getattr(model_type, "model_fields", None)
    if fields is None:
        fields = getattr(model_type, "__fields__", {})
    return sorted(fields)


def _verify_sdk() -> int:
    try:
        import google.genai as genai
        from google.genai import models as genai_models
        from google.genai import types
    except ImportError as exc:
        print(f"SDK check failed: {exc}", file=sys.stderr)
        return 1

    print(f"Python: {sys.version.split()[0]}")
    print(f"google-genai: {getattr(genai, '__version__', 'version unavailable')}")
    print(f"HttpOptions fields: {_field_names(types.HttpOptions)}")
    print(f"HttpRetryOptions fields: {_field_names(types.HttpRetryOptions)}")

    client_parameters = inspect.signature(genai.Client).parameters
    print(f"Client constructor fields: {sorted(client_parameters)}")
    if "enterprise" not in client_parameters:
        print(
            "SDK mismatch: genai.Client does not expose the plan's "
            "'enterprise' parameter.",
            file=sys.stderr,
        )
        return 1

    embed_method = getattr(genai_models.Models, "embed_content", None)
    if embed_method is None or hasattr(genai.Client, "embed_content"):
        print(
            "SDK mismatch: expected embed_content on client.models, "
            "not directly on client.",
            file=sys.stderr,
        )
        return 1

    print(f"embed_content signature: {inspect.signature(embed_method)}")
    print("embed_content location: client.models")
    return 0


def _verify_cloud() -> int:
    gcloud = shutil.which("gcloud")
    if gcloud is None:
        print("Cloud check unavailable: gcloud CLI is not installed.", file=sys.stderr)
        return 1

    result = subprocess.run(
        [gcloud, "auth", "application-default", "print-access-token"],
        check=False,
        capture_output=True,
        text=True,
    )
    if result.returncode:
        detail = result.stderr.strip() or "Application Default Credentials are missing."
        print(f"Cloud authentication check failed: {detail}", file=sys.stderr)
        return result.returncode

    print("Application Default Credentials: available (token not displayed)")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Inspect the Google Gen AI SDK and optionally check local ADC."
    )
    parser.add_argument(
        "--cloud",
        action="store_true",
        help="also verify gcloud and Application Default Credentials",
    )
    args = parser.parse_args(argv)

    sdk_status = _verify_sdk()
    cloud_status = _verify_cloud() if args.cloud else 0
    return 1 if sdk_status or cloud_status else 0


if __name__ == "__main__":
    raise SystemExit(main())
