"""Validate Hub Write and W&B credentials without printing secrets."""

import argparse
import base64
import json
import os
from pathlib import Path
import sys
from urllib.request import Request, urlopen

if __package__:
    from .vi_pipeline import load_env, required_env
else:
    from vi_pipeline import load_env, required_env


class CredentialError(Exception):
    pass


def ssh_public_key():
    for filename in ("id_ed25519.pub", "id_rsa.pub"):
        path = Path.home() / ".ssh" / filename
        if path.is_file():
            value = path.read_text(encoding="utf-8").strip()
            fields = value.split()
            if len(fields) >= 2 and fields[0] in {"ssh-ed25519", "ssh-rsa"}:
                try:
                    raw = base64.b64decode(fields[1], validate=True)
                except ValueError:
                    continue
                size = int.from_bytes(raw[:4], "big")
                if raw[4:4 + size] == fields[0].encode():
                    return value
    raise CredentialError("No valid ~/.ssh/id_ed25519.pub or ~/.ssh/id_rsa.pub; use ssh-keygen -t ed25519")


def credential(name):
    try:
        return required_env(name)
    except ValueError as exc:
        raise CredentialError(str(exc)) from None


def hub_write_identity():
    from huggingface_hub import HfApi
    from huggingface_hub.errors import HfHubHTTPError

    token = credential("HF_TOKEN")
    try:
        account = HfApi().whoami(token=token)
    except HfHubHTTPError as exc:
        status = exc.response.status_code if exc.response is not None else "unknown"
        raise CredentialError(f"Hugging Face authentication failed (HTTP {status})") from None
    role = account.get("auth", {}).get("accessToken", {}).get("role")
    if role != "write":
        raise CredentialError(f"HF_TOKEN must have the Hugging Face Write role (current role: {role})")
    username = account["name"]
    configured = os.getenv("HF_USERNAME")
    if configured and configured.casefold() != username.casefold():
        raise CredentialError("HF_USERNAME does not match the owner of HF_TOKEN")
    return username


def wandb_identity():
    key = credential("WANDB_API_KEY")
    encoded = base64.b64encode(f"api:{key}".encode()).decode("ascii")
    request = Request(
        "https://api.wandb.ai/graphql",
        data=json.dumps({"query": "{ viewer { username } }"}).encode(),
        headers={"Authorization": f"Basic {encoded}", "Content-Type": "application/json"},
    )
    with urlopen(request, timeout=20) as response:
        result = json.load(response)
    viewer = (result.get("data") or {}).get("viewer")
    if result.get("errors") or not viewer or not viewer.get("username"):
        raise CredentialError("W&B API did not return an authenticated viewer")
    return viewer["username"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-ssh", action="store_true", help="Skip the local SSH public-key check on a remote host.")
    args = parser.parse_args()
    load_env()
    checks = [
        ("Hugging Face Write", hub_write_identity),
        ("W&B", wandb_identity),
    ]
    if not args.no_ssh:
        checks.insert(0, ("Vast.ai → Keys (public SSH key)", ssh_public_key))
    failed = False
    for label, check in checks:
        try:
            print(f"{label}: {check()}")
        except Exception as exc:
            failed = True
            # Third-party exceptions can contain request headers. Only show
            # messages raised explicitly by this script.
            status = getattr(exc, "code", None)
            detail = str(exc) if isinstance(exc, CredentialError) else type(exc).__name__
            if status is not None:
                detail += f" HTTP {status}"
            print(f"{label}: FAILED ({detail})", file=sys.stderr)
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
