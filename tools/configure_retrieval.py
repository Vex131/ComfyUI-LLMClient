#!/usr/bin/env python3
"""Configure the external retrieval provider locally, without putting tokens in argv."""
import argparse
import getpass
import importlib.util
import json
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--disable", action="store_true")
    parser.add_argument("--enable", action="store_true", help="Enable using the selected access mode")
    parser.add_argument("--show", action="store_true", help="Show effective configuration without secrets or references")
    parser.add_argument("--auth-mode", choices=("token", "anonymous", "proxy"))
    parser.add_argument("--operation", action="append", choices=("inference", "collections", "admin"),
                        help="Replace enabled operation categories (repeatable)")
    parser.add_argument("--replace-models", action="store_true", help="Replace rather than extend model allowlist")
    parser.add_argument("--revoke", action="store_true", help="Revoke the specified owner")
    parser.add_argument("--owner", help="Stable namespace for the token")
    parser.add_argument("--model", action="append", default=[], help="Allowed installed model ID (repeatable)")
    parser.add_argument("--permission", action="append", choices=("inference", "collections", "admin"), default=[])
    args = parser.parse_args(argv)
    provider = _load("retrieval_provider_config", ROOT / "services" / "retrieval" / "provider.py")
    path = provider.config_path()
    try:
        config = provider.validate_config(json.loads(path.read_text(encoding="utf-8"))) if path.exists() else {
            "enabled": False, "models": [], "tokens": []}
    except (OSError, ValueError, TypeError):
        parser.error("Existing provider configuration is invalid; refusing to overwrite it.")
    if args.show:
        if any((args.disable, args.enable, args.revoke, args.owner, args.model, args.permission,
                args.auth_mode, args.operation, args.replace_models)):
            parser.error("--show cannot be combined with changes.")
        print(json.dumps({"enabled": config["enabled"], "models": config["models"],
                          "auth_mode": config.get("auth_mode", "token"),
                          "operations": config.get("operations", ["inference", "collections", "admin"]),
                          "permissions": config.get("permissions", []),
                          "tokens": [{"owner": item["owner"], "permissions": item["permissions"]}
                                     for item in config["tokens"]]}, indent=2))
        return 0
    if sum((args.disable, args.enable, args.revoke)) > 1:
        parser.error("Choose --disable, --enable or --revoke.")
    revoked_ref = None
    if args.disable:
        config["enabled"] = False
    elif args.revoke:
        if not args.owner:
            parser.error("--revoke requires --owner.")
        entry = next ( (item for item in config["tokens"] if item["owner"] == args.owner), None)
        if entry is None:
            parser.error("Owner not found.")
        revoked_ref = entry["secret_ref"]
        config["tokens"] = [item for item in config["tokens"] if item["owner"] != args.owner]
        if not config["tokens"] and config.get("auth_mode", "token") == "token":
            config["enabled"] = False
    else:
        if args.auth_mode:
            config["auth_mode"] = args.auth_mode
        mode = config.get("auth_mode", "token")
        if args.operation is not None:
            config["operations"] = args.operation
        config["models"] = list(dict.fromkeys(([] if args.replace_models else config["models"]) + args.model))
        ref = "retrieval." + (args.owner or "")
        existing = next((item for item in config["tokens"] if item["owner"] == args.owner), None)
        if existing:
            ref = existing["secret_ref"]
        if mode == "token" and args.owner:
            config["tokens"] = [item for item in config["tokens"] if item["owner"] != args.owner]
            config["tokens"].append({"owner": args.owner, "secret_ref": ref,
                                     "permissions": args.permission or (existing["permissions"] if existing else [])})
        elif mode != "token":
            if args.owner:
                parser.error("Shared access has a fixed owner; --owner is not accepted.")
            if args.permission:
                config["permissions"] = args.permission
        elif args.permission:
            parser.error("--permission requires --owner in token mode.")
        config["enabled"] = True
        try:
            provider.validate_config(config)
        except ValueError as exc:
            parser.error(str(exc))
        # The same built-in registry and server-controlled model root as the
        # HTTP layer must be available before an operator can enable access.
        try:
            sys.path.insert(0, str(ROOT))
            if args.model:
                import folder_paths
                from services.retrieval.models import ModelRegistry
                registry = ModelRegistry().refresh(root=folder_paths.models_dir)
                for model in args.model:
                    registry.lookup(model)
        except (ImportError, ValueError, OSError):
            parser.error("Enabled models must be registered and installed; "
                         "run with the ComfyUI directory on PYTHONPATH.")
        if mode == "token" and args.owner:
            token = getpass.getpass("Retrieval API bearer token: ")
            if not token or len(token) > 512 or any(c.isspace() for c in token):
                parser.error("Token must contain 1-512 non-whitespace characters.")
            credstore = _load("retrieval_credstore", ROOT / "core" / "security" / "credstore.py")
            credstore.set_secret(ref, token)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=".retrieval-", dir=str(path.parent), text=True)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(config, handle, indent=2)
            handle.write("\n")
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    if revoked_ref is not None:
        credstore = _load("retrieval_credstore", ROOT / "core" / "security" / "credstore.py")
        credstore.delete_secret(revoked_ref)
    return 0


if __name__ == "__main__":
    sys.exit(main())
