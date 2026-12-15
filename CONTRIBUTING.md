# Contributing

Contributions should preserve stable node IDs, sockets, ordering, and saved
workflow compatibility. Describe current behavior in the guide that owns it;
avoid duplicate guides, historical implementation reports, and generated
evidence in the repository. Never include credentials or private runtime data.

## Issues and development setup

Report bugs or propose changes in
[GitHub Issues](https://github.com/Vex131/ComfyUI-LLMClient/issues).
Include reproduction steps, expected and actual behavior, ComfyUI/frontend
versions, and the provider application/model involved. Attach a minimal sanitized
workflow and relevant error text, not credentials, session files, or private logs.

Follow the [manual installation instructions](README.md#manual-install) in a
separate development ComfyUI environment. Do not test by restarting a shared
production host. Keep example workflows editor-ready and API recipes separate;
document model/media prerequisites and never embed keys or persistent user IDs.

## Checks

From the repository root, use the development Python environment and run the
focused checks appropriate to your change:

```powershell
python -m unittest discover -s tests -q
node --test tests/*.cjs
python -m compileall -q core nodes providers services tools tests api __init__.py config.py routes.py
git diff --check
```

The credential-vault integration test is opt-in; do not enable it casually on a
host with real credentials. See [Testing and verification](docs/development/testing.md)
for focused checks, frontend syntax validation, environmental limits, and
qualification status. See [Architecture](docs/development/architecture.md)
before changing shared contracts.
