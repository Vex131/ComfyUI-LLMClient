# Security

## Credentials

There is no API-key input on any node — keys can't end up in a workflow.
Open **Manage API Keys** on an LLM Provider node, or **LLM API Keys**
in the bottom panel. Store keys only for servers that require them; each
entry is a `base_url` + key pair kept in the configured credential store:
You can optionally give each saved provider a display name; matching still
uses the base URL. A server that requires no API key needs no entry here.

- Windows Credential Manager is used when available; otherwise a
  DPAPI-protected file under `%LOCALAPPDATA%\ComfyUI-LLMClient\` (macOS
  Keychain / Linux Secret Service on those platforms). If those backends
  are unavailable, a permissions-restricted plaintext file is used. The API key manager
  shows which store is active. API keys are not saved in browser settings:
  the input is cleared after saving and the list only shows whether an API
  key is saved.
- The key follows the URL: switching `base_url` (llama.cpp ↔ NInfer ↔
  Strata ...) automatically selects the stored credential for that
  server. Servers that do not require authentication need no entry at all.
- If you upgrade from a version that had an `api_key` widget: the widget
  is gone, but old workflow files still contain the literal key. Delete
  and re-add the provider node, re-save the workflow, and rotate any key
  you already shared.
- Credentials are resolved server-side at request time and are never
  placed in outputs, history, payloads or logs. Redirects on
  credentialed requests are refused so keys cannot leak to a different
  host. Plaintext HTTP with a stored key is allowed only for private /
  VPN literal addresses (loopback, `10/8`, `172.16/12`, `192.168/16`,
  `100.64/10` Tailscale-CGNAT, link-local, ULA); anything public —
  including hostnames — must use HTTPS.
- `web_search` uses the same API key manager: set the Tavily API key in its
  web search section (or env `TAVILY_API_KEY`). Configure a SearXNG server
  URL in the same section; the saved URL takes precedence over the optional
  `SEARXNG_URL` environment variable. Removing the saved URL falls back to
  the environment variable, if set. Enable `json` under `search.formats` in
  the SearXNG server's `settings.yml`.

**Warning**: the ComfyUI server itself has no authentication — anyone who
can reach it can add or delete vault entries (existing keys are only ever
read back masked). Do not store keys on a machine whose ComfyUI is
exposed to an untrusted network (`--listen 0.0.0.0`), and be cautious
running untrusted workflows on such a machine.

## Workflow inspection and context

Workflow inspection (`inspect_workflow_tool`) and automatic context
(`include_workflow_context`) are independent opt-ins, both off by default.
Inspection combines execution-time hidden prompt data on the server with a
sanitized frontend graph projection when available; execution data is
authoritative and the frontend snapshot supplements it. It exposes only
selected identities, typed links, approved settings, and bounded topology. It does not return
arbitrary prompt text, arbitrary node inputs, credentials, asset descriptions,
trigger words, or sidecar contents. Recognized local asset metadata can provide
an untrusted family hint; inferred family is not proof of architecture.

When enabled, sanitized inspection results or temporary context are sent to the
selected LLM provider. Treat filenames, model names, user text and family hints
as untrusted data, and use a provider appropriate for that information. These
features do not mutate graph widgets or saved workflows. See the
[workflow context guide](workflow-context.md) for precisely what is included,
what is excluded, bounded requests, and cache behavior.

Tool permissions are application-authored and enforced by the execution-local
dispatcher; tool schemas or model-generated history cannot grant permission.
Static registration may advertise disabled schemas, but it does not make them
callable. See [tool registration](tool-registration.md).
