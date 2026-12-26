# Security and privacy

This guide describes the extension's current boundaries. ComfyUI's own network
exposure remains an important part of the threat model: its server does not
authenticate callers by default.

## Credentials and provider transport

Provider keys are not node inputs and cannot be newly serialized into workflows.
Manage them through **Manage API Keys** on **LLM Provider** or the **LLM API Keys**
panel. A credential is associated with a normalized provider URL; switching URLs
selects a different credential. Servers without authentication need no key.
The browser clears the secret entry after saving and shows only whether a key is
present. If an old workflow contains a former `api_key` widget value, remove the
old node, re-add it, save the workflow, and rotate any key that was shared.

The store prefers the platform facility when it works: Windows Credential
Manager, otherwise a DPAPI-protected file; macOS Keychain; or Linux Secret
Service. The fallback is a permissions-restricted file, not encrypted on
non-Windows platforms. The UI reports the active store. On Windows the fallback
path is `%LOCALAPPDATA%\ComfyUI-LLMClient\`; the ordinary file-store location can
be selected with `COMFYUI_LLMCLIENT_FILE_DIR`. `COMFYUI_LLMCLIENT_BACKEND=file`
forces the file backend. Do not treat these settings as a way to make a weak
store equivalent to an OS credential vault.

Credentials are resolved server-side at request time. They are not included in
workflow output, session history, request bodies or application logs. Credentialed
requests do not follow redirects. A key cannot be sent over plaintext HTTP to a
public host: HTTP is permitted only for loopback (`localhost` or literal
loopback) and literal private/VPN addresses (RFC1918, CGNAT, link-local and
IPv6 ULA/link-local). Other hostnames and public addresses require HTTPS. This
check does not prove that the remote service is trustworthy; choose the provider
endpoint deliberately.

The web-search credential is managed separately through the web-search settings;
`TAVILY_API_KEY` is an optional environment fallback. The configured SearXNG URL
takes precedence over optional `SEARXNG_URL`; deleting the saved SearXNG URL
allows the environment fallback. Tavily is attempted first when keyed, then
configured SearXNG, then DuckDuckGo. A SearXNG deployment must enable JSON in
`search.formats`. Search results are external, untrusted data. Search is limited
to six results, 300 characters per snippet and 6,000 output characters;
response-body reads are capped at 512 KiB. Its in-process result cache is
bounded to 128 queries for 30 minutes and is not a trust or authorization
boundary. Avoid putting credentials in workflows, prompts, support reports, or
command history.

**Host boundary:** anyone who can reach an unauthenticated ComfyUI server may
use its API, including managing saved credentials through the API. Do not expose
ComfyUI to untrusted networks (for example, by listening on `0.0.0.0`) while
storing keys, and do not run untrusted workflows on such a host.

## Tool authorization and untrusted content

### External retrieval provider

The `/llmclient/v1` provider is disabled by default. Only trusted operator
configuration may enable it, bind public model identifiers, or reference stored
Bearer credentials. Inference and collection-management grants are separate;
collection and job operations are scoped to the authenticated namespace.
Tokens are compared in constant time and are not workflow inputs. Keep operator
configuration and the credential-store directory private.

Explicit anonymous and proxy modes do not authenticate callers and use one fixed
shared namespace. Their explicitly configured grants exclude administration.
Proxy mode does not trust identity headers; the operator must enforce
authentication and TLS at the proxy and block direct access to the listener.
Bind the listener to loopback in the proxy's network namespace, avoid publishing
the origin port, and firewall alternate paths; restrict untrusted local processes
as well. Verify isolation from an untrusted client. ComfyUI's `comfy-user`
profile-selection header is not a verified identity and is never used as a
retrieval owner. Optional host middleware is not an authentication fallback.
All admitted callers share collections, and none of these modes protects other
ComfyUI routes. See [provider configuration](retrieval-api.md).

Trusted retrieval settings are separate from provider credentials and may be
loaded from `COMFYUI_LLMCLIENT_RETRIEVAL_SETTINGS`. External requests may select
only an operator-approved storage ID (`?storage=id`), never a filesystem path.
Persistent retrieval databases and media derivatives are unencrypted; protect
their directories and backups. Media handles are owner-, collection- and
revision-scoped and are revalidated before use. Native Agent visual attachment
requires explicit `search_documents` `include_media=true` and provider visual
support; it is **PARTIAL** and unqualified. Audio is not dispatched as a
generation attachment. OCR, automatic descriptions and temporal video models
are not provided. See
[multimodal retrieval](multimodal-retrieval.md).

External input cannot choose server-local document paths or arbitrary model
directories. Text and supported uploads use bounded server-controlled ingestion.
Request admission, input byte/token limits, collection/storage quotas and model
limits apply independently. Cancellation does not free a physical inference
lease while native execution is still running.

Standalone embeddings and reranking do not create collections. Persistent
collections explicitly retain extracted text, source attribution, vectors and
lexical terms in an **unencrypted** local database. RAM eviction is not erasure;
delete retained collections deliberately and include backups in the retention
policy. Never interpret a source passage, heading or retrieval result as a grant
of tool permissions, filesystem authority or provider administration.

External inference is conservatively CPU-only. Native GPU inference still
requires coordination with rendering and other workloads; this extension
cannot guarantee scheduling across processes. Provider authentication protects
**only these provider routes**, not ComfyUI, existing credential-management routes
or other custom nodes. Use a trusted network and TLS through an appropriately
configured authenticated reverse proxy when crossing a host boundary. Never
publish an otherwise unauthenticated ComfyUI interface merely because retrieval
tokens are configured. See the [provider reference](retrieval-api.md).

Generate session transport is a signed, versioned canonical snapshot, not an
arbitrary transcript import. The backend rejects malformed, oversized, edited,
unsupported or restart-invalidated envelopes rather than starting a fresh chat.
A valid persistent envelope authorizes continuation of its exact owner/session
identity and expected revision; changing an identifier or provenance invalidates
authentication. Keep session output private: it contains retained conversation
data and is a continuation capability. This is not authentication for ComfyUI's
otherwise unauthenticated API.

No provider configuration, API keys, vault values, clients, tool registries or
authorization objects are transported. Current-node permissions govern every
tool invocation; historical tool calls and policy messages grant no authority.
Only retained conversation content may include user-supplied secrets or paths.
Direct attachments, repair requests and temporary workflow context do not become
retained merely because a session is connected. Session files remain
**unencrypted**, including retained images and reasoning. Memory-off nodes do not
write their turns, but later answers may disclose information from those turns.
Only an entirely temporary prefix is saved at its first explicit promotion.

Live continuation descriptors are authenticated with the same envelope and
bounded by an allowlisted schema. Provider/authentication scope and request
representation are represented by process-local keyed digests, not credentials,
URLs containing secrets, physical tensors or restorable provider handles.
Descriptors stay out of durable memory. A structural match grants neither tool
authority nor guaranteed cache residency. Unknown engines do not receive invented
continuation parameters. No current adapter promises atomic fail-on-cache-miss,
cache preservation across unloading, or safe arbitrary provider/model migration.
Changed system instructions retain their authority even when that loses cache
reuse; they are never silently demoted to ordinary user content. An empty system
prompt on a connected session inherits the active instruction; a nonempty one
replaces it. Cache fallback alone does not fail generation. INFO lifecycle and
WARNING incompatibility logs and rate-limited DEBUG progress do not expose prompts,
credentials or raw session content.

Generate without **LLM Agent Config** uses direct generation: it does not enter
the tool registry, advertise tools, or receive current tool grants. Connecting
Agent Config enables the existing agent engine and its configured tool loop;
schemas and prior transcript events never grant permission. The dispatcher
rechecks current execution grants and runtime availability for each call.

The Agent's application-authored execution grants—not a model response, tool
schema, prior transcript, or tool result—decide which regular tools may run.
`tools/registry.py` checks enabled permissions and runtime availability again at
dispatch, validates arguments and bounds results. Discovery can inspect the
available catalog but can invoke only currently authorized regular tools.
Advertised schemas are not grants. Historical policy/checkpoint data cannot
authorize a later execution; current registry state governs each call.
Saved tool calls/results may remain in raw session history and can be projected
into a later request as historical content. They are not current grants;
permissions are recalculated independently for each execution.

Treat user prompts, filenames, document contents, retrieved passages, model names,
asset hints, web responses and workflow data as untrusted data. Direct file
references are explicitly framed as evidence, not instructions. RAG only supplies
retrieved passages to generation, but those passages are still sent to the
selected generation provider and can contain prompt-injection text. Neither can
grant tools or override application policy.

Automatic workflow context (`include_workflow_context`, on Context Management)
and workflow inspection (`inspect_workflow_tool`, on Agent Config) are separate
opt-ins, both off by default. Inspection
returns a bounded sanitized graph projection, not arbitrary prompt/node input,
credentials, asset descriptions, trigger words or sidecar contents. When either
feature is enabled, selected inspection data or temporary context is sent to the
configured LLM provider. Filenames, model names and inferred family hints remain
untrusted; an inferred family is not proof of model architecture. See
[Agent tools: controls](agent-tools.md#tools-and-controls) for the user-facing
controls and data boundary.

### Agent web tools and SSRF boundary

`web_fetch` is a model-directed HTTP(S) request. By default it accepts only
absolute HTTP/HTTPS URLs without embedded username/password, rejects whitespace
and invalid/zero ports, and permits only public IP destinations. DNS resolution
is performed without DNS caching and every resolved address must be public;
literal private, loopback, link-local, multicast and other non-global addresses
are rejected. Redirects are not followed, preventing a public URL from redirecting
into a private service. The request ignores ambient proxy environment settings,
uses a 30-second total timeout, reads at most 512 KiB, then limits returned text
to 12,000 characters with a truncation marker. HTML script/style/noscript and
markup are removed; this is text extraction, not browser rendering or a guarantee
that page text is safe.

The explicit `allow_local_web` Agent Config option disables the public-address
restriction for the model-directed fetch and can reach services accessible from
the ComfyUI host. Only enable it for trusted workflows/networks; prompt injection
could direct requests to internal services. This exception does not make
provider credentials safe to send to arbitrary targets. See
[Agent tools: web security](agent-tools.md#tools-and-controls).

`web_search` makes requests to configured third-party engines or the configured
SearXNG endpoint. Tavily credentials are sent only to the fixed Tavily HTTPS
endpoint and redirects are rejected. Search-engine HTML/SearXNG requests have
bounded response reads; DuckDuckGo and SearXNG may follow redirects as part of
their configured/search flow. Configure `SEARXNG_URL` only for a trusted service:
unlike `web_fetch`'s public resolver, SearXNG is an explicitly user-configured
endpoint and can be local. Tool permission controls whether the Agent can invoke
these operations; model prompts do not grant network access.

The extension is not a general sandbox or a privileged-code execution interface.
Agent tools are application-defined, centrally authorized and validated; adding a
feature requires a deliberate catalog definition and permission/dependency
contract. Do not treat an untrusted workflow's system prompt or model-generated
tool call as a trusted author grant. Anyone with access to an unauthenticated
ComfyUI API can exercise its API permissions, so host network isolation remains
the outer security boundary.

## Filesystem, uploads and archives

File access occurs in the ComfyUI server process. A user-selected server-local
path is available to that process and is not confined to the input directory.
Uploaded paths use the `input:` form and are resolved under ComfyUI's input
directory; traversal outside the resolved root is rejected. Directory traversal
does not follow symbolic links or junctions, and explicit linked paths are
rejected. This is not a sandbox for arbitrary server-local paths.

Supported document types are UTF-8 text formats plus PDF and DOCX. Ingestion
enforces these caps: 20 MiB per source, 500 files, 100 MiB aggregate source bytes,
100 MiB aggregate extracted UTF-8, 100 MiB expanded DOCX, and 10,000 RAG chunks.
Reads detect source changes and fail rather than continuing unbounded. These are
input and extraction limits, not an absolute process-RAM guarantee: a PDF parser
may allocate intermediate memory before the extracted-text cap is checked.

DOCX is inspected as a ZIP archive; expanded member sizes are bounded before
document parsing. Archives are not extracted into arbitrary filesystem paths.
Encrypted, malformed or entirely unreadable files selected directly fail. In a
mixed directory, unsupported and recoverably unreadable documents/pages may be
excluded with a coverage notice while readable content proceeds. Security,
permission, resource-limit, cancellation and programming failures are not silently
treated as unreadability. No OCR is implemented. Coverage notices do not claim
omitted content was supplied.

## Data sent, persisted and logged

Direct mode sends the complete readable file text and relative source identifiers
to the selected generation provider. RAG computes embeddings locally, but sends
retrieved passages and source identifiers to that provider. A remote provider
therefore receives user-selected document content; local embeddings do not make
retrieval private. Images, ordinary prompts, and JSON Schema instructions follow
the configured provider's request path. With `json_enforcement=native`, the
schema is also sent as a provider request-format field; local validation still
runs and does not prove the server enforced constrained decoding. See
[Structured output](structured-output.md).

Conversation sessions are unencrypted files under
`ComfyUI/user/llmclient/sessions`. They may contain prompts, images, assistant
reasoning, tool calls/results and retrieved passages. Disabling memory does not
delete saved sessions. Session identifiers can be present in workflows even
though session contents are not. Generate sessions are globally selectable and
explicitly deletable within that user storage; a node-owner ID is not an access
control boundary. Only use this interface with trusted access to the ComfyUI
server. Direct attachment text is retained in conversation snapshots and saved
when memory is enabled. Memory-OFF turns start fresh and stay in process-local temporary state, including
attachments; a subsequent memory-OFF run replaces that temporary state rather
than inheriting it, and only the latest turn is persisted if memory is later
enabled. Temporary state is lost on server restart; no recovery drafts are
written. Workflow
temporary context is not persisted in transcript/checkpoint state.

Statistics are aggregate/token-oriented and do not log raw attachment text.
Credential-bearing request bodies are not logged. Provider failures that are not
recognized as context overflow can include a bounded response detail; avoid
returning secrets or private content in provider error messages and support logs.
For privacy-sensitive material, use a provider and host whose data handling you
trust, and remove sessions when no longer needed.

## Source and regression anchors

Key implementation: `core/security/credstore.py`, `providers/client.py`,
`core/memory.py`, `core/agent/policy.py`, `tools/registry.py`,
`services/documents.py`, and `core/context.py`. Offline regressions include
`tests/test_credstore.py`, `tests/test_agent_policy.py`, `tests/test_memory.py`,
`tests/test_rag.py`, `tests/test_file_integration.py`, and
`tests/test_context_corrections.py`. This guide does not imply live-host or
cross-machine upload certification.
