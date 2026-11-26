# Text Preview

**LLM Text Preview** displays completed text output on the ComfyUI canvas. Add
it where a workflow currently needs a connected STRING output node, such as
Easy-Use **Show Anything**, and connect the LLM Chat or Agent `output` to its
required `text` input. It can also be used with any other STRING source.
Optionally connect `text` to downstream nodes, for example
**LLM Pattern Extract**. This is an explicit replacement choice; existing
viewer nodes are not automatically replaced.

The node is terminal for display (`is_output_node = true`) and passes the
original input through `text` exactly. It does not invoke an LLM, provider,
or network request. The read-only preview renders text as text—not HTML or
Markdown—and does not persist it as a workflow setting. Reopening a workflow
shows an empty preview until a current or cached execution result is actually
delivered.

## Preview limits and controls

The preview counts the original string's Unicode code points, LF-delimited
lines, and UTF-8 bytes. A nonempty string has one line plus its LF count; an
empty string has zero lines. Invalid surrogate code points are replaced only
for UI UTF-8 display/counting; the backend passthrough remains the original
string. Such invalid Unicode may not be supported by downstream transport.

The node retains at most 1 MiB of UTF-8 preview data and displays at most 64
KiB of valid UTF-8 text. Large inputs can therefore be passed downstream in
full while only a bounded prefix is visible. JSON escaping and metadata mean
serialized UI payload size can be larger than the retained text; it is not a
1 MiB whole-wire limit.

**Copy** copies all retained preview text (up to 1 MiB), including text beyond
the visible 64 KiB. When only a truncated preview is available, the button is
labeled **Copy available preview**. On insecure HTTP origins where the Clipboard
API is unavailable, the node attempts the browser's native copy fallback. If
copying still fails, the UI exposes a selection and directs the user to
Ctrl+C/Cmd+C; that fallback can copy only visible text.

**Clear** releases this node's preview data and UI counters/markers. It does
not clear ComfyUI's unrelated execution caches, frontend output store, browser
drafts, or history. Consequently, an unchanged cached workflow may replay its
output after Clear without regenerating upstream nodes. A failed or interrupted
execution keeps the last successful preview unless it was cleared. There is no
fingerprint override. Separate node instances have independent preview state.

The initial node size is 320×220. The native DOM widget follows vertical and
horizontal node resizing; the text does not auto-size the node. Clearing does
not create persistent configuration or backend execution state.

## Workflow and draft behavior

The native DOM widget is excluded from both workflow widget serialization and
prompt serialization. Preview state is held in a WeakMap keyed by node objects
and callback closures, not widget values or node properties. No global
serialization patch is used. Ordinary workflow configuration elsewhere in the
graph remains serialized normally; the preview node has no seed widget.

Acceptance confirmed that a populated preview remained absent from both actual
workflow and prompt serialization. An actual ComfyUI localStorage draft also
contained no preview output; clearing changed neither graph nor draft envelope.
This documents preview-node behavior only and does not claim to fix or alter
other host-wide draft/storage behavior.

## Measured acceptance

Acceptance was run against ComfyUI 0.45.6, frontend 1.58.5, Chrome 158 on
Windows, Python 3.13.7, and Node 24.15. The generated
`artifacts/text-preview-acceptance.json`, serialization/draft JSON artifacts,
and rendered reference image `artifacts/text-preview-acceptance.png` were
captured locally. Artifacts may be ignored by Git and are not guaranteed to be
present in a checkout; they are evidence, not portable test fixtures.

The final browser matrix ran 100 queues total: 20 at each input size (1 KiB,
64 KiB, 1 MiB, 5.58 MiB, and 10 MiB), measuring before execution and after actions including
execution, copy, clear, saved-workflow serialization, and reopen. Node
serialization remained 349 bytes throughout each case. Workflow and API prompt
sizes remained constant across every action and reopen; the sizes below show
workflow/prompt bytes before execution. UI payload and rendered text are
measured after execution:

| Input | Workflow bytes | Prompt bytes | UI JSON bytes | Rendered text bytes |
| ---: | ---: | ---: | ---: | ---: |
| 1,024 B | 1,392 | 327 | 1,119 | 1,024 |
| 65,536 B | 1,394 | 328 | 65,633 | 65,536 |
| 1,048,576 B | 1,398 | 330 | 1,048,677 | 65,536 |
| 5,851,054 B | 1,398 | 330 | 1,048,676 | 65,536 |
| 10,485,760 B | 1,400 | 331 | 1,048,678 | 65,536 |

The small size variation in workflow and prompt bytes reflects legitimate
synthetic fixture configuration, not preview text growth. At 100 MiB,
installed-host execution preserved the
complete 104,857,600-byte output while the preview retained 1,048,576 bytes;
the measured descriptor JSON was 1,048,664 bytes (this host measurement excludes
the browser wrapper). The host executor also exercised empty output, cache
replay, failure retention, a synthetic loopback provider-backed response, and
both legacy and typed STRING extraction integrations. No real provider was used.

Resize checks confirmed native layout behavior; two node instances remained
independent through clear/removal. A real insecure-HTTP loopback alias had no
secure-context Clipboard API and successfully used the native fallback to copy
the full retained 1 MiB. This is a local-origin check, not a cross-machine test.
Actual draft autosave was checked with the installed host callback and its
512 ms debounce: clearing left the graph unchanged and the draft envelopes
identical.

Final regression counts were 564 Python tests run (563 passed, one opt-in skip)
and 58 frontend tests passed after the final layout adjustment. These test counts are implementation evidence, not a
replacement for the focused opt-in procedures above.

## Practical notes

- If you clear a preview and rerun an unchanged graph, ComfyUI may replay cached
  output rather than rerun upstream generation.
- Export or save text explicitly if it must be retained; the preview is
  deliberately not conversation memory, workflow content, or durable storage.
- The full passthrough remains subject to ComfyUI's normal backend cache
  lifecycle and eviction.
