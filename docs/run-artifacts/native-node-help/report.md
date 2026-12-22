# Native Node Help acceptance

Status: PASS.

ComfyUI frontend 1.58.5 resolved all 15 public node pages through its own Node
Info action. Every page rendered four section headings, two parameter/output
tables and at least one fenced code example. No custom help widgets were added.
The internal execution adapter `LLMExtractOutput` is intentionally excluded.

A disposable installed-host workflow with 30 normal extraction declarations and
10 typed INT declarations was serialized, reopened and executed successfully.
Extended connections remained intact; output previews returned `prompt-29` and
`29`. This uses synthetic local JSON, not a remote model or private data.

The distribution regression checks the repository export's tracked plus
nonignored-untracked file selection and reads back help pages from a focused
in-memory ZIP. The existing repository ZIP was not overwritten or published.

Supporting evidence and exact checks are listed in `verification.json`.

Final gates passed: 1,122 Python tests (one skipped), 142 JavaScript tests,
frontend bundle consistency and `git diff --check`. Independent read-only
review found no blocking issues. Native Node Info exposes an accessible name
and opens with Enter when focused. Both screenshots show the unmodified native
panel beside the extraction workflow, including tables and code examples.

The frontend probes localized `en.md` pages before using the supplied fallback
Markdown; those missing-locale requests return 404 as expected. The disposable
user profile also lacks optional user CSS/templates/workflow folders. No
LLMClient frontend initialization errors occurred. Browser coverage is limited
to the installed frontend version; this is not a cross-version certification.
Changes remain uncommitted; no publication or remote changes were performed.
