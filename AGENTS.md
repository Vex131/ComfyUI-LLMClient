# Development policy

These rules keep the repository clean and maintainable for public release.

1. Update the existing guide that owns a behavior instead of creating
   overlapping documents. `docs/development/` holds `architecture.md` and
   `testing.md`; user guides live under `docs/`.
2. Development documentation describes the current implementation, not the
   chronology of how it was built.
3. Store local review evidence in `docs/run-artifacts/<descriptive-run-name>/`
   inside this project. This folder is ignored by Git and excluded from the
   repository zip, so it is never committed to the public project.
4. Keep one concise report, one verification manifest and only necessary
   supporting evidence per run. Keep disposable intermediate files outside the
   maintained evidence folder, for example in ignored `artifacts/` or `.tmp/`.
5. Downloads, SSH transfer and laptop delivery are not default requirements.
   Never classify a run as BLOCKED because laptop delivery was not performed.
6. Do not include credentials, full source videos, model weights, raw base64
   payloads or private conversations in maintained evidence. Do not create
   recursive archives, repeated repository exports or duplicate copies of all
   evidence.
7. Deliver implementation summaries in the final response; the concise
   per-run review report is the maintained evidence exception. Ordinary user
   and development documentation stays focused on current behavior.
8. Regression tests and their required fixtures remain permanent; none are
   removed merely to reduce repository size.
9. Known limitations, deferred capabilities and unresolved defects stay
   documented with their exact status terms (for example PARTIAL, DEFERRED,
   blocked at investigation, INCONCLUSIVE). Historical PASS results are never
   presented as current verification results.
10. Do not create new permanent phase reports unless the repository owner
    explicitly requests them.
11. Never include credentials, API keys or private runtime information in
    review bundles, evidence or documentation.
12. Release preparation never authorizes publication, registry upload or
    production modification by itself.
