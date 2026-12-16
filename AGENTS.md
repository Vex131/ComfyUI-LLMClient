# Development policy

These rules keep the repository clean and maintainable for public release.

1. Update the existing guide that owns a behavior instead of creating
   overlapping documents. `docs/development/` holds `architecture.md` and
   `testing.md`; user guides live under `docs/`.
2. Development documentation describes the current implementation, not the
   chronology of how it was built.
3. Historical implementation reports, phase handovers and qualification
   snapshots belong in the external development archive or Git history, not as
   permanent repository files.
4. Write generated evidence (browser captures, replay artifacts, transcripts)
   to ignored locations such as `artifacts/` or to an external workspace.
5. Deliver all review artifacts directly to `C:\Users\Naavil\Downloads\` on the
   operator's local laptop. For remote development through SSH, transfer artifacts
   using the established SSH/SCP connection. Do not use remote Documents, AppData,
   Temp or repository directories as final delivery destinations. Do not create
   additional local destination subdirectories. Verify transferred artifact
   integrity and report exact local upload-ready paths. Preserve review artifacts
   until the operator authorizes cleanup. Never claim successful local delivery
   without verification. If transfer is unavailable, provide an exact retrieval
   command. Ordinary repository exports are not substitutes for focused review
   packages.
6. Browser screenshots and test transcripts are not permanent repository files
   unless they are intentionally maintained product assets or required test
   fixtures.
7. Agent implementation summaries are delivered in the final response, not as
   repository reports.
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
