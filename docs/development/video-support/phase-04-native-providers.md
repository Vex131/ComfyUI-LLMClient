# Phase 4 — Native provider investigation

Status: **BLOCKED at investigation; native integration not implemented.**
Investigation date: 2026-12-15. This is not Phase 4 acceptance.

The user's follow-up requires stopping here when no available provider has
positively established native-video support. No speculative adapter against an
unfinished Strata PR is implemented. Phase 5 is not started.

## Installed inventory

Runner: `tests/qualify_native_video_inventory.py`, executed with the installed
ComfyUI interpreter through normal shell permissions after explicit user
approval. The earlier inline inventory command was blocked by the shell scanner;
it was not bypassed. The auditable script was accepted and completed.

Only metadata GETs were issued, using the existing credential resolver. No
inference or explicit model load/unload, configuration update, cache operation,
dependency installation or service restart endpoint was requested. The corrected
probe skips llama.cpp model-scoped `/props` even when router state is unknown;
Strata identification takes precedence over a router-like
model listing. Credentials, endpoint addresses, source paths, full configurations
and raw response bodies are not retained.

`evidence/phase-04/installed-inventory.json` records the final sanitized probe.
`installed-strata-initial.json` preserves a sanitized extract from the initial
successful tool observation: build `Strata 0.1.77`, both advertised model aliases,
and vision-only metadata. The final corrected probe returned Strata health, but
models/props were unavailable. The reason is unknown; no additional retry was
made. These observations are not combined into a fictitious single response.
Its UTC timestamp is the host's clock (2026-12-14); the investigation date above
is the session date. The discrepancy is preserved, not silently corrected.

| Provider/model | Installed evidence | Native status / blocker |
| --- | --- | --- |
| Strata / `qwen4-35b-a3b-ud-q6_k_xl-ple-bf16` | Active initial/final health model; initial `/props` build `Strata 0.1.77`; 262144 context; images true, initial modalities vision true | **Unverified, ineligible.** No video declaration, encoder identity, video profile, settings, formats or budgets exposed. Final models/props unavailable. Application and engine versions cannot be separated from the initial build string. |
| Strata / `qwen4-35b-a3b-ud-q6_k_xl` | Also advertised by initial `/v1/models` | **Unverified, ineligible.** Advertisement is not active-model, encoder or semantic video evidence. |
| Four configured llama.cpp endpoints | Cached model inventory only; no usable live metadata returned; corrected probe skips `/props` | **Unverified, ineligible.** Installed build, active model, projector and native request contract unavailable. No explicit start/update/load operation requested; see R-001 below. |
| Two configured generic endpoints | Cached model inventory only; no usable live metadata returned | **Unknown, ineligible.** No universal OpenAI-compatible video contract. |
| vLLM / NInfer | No configured endpoints | **Unavailable for live qualification.** Upstream documentation is not installed support. |

Null metadata means unavailable to this probe; it does **not** prove that a
server is stopped, that authentication succeeded, or that video is confirmed
unsupported. Missing video fields likewise are not a positive unsupported
declaration. No native source was submitted to any endpoint.

Host interpreter: Python 3.13.7; PyAV 17.1.0; aiohttp 3.14.1; numpy 2.4.6;
Pillow 12.3.0; torch 2.12.1+cu130; frontend package 1.58.5.

## Upstream correction and contracts

The Phase 0 original research record is preserved with an explicit correction.

- Strata [#1327](https://github.com/Niko1221/Strata/pull/1327) was **closed,
  not merged**, on 2026-10-12 in favor of #1609. Last listed proposal head:
  `6e717759911a7e245e9362c622d817b6b90d7246`.
- Strata [#1609](https://github.com/Niko1221/Strata/pull/1609) is **open**;
  listed revision `b72405241a9a4cd537c71df9b46f2f0e13b8e26a`, based on main
  `7db50583`, reopened 2026-12-10. Its temporal-pair processing and adaptive
  budgets differ from #1327. Neither unfinished proposal establishes this
  installed Qwen4 engine's contract.
- Strata [#9027](https://github.com/Niko1221/Strata/issues/9027) reports silent
  `video_url` loss despite HTTP 200 and working images: terminal 0.1.78 at
  `3c18849d1ec6a9d737c05a691b0f339f502da6e5`, engine 0.1.77. This externally
  reported failure was not reproduced here; no inference was authorized in
  inventory. A matching version number is not proof of identical configuration.
- [llama.cpp server documentation](https://github.com/ggml-org/llama.cpp/blob/057494f93f859308297cf8d21eee88e3fa17603c/tools/server/README.md)
  at `057494f93f859308297cf8d21eee88e3fa17603c` describes `input_video`;
  the [referenced commit](https://github.com/ggml-org/llama.cpp/commit/057494f93f859308297cf8d21eee88e3fa17603c)
  adds the `video_url` alias. Documented server controls include `--video-fps`,
  `--video-timestamp-interval` and `--video-ffmpeg-dir`. A usable installed
  transport shape, video-capable projector, decoder dependencies and processing
  contract must still be verified.
- [vLLM multimodal inputs](https://docs.vllm.ai/en/stable/features/multimodal_inputs/)
  document `video_url` as a provider extension, not universal model support.
- [NInfer serving](https://github.com/iamwavecut/ninfer-all/blob/8b736a7a8a63ddc916738a3c15cc5577c607e67b/docs/serving.md),
  [CLI](https://github.com/iamwavecut/ninfer-all/blob/8b736a7a8a63ddc916738a3c15cc5577c607e67b/docs/cli.md)
  at `8b736a7a8a63ddc916738a3c15cc5577c607e67b`, and
  [Gemma 4](https://github.com/iamwavecut/ninfer-all/blob/master/docs/gemma4.md)
  describe model-specific video and server-controlled sampling. No installed
  NInfer processing limits or client override contract were established.

References rechecked 2026-12-15. Mutable branch/stable documentation is not
presented as an installed release identifier.

## Settings, resources and qualification

No native adapter is enabled; therefore no field has a qualified native
interpretation. Existing defaults and sampled semantics remain unchanged.

| Video Config field | Native investigation outcome |
| --- | --- |
| mode | Explicit native still rejects; auto remains sampled; forced sampled unchanged |
| sampling | No installed native strategy qualified |
| sample_fps | No installed enforceable native cadence qualified |
| max_frames | No installed enforceable native frame allowance qualified |
| max_resolution | No installed enforceable native processing bound qualified |
| start_time / end_time | No native clip conversion/passthrough qualified |
| frame_timestamps | No native timestamp representation qualified; no artificial labels added |

No native MIME/container/codec, duration/count/byte budget, mixed-media contract,
source/trim/crop/orientation path, audio-exclusion conversion or context-accounting
formula is advertised. Values from a closed proposal are not effective installed
budgets. No native visual count, count-endpoint equivalence, processing evidence,
cache reuse, performance comparison or visual correctness measurement exists.
Image capability never authorizes native transport.

| Provider/model | Adapter implemented | Local fixture tests | Live native transport | Visual understanding | Session qualification | Auto eligible | Limitations |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Installed Strata / both advertised Qwen4 aliases | No | No | Not attempted | Unverified | Not implemented | No | No established installed native contract; unfinished upstream proposals |
| Configured llama.cpp / cached models | No | No | Not attempted | Unverified | Not implemented | No | Live build/projector metadata unavailable |
| vLLM / none configured | No | No | Unavailable | Unverified | Not implemented | No | No live endpoint |
| NInfer / none configured | No | No | Unavailable | Unverified | Not implemented | No | No live endpoint |
| Generic / cached models | No | No | Not attempted | Unverified | Not implemented | No | No positively established native extension |

## Source audit and unchanged runtime

Reviewed the required Phase 0–3 reports, corrections and user guide, Phase 3
independent-review and continuity evidence. Audited video configuration/content,
safe source inspection and resource ownership, image encoding, provider
discovery/capability/client/state/lifecycle/transport/accounting/adapters,
shared generation preparation, Direct/Agent request boundaries, Agent message
projections, session snapshots/persistence, context accounting, continuation and
stats. Symbol overviews and targeted bodies were used rather than claiming a
line-by-line security review of every subsystem.

Phase 3's “native baseline” means direct provider API calls with sampled
`image_url` frames, not encoded native video. Its accepted visual/session/cache
results therefore do not qualify Phase 4 transport or native visual processing.

Key extension risks, not implemented fixes:

1. `core/session_transport.py::_message()` admits text/images only: native parts
   need strict validation/preservation, including checkpoints and persistence.
2. `core/context.py::estimate_tokens()` special-cases images only: native Base64
   must not be ordinary text, and unknown visual expansion must not be zero.
3. Outbound conversion must precede final payload validation, counting and
   `continuation.observe()` for both Direct and Agent. Existing compatibility
   retries must not discard native media.
4. Phase 3 projected-image policy must remain intact and gain an independent
   native capability check only when native integration is authorized.
5. Provider-controlled sampling cannot silently redefine the eight Video Config
   fields, including their default values.

Production code, public nodes/sockets/outputs, preparation, session envelope v1,
HMAC/revision/promotion rules, request/session limits, stats and sampled frames
are unchanged. There is no backend change requiring a ComfyUI restart; no restart
question or live/browser inference acceptance is appropriate at this boundary.

## Resumption conditions

Provide a reachable installed provider with independently identifiable runtime,
active video-capable model/encoder and a documented native contract. Establish
all requested setting semantics and bounded visual accounting before designing
transport. Then implement, test, independently review, request the prescribed
ComfyUI restart confirmation, and perform controlled semantic and installed-host
qualification. An inference/configuration change needs separate authorization.

No native support is accepted by this report. No Phase 5 handover or execution
is authorized; this investigation is submitted for review.

## Investigation-tool review corrections

- **R-001:** the initial probe treated missing/malformed llama.cpp router metadata
  as standalone and attempted `/props`. That endpoint can autoload on a router.
  No usable llama.cpp response or model-load evidence was returned; absence of
  an unintended side effect is not independently proven. The final probe skips
  llama.cpp `/props` entirely, represents router uncertainty as null, and tests
  absent/empty/malformed listings. The safe probe was rerun once for corrected
  evidence; it sent no inference or management request.
- **R-002:** hash verification originally checked existing entries only. The
  regression recorder, verifier and Phase 4 exporter now share an exact
  Git-selected source/runtime-input inventory, including JSON and resource text.
  Added/removed paths and changed hashes invalidate the gate. Tests cover a
  newly added source at refresh, strict verification and export, plus changed
  runtime JSON; failed export preserves the previous ZIP.

Final regression and independent recheck results are recorded in the evidence
directory. Provisional suites run before source freeze are not final acceptance
evidence; investigation-tool results do not imply native qualification.

## Final checks and review package

- Focused investigation/export/integrity suite: **15 passed**.
- Final complete Python suite: **847 total, 846 passed, one opt-in Windows
  Credential Manager skip, zero failures/errors**.
- Final complete frontend suite: **122 passed, zero failures/skips**.
- The final regression recorder reports unchanged source/runtime-input hashes
  throughout both suites. `git diff --check` passed.
- Independent focused source review: **pass**, both substantive findings
  resolved. The reviewer reused owner test evidence; it did not contact providers
  or independently certify live/native/browser behavior.

Permanent evidence: `evidence/phase-04/` contains initial/final sanitized
inventory observations, pinned upstream references, final full logs/hash record,
review findings/resolutions, reproduction instructions and final integrity
manifest. No raw video, Base64, signed session, private endpoint or credential
value is retained.

Verified deliverables in `%LOCALAPPDATA%\Temp\opencode\`:
`phase-04-review.zip` and `phase-04-review.verification.json`.
The exporter checks actual ZIP member names/hashes and all ten historical
required screenshots against preserved Phase 1–3 manifests, with current source
checked against Phase 4 only. The detached receipt records the ZIP SHA-256,
member count and verified entries. Its scope/status explicitly say
**investigation-only / blocked-at-investigation**. No Phase 4 screenshots or
native acceptance are claimed.

Upload this verified archive, **not** the ordinary timestamped repository export.
No Git staging, commit or push was performed. Runtime implementation, native
semantic/session/performance/cache qualification, restart and installed-host
acceptance remain unperformed by design under the user's stop instruction.
