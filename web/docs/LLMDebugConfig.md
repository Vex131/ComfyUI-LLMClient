# LLM Debug Config

Connect output `debug` (`LLM_DEBUG_CONFIG`) to Generate's optional `debug` input. The configuration is execution-local; it does not alter prompts or conversation state.

## Inputs
| Input ID | Default / range | Description |
| --- | --- | --- |
| `console_logs` | true | Master switch for routine console output and diagnostics. |
| `log_level` | `INFO` (`INFO` / `DEBUG`) | DEBUG adds bounded progress detail. |
| `request_diagnostics` | false | Limited request settings/retry summary; no request bodies. |
| `cache_diagnostics` | false | Structural compatibility and available provider-cache measurements; compatibility is not proof of a cache hit. |
| `performance_profiling` | false | Bounded client timing summary; adds measurement overhead. |
| `effective_prompt_trace` | false | Logs actual outbound system instructions locally with limited redaction/truncation; may expose confidential instructions. |
| `live_stats_interval` | 1.0; 0.1–10.0 seconds, step .1 | Periodic numerical refresh interval, only when Generate Live Stats is on. |

## Outputs

| Output ID | Type | Description |
| --- | --- | --- |
| `debug` | `LLM_DEBUG_CONFIG` | Diagnostics configuration for Generate. |

## Example

```text
LLM Debug Config.debug → LLM Generate.debug
```

## Limitations and common mistakes

Turning `console_logs` off disables the diagnostic switches above, but does not turn off Generate's live status or final stats. Debug configuration is not inherited through session connections. Errors and critical security/data-integrity warnings remain independent of routine logging.
