# LLM Context Management

Connect `context_management` to **LLM Generate** to set context planning and optional conversation compaction.

## Inputs

| Input ID | Default / range | Description |
| --- | --- | --- |
| `max_context` | -1; -1–10,000,000 | -1 uses a reliably detected serving limit when available. A positive value is a management target and cannot raise a known server limit. |
| `include_workflow_context` | false | Attach a sanitized workflow description to requests. This is separate from Agent workflow-inspection tools. |
| `auto_compaction` | false | Summarize eligible older conversation when approaching the managed limit; can make extra model requests and loses detail. |
| `buffer` | `15%` | Headroom as a percentage (for example `15%`) or a whole token count above 100. Bare values below 100 mean percent; 0 and exactly 100 are invalid. |
| `keep_recent_tokens` | 2048; 0–1,000,000 | Approximate recent-history target retained unsummarized during compaction. |

## Outputs

| Output ID | Type | Description |
| --- | --- | --- |
| `context_management` | `LLM_CONTEXT_MANAGEMENT` | Context and compaction settings. |

## Example

```text
LLM Context Management.context_management → LLM Generate.context_management
```

Enable `auto_compaction` for a long-running conversation; keep the default buffer and recent-history reserve unless a different budget is intended.

## Limitations and common mistakes

Capacity discovery and request planning may still operate when compaction is off. Estimates are planning aids, not provider-enforced limits. Compaction is lossy; current prompts and active-turn work are protected where possible.
