# 1-minute demo: script

What the recording shows, in order, with the commands to type. Record the terminal and
the Jaeger tab at a readable font size; cut the waits.

| Time | Show | Command or action | Say (caption) |
|---|---|---|---|
| 0:00 | Terminal, gateway starting with tracing on | `just jaeger` then `OTEL_EXPORTER=otlp just run` | "One gateway in front of Groq: rate limits, retries, caching, metrics and traces." |
| 0:08 | Second terminal, benchmark against the running gateway | `just bench --url http://127.0.0.1:8000 --limit 10` | "10 prompts per model. The limiter paces them under the free-tier limits." |
| 0:25 | The results table | (wait for it) | "p50, p95, tokens per second and what this traffic would cost on the paid tier." |
| 0:32 | The same command again | `just bench --url http://127.0.0.1:8000 --limit 10` | "Same prompts again: all cache hits, about 1 ms, no quota used." |
| 0:40 | Per-model summary from the metrics table | `just stats 1h` | "Every request is one row in metrics.db." |
| 0:47 | Jaeger UI, one request's trace | open http://127.0.0.1:16686, service llm-gateway | "And one trace per request: cache lookup, rate-limit wait, the Groq call, with retries as their own spans." |
| 0:57 | End card | repo URL | |

Needs a Groq key in `.env` and `just setup-tracing` once. Without a key, use
`--models mock/bench` in both bench commands; everything else is the same.

When the recording is done, put the link (or a GIF) in the README's Demo section.
