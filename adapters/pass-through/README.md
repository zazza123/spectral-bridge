# pass-through adapter

Transparent proxy for targets that already expose an OpenAI-compatible endpoint — `POST /v1/chat/completions` (Chat Completions API) and/or `POST /v1/responses` (Responses API). Each request is forwarded to the matching path on the target.

For full documentation see [spectral.principled.app/docs](https://spectral.principled.app/docs/spectral-bridge/adapters/passthrough).

## Settings

| Variable | Default | Meaning |
|---|---|---|
| `TARGET_URL` | required | Base URL of the target |
| `TARGET_TIMEOUT` | `595` | Seconds to wait for the target. `spectral-bridge start` sets it a little under `--request-timeout` |

A slow target is answered with `504` and `error.type` `target_timeout`; one that cannot be reached with `502` and `target_connect`.

Log lines carry the first 8 characters of the `X-Spectral-Request-Id` header, so `spectral-bridge trace` can find them. A `Server-Timing` header from the target is passed back unchanged.
