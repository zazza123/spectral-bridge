# spectral-bridge

Open protocol and implementation of relay client for testing AI systems that are not reachable from the internet (on-prem, VPN-only, private networks). A local process connects outbound to a cloud relay server via WebSocket, letting a testing platform send requests without the internal target ever being directly exposed.

## Protocol Overview

```
Cloud platform
    ↓ requests
Relay server
    ↑ outbound WebSocket (customer initiates)
spectral-bridge
    ↓ localhost
Local adapter → Internal target
```

- **Relay client** (`src/spectral_bridge/`): outbound WebSocket connection to relay server, forwards requests to a local adapter
- **Adapters** (`adapters/`): translate any local target into OpenAI-compatible endpoints — `POST /v1/chat/completions` and/or `POST /v1/responses` — or serve `POST /v1/spectrograph` (session events, PROTOCOL.md "Spectrograph endpoint") (the relay client forwards each request to the endpoint it names)

See `PROTOCOL.md` for the full spec.

## Project Structure

```
src/spectral_bridge/     # Relay client SDK and CLI
  client.py              # WebSocket relay client
  events.py              # what a RelayClient reports (state, requests)
  conversations.py       # which requests are turns of the same conversation
  cli/                   # `spectral-bridge` commands
    adapters.py          # spawning and restarting built-in adapters
    manifest.py          # bridge.toml
    supervisor.py        # `up`: many agents in one process, control socket
    fleet.py             # up, ps, logs, down, drain, restart
    control.py           # client side of the control socket
    capture.py           # capture store: request records on disk, redaction
    debug.py             # requests, trace
    send.py              # send: call an adapter directly
    replay.py            # replay, diff: captured requests again, saved runs
    doctor.py            # doctor: can each agent run, and how to fix it
    config.py            # config show/check: resolved settings and their source
    visuals.py           # palette, Boo the ghost, title, sparklines (Rich only)
    monitor/             # `monitor`: Textual app, from the [cli] extra
adapters/                # Each adapter is self-contained (any language)
  pass-through/          # Proxy for local OpenAI-compatible endpoints
PROTOCOL.md              # Relay protocol and adapter contract spec
```

## Conventions

- **Logging:** short, lowercase, minimal punctuation — `connected to relay`, `adapter unavailable`, `reconnecting in 4s`
- **Dependencies:** `src/spectral_bridge/` stays minimal. Heavy deps (Playwright, browser-use, etc.) belong in `adapters/` only. Exception: `rich` is an allowed core dep (used for CLI logging). Textual is optional (`[cli]` extra) and imported only by `monitor`.
- **Adapters**: can be in any language and must be self-contained within the `adapters/` folder
