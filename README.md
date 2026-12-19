# spectral-bridge

Connect your private AI system to external testing and evaluation platforms — safely, and without any network changes. Use it for red-teaming, capability evaluations, safety benchmarks, and any other workflow where an outside platform needs to send prompts to a model it can't reach directly.

`spectral-bridge` is a relay client that makes AI systems reachable to outside platforms over a single outbound connection, without exposing them to the internet or requiring firewall and VPN changes. Built on an open protocol any platform can adopt.

Full documentation: [spectral.principled.app/docs](https://spectral.principled.app/docs)

## Who this is for

**AI teams running models on private infrastructure.** If your AI system runs somewhere that isn't reachable from the public internet — inside a corporate VPN, on an air-gapped research cluster, on a private cloud subnet, or on a developer's laptop — you've probably hit a wall when trying to use external testing or evaluation platforms. They expect a public URL. You don't have one, and getting one means weeks of security review, firewall exceptions, or sharing VPN credentials with a third party.

**Testing and evaluation platforms.** If you run a platform that needs to send requests to customer-hosted AI systems, you've seen the same wall from the other side. Every new customer is a custom integration: their network, their security team, their constraints. `spectral-bridge` gives you a single protocol to support instead.

## What it solves

The core problem is asymmetric: testing platforms need to *initiate* requests, but private AI systems can't *receive* them from the outside. The usual fixes all have real costs:

- **Opening inbound firewall rules** requires a security review and creates a permanent attack surface.
- **Granting VPN access** to a third party means sharing credentials to your whole network, not just the AI system.
- **Deploying a public proxy** means standing up and securing new infrastructure for every platform you want to use.
- **Skipping external evaluation entirely** means flying blind on safety, capability, and regression testing.

`spectral-bridge` replaces all of these with a single outbound WebSocket connection from inside your network to the testing platform's relay. Nothing inbound. No VPN sharing. No new public infrastructure. What crosses the boundary depends on the endpoint your adapter serves: the chat and Responses endpoints forward the AI system's response to a test prompt (and, for Responses, its tool calls), and `/v1/spectrograph` forwards the session's events, including tool arguments, sub-agent prompts and handoffs. Nothing else on your network is reachable.

## How it works

`spectral-bridge` defines an [open protocol](https://github.com/Principled-Intelligence/spectral-bridge/blob/main/PROTOCOL.md) that testing platforms can adopt to let you safely connect your AI system to their infrastructure. A client runs inside your network and opens a single **outbound** WebSocket connection to a relay server. Requests flow from the relay to the client; responses flow back the same way. No inbound ports, no firewall changes, no VPN sharing.

![spectral-bridge architecture](https://raw.githubusercontent.com/Principled-Intelligence/spectral-bridge/main/assets/overview.svg)

**Client.** This repo provides a ready-to-use implementation, released under [Apache License 2.0](https://github.com/Principled-Intelligence/spectral-bridge/blob/main/LICENSE). It's written in Python, released on [PyPI](https://pypi.org/project/spectral-bridge/), and works out of the box with all compliant servers.

**Server.** The relay server is the testing platform's responsibility.

**Security boundary.** The relay does not give the testing platform access to your network. Traffic terminates at the adapter — a small process you control that exposes only the protocol's adapter endpoints (see above for what each one forwards). Nothing else is forwarded.

## Quickstart

### Install

```bash
pip install spectral-bridge

# Include the built-in pass-through adapter:
pip install "spectral-bridge[pass-through]"
```

### Connect

Set your Spectral API key as an environment variable (this keeps it out of shell history):

```bash
export SPECTRAL_BRIDGE_API_KEY=<your-api-key>
```

If your AI system already exposes an OpenAI-compatible HTTP endpoint, the built-in `pass-through` adapter is all you need. Point `--target` at your internal AI system's URL:

```bash
spectral-bridge start \
  --adapter pass-through \
  --target  <your-ai-system-url>
```

This starts the adapter locally, connects to the [Spectral](https://spectral.principled.app) relay, and begins forwarding requests. If the adapter exits, it is restarted. A `--port` that is already in use is refused, and `--port 0` picks a free one.

`start` and `start-relay` exit with `0` after a shutdown you asked for (Ctrl+C, SIGTERM), and with `1` when they stop on their own: the relay refused the key, it speaks another protocol version, or the adapter keeps exiting.

The same setup is also available as a [container image](https://github.com/Principled-Intelligence/spectral-bridge/pkgs/container/spectral-bridge) — no ports to publish, since all connections are outbound:

```bash
docker run -d --restart always --read-only --cap-drop ALL \
  -e SPECTRAL_BRIDGE_API_KEY=<your-api-key> \
  -e TARGET_URL=<your-ai-system-url> \
  ghcr.io/principled-intelligence/spectral-bridge:latest
```

**Using another platform?** `spectral-bridge` works with any relay server that implements the [open protocol](https://github.com/Principled-Intelligence/spectral-bridge/blob/main/PROTOCOL.md). Point it at your platform's relay with `--relay-url wss://relay.example.com/connect` (or the `SPECTRAL_BRIDGE_RELAY_URL` environment variable; `RELAY_URL` in Docker).

### Several agents

To run several agents together, list them in a `bridge.toml`. Each agent names the environment variable that holds its key, never the key itself, so the file can be committed:

```toml
[agents.support-bot]
key_env = "SB_KEY_SUPPORT"
adapter = "pass-through"          # spawned and restarted for you
target  = "http://10.0.0.12:8000" # a free port is picked unless you set port

[agents.rag-agent]
key_env     = "SB_KEY_RAG"
adapter_url = "http://127.0.0.1:9100"  # an adapter you run yourself
request_timeout = 300
```

```bash
spectral-bridge up -d       # start them all in the background
spectral-bridge ps          # one row per agent: state, traffic, p95, errors
spectral-bridge logs -f rag-agent
spectral-bridge down        # drain and stop
```

`spectral-bridge drain rag-agent` lets one agent finish what is in flight and disconnect while the others keep running; `spectral-bridge restart rag-agent` reconnects it (and restarts its adapter if spawned).

Before starting, or when something is off:

```bash
spectral-bridge doctor            # keys, relay (DNS, TCP, the real handshake), adapters, targets, timeouts
spectral-bridge config show rag-agent   # every setting, and the line or default it comes from
spectral-bridge config check      # exit 0 if the manifest can run, 2 if not
```

`doctor` names what failed and how to fix it, uses the running supervisor's view instead of opening a second connection with a key already in use, and exits `1` on a failure (`2` on warnings with `--strict`).

One supervisor runs every agent. An agent that stops on its own (its key refused, say) stops alone, and `ps` says what to fix. Two agents on the same key or port are refused before anything connects. `ps`, `logs` and `down` reach the supervisor through a Unix socket that only you can open; nothing listens on the network. For scripts, `ps` and `up -d` exit with `0` when every agent is connected, `1` when one is not, and `3` when no supervisor is running; `--json` prints the full snapshot.

### Following one request

The supervisor keeps a record of every request: in memory for the last 2,000 per agent, and on disk for 24 hours under `$XDG_STATE_HOME/spectral-bridge/` (files only you can read). By default it stores metadata only: path, status, where it failed, timings, token counts. To keep the bodies too while you debug, turn capture up for one agent and name the fields to blank out:

```toml
[agents.rag-agent]
capture = "full"                  # off, metadata (default) or full
redact  = ["api_key", "password"] # blanked at any depth, case-insensitive
capture_ttl_hours = 6
```

```bash
spectral-bridge requests -e         # recent failures, all agents
spectral-bridge trace --last -e     # the latest failure, in full
spectral-bridge trace 3f9c          # a request by id prefix
spectral-bridge send rag-agent "hello" --then "and again?"
```

`trace` shows where a request failed and what that means, which timeout bound it, a timeline (adapter time and the target's `Server-Timing`), tokens, the bodies when captured, and the log lines of the client and the adapter that carry its id. `send` calls an agent's adapter directly, bypassing the relay, to tell an adapter problem from a relay one; `--responses` uses the Responses API and chains turns with `previous_response_id`. Each request reaches the adapter with an `X-Spectral-Request-Id` header, so your own logs can carry the same id. `trace` and `send` exit with `1` when the request failed.

After a fix, send the failures again without starting a new evaluation:

```bash
spectral-bridge replay --last -e            # the newest failure, to its adapter
spectral-bridge replay -e -n 50 --to rag-v2 # the 50 newest, to another agent
spectral-bridge diff                        # the replay against the live answers
spectral-bridge diff --request 3f9c         # one answer, line by line
```

`replay` needs the bodies (`capture = "full"`), talks to the adapter only, never through the relay, and marks each request with `X-Spectral-Replay: 1` so an agent with real side effects can skip them. A Responses turn is replayed after the turns it continues from, with `previous_response_id` remapped to the ids the adapter returns now. Each run is saved (`rpl_…`), so `diff` can compare it with the live answers or with another run: errors, latency, Server-Timing, tokens, and per request what was fixed, changed or newly broken.

### Watching a fleet live

```bash
pip install "spectral-bridge[cli]"   # adds Textual
spectral-bridge monitor
```

`monitor` opens a live view of a running `up`: every agent with its traffic over the last 24 minutes, latency and errors, then every request, newest first, in flight ones against their deadline. `enter` on a request opens the conversation it belongs to, turn by turn, with the trace of the selected turn (`←` and `→` move between turns); `c` lists conversations instead of requests. `e` shows only failures, `/` filters (`agent:rag status>=500 origin:adapter_timeout`), `space` pauses the table. `R` replays the request under the cursor, `r` and `d` restart or drain an agent (after asking). `enter` on an agent opens its own screen: errors by origin, where the time goes (from `Server-Timing`), a latency spectrogram, its requests and its log lines; `tab` moves between the two, `enter` on a log line shows all of it and leads to its request, and `z` gives the focused table the whole screen. It reads the control socket, so it can be opened and closed at any time; only `r` and `d` change anything, after asking. `?` lists the keys.

The relay does not say which requests are turns of the same conversation, so the bridge works it out: from `conversation_id` (Spectrograph), from `previous_response_id` (Responses), or from the history each request repeats (Chat Completions). In the last case, when two conversations are word for word the same so far, a later turn may be shown under the wrong one of the two. Reading what was said needs `capture = "full"`.

### From Python

`RelayClient` can run inside your own process. Pass `on_event` to follow the connection and each request, without parsing log lines:

```python
from spectral_bridge import RelayClient
from spectral_bridge.events import RequestFinished, StateChanged

def on_event(event):
    if isinstance(event, StateChanged):
        print("relay:", event.state.value, event.detail or "")
    elif isinstance(event, RequestFinished) and not event.record.ok:
        r = event.record
        print(f"{r.request_id} failed: {r.status} {r.error_origin.value} {r.message}")

client = RelayClient(relay_url, api_key, "http://127.0.0.1:8000", on_event=on_event)
await client.run()
print("stopped:", client.close_reason)  # authentication, protocol_version, shutdown...
```

`client.state` and `client.in_flight` can also be read at any time. Each request's record carries its status, where it failed (`adapter_timeout`, `adapter_connect`, `target_timeout`...), its timings, and the token counts the adapter reported. See [`events.py`](src/spectral_bridge/events.py).

## Adapters

An adapter is a thin translation layer that sits between `spectral-bridge` and your AI system. It serves `POST /v1/chat/completions` (Chat Completions API) and/or `POST /v1/responses` (Responses API), using standard OpenAI request and response shapes, or `POST /v1/spectrograph` (session events, see the protocol). An adapter can implement any of them; the relay client forwards each request to the endpoint it names.

Adapters can be written in any language. Any process, container, or script that serves one of those endpoints qualifies.

The built-in [`pass-through`](https://github.com/Principled-Intelligence/spectral-bridge/blob/main/adapters/pass-through/) adapter proxies to an existing OpenAI-compatible endpoint and covers most cases. If your AI system has a different shape, writing a custom adapter takes minimal effort — one HTTP endpoint, one JSON schema. See the [adapter documentation](https://spectral.principled.app/docs/spectral-bridge/adapters/custom) for details.

## Protocol

`spectral-bridge` is built on an open protocol so that any testing platform can integrate relay support. The protocol has three parts:

1. **Adapter contract** — any process serving `POST /v1/chat/completions`, `POST /v1/responses` and/or `POST /v1/spectrograph` qualifies. The chat and Responses endpoints forward the AI system's response to the test prompt (and, for Responses, its tool calls); `/v1/spectrograph` forwards the session's events, including tool arguments, sub-agent prompts and handoffs. No raw traffic from the internal host is forwarded.

2. **Relay client** — connects outbound to `wss://<relay-host>/connect` with bearer auth. The server pushes request frames; the client dispatches them to the adapter concurrently and returns response frames matched by `request_id`. Reconnects automatically with exponential backoff.

3. **Relay server** — must expose `/connect` and treat reconnects from the same key as an upsert. How callers reach the relay is up to the platform — the spec accommodates single-tenant, multi-tenant, and dynamic provisioning designs.

The full specification is in [PROTOCOL.md](https://github.com/Principled-Intelligence/spectral-bridge/blob/main/PROTOCOL.md).

## License

`spectral-bridge` — both the client and the protocol specification — is licensed under the [Apache License 2.0](https://github.com/Principled-Intelligence/spectral-bridge/blob/main/LICENSE). You're free to use, modify, and distribute it, including for commercial purposes. The license includes an explicit patent grant, which means anyone implementing the protocol can do so without worrying about future patent claims from the project's authors.

Contributions are welcome. We use the [Apache Individual Contributor License Agreement](https://www.apache.org/licenses/icla.pdf), which contributors sign once when opening their first pull request. See [CONTRIBUTING.md](https://github.com/Principled-Intelligence/spectral-bridge/blob/main/CONTRIBUTING.md) for details.
