"""spectral-bridge CLI.

Entry point for the `spectral-bridge` command.

Commands:
  start        — spawn a built-in adapter, connect the relay client, and
                 restart the adapter if it exits
  start-relay  — connect the relay client to an already-running adapter
  up           — run every agent of a bridge.toml under one supervisor
  ps, logs     — show a running supervisor's agents and logs
  down         — drain and stop a running supervisor
  drain, restart — one agent of a running supervisor
  requests     — a running supervisor's recent requests
  trace        — everything about one request
  send         — a request straight to an agent's adapter, without the relay
  replay, diff — captured requests to the adapter again, and what changed
  doctor       — can each agent run, and how to fix it
  config       — what a bridge.toml resolves to, line by line
  monitor      — a live view of a running fleet (needs the [cli] extra)
"""

from __future__ import annotations

import asyncio
import logging
import os
import signal

import click
from rich.logging import RichHandler
from rich.text import Text

from spectral_bridge.cli.adapters import (
    ADAPTERS,
    API_KEY_ENV,
    AdapterError,
    SpawnedAdapter,
    adapter_logger,
    watch_adapter,
)
from spectral_bridge.cli.defaults import SPECTRAL_RELAY_URL
from spectral_bridge.client import (
    DEFAULT_MAX_WS_MESSAGE_BYTES,
    DEFAULT_REQUEST_TIMEOUT,
    DEFAULT_SHUTDOWN_GRACE,
    RelayClient,
)
from spectral_bridge.events import CloseReason

logger = logging.getLogger("spectral_bridge.cli")

# what to do about each way run() can end on its own, other than a shutdown
_CLOSE_HINTS = {
    CloseReason.AUTHENTICATION: f"the relay refused the key: check {API_KEY_ENV}",
    CloseReason.PROTOCOL_VERSION: "the relay speaks another protocol version: "
    "upgrade spectral-bridge",
    CloseReason.FRAME_TOO_LARGE: "a frame was over --max-ws-message-bytes",
}


class _SourceRichHandler(RichHandler):
    """Prefix each log line with where it comes from, docker-compose style."""

    def render_message(self, record: logging.LogRecord, message: str) -> Text:
        # spectral_bridge.adapter[.<agent>] / spectral_bridge.client[.<agent>]
        parts = record.name.split(".")
        agent = parts[2] if len(parts) > 2 else None
        if record.name.startswith(adapter_logger.name):
            source, style = "adapter", "magenta"
        else:
            source, style = "bridge", "cyan"
        if agent is not None and parts[1] in ("adapter", "client"):
            source = f"{agent} {source}"
        width = 24 if agent is not None else 7
        return Text.assemble(
            (f"{source:<{width}} | ", style), super().render_message(record, message)
        )


def _relay_api_key_from_env() -> str:
    raw = os.environ.get(API_KEY_ENV, "").strip()
    if not raw:
        raise click.ClickException(f"set {API_KEY_ENV} to the relay API key")
    return raw


async def _run_until_stopped(
    client: RelayClient, adapter: SpawnedAdapter | None = None
) -> str | None:
    """Run the client until a shutdown signal has drained it.

    With ``adapter``, also restart it whenever it exits. Returns why the bridge
    stopped on its own, or ``None`` after a shutdown it was asked for.
    """
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGTERM, signal.SIGINT):
        try:
            loop.add_signal_handler(sig, client.shutdown)
        except NotImplementedError:
            break
    watcher = None
    gave_up: list[str] = []
    if adapter is not None:
        watcher = asyncio.create_task(_supervise_adapter(adapter, client, gave_up))
    try:
        await client.run()
    finally:
        if watcher is not None:
            watcher.cancel()
            await asyncio.gather(watcher, return_exceptions=True)
    if gave_up:
        return gave_up[0]
    return _CLOSE_HINTS.get(client.close_reason)


async def _supervise_adapter(
    adapter: SpawnedAdapter, client: RelayClient, gave_up: list[str]
) -> None:
    """Restart the adapter whenever it exits; stop the bridge if it keeps exiting."""

    def give_up(reason: str) -> None:
        gave_up.append(reason)
        client.shutdown()

    await watch_adapter(adapter, give_up, logger)


def _exit_if_stopped_on_its_own(reason: str | None) -> None:
    """Exit non-zero when the bridge stopped without being asked to."""
    if reason is not None:
        raise click.ClickException(f"stopped: {reason}")


@click.group()
def cli() -> None:
    """spectral-bridge — bridge local AI targets to the cloud."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(message)s",
        datefmt="[%X]",
        handlers=[_SourceRichHandler(show_path=False, markup=False)],
    )
    # one line per adapter health poll is noise in the bridge's own log
    logging.getLogger("httpx").setLevel(logging.WARNING)


@cli.command("start-relay")
@click.option(
    "--relay-url",
    envvar="SPECTRAL_BRIDGE_RELAY_URL",
    default=SPECTRAL_RELAY_URL,
    show_default=True,
    help="Relay server WebSocket URL; defaults to the Spectral relay "
    "(override to use another platform, env: SPECTRAL_BRIDGE_RELAY_URL)",
)
@click.option(
    "--adapter-url",
    required=True,
    help="URL of the running adapter (e.g. http://localhost:8000)",
)
@click.option(
    "--insecure-relay",
    is_flag=True,
    help="Allow ws:// to the relay (not spec conforming; development only)",
)
@click.option(
    "--insecure-adapter",
    is_flag=True,
    help="Allow a non-loopback adapter URL (development only; the adapter is "
    "normally reached over localhost)",
)
@click.option(
    "--max-ws-message-bytes",
    type=click.IntRange(min=1),
    default=DEFAULT_MAX_WS_MESSAGE_BYTES,
    show_default=True,
    help="Maximum incoming WebSocket message size from the relay (bytes)",
)
@click.option(
    "--request-timeout",
    type=click.FloatRange(min=0, min_open=True),
    default=DEFAULT_REQUEST_TIMEOUT,
    show_default=True,
    help="Max seconds to wait for the adapter to return a completion "
    "(default is matched to the Spectral relay; on another platform keep "
    "it >= that relay's server-side timeout)",
)
@click.option(
    "--shutdown-grace",
    type=click.FloatRange(min=0),
    default=DEFAULT_SHUTDOWN_GRACE,
    show_default=True,
    help="On shutdown (SIGTERM, Ctrl+C), max seconds to let in-flight requests "
    "finish before closing; a second signal stops at once",
)
def start_relay(
    relay_url: str,
    adapter_url: str,
    insecure_relay: bool,
    insecure_adapter: bool,
    max_ws_message_bytes: int,
    request_timeout: float,
    shutdown_grace: float,
) -> None:
    """Connect the relay client to an already-running adapter."""
    relay_url = relay_url.strip()
    api_key = _relay_api_key_from_env()
    try:
        client = RelayClient(
            relay_url,
            api_key,
            adapter_url,
            insecure_relay=insecure_relay,
            insecure_adapter=insecure_adapter,
            max_ws_message_bytes=max_ws_message_bytes,
            request_timeout=request_timeout,
            shutdown_grace=shutdown_grace,
        )
    except ValueError as exc:
        raise click.ClickException(str(exc)) from exc
    reason = None
    try:
        reason = asyncio.run(_run_until_stopped(client))
    except KeyboardInterrupt:
        logger.info("shutting down")
    _exit_if_stopped_on_its_own(reason)


@cli.command()
@click.option(
    "--relay-url",
    envvar="SPECTRAL_BRIDGE_RELAY_URL",
    default=SPECTRAL_RELAY_URL,
    show_default=True,
    help="Relay server WebSocket URL; defaults to the Spectral relay "
    "(override to use another platform, env: SPECTRAL_BRIDGE_RELAY_URL)",
)
@click.option(
    "--adapter",
    required=True,
    type=click.Choice(list(ADAPTERS)),
    help="Built-in adapter to start",
)
@click.option("--target", required=True, help="Target URL passed to the adapter")
@click.option(
    "--port",
    default=8840,
    type=click.IntRange(min=0, max=65535),
    help="Local port for the adapter (default: 8840); 0 picks a free one. "
    "A port already in use is refused",
)
@click.option(
    "--insecure-relay",
    is_flag=True,
    help="Allow ws:// to the relay (not spec conforming; development only)",
)
@click.option(
    "--max-ws-message-bytes",
    type=click.IntRange(min=1),
    default=DEFAULT_MAX_WS_MESSAGE_BYTES,
    show_default=True,
    help="Maximum incoming WebSocket message size from the relay (bytes)",
)
@click.option(
    "--request-timeout",
    type=click.FloatRange(min=0, min_open=True),
    default=DEFAULT_REQUEST_TIMEOUT,
    show_default=True,
    help="Max seconds to wait for the adapter to return a completion "
    "(default is matched to the Spectral relay; on another platform keep "
    "it >= that relay's server-side timeout)",
)
@click.option(
    "--shutdown-grace",
    type=click.FloatRange(min=0),
    default=DEFAULT_SHUTDOWN_GRACE,
    show_default=True,
    help="On shutdown (SIGTERM, Ctrl+C), max seconds to let in-flight requests "
    "finish before closing; a second signal stops at once",
)
def start(
    relay_url: str,
    adapter: str,
    target: str,
    port: int,
    insecure_relay: bool,
    max_ws_message_bytes: int,
    request_timeout: float,
    shutdown_grace: float,
) -> None:
    """Start a built-in adapter and connect the relay client."""
    relay_url = relay_url.strip()
    api_key = _relay_api_key_from_env()
    spawned = SpawnedAdapter(adapter, target, port, request_timeout=request_timeout)
    try:
        spawned.start()
        logger.info(
            "starting %s adapter, forwarding traffic from port %d to target %s",
            adapter,
            spawned.port,
            target,
        )
        spawned.wait_ready()
    except AdapterError as exc:
        spawned.stop()
        raise click.ClickException(str(exc)) from exc

    logger.info("adapter ready")
    try:
        client = RelayClient(
            relay_url,
            api_key,
            spawned.url,
            insecure_relay=insecure_relay,
            max_ws_message_bytes=max_ws_message_bytes,
            request_timeout=request_timeout,
            shutdown_grace=shutdown_grace,
        )
    except ValueError as exc:
        spawned.stop()
        raise click.ClickException(str(exc)) from exc

    reason = None
    try:
        reason = asyncio.run(_run_until_stopped(client, spawned))
    except KeyboardInterrupt:
        logger.info("shutting down")
    finally:
        spawned.stop()
    _exit_if_stopped_on_its_own(reason)


def _add_fleet_commands() -> None:
    from spectral_bridge.cli.debug import requests, trace
    from spectral_bridge.cli.fleet import down, drain, logs, ps, restart, up
    from spectral_bridge.cli.monitor import monitor
    from spectral_bridge.cli.replay import diff, replay
    from spectral_bridge.cli.config import config
    from spectral_bridge.cli.doctor import doctor
    from spectral_bridge.cli.send import send

    for command in (up, ps, logs, down, drain, restart, requests, trace, send, replay, diff, doctor, config, monitor):
        cli.add_command(command)


_add_fleet_commands()


if __name__ == "__main__":
    cli()
