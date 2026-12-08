"""``spectral-bridge monitor``: a live view of a running fleet (``up``).

Needs Textual, from the ``[cli]`` extra; this module imports it only when
the command runs, so the other commands never need it.
"""

from __future__ import annotations

import sys

import click

from spectral_bridge.cli.fleet import EXIT_USAGE, _unreachable, name_option
from spectral_bridge.cli.supervisor import socket_path


@click.command()
@name_option
@click.option(
    "--interval",
    type=click.FloatRange(min=0.2),
    default=1.0,
    show_default=True,
    help="Seconds between refreshes",
)
def monitor(fleet: str, interval: float) -> None:
    """A live view of a running fleet: agents, requests, traces and logs."""
    try:
        import textual  # noqa: F401
    except ImportError:
        click.echo(
            'the monitor needs Textual: pip install "spectral-bridge[cli]"', err=True
        )
        sys.exit(EXIT_USAGE)
    from spectral_bridge.cli.monitor.app import MonitorApp
    from spectral_bridge.cli.monitor.source import SocketSource, SourceError

    source = SocketSource(socket_path(fleet))
    try:
        source.snapshot()
    except SourceError as exc:
        raise _unreachable(fleet) from exc
    MonitorApp(source, interval=interval).run()
