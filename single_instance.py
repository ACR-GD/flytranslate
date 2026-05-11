from __future__ import annotations

import os
import sys

from PyQt6.QtNetwork import QLocalServer, QLocalSocket


def default_instance_key() -> str:
    """One socket name per entry binary (app.py vs FlyTranslate.app vs Lite)."""
    base = os.path.splitext(os.path.basename(sys.argv[0] or "flytranslate"))[0]
    return f"FlyTranslate_instance_{base}"


def try_acquire_single_instance(
    key: str | None = None,
) -> tuple[QLocalServer | None, bool, str]:
    """
    Returns (server, should_continue, key).
    If should_continue is False, another instance is already running — exit the process.
    """
    resolved = key if key is not None else default_instance_key()
    probe = QLocalSocket()
    probe.connectToServer(resolved)
    if probe.waitForConnected(300):
        probe.disconnectFromServer()
        return None, False, resolved
    probe.abort()

    QLocalServer.removeServer(resolved)
    server = QLocalServer()
    if not server.listen(resolved):
        return None, True, resolved
    return server, True, resolved


def release_single_instance(key: str, server: QLocalServer | None) -> None:
    if server is None:
        return
    server.close()
    QLocalServer.removeServer(key)
