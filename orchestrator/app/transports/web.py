"""Trasporto web (browser): microfono/altoparlante via WebRTC/WebSocket.

Stub di scaffolding: configurare il transport Pipecat per il client in `web/`.
"""

from __future__ import annotations

from typing import Any

from app.config import Settings


def build_web_transport(settings: Settings) -> Any:
    """Crea il transport Pipecat per il client browser (host/porta da Settings)."""
    # TODO(runtime): istanziare il transport WebRTC/WebSocket di Pipecat.
    raise NotImplementedError("Configurare il transport web di Pipecat")
