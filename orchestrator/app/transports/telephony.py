"""Trasporto telefonia (Twilio/SIP) — ESTENSIONE FUTURA.

Tenuto come placeholder: lo stesso orchestratore/cervello, diverso transport.
Vedi docs/architecture.md (canale agnostico al trasporto).
"""

from __future__ import annotations

from typing import Any

from app.config import Settings


def build_telephony_transport(settings: Settings) -> Any:
    """Placeholder per il transport telefonia (da implementare quando si abilita il canale)."""
    raise NotImplementedError("Trasporto telefonia non ancora abilitato (estensione futura)")
