from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from machine_translate import MachineTranslator


class OfflineTranslator(Protocol):
    """Lightweight import boundary (e.g. app_lite without offline MT)."""

    def maybe_unload(self) -> None: ...

    def translate(self, text: str) -> tuple[str | None, str]: ...


@dataclass(frozen=True)
class TranslationOutcome:
    text: str | None
    error: str
    """Which engine produced the text: offline, online, none."""
    source: str


class TranslateService:
    """
    Routes: offline CTranslate2, online (deep-translator), both, or both_online_first (PlayTranslate-like).
    """

    def __init__(
        self,
        backend: str,
        offline: OfflineTranslator | None,
        online: MachineTranslator | None,
    ):
        self.backend = backend.strip().lower()
        self.offline = offline
        self.online = online

    def tick(self) -> None:
        if self.offline is not None:
            self.offline.maybe_unload()

    def translate(self, text: str) -> TranslationOutcome:
        text = text.strip()
        if not text:
            return TranslationOutcome("", "", "none")

        if self.backend == "both_online_first":
            if self.online is not None:
                out, err_on = self.online.translate(text)
                if out:
                    return TranslationOutcome(out, "", "online")
            else:
                err_on = ""

            if self.offline is not None:
                self.offline.maybe_unload()
                out, err_off = self.offline.translate(text)
                if out:
                    return TranslationOutcome(out, "", "offline")
                msg_parts = [p for p in (err_on, err_off) if p]
                return TranslationOutcome(
                    None,
                    " ; ".join(msg_parts) if msg_parts else "translation failed",
                    "none",
                )
            tail = err_on or "online failed, offline disabled"
            return TranslationOutcome(None, tail, "none")

        if self.backend in ("offline", "both") and self.offline is not None:
            self.offline.maybe_unload()
            out, err = self.offline.translate(text)
            if out:
                return TranslationOutcome(out, "", "offline")
            if self.backend == "offline":
                return TranslationOutcome(None, err or "offline translation failed", "none")

        if self.backend in ("online", "both") and self.online is not None:
            out, err = self.online.translate(text)
            if out:
                return TranslationOutcome(out, "", "online")
            return TranslationOutcome(None, err or "online translation failed", "none")

        return TranslationOutcome(None, "no translation engine enabled", "none")
