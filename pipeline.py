from __future__ import annotations

import difflib
from collections import OrderedDict
import time
from dataclasses import dataclass
import re

from capture import ScreenCapturer, capture_looks_like_privacy_blackout
from custom_glossary import CustomGlossary
from dictionary import DictionaryLookup
from furigana import FuriganaEngine
from japanese_text import (
    canonicalize_japanese_text,
    extract_japanese_segments,
    has_meaningful_japanese,
)
from ocr_engine import OcrEngine
from overlay import OverlayWindow
from translate_service import TranslateService


@dataclass
class PipelineState:
    """Apres traduction: verrou sur le JP (canonique + surface OCR envoyee au MT)."""
    locked_source_canonical: str = ""
    locked_jp_surface: str = ""
    candidate_canonical: str = ""
    candidate_text: str = ""
    candidate_count: int = 0
    last_raw_text: str = ""
    empty_ocr_count: int = 0
    last_status: str = ""
    """Contenu dernier envoye a l'overlay (eviter set_text repetitifs)."""
    last_rendered: str = ""
    """Frames consecutives sans texte japonais utile (pour lever le verrou)."""
    no_japanese_streak: int = 0
    """Timestamp monotonic du dernier allongement du candidat courant."""
    candidate_last_growth_ts: float = 0.0
    """Consecutive grabs that look like macOS privacy blackout (flat black)."""
    privacy_black_streak: int = 0


class TranslationPipeline:
    """
    Regle utilisateur:
    - Tant que le japonais est la meme ligne (au sens OCR), ne rien refaire:
      pas de MT, pas de rafraichissement overlay.
    - Une nouvelle traduction seulement quand le japonais change (plus stable_frames).
    - Optionnel: apres N frames sans texte japonais, lever le verrou (boite vide).
    """

    def __init__(
        self,
        capturer: ScreenCapturer,
        ocr: OcrEngine,
        dictionary: DictionaryLookup | None,
        custom_glossary: CustomGlossary | None,
        furigana: FuriganaEngine | None,
        translate_service: TranslateService | None,
        overlay: OverlayWindow,
        poll_interval_seconds: float = 0.7,
        max_results: int = 3,
        enable_furigana: bool = True,
        use_dictionary: bool = False,
        min_japanese_chars: int = 2,
        target_lang_label: str = "EN",
        show_translation_backend_label: bool = True,
        stable_frames_required: int = 2,
        candidate_settle_delay_seconds: float = 0.0,
        dialogue_clear_frames: int = 3,
        clear_overlay_on_no_japanese: bool = True,
        max_cache_entries: int = 128,
        low_memory_mode: bool = True,
        debug_show_raw_ocr: bool = False,
        show_capture_troubleshoot_hints: bool = True,
    ):
        self.capturer = capturer
        self.ocr = ocr
        self.dictionary = dictionary
        self.custom_glossary = custom_glossary
        self.furigana = furigana
        self.translate_service = translate_service
        self.overlay = overlay
        self.poll_interval_seconds = poll_interval_seconds
        self.max_results = max_results
        self.enable_furigana = enable_furigana
        self.use_dictionary = use_dictionary
        self.min_japanese_chars = min_japanese_chars
        self.target_lang_label = (target_lang_label or "TR").strip().upper()
        self.show_translation_backend_label = show_translation_backend_label
        self.stable_frames_required = max(1, stable_frames_required)
        self.candidate_settle_delay_seconds = max(0.0, candidate_settle_delay_seconds)
        self.dialogue_clear_frames = max(1, dialogue_clear_frames)
        self.clear_overlay_on_no_japanese = clear_overlay_on_no_japanese
        self.max_cache_entries = max(16, max_cache_entries)
        self.low_memory_mode = low_memory_mode
        self.debug_show_raw_ocr = debug_show_raw_ocr
        self.show_capture_troubleshoot_hints = show_capture_troubleshoot_hints
        self.state = PipelineState()
        self.cache: OrderedDict[str, str] = OrderedDict()

    def run(self) -> None:
        while True:
            try:
                if self.translate_service is not None:
                    self.translate_service.tick()

                image = self.capturer.grab()
                looks_blocked = capture_looks_like_privacy_blackout(image)
                raw_text = self.ocr.extract_text(image)
                raw_text = self._strip_overlay_echo(raw_text)
                japanese_text = extract_japanese_segments(raw_text)
                # If OCR glued Latin noise to kana/kanji, segments can be empty while raw still has JP.
                if not japanese_text.strip() and has_meaningful_japanese(
                    canonicalize_japanese_text(raw_text), self.min_japanese_chars
                ):
                    japanese_text = raw_text.strip()
                canonical = canonicalize_japanese_text(japanese_text)

                if not raw_text.strip():
                    self.state.empty_ocr_count += 1
                    self.state.no_japanese_streak += 1
                    if looks_blocked:
                        self.state.privacy_black_streak += 1
                    else:
                        self.state.privacy_black_streak = 0
                    if self.debug_show_raw_ocr:
                        self._maybe_show_empty_ocr_status()
                    if self.show_capture_troubleshoot_hints:
                        self._maybe_show_capture_troubleshoot()
                    self._reset_candidate()
                    self._maybe_clear_lock_on_empty_dialogue()
                    time.sleep(self.poll_interval_seconds)
                    continue

                self.state.empty_ocr_count = 0
                self.state.privacy_black_streak = 0
                if not has_meaningful_japanese(canonical, self.min_japanese_chars):
                    self.state.no_japanese_streak += 1
                    if self.debug_show_raw_ocr:
                        self._maybe_show_raw_ocr(raw_text)
                    self._reset_candidate()
                    self._maybe_clear_lock_on_empty_dialogue()
                    time.sleep(self.poll_interval_seconds)
                    continue

                self.state.no_japanese_streak = 0

                # Verrou engage: zero MT, zero set_text tant que c'est encore cette replique.
                if self.state.locked_source_canonical and self._is_same_committed_line(
                    canonical,
                    self.state.locked_source_canonical,
                    japanese_text,
                    self.state.locked_jp_surface,
                ):
                    self._reset_candidate()
                    time.sleep(self.poll_interval_seconds)
                    continue

                # Japonais different du verrou: accumuler stabilit OCR avant MT.
                self._update_candidate(canonical, japanese_text)
                if self.state.candidate_count < self.stable_frames_required:
                    time.sleep(self.poll_interval_seconds)
                    continue
                if self._needs_settle_wait():
                    time.sleep(self.poll_interval_seconds)
                    continue

                # Encore une fois: si pendant la stabilit on est revenu a la meme ligne que le verrou
                if self.state.locked_source_canonical and self._is_same_committed_line(
                    self.state.candidate_canonical,
                    self.state.locked_source_canonical,
                    self.state.candidate_text,
                    self.state.locked_jp_surface,
                ):
                    self._reset_candidate()
                    time.sleep(self.poll_interval_seconds)
                    continue

                rendered = self._render_translation(self.state.candidate_text)
                if rendered != self.state.last_rendered:
                    self.overlay.set_text(rendered)
                    self.state.last_rendered = rendered
                self.state.last_status = rendered
                self.state.locked_source_canonical = self.state.candidate_canonical
                self.state.locked_jp_surface = self.state.candidate_text.strip()
                self._reset_candidate()
                time.sleep(self.poll_interval_seconds)
            except Exception as exc:
                self.overlay.set_text(
                    "Pipeline error:\n"
                    f"{type(exc).__name__}: {exc}\n\n"
                    "Tip: check macOS Screen Recording permission for FlyTranslate."
                )
                time.sleep(max(1.0, self.poll_interval_seconds))

    @staticmethod
    def _strip_overlay_echo(raw_text: str) -> str:
        """
        Remove FlyTranslate overlay line prefixes if OCR picks them up.
        Only strip at line start or whole-line prefixes — avoids eating in-game Latin
        that could match mid-string patterns.
        """
        if not raw_text:
            return raw_text

        header = re.compile(
            r"^(?:(?:JP|EN|FR)(?:\s*\([^)]*\))?\s*:\s*|\(MT\)\s*)+",
            re.IGNORECASE | re.MULTILINE,
        )
        cleaned = header.sub("", raw_text)
        cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
        return cleaned.strip()

    def _maybe_clear_lock_on_empty_dialogue(self) -> None:
        if self.state.no_japanese_streak < self.dialogue_clear_frames:
            return
        # Only clear the overlay after we had a real committed line (dialogue gap).
        # Otherwise empty OCR at startup would wipe hints and leave a blank box.
        if not self.state.locked_source_canonical:
            return
        self.state.locked_source_canonical = ""
        self.state.locked_jp_surface = ""
        if self.clear_overlay_on_no_japanese and self.state.last_rendered:
            self.overlay.set_text("")
            self.state.last_rendered = ""
            self.state.last_status = ""

    def _render_translation(self, text: str) -> str:
        # Securite: ne jamais relancer le MT sur la meme replique (bruit OCR).
        if self.state.locked_jp_surface and self.state.last_rendered:
            canon = canonicalize_japanese_text(text)
            if self._is_same_committed_line(
                canon,
                self.state.locked_source_canonical,
                text.strip(),
                self.state.locked_jp_surface,
            ):
                return self.state.last_rendered

        cached = self._get_cached(text)
        if cached is not None:
            return cached

        lines: list[str] = [f"JP: {text}"]

        enable_furigana = self.enable_furigana and not self.low_memory_mode
        if enable_furigana and self.furigana is not None and self.furigana.available:
            reading_line = self.furigana.annotate_inline(text)
            if reading_line:
                lines.extend(["", f"Reading: {reading_line}"])

        if self.custom_glossary is not None:
            matches = self.custom_glossary.match_in_text(text, limit=self.max_results)
            if matches:
                lines.extend(["", "Known terms:"])
                for idx, (term, translation) in enumerate(matches, start=1):
                    lines.append(f"{idx}. {term} -> {translation}")

        translated = False
        if self.translate_service is not None:
            outcome = self.translate_service.translate(text)
            lines.append("")
            if outcome.text:
                label = self.target_lang_label
                if self.show_translation_backend_label:
                    if outcome.source == "offline":
                        label = f"{self.target_lang_label} (local)"
                    elif outcome.source == "online":
                        label = f"{self.target_lang_label} (network)"
                lines.append(f"{label}: {outcome.text}")
                translated = True
            elif outcome.error:
                lines.append(f"(MT) {outcome.error}")

        if (
            self.use_dictionary
            and self.dictionary is not None
            and (not translated or len(text) <= 48)
        ):
            entries = self.dictionary.lookup(text, limit=self.max_results)
            if entries:
                lines.extend(["", "Dictionary:"])
                for idx, entry in enumerate(entries, start=1):
                    reading = f" [{entry.reading}]" if entry.reading else ""
                    lines.append(f"{idx}. {entry.term}{reading} -> {entry.gloss_fr}")

        rendered = "\n".join(lines)
        self._put_cached(text, rendered)
        return rendered

    def _update_candidate(self, canonical: str, text: str) -> None:
        if self._is_same_candidate(canonical):
            # Important pour les dialogues qui se revelent progressivement:
            # conserver la version la plus complete avant de lancer le MT.
            if self._is_better_candidate_surface(
                canonical,
                text,
                self.state.candidate_canonical,
                self.state.candidate_text,
            ):
                self.state.candidate_canonical = canonical
                self.state.candidate_text = text
                self.state.candidate_last_growth_ts = time.monotonic()
            self.state.candidate_count += 1
            return
        self.state.candidate_canonical = canonical
        self.state.candidate_text = text
        self.state.candidate_count = 1
        self.state.candidate_last_growth_ts = time.monotonic()

    def _reset_candidate(self) -> None:
        self.state.candidate_canonical = ""
        self.state.candidate_text = ""
        self.state.candidate_count = 0
        self.state.candidate_last_growth_ts = 0.0

    def _needs_settle_wait(self) -> bool:
        delay = self.candidate_settle_delay_seconds
        if delay <= 0.0:
            return False
        last_growth = self.state.candidate_last_growth_ts
        if last_growth <= 0.0:
            return False
        return (time.monotonic() - last_growth) < delay

    def _get_cached(self, key: str) -> str | None:
        value = self.cache.get(key)
        if value is not None:
            self.cache.move_to_end(key)
        return value

    def _put_cached(self, key: str, value: str) -> None:
        self.cache[key] = value
        self.cache.move_to_end(key)
        if len(self.cache) > self.max_cache_entries:
            self.cache.popitem(last=False)

    def _maybe_show_raw_ocr(self, raw_text: str) -> None:
        raw_text = raw_text.strip()
        if not raw_text:
            return
        if raw_text == self.state.last_raw_text:
            return
        self.state.last_raw_text = raw_text
        msg = "OCR debug (no Japanese detected):\n" + raw_text
        if msg != self.state.last_rendered:
            self.overlay.set_text(msg)
            self.state.last_rendered = msg
        self.state.last_status = raw_text

    def _maybe_show_empty_ocr_status(self) -> None:
        if self.state.empty_ocr_count % 12 != 0:
            return
        message = (
            "OCR debug: no text detected.\n"
            "Check the capture region and macOS Screen Recording\n"
            "permission for FlyTranslate."
        )
        if message == self.state.last_status:
            return
        self.overlay.set_text(message)
        self.state.last_rendered = message
        self.state.last_status = message

    def _maybe_show_capture_troubleshoot(self) -> None:
        """User-visible hints even when debug_show_raw_ocr is False."""
        n = self.state.empty_ocr_count
        if n < 4 or n % 5 != 0:
            return
        if self.state.privacy_black_streak >= 2:
            message = (
                "Screen capture looks blocked (black image).\n\n"
                "System Settings > Privacy & Security >\n"
                "Screen & System Audio Recording:\n"
                "Turn FlyTranslate ON (blue), then quit and reopen this app.\n\n"
                "If you run from Terminal: enable Screen Recording for your\n"
                "terminal app too (not only FlyTranslate.app).\n\n"
                "Then unpause the game so dialogue is visible in the capture box."
            )
        else:
            message = (
                "No text from OCR yet.\n\n"
                "1) Calibrate: python calibrate_capture.py — box must cover dialogue text.\n"
                "2) Retina Mac: if still empty, set capture_mss_scale = 1.0 or 2.0 in config.py.\n"
                "3) Unpause the game; Screen Recording ON for FlyTranslate.app.\n"
                "4) Game window must be on the same display as when you calibrated."
            )
        if message == self.state.last_status:
            return
        self.overlay.set_text(message)
        self.state.last_rendered = message
        self.state.last_status = message

    def _is_same_candidate(self, canonical: str) -> bool:
        prev = self.state.candidate_canonical
        if not prev:
            return False
        return self._is_same_dialogue(canonical, prev)

    def _is_same_committed_line(
        self,
        cur_canon: str,
        lock_canon: str,
        cur_surface: str,
        lock_surface: str,
    ) -> bool:
        """
        Tres tolere apres une traduction validee: le bruit OCR ne doit plus relancer le MT.
        """
        if not lock_canon:
            return False
        # Garde-fou: si la nouvelle OCR ressemble a une vraie nouvelle replique,
        # ne pas la confondre avec la replique verrouillee.
        if self._looks_like_new_dialogue(cur_canon, lock_canon):
            return False
        if self._is_same_locked_relax(cur_canon, lock_canon):
            return True
        ls = (lock_surface or "").strip()
        cs = (cur_surface or "").strip()
        if ls and cs:
            if cs == ls:
                return True
            if difflib.SequenceMatcher(None, cs, ls).ratio() >= 0.84:
                return True
            a, b = (cs, ls) if len(cs) <= len(ls) else (ls, cs)
            if len(b) >= 1 and b.startswith(a) and len(a) >= 4:
                return True
            if a in b and len(a) >= 4 and len(b) - len(a) <= 10:
                return True
        return False

    @staticmethod
    def _is_same_locked_relax(a: str, b: str) -> bool:
        if not a or not b:
            return False
        if a == b:
            return True
        if TranslationPipeline._is_same_dialogue(a, b):
            return True
        if difflib.SequenceMatcher(None, a, b).ratio() >= 0.84:
            return True
        short, long = (a, b) if len(a) <= len(b) else (b, a)
        if long.startswith(short) and len(short) >= 4:
            return True
        if short in long and len(short) >= 4 and len(long) - len(short) <= 10:
            return True
        return False

    @staticmethod
    def _looks_like_new_dialogue(cur: str, lock: str) -> bool:
        """
        Heuristique anti-faux-positif:
        si la similarite est moyenne/faible et qu'il n'y a pas de relation
        de prefixe/sous-chaine claire, considerer cela comme une nouvelle replique.
        """
        if not cur or not lock:
            return False
        if cur == lock:
            return False
        short, long = (cur, lock) if len(cur) <= len(lock) else (lock, cur)
        if long.startswith(short) and len(short) >= 4:
            return False
        if short in long and len(short) >= 4 and len(long) - len(short) <= 6:
            return False
        ratio = difflib.SequenceMatcher(None, cur, lock).ratio()
        return ratio < 0.84

    @staticmethod
    def _is_same_dialogue(a: str, b: str) -> bool:
        """
        Meme ligne de dialogue meme si:
        - identiques
        - tapement JRPG (plus court est prefixe du plus long en canonique)
        - petite variation OCR (ratio eleve ou sous-chaine proche).
        """
        if not a or not b:
            return False
        if a == b:
            return True
        shorter, longer = (a, b) if len(a) <= len(b) else (b, a)
        if longer.startswith(shorter) and shorter:
            # JRPG ligne qui s'allonge sans casser la continuite OCR
            grown = len(longer) - len(shorter)
            if grown == 0:
                return True
            ratio = len(shorter) / max(len(longer), 1)
            if grown <= 10 and ratio >= 0.38:
                return True
            if shorter in longer and grown <= 6:
                return True
        elif shorter in longer and len(longer) - len(shorter) <= 6:
            return True
        return difflib.SequenceMatcher(None, a, b).ratio() >= 0.91

    @staticmethod
    def _is_better_candidate_surface(
        new_canon: str,
        new_text: str,
        old_canon: str,
        old_text: str,
    ) -> bool:
        """
        Decide si `new_*` represente une version plus complete du meme dialogue.
        """
        if not old_text:
            return True
        if not new_text:
            return False
        if new_text == old_text:
            return False

        # Priorite au canonique le plus riche (plus de contenu japonais utile).
        if len(new_canon) > len(old_canon):
            return True
        if len(new_canon) < len(old_canon):
            return False

        # A canonique egal, preferer la surface OCR la plus informative.
        if len(new_text) > len(old_text):
            return True
        if len(new_text) < len(old_text):
            return False

        # Dernier recours: moins de repetition suspecte = meilleur OCR.
        old_repeat = len(
            re.findall(r"(JP\s*:|EN\s*:|FR\s*:)", old_text, flags=re.IGNORECASE)
        )
        new_repeat = len(
            re.findall(r"(JP\s*:|EN\s*:|FR\s*:)", new_text, flags=re.IGNORECASE)
        )
        return new_repeat < old_repeat
