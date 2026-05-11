from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import sys


def _candidate_roots() -> list[Path]:
    roots: list[Path] = [Path.cwd()]
    this_file_root = Path(__file__).resolve().parent
    roots.append(this_file_root)

    # When launched from a PyInstaller .app bundle
    exe = Path(sys.executable).resolve()
    roots.append(exe.parent)  # .../Contents/MacOS
    roots.append(exe.parent.parent)  # .../Contents
    roots.append(exe.parent.parent.parent)  # .../FlyTranslate.app
    roots.append(exe.parent.parent.parent.parent)  # .../dist
    roots.append(exe.parent.parent.parent.parent.parent)  # likely project root
    return roots


@dataclass(frozen=True)
class AppConfig:
    capture_x: int = 100
    capture_y: int = 420
    capture_width: int = 900
    capture_height: int = 280
    capture_region_path: Path = Path("capture_region.json")
    # macOS Retina: Qt calibration uses points; mss needs physical pixels. 0 = auto from primary screen scale.
    # Set to 1.0 if capture is misaligned (wrong zoom).
    capture_mss_scale: float = 0.0
    poll_interval_seconds: float = 0.7
    db_path: Path = Path("db/jmdict.db")
    custom_terms_path: Path = Path("data/custom_terms.tsv")
    max_results: int = 3
    enable_furigana: bool = True
    # If True: JMdict lookup (word glosses, not full-sentence translation).
    use_dictionary: bool = False
    # Comme PlayTranslate (Android) : qualité via MT en ligne en priorité ; hors ligne = CTranslate2 léger (pas PyTorch).
    # "both" = hors ligne puis en ligne ; "both_online_first" = en ligne puis hors ligne (défaut).
    # Valeurs : "offline" | "online" | "both" | "both_online_first"
    translation_backend: str = "both_online_first"
    # Répertoire avec model.bin (ct2-transformers-converter --model … --output_dir …).
    offline_ct2_model_dir: Path = Path("models/opus-mt-ja-en-ct2")
    # Téléchargement du seul tokenizer.json si absent du dossier ci-dessus (même id que le modèle HF converti).
    offline_ct2_tokenizer_hub_id: str = "Helsinki-NLP/opus-mt-ja-en"
    offline_ct2_device: str = "auto"
    offline_ct2_compute_type: str = "auto"
    # Troncature entrée (tokens).
    offline_max_input_tokens: int = 192
    # Précharge CT2 au démarrage (thread) pour éviter la latence au premier dialogue.
    offline_preload_at_startup: bool = True
    # True = pas d’appel réseau Hub (tokenizer obligatoire dans offline_ct2_model_dir).
    # False = peut télécharger tokenizer.json une fois depuis le Hub puis cache local.
    offline_hf_local_files_only: bool = False
    # Online mode (deep-translator) when backend is online or both.
    translation_source_lang: str = "ja"
    translation_target_lang: str = "en"
    # Minimum Japanese characters before translating / showing output.
    min_japanese_chars: int = 2
    # OCR stability: require N matching frames before translating.
    stable_frames_required: int = 1
    # Extra delay (s) after the candidate text last grew.
    # Helps progressive dialogue (fade-in / typewriter).
    candidate_settle_delay_seconds: float = 0.22
    # After a translation, clear the lock when Japanese changes or after N frames
    # in a row with no useful Japanese (empty box between lines).
    dialogue_clear_frames: int = 3
    # If Japanese disappears, clear the overlay too (recommended for JRPGs).
    clear_overlay_on_no_japanese: bool = True
    # Bounded cache to limit RAM growth in long sessions.
    max_cache_entries: int = 128
    # Save RAM/CPU: disables some heavier options.
    low_memory_mode: bool = True
    # Unload offline model after idle time (seconds).
    offline_unload_after_s: int = 90
    # Vision recognition level: "accurate" or "fast" (accurate is usually better for JP).
    ocr_recognition_level: str = "accurate"
    # Optional second OCR pass (upscale/contrast) when the raw capture yields nothing.
    # Off by default: Vision often works better on the original game pixels.
    ocr_font_boost: bool = False
    # Debug: show raw OCR when no Japanese is detected.
    debug_show_raw_ocr: bool = True
    # Show periodic hints when OCR returns nothing (not only in debug mode).
    show_capture_troubleshoot_hints: bool = True

    def resolve_db_path(self) -> Path:
        if self.db_path.is_absolute() and self.db_path.exists():
            return self.db_path
        for root in _candidate_roots():
            candidate = root / self.db_path
            if candidate.exists():
                return candidate
        return self.db_path

    def resolve_custom_terms_path(self) -> Path:
        if self.custom_terms_path.is_absolute() and self.custom_terms_path.exists():
            return self.custom_terms_path
        for root in _candidate_roots():
            candidate = root / self.custom_terms_path
            if candidate.exists():
                return candidate
        return self.custom_terms_path

    def resolve_capture_region_path(self) -> Path:
        if self.capture_region_path.is_absolute():
            return self.capture_region_path
        for root in _candidate_roots():
            candidate = root / self.capture_region_path
            if candidate.exists():
                return candidate
        return self.capture_region_path

    def resolve_offline_ct2_model_dir(self) -> Path:
        p = self.offline_ct2_model_dir
        if p.is_absolute():
            return p
        for root in _candidate_roots():
            candidate = root / p
            if candidate.is_dir():
                return candidate
        return p

    def get_capture_region(self) -> tuple[int, int, int, int]:
        default = (self.capture_x, self.capture_y, self.capture_width, self.capture_height)
        path = self.resolve_capture_region_path()
        if not path.exists():
            return default
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            return (
                int(payload["x"]),
                int(payload["y"]),
                int(payload["width"]),
                int(payload["height"]),
            )
        except Exception:
            return default
