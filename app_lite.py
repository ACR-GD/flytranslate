from __future__ import annotations

"""
Point d'entree leger (sans PyTorch/transformers).
Traduction uniquement en ligne via deep-translator (~FR reseau).

Usage developpement: python app_lite.py
Build: voir build_macos_app.sh -> FlyTranslateLite.app
"""

import sys
import threading

from capture import CaptureRegion, ScreenCapturer, resolve_mss_scale
from config import AppConfig
from custom_glossary import CustomGlossary
from dictionary import DictionaryLookup
from furigana import FuriganaEngine
from machine_translate import MachineTranslator
from ocr_engine import OcrEngine
from overlay import OverlayWindow, ensure_qt_app
from pipeline import TranslationPipeline
from screen_permission import ensure_screen_recording_permission
from single_instance import release_single_instance, try_acquire_single_instance
from translate_service import TranslateService


def main() -> None:
    cfg = AppConfig()
    backend = "online"

    db_path = cfg.resolve_db_path()
    custom_terms_path = cfg.resolve_custom_terms_path()
    rx, ry, rw, rh = cfg.get_capture_region()
    region = CaptureRegion(x=rx, y=ry, width=rw, height=rh)

    dictionary = None
    if cfg.use_dictionary:
        try:
            dictionary = DictionaryLookup(db_path)
            dictionary.connect()
        except FileNotFoundError:
            dictionary = None

    custom_glossary = CustomGlossary(custom_terms_path)
    custom_glossary.load()
    furigana = FuriganaEngine()

    online_mt = MachineTranslator(
        source_lang=cfg.translation_source_lang,
        target_lang=cfg.translation_target_lang,
    )

    translate_service = TranslateService(
        backend=backend,
        offline=None,
        online=online_mt,
    )
    target_label = (cfg.translation_target_lang or "tr").strip().upper()

    app = ensure_qt_app()
    instance_server, instance_ok, instance_key = try_acquire_single_instance()
    if not instance_ok:
        sys.exit(0)
    if instance_server is not None:
        app.aboutToQuit.connect(
            lambda s=instance_server, k=instance_key: release_single_instance(k, s)
        )

    overlay = OverlayWindow()
    overlay.place_away_from_capture(rx, ry, rw, rh)
    permission_ok, permission_msg = ensure_screen_recording_permission()
    if permission_ok:
        overlay.set_text(
            "FlyTranslate Lite starting... (online translation, no PyTorch bundle)"
        )
    else:
        overlay.set_text(permission_msg)
    overlay.show()

    if not permission_ok:
        app.exec()
        if dictionary is not None:
            dictionary.close()
        return

    mss_scale = resolve_mss_scale(cfg.capture_mss_scale)
    pipeline = TranslationPipeline(
        capturer=ScreenCapturer(region, mss_scale=mss_scale),
        ocr=OcrEngine(
            language="ja-JP",
            recognition_level=cfg.ocr_recognition_level,
            font_boost=cfg.ocr_font_boost,
        ),
        dictionary=dictionary,
        custom_glossary=custom_glossary,
        furigana=furigana,
        translate_service=translate_service,
        overlay=overlay,
        poll_interval_seconds=cfg.poll_interval_seconds,
        max_results=cfg.max_results,
        enable_furigana=cfg.enable_furigana,
        use_dictionary=cfg.use_dictionary,
        min_japanese_chars=cfg.min_japanese_chars,
        target_lang_label=target_label,
        stable_frames_required=cfg.stable_frames_required,
        candidate_settle_delay_seconds=cfg.candidate_settle_delay_seconds,
        dialogue_clear_frames=cfg.dialogue_clear_frames,
        clear_overlay_on_no_japanese=cfg.clear_overlay_on_no_japanese,
        max_cache_entries=cfg.max_cache_entries,
        low_memory_mode=cfg.low_memory_mode,
        debug_show_raw_ocr=cfg.debug_show_raw_ocr,
        show_capture_troubleshoot_hints=cfg.show_capture_troubleshoot_hints,
    )

    worker = threading.Thread(target=pipeline.run, daemon=True)
    worker.start()
    app.exec()

    if dictionary is not None:
        dictionary.close()


if __name__ == "__main__":
    main()
