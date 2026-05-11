from __future__ import annotations

import sys
import threading

from capture import CaptureRegion, ScreenCapturer, resolve_mss_scale
from config import AppConfig
from custom_glossary import CustomGlossary
from dictionary import DictionaryLookup
from furigana import FuriganaEngine
from machine_translate import MachineTranslator
from offline_ct2 import OfflineCt2Translator, ct2_model_dir_looks_valid
from ocr_engine import OcrEngine
from overlay import OverlayWindow, ensure_qt_app
from pipeline import TranslationPipeline
from screen_permission import ensure_screen_recording_permission
from single_instance import release_single_instance, try_acquire_single_instance
from translate_service import TranslateService


def _ct2_importable() -> tuple[bool, str]:
    try:
        import ctranslate2  # noqa: F401
    except ImportError as exc:
        return False, str(exc)
    return True, ""


def main() -> None:
    cfg = AppConfig()
    backend = cfg.translation_backend.strip().lower()
    if backend not in ("offline", "online", "both", "both_online_first"):
        backend = "offline"

    need_offline = backend in ("offline", "both", "both_online_first")
    need_online = backend in ("online", "both", "both_online_first")

    db_path = cfg.resolve_db_path()
    custom_terms_path = cfg.resolve_custom_terms_path()
    rx, ry, rw, rh = cfg.get_capture_region()
    region = CaptureRegion(
        x=rx,
        y=ry,
        width=rw,
        height=rh,
    )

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

    ct2_ok, ct2_err = _ct2_importable()
    ct2_path = cfg.resolve_offline_ct2_model_dir()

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

    offline_mt: OfflineCt2Translator | None = None
    if need_offline and ct2_ok and ct2_model_dir_looks_valid(ct2_path):
        offline_mt = OfflineCt2Translator(
            model_dir=ct2_path,
            tokenizer_hub_id=cfg.offline_ct2_tokenizer_hub_id,
            max_input_tokens=cfg.offline_max_input_tokens,
            low_memory_mode=cfg.low_memory_mode,
            unload_after_s=cfg.offline_unload_after_s,
            compute_type=cfg.offline_ct2_compute_type,
            device=cfg.offline_ct2_device,
            load_message_callback=overlay.set_text,
            hf_local_files_only=cfg.offline_hf_local_files_only,
        )

    online_mt: MachineTranslator | None = None
    if need_online:
        online_mt = MachineTranslator(
            source_lang=cfg.translation_source_lang,
            target_lang=cfg.translation_target_lang,
        )

    translate_service = TranslateService(
        backend=backend,
        offline=offline_mt,
        online=online_mt,
    )
    target_label = (cfg.translation_target_lang or "tr").strip().upper()

    permission_ok, permission_msg = ensure_screen_recording_permission()
    if permission_ok:
        if backend == "offline" and offline_mt is None:
            overlay.set_text(
                "Traduction hors ligne impossible.\n\n"
                "1) pip install ctranslate2 tokenizers huggingface_hub\n"
                "2) Convertir le modèle OPUS vers CT2, ex. :\n"
                "   ct2-transformers-converter --model Helsinki-NLP/opus-mt-ja-en \\\n"
                f"     --output_dir {ct2_path} --quantization int8\n"
                f"\nctranslate2: {ct2_err}\n"
                f"Dossier attendu: {ct2_path} (model.bin)\n\n"
                "Ou passe translation_backend à « online » / « both_online_first » "
                "pour n’utiliser que la traduction réseau."
            )
        elif backend == "both" and offline_mt is None:
            overlay.set_text(
                "Pas de moteur hors ligne (CT2).\n"
                "Traduction en ligne uniquement.\n\n"
                f"ctranslate2: {ct2_err}\n"
                f"Modèle CT2: {ct2_path}"
            )
        else:
            if offline_mt is not None and cfg.offline_preload_at_startup:
                if backend == "both_online_first":
                    overlay.set_text(
                        "FlyTranslate (réseau d’abord, repli CTranslate2).\n"
                        "Chargement du modèle hors ligne en arrière-plan.\n"
                        "Jouez un dialogue dans la zone de capture."
                    )
                else:
                    overlay.set_text(
                        "FlyTranslate (CTranslate2 hors ligne).\n"
                        "Chargement en arrière-plan.\n"
                        "Premier lancement : tokenizer Hub possible ; puis uniquement local si cache."
                    )
            else:
                overlay.set_text(
                    "FlyTranslate démarrage… en attente de texte.\n\n"
                    "Réglages → Confidentialité → Enregistrement de l’écran : activer FlyTranslate.\n"
                    "Vérifiez la zone de capture sur le dialogue."
                )
    else:
        overlay.set_text(permission_msg)
    overlay.show()

    if not permission_ok:
        app.exec()
        if dictionary is not None:
            dictionary.close()
        return

    if backend == "offline" and offline_mt is None:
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

    if offline_mt is not None and cfg.offline_preload_at_startup:

        def _preload_offline() -> None:
            offline_mt.warmup()
            if offline_mt.load_error is None:
                overlay.set_text(
                    "FlyTranslate prêt (CTranslate2 hors ligne).\n"
                    "En attente de japonais dans la zone de capture."
                )

        threading.Thread(target=_preload_offline, daemon=True).start()

    app.exec()

    if dictionary is not None:
        dictionary.close()


if __name__ == "__main__":
    main()
