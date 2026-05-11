from __future__ import annotations

"""
Traduction hors ligne via CTranslate2 (pas de PyTorch).

Le dossier doit contenir model.bin (conversion HF → CT2). Le tokenizer est préféré
dans ce même dossier (tokenizer.json, copié par ct2-transformers-converter) ;
sinon téléchargement du seul tokenizer.json depuis le Hub (Hugging Face).

  pip install ctranslate2 tokenizers huggingface_hub
  ct2-transformers-converter --model Helsinki-NLP/opus-mt-ja-en \\
    --output_dir models/opus-mt-ja-en-ct2 --quantization int8
"""

from collections.abc import Callable
import gc
import threading
import time
from pathlib import Path
from typing import Any


def ct2_model_dir_looks_valid(model_dir: Path) -> bool:
    if not model_dir.is_dir():
        return False
    return (model_dir / "model.bin").is_file()


class OfflineCt2Translator:
    """Inférence CT2 + tokenizer Hugging Face au format tokenizers (sans PyTorch)."""

    def __init__(
        self,
        model_dir: Path,
        *,
        tokenizer_hub_id: str = "Helsinki-NLP/opus-mt-ja-en",
        max_input_tokens: int = 192,
        low_memory_mode: bool = True,
        unload_after_s: int = 90,
        compute_type: str = "auto",
        device: str = "auto",
        load_message_callback: Callable[[str], None] | None = None,
        hf_local_files_only: bool = False,
    ):
        self.model_dir = Path(model_dir).resolve()
        self.tokenizer_hub_id = (tokenizer_hub_id or "Helsinki-NLP/opus-mt-ja-en").strip()
        self.max_input_tokens = max(32, int(max_input_tokens))
        self.low_memory_mode = low_memory_mode
        self.unload_after_s = unload_after_s
        self.compute_type = (compute_type or "auto").strip().lower()
        self.device = (device or "auto").strip().lower()
        self._load_message_callback = load_message_callback
        self.hf_local_files_only = hf_local_files_only

        self._translator = None
        self._tokenizer = None
        self._load_error: str | None = None
        self._lock = threading.Lock()
        self._last_used_ts = 0.0

    @property
    def load_error(self) -> str | None:
        return self._load_error

    def warmup(self) -> None:
        self._ensure_loaded()

    def _emit(self, msg: str) -> None:
        cb = self._load_message_callback
        if cb is not None:
            try:
                cb(msg)
            except Exception:
                pass

    def _load_hf_tokenizer(self) -> tuple[Any | None, str | None]:
        try:
            from tokenizers import Tokenizer
        except Exception as exc:
            return None, f"tokenizers non disponible: {exc}"

        local = self.model_dir / "tokenizer.json"
        if local.is_file():
            try:
                return Tokenizer.from_file(str(local)), None
            except Exception as exc:
                return None, str(exc)

        if self.hf_local_files_only:
            return None, (
                f"Pas de tokenizer.json dans {self.model_dir} "
                "et offline_hf_local_files_only=True"
            )

        try:
            from huggingface_hub import hf_hub_download
        except Exception as exc:
            return None, f"huggingface_hub non disponible: {exc}"

        try:
            path = hf_hub_download(
                repo_id=self.tokenizer_hub_id,
                filename="tokenizer.json",
                local_files_only=self.hf_local_files_only,
            )
            return Tokenizer.from_file(path), None
        except Exception as exc:
            return None, f"téléchargement tokenizer Hub: {exc}"

    def _pick_device_and_compute(self) -> tuple[str, str]:
        import ctranslate2

        dev = self.device
        if dev == "auto":
            count_fn = getattr(ctranslate2, "get_cuda_device_count", None)
            n = count_fn() if callable(count_fn) else 0
            dev = "cuda" if n > 0 else "cpu"

        ct = self.compute_type
        if ct == "auto":
            ct = "int8" if dev == "cpu" else "default"

        return dev, ct

    def _ensure_loaded(self) -> None:
        if self._load_error is not None:
            return
        if self._translator is not None:
            return
        try:
            import ctranslate2
        except Exception as exc:
            with self._lock:
                self._load_error = f"ctranslate2 manquant: {exc}"
            return

        if not ct2_model_dir_looks_valid(self.model_dir):
            with self._lock:
                self._load_error = (
                    f"Dossier CTranslate2 invalide (model.bin absent): {self.model_dir}"
                )
            return

        with self._lock:
            if self._load_error is not None:
                return
            if self._translator is not None:
                return

            tok, terr = self._load_hf_tokenizer()
            if terr or tok is None:
                self._load_error = terr or "tokenizer indisponible"
                self._emit(f"Erreur tokenizer hors ligne:\n{self._load_error}")
                return

            self._emit(
                "Chargement modèle CTranslate2 (hors ligne, pas PyTorch)…\n"
                f"{self.model_dir}"
            )
            try:
                device, compute_type = self._pick_device_and_compute()
                inter_threads = 1 if self.low_memory_mode else 2
                intra_threads = 1 if self.low_memory_mode else 0
                self._translator = ctranslate2.Translator(
                    str(self.model_dir),
                    device=device,
                    compute_type=compute_type,
                    inter_threads=inter_threads,
                    intra_threads=intra_threads,
                )
                self._tokenizer = tok
                self._tokenizer.enable_truncation(max_length=self.max_input_tokens)
            except Exception as exc:
                self._load_error = f"Échec chargement CT2: {exc}"
                self._translator = None
                self._tokenizer = None
                self._emit(f"Erreur CT2:\n{self._load_error}")

    def maybe_unload(self) -> None:
        if self._translator is None:
            return
        if self.unload_after_s <= 0:
            return
        if (time.time() - self._last_used_ts) < self.unload_after_s:
            return
        with self._lock:
            self._translator = None
            self._tokenizer = None
        gc.collect()

    def _decode_target_tokens(self, tokens: list[str]) -> str:
        assert self._tokenizer is not None
        ids: list[int] = []
        for t in tokens:
            i = self._tokenizer.token_to_id(t)
            if i is not None:
                ids.append(i)
        return self._tokenizer.decode(ids, skip_special_tokens=True)

    def translate(self, text: str) -> tuple[str | None, str]:
        text = text.strip()
        if not text:
            return "", ""

        self._ensure_loaded()
        if self._load_error:
            return None, self._load_error
        if self._tokenizer is None or self._translator is None:
            return None, "CTranslate2 non initialisé"

        try:
            enc = self._tokenizer.encode(text)
            source_tokens = list(enc.tokens)

            results = self._translator.translate_batch([source_tokens])
            if not results:
                return None, "résultat CT2 vide"
            tr = results[0]
            hyps = getattr(tr, "hypotheses", None)
            if not hyps:
                return None, "pas d’hypothèse"
            target_tokens = hyps[0]
            out = self._decode_target_tokens(target_tokens)
        except Exception as exc:
            return None, str(exc)

        self._last_used_ts = time.time()
        return (out.strip() if out else ""), ""
