from __future__ import annotations

import unicodedata

from PIL import Image, ImageEnhance, ImageFilter, ImageOps

try:
    from ocrmac import ocrmac
except Exception:  # pragma: no cover
    ocrmac = None


class OcrEngine:
    def __init__(
        self,
        language: str = "ja-JP",
        recognition_level: str = "accurate",
        font_boost: bool = False,
    ):
        self.language = language
        self.recognition_level = recognition_level
        self.font_boost = font_boost

    def extract_text(self, image: Image.Image) -> str:
        if ocrmac is None:
            return ""

        # ocrmac accepts a filesystem path or a PIL.Image object.
        pil_image = image.convert("RGB")
        annotations = self._recognize_with_fallbacks(pil_image)
        if self.font_boost and not self._annotations_meaningful(annotations):
            boosted = self._font_boost_preprocess(pil_image)
            boosted_ann = self._recognize_with_fallbacks(boosted)
            if self._annotations_meaningful(boosted_ann):
                annotations = boosted_ann

        lines = [item[0] for item in annotations if item and item[0].strip()]
        text = " ".join(lines)
        return self._normalize(text)

    def _recognize_with_fallbacks(self, pil_image: Image.Image):
        # 1) Config utilisateur
        try:
            return ocrmac.OCR(
                pil_image,
                recognition_level=self.recognition_level,
                language_preference=[self.language],
            ).recognize()
        except ValueError:
            pass

        # 2) Fallback: same recognition level, forced ja-JP
        try:
            return ocrmac.OCR(
                pil_image,
                recognition_level=self.recognition_level,
                language_preference=["ja-JP"],
            ).recognize()
        except ValueError:
            pass

        # 3) Last resort: accurate + ja-JP (stable for Japanese even if user chose "fast")
        try:
            return ocrmac.OCR(
                pil_image,
                recognition_level="accurate",
                language_preference=["ja-JP"],
            ).recognize()
        except ValueError:
            pass

        return ocrmac.OCR(
            pil_image,
            recognition_level="accurate",
        ).recognize()

    @staticmethod
    def _normalize(text: str) -> str:
        normalized = unicodedata.normalize("NFKC", text)
        return " ".join(normalized.split())

    @staticmethod
    def _font_boost_preprocess(image: Image.Image) -> Image.Image:
        """
        Light OCR preprocessing for JRPG fonts:
        - 2x upscale
        - contrast / brightness
        - sharpen
        """
        gray = ImageOps.grayscale(image)
        upscaled = gray.resize(
            (max(1, gray.width * 2), max(1, gray.height * 2)),
            Image.Resampling.LANCZOS,
        )
        contrasted = ImageEnhance.Contrast(upscaled).enhance(1.8)
        brightened = ImageEnhance.Brightness(contrasted).enhance(1.08)
        sharpened = brightened.filter(ImageFilter.SHARPEN)
        return sharpened.convert("RGB")

    @staticmethod
    def _annotations_meaningful(annotations) -> bool:
        if not annotations:
            return False
        for item in annotations:
            if item and item[0] and item[0].strip():
                return True
        return False

