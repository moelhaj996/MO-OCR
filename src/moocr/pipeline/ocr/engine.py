"""OCR engine with TrOCR (printed) and Qwen-VL (complex/handwritten) routing."""

from __future__ import annotations

from dataclasses import dataclass

from PIL import Image


@dataclass
class OCRResult:
    """Result from the OCR engine for a single image region."""

    text: str
    confidence: float
    model_used: str


class OCREngine:
    """
    Routes image regions to the appropriate OCR model:

    - TrOCR for clean printed text (fast, high accuracy)
    - Qwen-VL-Chat for complex layouts, mixed scripts, or low-quality scans
    """

    def __init__(
        self,
        trocr_model: str = "microsoft/trocr-base-printed",
        qwen_model: str = "Qwen/Qwen-VL-Chat",
        complexity_threshold: float = 0.5,
    ) -> None:
        self.trocr_model = trocr_model
        self.qwen_model = qwen_model
        self.complexity_threshold = complexity_threshold
        self._trocr_processor = None
        self._trocr_model_obj = None
        self._qwen_tokenizer = None
        self._qwen_model_obj = None

    def _load_trocr(self) -> bool:
        """Lazily load TrOCR."""
        if self._trocr_model_obj is not None:
            return True
        try:
            from transformers import TrOCRProcessor, VisionEncoderDecoderModel

            self._trocr_processor = TrOCRProcessor.from_pretrained(self.trocr_model)
            self._trocr_model_obj = VisionEncoderDecoderModel.from_pretrained(self.trocr_model)
            return True
        except Exception:
            return False

    def _load_qwen(self) -> bool:
        """Lazily load Qwen-VL."""
        if self._qwen_model_obj is not None:
            return True
        try:
            from transformers import AutoModelForCausalLM, AutoTokenizer

            self._qwen_tokenizer = AutoTokenizer.from_pretrained(
                self.qwen_model, trust_remote_code=True
            )
            self._qwen_model_obj = AutoModelForCausalLM.from_pretrained(
                self.qwen_model, trust_remote_code=True
            )
            return True
        except Exception:
            return False

    def _estimate_complexity(self, image: Image.Image) -> float:
        """
        Heuristic complexity score in [0, 1].

        Uses image entropy as a proxy for visual complexity.
        """
        try:
            import math

            gray = image.convert("L")
            histogram = gray.histogram()
            total = sum(histogram)
            if total == 0:
                return 0.0
            entropy = -sum(
                (count / total) * math.log2(count / total) for count in histogram if count > 0
            )
            # Normalise: typical text page entropy ~ 3-5 bits
            return float(min(entropy / 8.0, 1.0))
        except Exception:
            return 0.5

    def _run_trocr(self, image: Image.Image) -> OCRResult:
        """Run TrOCR inference."""
        try:
            import torch

            pixel_values = self._trocr_processor(  # type: ignore[misc,union-attr]
                images=image, return_tensors="pt"
            ).pixel_values
            with torch.no_grad():
                generated_ids = self._trocr_model_obj.generate(pixel_values)  # type: ignore[union-attr,attr-defined]
            text = self._trocr_processor.batch_decode(  # type: ignore[union-attr,attr-defined]
                generated_ids, skip_special_tokens=True
            )[0]
            # TrOCR doesn't expose token-level scores; estimate confidence via length
            confidence = min(len(text.strip()) / 50.0, 1.0) if text.strip() else 0.0
            return OCRResult(text=text.strip(), confidence=confidence, model_used="trocr")
        except Exception:
            return OCRResult(text="", confidence=0.0, model_used="trocr_error")

    def _run_qwen(self, image: Image.Image, critique_text: str | None = None) -> OCRResult:
        """Run Qwen-VL inference with optional critique prompt."""
        try:
            import tempfile

            import torch

            prompt = "Please extract all text from this document image accurately."
            if critique_text:
                prompt = (
                    f"The previous OCR extracted: '{critique_text}'. "
                    "Please correct any errors and re-extract all text accurately."
                )

            with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
                image.save(tmp.name)
                query = self._qwen_tokenizer.from_list_format(  # type: ignore[union-attr,attr-defined]
                    [
                        {"image": tmp.name},
                        {"text": prompt},
                    ]
                )

            with torch.no_grad():
                response, _ = self._qwen_model_obj.chat(  # type: ignore[union-attr,attr-defined]
                    self._qwen_tokenizer, query=query, history=None
                )

            text = response.strip() if response else ""
            confidence = min(len(text) / 100.0, 1.0) if text else 0.0
            return OCRResult(text=text, confidence=confidence, model_used="qwen-vl")
        except Exception:
            return OCRResult(text="", confidence=0.0, model_used="qwen_error")

    def run(self, image: Image.Image, force_qwen: bool = False) -> OCRResult:
        """
        Run OCR on a single image region.

        Automatically routes to TrOCR or Qwen-VL based on image complexity.
        """
        complexity = self._estimate_complexity(image)
        use_qwen = force_qwen or (complexity >= self.complexity_threshold)

        if use_qwen and self._load_qwen():
            return self._run_qwen(image)

        if self._load_trocr():
            return self._run_trocr(image)

        # Final fallback — return empty result
        return OCRResult(text="", confidence=0.0, model_used="none")

    def run_with_critique(self, image: Image.Image, original_text: str) -> OCRResult:
        """Re-run Qwen-VL with a critique prompt to correct the original text."""
        if self._load_qwen():
            return self._run_qwen(image, critique_text=original_text)
        return OCRResult(text=original_text, confidence=0.0, model_used="none")
