# multilingual_translator.py
import logging
from langdetect import detect, DetectorFactory
from transformers import MBart50TokenizerFast, MBartForConditionalGeneration
import torch

DetectorFactory.seed = 0
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class Translator:
    def __init__(self, model_name: str = "facebook/mbart-large-50-many-to-many-mmt"):
        self.model_name = model_name
        self.tokenizer = None
        self.model = None
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # mapping for common language codes -> mBART codes
        self.lang_map = {
            "en": "en_XX",
            "fr": "fr_XX",
            "es": "es_XX",
            "pt": "pt_XX",
            "it": "it_IT",
            "nl": "nl_XX",
            "ru": "ru_RU",
            "zh-cn": "zh_CN",
            "zh": "zh_CN",
            "zh-tw": "zh_TW",
            "ja": "ja_XX",
            "ko": "ko_KR",
            "ar": "ar_AR",
            "vi": "vi_VN",
            "tr": "tr_TR",
            "de": "de_DE",
            "pl": "pl_PL",
            "sv": "sv_SE",
            "no": "no_NO",
            "fi": "fi_FI",
            "hi": "hi_IN",
            "bn": "bn_BD",
        }

    def load(self):
        """Load tokenizer and model once."""
        if self.tokenizer and self.model:
            return
        logger.info("Loading tokenizer and model (%s). This may take a few minutes...", self.model_name)
        self.tokenizer = MBart50TokenizerFast.from_pretrained(self.model_name)
        self.model = MBartForConditionalGeneration.from_pretrained(self.model_name).to(self.device)
        logger.info("Model loaded and moved to %s", self.device)

    def detect_language(self, text: str) -> str:
        """Return short code like 'en', 'ja' or 'unknown'."""
        if not text or not text.strip():
            return "unknown"
        try:
            return detect(text)
        except Exception:
            return "unknown"

    def _map_to_mbart(self, lang_code: str) -> str:
        """Map detected lang code to a tokenizer.lang_code (mBART)."""
        if not lang_code:
            return "en_XX"
        lc = lang_code.lower()
        if lc in self.lang_map:
            return self.lang_map[lc]
        # heuristics: two-letter -> _XX variant if available
        if len(lc) == 2:
            candidate = f"{lc}_XX"
            if self.tokenizer and candidate in self.tokenizer.lang_code_to_id:
                return candidate
        # zh fallback
        if lc.startswith("zh"):
            return "zh_CN"
        return "en_XX"

    def translate_to_english(
        self,
        text: str,
        src_lang_hint: str = None,
        quality: str = "high",
        max_input_length: int = 1024
    ) -> tuple:
        """
        Translate `text` to English. Returns (detected_lang_code, translated_text).

        quality: "fast" or "high"
        - fast -> fewer beams, shorter max_length (faster)
        - high -> more beams, longer max_length (better quality)
        """
        if not text or not text.strip():
            return ("unknown", "")

        if not self.model or not self.tokenizer:
            raise RuntimeError("Model not loaded. Call load() before translating.")

        # detect language (or use hint)
        detected = src_lang_hint.lower() if src_lang_hint else self.detect_language(text)
        mbart_src = self._map_to_mbart(detected)

        # configure generation parameters
        if quality == "fast":
            num_beams = 2
            max_gen_length = 256
        else:
            # high quality defaults
            num_beams = 5
            max_gen_length = 512

        # prepare tokenizer and inputs (truncate long inputs)
        self.tokenizer.src_lang = mbart_src
        inputs = self.tokenizer(
            text, return_tensors="pt", truncation=True, max_length=max_input_length
        )
        # move to device
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        forced_bos_token_id = self.tokenizer.lang_code_to_id.get("en_XX", None)

        gen_kwargs = dict(
            forced_bos_token_id=forced_bos_token_id,
            num_beams=num_beams,
            max_length=max_gen_length,
            early_stopping=True,
            length_penalty=1.0,
            no_repeat_ngram_size=3
        )

        generated = self.model.generate(**inputs, **gen_kwargs)
        translated = self.tokenizer.batch_decode(generated, skip_special_tokens=True)[0]
        return (detected, translated)

    def generate_reply(self, translated_text: str) -> str:
        """Simple rule-based reply generator (kept for compatibility)."""
        if not translated_text or not translated_text.strip():
            return "Thanks — could you provide more details?"
        t = translated_text.lower()
        if any(word in t for word in ["refund", "return", "money back"]):
            return "I’m sorry for the trouble. Please share your order/reference number."
        if any(word in t for word in ["not working", "broken", "error", "issue", "problem"]):
            return "Sorry to hear that; please share the device/model and steps to reproduce."
        if "thank" in t:
            return "You're welcome!"
        return "Thank you for contacting us. How can I help further?"


# singleton instance
translator = Translator()
