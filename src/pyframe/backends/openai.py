from __future__ import annotations

import base64
import io
import os

from ..errors import BackendUnavailableError
from ..results import Label
from .base import Backend


class OpenAIBackend(Backend):
    name = "openai"
    cost_per_image = 0.0
    default_min_confidence = 0.5
    _default_direct_min_confidence = default_min_confidence

    def __init__(self):
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise BackendUnavailableError(
                "openai", "pip install 'pyframe-gif-video-image-moderation[openai]'"
            ) from exc

        api_key = os.environ.get("OPENAI_API_KEY", "").strip()
        if not api_key:
            raise ValueError("Set OPENAI_API_KEY to use the 'openai' backend.")
        self._client = OpenAI(api_key=api_key, timeout=15.0, max_retries=0)

    def _score(self, image):
        buffer = io.BytesIO()
        image.convert("RGB").save(buffer, format="JPEG")
        if buffer.tell() > 20_000_000:
            raise ValueError("The encoded image exceeds OpenAI's 20 MB moderation limit.")
        encoded = base64.b64encode(buffer.getvalue()).decode("ascii")

        response = self._invoke(
            self._client.moderations.create,
            model="omni-moderation-latest",
            input=[{"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{encoded}"}}],
        ).to_dict()
        results = response.get("results")
        if not isinstance(results, list) or len(results) != 1:
            raise ValueError("OpenAI did not return a single moderation result for the image.")

        result = results[0]
        scores = result["category_scores"]
        labels = [
            Label(name=name, confidence=scores[name])
            for name, input_types in result["category_applied_input_types"].items()
            if "image" in input_types
        ]
        if not labels or any(not 0.0 <= label.confidence <= 1.0 for label in labels):
            raise ValueError("OpenAI did not return valid image moderation scores.")

        return max(label.confidence for label in labels), labels, response
