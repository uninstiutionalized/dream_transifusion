"""Prompt sampling for the auxiliary ASR task."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Mapping


DEFAULT_ASR_PROMPT_LIBRARY = Path(__file__).with_name("asr_prompt_library.json")


class ASRPromptSampler:
    """Compose a transcription instruction with an explicit output format."""

    def __init__(
        self,
        library_path: str | Path = DEFAULT_ASR_PROMPT_LIBRARY,
        language_prompt_probability: float = 0.5,
    ) -> None:
        self.library_path = Path(library_path).expanduser()
        self.language_prompt_probability = float(language_prompt_probability)
        if not 0.0 <= self.language_prompt_probability <= 1.0:
            raise ValueError("language_prompt_probability must be in [0, 1]")
        with self.library_path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        if not isinstance(payload, dict):
            raise ValueError(f"ASR prompt library must be a JSON object: {self.library_path}")
        self.generic_tasks = self._string_list(payload, "task_generic")
        self.language_tasks = self._string_list(payload, "task_language")
        formats = payload.get("formats")
        if not isinstance(formats, dict):
            raise ValueError(f"ASR prompt library missing formats: {self.library_path}")
        self.formats = {
            str(key): self._string_list(formats, str(key))
            for key in ("plain", "written", "written_upper")
        }
        raw_languages = payload.get("languages") or {}
        if not isinstance(raw_languages, dict):
            raise ValueError("ASR prompt library languages must be an object")
        self.languages = {str(key).lower(): str(value) for key, value in raw_languages.items()}

    @staticmethod
    def _string_list(mapping: Mapping[str, Any], key: str) -> list[str]:
        value = mapping.get(key)
        if not isinstance(value, list) or not value or not all(isinstance(item, str) and item for item in value):
            raise ValueError(f"ASR prompt library key {key!r} must be a non-empty string list")
        return list(value)

    def sample(
        self,
        *,
        language: str,
        transcript_style: str,
        written_case: str = "standard",
        return_metadata: bool = False,
    ) -> str | dict[str, str]:
        language_key = str(language).lower()
        language_base = language_key.split("-", 1)[0]
        language_name = self.languages.get(language_key) or self.languages.get(language_base)
        use_language = language_name is not None and random.random() < self.language_prompt_probability
        if use_language:
            task = random.choice(self.language_tasks).format(language_name=language_name)
            task_style = "language"
        else:
            task = random.choice(self.generic_tasks)
            task_style = "generic"

        if transcript_style == "plain":
            format_key = "plain"
        elif transcript_style == "written" and written_case == "upper":
            format_key = "written_upper"
        elif transcript_style == "written":
            format_key = "written"
        else:
            raise ValueError(f"Unsupported transcript style: {transcript_style!r}")
        format_instruction = random.choice(self.formats[format_key])
        prompt = f"{task.rstrip()} {format_instruction.lstrip()}"
        if return_metadata:
            return {
                "prompt": prompt,
                "prompt_task_style": task_style,
                "prompt_format": format_key,
            }
        return prompt
