from __future__ import annotations

import json
import random
import re
from pathlib import Path
from typing import Any, Mapping, Sequence


DEFAULT_PROMPT_LIBRARY = Path(__file__).with_name("prompt_library.json")


_EFFECT_ORDER = {
    "noise": 0,
    "reverb": 1,
    "clip": 2,
    "lowpass": 3,
    "downsample": 4,
    "dynamic_eq": 5,
    "microphone": 6,
    "codec": 7,
    "packet_loss": 8,
}


_BUILTIN_EFFECT_BUCKETS = {
    "codec": {
        "primary": [
            "Remove {codec_label} compression artifacts and restore natural speech detail.",
            "Repair the codec-damaged voice and recover a clean wideband signal.",
        ],
        "alt": [
            "Clean up the compressed audio so the voice sounds natural again.",
            "Undo the low-bitrate codec damage while keeping the speaker clear.",
        ],
        "professional": [
            "Mitigate {codec_label} quantization and bandwidth artifacts while preserving intelligibility.",
            "Reconstruct speech detail lost during low-bitrate codec transmission.",
        ],
    },
    "packet_loss": {
        "primary": [
            "Fill in the {packet_loss_label} packet gaps and restore continuous speech.",
            "Repair the missing audio packets without changing the speaker or timing.",
        ],
        "alt": [
            "Recover the dropped parts so the sentence sounds complete again.",
            "Fix the transmission dropouts and keep the voice continuous.",
        ],
        "professional": [
            "Perform packet-loss concealment for {packet_loss_label} burst erasures while preserving phonetic content.",
            "Reconstruct speech segments removed by network packet loss with stable timbre.",
        ],
    },
    "microphone": {
        "primary": [
            "Correct the {microphone_label} microphone coloration and restore a natural voice.",
            "Repair the low-quality microphone sound and recover clear speech detail.",
        ],
        "alt": [
            "Make this cheap-microphone recording sound clean and balanced.",
            "Undo the muffled microphone tone while keeping the speaker natural.",
        ],
        "professional": [
            "Compensate for {microphone_label} capture response and mild nonlinear distortion.",
            "Restore wideband speech from a bandwidth-limited colored microphone recording.",
        ],
    },
}


class _FormatContext(dict):
    def __missing__(self, key: str) -> str:
        return ""


class DegradationPromptSampler:
    """Sample restoration prompts from online degradation metadata.

    The sampler supports two library formats:
    - legacy: {"noise": ["Remove noise ..."]}
    - structured: {"buckets": {"noise": {"primary": [...], "alt": [...], ...}}}

    Structured libraries can carry primary, alt, and professional prompt styles.
    Prompts may contain placeholders such as ``{noise_label}`` and
    ``{rir_label}``; these are filled from ``degrade_info`` paths when possible.
    """

    def __init__(
        self,
        library_path: str | Path = DEFAULT_PROMPT_LIBRARY,
        prompt_dropout: float = 0.1,
        generic_prob: float = 0.1,
        alt_prompt_prob: float = 0.2,
        professional_prompt_prob: float = 0.2,
        scene_prompt_prob: float = 0.7,
    ) -> None:
        self.library_path = Path(library_path)
        self.prompt_dropout = float(prompt_dropout)
        self.generic_prob = float(generic_prob)
        self.alt_prompt_prob = float(alt_prompt_prob)
        self.professional_prompt_prob = float(professional_prompt_prob)
        self.scene_prompt_prob = float(scene_prompt_prob)

        if self.prompt_dropout < 0 or self.generic_prob < 0:
            raise ValueError("prompt_dropout and generic_prob must be non-negative")
        if self.alt_prompt_prob < 0 or self.professional_prompt_prob < 0:
            raise ValueError("alt/professional prompt probabilities must be non-negative")
        if self.alt_prompt_prob + self.professional_prompt_prob > 1:
            raise ValueError("alt_prompt_prob + professional_prompt_prob must be <= 1")

        with self.library_path.open("r", encoding="utf-8") as f:
            raw = json.load(f)

        self.library, self.scene_aliases = self._normalize_library(raw)
        for key, bucket in _BUILTIN_EFFECT_BUCKETS.items():
            self.library.setdefault(key, bucket)
        self._gtu_record_cache: dict[Path, list[dict[str, str]]] = {}
        if "generic" not in self.library:
            raise ValueError(f"Prompt library must contain a generic bucket: {self.library_path}")

    def sample(self, degrade_info: Mapping[str, Any] | None, return_metadata: bool = False):
        if random.random() < self.prompt_dropout:
            if return_metadata:
                return {"prompt": "", "prompt_style": "dropout", "prompt_key": "dropout"}
            return ""

        key = self._select_key(degrade_info)
        style = self._select_style()
        context = self._extract_context(degrade_info)
        prompt = self._format_prompt(self._choice(key, style, context), context)

        if return_metadata:
            return {
                "prompt": prompt,
                "prompt_style": style,
                "prompt_key": key,
                "prompt_context": context,
            }
        return prompt

    def _select_key(self, degrade_info: Mapping[str, Any] | None) -> str:
        if degrade_info is None:
            return "generic"

        applied = self._normalize_applied(degrade_info.get("applied", []))
        if not applied:
            return "none" if "none" in self.library else "generic"

        if random.random() < self.generic_prob:
            return "generic"

        key = "+".join(applied)
        if key in self.library:
            return key

        if len(applied) >= 2 and "multi" in self.library:
            return "multi"

        available = [name for name in applied if name in self.library]
        if available:
            return random.choice(available)

        return "generic"

    def _choice(self, key: str, style: str, context: Mapping[str, Any] | None = None) -> str:
        bucket = self.library.get(key) or self.library["generic"]
        prompts = bucket.get(style) or bucket.get("primary") or bucket.get("alt") or bucket.get("professional")
        if not prompts:
            prompts = self.library["generic"].get("primary") or next(iter(self.library["generic"].values()))

        context = context or {}
        scene_prompts = self._scene_filtered_prompts(key, prompts, context)
        if scene_prompts:
            prompts = scene_prompts
        return random.choice(prompts)

    def _scene_filtered_prompts(self, key: str, prompts: Sequence[str], context: Mapping[str, Any]) -> list[str]:
        marker_groups = []
        if "noise" in key and context.get("noise_label") not in (None, "", "noisy"):
            marker_groups.append(["{noise_label}", "{noise_source}"])
        if "reverb" in key and context.get("rir_label") not in (None, "", "room"):
            marker_groups.append(["{rir_label}", "{reverb_space}"])
        if not marker_groups:
            return []
        return [
            prompt
            for prompt in prompts
            if all(any(marker in prompt for marker in group) for group in marker_groups)
        ]

    def _select_style(self) -> str:
        value = random.random()
        if value < self.professional_prompt_prob:
            return "professional"
        if value < self.professional_prompt_prob + self.alt_prompt_prob:
            return "alt"
        return "primary"

    def _format_prompt(self, prompt: str, context: Mapping[str, Any]) -> str:
        return prompt.format_map(_FormatContext(context)).replace("  ", " ").strip()

    def _normalize_applied(self, applied: Any) -> list[str]:
        if isinstance(applied, str):
            applied = [applied]
        if not isinstance(applied, Sequence):
            return []

        normalized = []
        for item in applied:
            name = str(item).strip().lower().replace("-", "_")
            if name in _EFFECT_ORDER and name not in normalized:
                normalized.append(name)
        return sorted(normalized, key=lambda name: _EFFECT_ORDER[name])

    def _join_phrases(self, phrases: Sequence[str]) -> str:
        phrases = [phrase for phrase in phrases if phrase]
        if not phrases:
            return "multiple degradations"
        if len(phrases) == 1:
            return phrases[0]
        if len(phrases) == 2:
            return f"{phrases[0]} and {phrases[1]}"
        return f"{', '.join(phrases[:-1])}, and {phrases[-1]}"

    def _describe_applied(self, applied: Sequence[str], context: Mapping[str, str]) -> str:
        descriptions = {
            "noise": context.get("noise_source", "background noise"),
            "reverb": f"{context.get('reverb_space', 'room')} reverberation",
            "clip": f"{context.get('clip_label', 'clipped')} distortion",
            "lowpass": f"{context.get('lowpass_label', 'muffled')} tone",
            "downsample": f"{context.get('downsample_label', 'low-resolution')} artifacts",
            "dynamic_eq": f"{context.get('eq_label', 'unevenly colored')} frequency balance",
            "codec": f"{context.get('codec_label', 'low-bitrate')} codec artifacts",
            "packet_loss": f"{context.get('packet_loss_label', 'intermittent')} packet loss",
            "microphone": f"{context.get('microphone_label', 'low-quality')} microphone coloration",
        }
        return self._join_phrases([descriptions[name] for name in applied if name in descriptions])

    def _extract_context(self, degrade_info: Mapping[str, Any] | None) -> dict[str, str]:
        context = {
            "noise_label": "noisy",
            "noise_source": "background noise",
            "rir_label": "room",
            "reverb_space": "room",
            "lowpass_label": "muffled",
            "downsample_label": "low-resolution",
            "clip_label": "clipped",
            "eq_label": "unevenly colored",
            "codec_label": "low-bitrate",
            "packet_loss_label": "intermittent",
            "microphone_label": "low-quality",
            "multi_effects": "multiple degradations",
        }
        if not degrade_info:
            return context

        use_scene = random.random() < self.scene_prompt_prob
        if use_scene:
            noise_path = degrade_info.get("noise_path")
            if noise_path:
                label = self._label_from_path(str(noise_path), self.scene_aliases.get("noise_scenes", {}))
                if label:
                    context["noise_label"] = label
                    context["noise_source"] = f"{label} noise"

            rir_path = degrade_info.get("rir_path")
            if rir_path:
                gtu_label = self._gtu_rir_label_from_path(str(rir_path))
                label = gtu_label or self._label_from_path(str(rir_path), self.scene_aliases.get("rir_scenes", {}))
                if label:
                    context["rir_label"] = label
                    context["reverb_space"] = label

        cutoff = degrade_info.get("lowpass_cutoff")
        if isinstance(cutoff, (int, float)):
            if cutoff <= 4000:
                context["lowpass_label"] = "heavily muffled"
            elif cutoff <= 8000:
                context["lowpass_label"] = "bandwidth-limited"
            else:
                context["lowpass_label"] = "slightly dulled"

        downsample_rate = degrade_info.get("downsample_rate")
        if isinstance(downsample_rate, (int, float)):
            if downsample_rate <= 4000:
                context["downsample_label"] = "telephone-like"
            elif downsample_rate <= 12000:
                context["downsample_label"] = "narrowband"
            else:
                context["downsample_label"] = "low-resolution"

        clip_bound = degrade_info.get("clip_bound")
        if isinstance(clip_bound, (int, float)):
            context["clip_label"] = "strongly clipped" if clip_bound <= 0.2 else "clipped"

        codec_profile = str(degrade_info.get("codec_profile", ""))
        if codec_profile:
            context["codec_label"] = codec_profile.replace("_", " ")

        packet_loss_rate = degrade_info.get("packet_loss_rate")
        if isinstance(packet_loss_rate, (int, float)):
            if packet_loss_rate >= 0.15:
                context["packet_loss_label"] = "heavy burst"
            elif packet_loss_rate >= 0.07:
                context["packet_loss_label"] = "moderate burst"
            else:
                context["packet_loss_label"] = "light intermittent"

        microphone_lowpass = degrade_info.get("microphone_lowpass_hz")
        if isinstance(microphone_lowpass, (int, float)):
            if microphone_lowpass <= 5000:
                context["microphone_label"] = "narrowband low-quality"
            elif microphone_lowpass <= 8000:
                context["microphone_label"] = "muffled consumer"
            else:
                context["microphone_label"] = "colored consumer"

        applied = self._normalize_applied(degrade_info.get("applied", []))
        context["multi_effects"] = self._describe_applied(applied, context)

        return context

    def _label_from_path(self, path: str, aliases: Mapping[str, Any]) -> str | None:
        path_upper = path.upper()
        matches: list[tuple[int, str]] = []
        for key, value in aliases.items():
            if key.upper() not in path_upper:
                continue
            if isinstance(value, str):
                label = value
            elif isinstance(value, Sequence) and value:
                label = str(random.choice(list(value)))
            else:
                continue
            matches.append((len(key), label))
        if not matches:
            return None
        return sorted(matches, reverse=True)[0][1]

    def _gtu_rir_label_from_path(self, path: str) -> str | None:
        if "rirData_" not in path:
            return None
        match = re.search(r"rirData_(\d+)\.wav", path)
        if not match:
            return None
        record_index = int(match.group(1))
        all_records_path = self._find_parent_file(Path(path), "all_records.txt")
        if all_records_path is None:
            return None
        records = self._load_gtu_records(all_records_path)
        if record_index < 0 or record_index >= len(records):
            return None
        return self._classify_rir_record(records[record_index])

    def _find_parent_file(self, path: Path, filename: str) -> Path | None:
        for parent in [path.parent, *path.parents]:
            candidate = parent / filename
            if candidate.exists():
                return candidate
        return None

    def _load_gtu_records(self, path: Path) -> list[dict[str, str]]:
        path = path.resolve()
        cached = self._gtu_record_cache.get(path)
        if cached is not None:
            return cached

        records = []
        for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            record = {}
            for token in line.split():
                if "=" not in token:
                    continue
                key, value = token.split("=", 1)
                record[key] = value
            if record:
                records.append(record)
        self._gtu_record_cache[path] = records
        return records

    def _classify_rir_record(self, record: Mapping[str, str]) -> str | None:
        try:
            rt60 = float(record.get("rt60", "0"))
        except ValueError:
            rt60 = 0.0

        try:
            depth = float(record.get("roomDepth", "0"))
            width = float(record.get("roomWidth", "0"))
            height = float(record.get("roomHeight", "0"))
            volume = depth * width * height
        except ValueError:
            volume = 0.0

        if volume >= 160:
            size = "large"
        elif volume >= 80:
            size = "medium-sized"
        elif volume > 0:
            size = "small"
        else:
            size = "measured"

        if rt60 >= 1.2:
            tail = "live-like reverberant"
        elif rt60 >= 0.8:
            tail = "reverberant"
        elif rt60 >= 0.45:
            tail = "moderately reverberant"
        elif rt60 > 0:
            tail = "short-reverb"
        else:
            tail = "measured"

        return f"{size} {tail} room"

    def _normalize_library(self, raw: Any) -> tuple[dict[str, dict[str, list[str]]], dict[str, Any]]:
        scene_aliases: dict[str, Any] = {}
        if isinstance(raw, Mapping) and "buckets" in raw:
            scene_aliases = dict(raw.get("scene_aliases", {}))
            raw_buckets = raw["buckets"]
        else:
            raw_buckets = raw

        if not isinstance(raw_buckets, Mapping):
            raise ValueError(f"Invalid prompt library format: {self.library_path}")

        library: dict[str, dict[str, list[str]]] = {}
        for key, value in raw_buckets.items():
            if isinstance(value, list):
                library[str(key)] = {"primary": [str(item) for item in value]}
                continue
            if isinstance(value, Mapping):
                styles = {}
                for style, prompts in value.items():
                    if isinstance(prompts, list):
                        styles[str(style)] = [str(item) for item in prompts]
                if styles:
                    library[str(key)] = styles
        return library, scene_aliases
