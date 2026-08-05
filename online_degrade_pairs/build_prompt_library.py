from __future__ import annotations

import argparse
import json
from itertools import product
from pathlib import Path


DEFAULT_OUTPUT = Path(__file__).with_name("prompt_library.json")

EFFECT_ORDER = [
    "noise",
    "reverb",
    "clip",
    "lowpass",
    "downsample",
    "dynamic_eq",
    "codec",
    "packet_loss",
    "microphone",
]
SINGLE_EFFECTS = set(EFFECT_ORDER)
COMBO_KEYS = [
    "noise+reverb",
    "noise+clip",
    "noise+lowpass",
    "noise+downsample",
    "noise+dynamic_eq",
    "reverb+clip",
    "reverb+lowpass",
    "reverb+downsample",
    "reverb+dynamic_eq",
    "clip+lowpass",
    "clip+downsample",
    "clip+dynamic_eq",
    "lowpass+downsample",
    "lowpass+dynamic_eq",
    "downsample+dynamic_eq",
]
ALL_BUCKETS = ["generic", "none", *EFFECT_ORDER, *COMBO_KEYS, "multi"]

PRIMARY_MIN = 180
ALT_MIN = 900
PROFESSIONAL_MIN = 240

SCENE_ALIASES = {
    "noise_scenes": {
        "DLIVING": ["living-room", "home interior", "domestic room"],
        "DKITCHEN": ["kitchen", "dish and appliance", "domestic kitchen"],
        "DWASHING": ["washing-machine", "laundry", "washer"],
        "NFIELD": ["open-field", "outdoor field", "windy field"],
        "NPARK": ["park", "outdoor park", "public park"],
        "NRIVER": ["river", "running-water", "stream"],
        "PRESTO": ["restaurant", "busy restaurant", "dining-room"],
        "PCAFETER": ["cafeteria", "canteen", "crowded cafeteria"],
        "SCAFE": ["street-cafe", "outdoor cafe", "cafe terrace"],
        "SPSQUARE": ["public-square", "crowd", "open public square"],
        "STRAFFIC": ["street-traffic", "road", "urban traffic"],
        "TBUS": ["bus", "vehicle cabin", "bus interior"],
        "TCAR": ["car", "car cabin", "driving"],
        "TMETRO": ["metro", "subway", "train carriage"],
        "PSTATION": ["train-station", "station concourse", "platform"],
        "OMEETING": ["meeting-room", "office meeting", "group conversation"],
        "OHALLWAY": ["hallway", "corridor", "building hallway"],
        "OOFFICE": ["office", "workspace", "office room"],
        "DESED": ["sound-event", "environmental event", "foreground event"],
    },
    "rir_scenes": {
        "GTU-RIR": ["measured room", "indoor room", "room impulse response"],
        "RIR_44K": ["recorded room", "measured acoustic space", "room reverb"],
        "C4DM": ["large venue", "live-like space", "concert-space"],
        "MIRACLE": ["reflective lab", "measured array space", "controlled room"],
        "SOUNDCAM": ["living-room or conference-room", "real room", "conference-room"],
        "BUT": ["office-like room", "meeting room", "measured room"],
        "MIT": ["natural room", "real-world space", "distinct place"],
        "AACHEN": ["church or office room", "binaural room", "real acoustic space"],
        "OPENAIR": ["large acoustic venue", "live acoustic space", "open-air library space"],
    },
}

EFFECT_TARGETS = {
    "noise": [
        "{noise_source}",
        "the {noise_label} background",
        "unwanted ambience",
        "background interference",
        "non-speech noise",
        "environmental noise",
        "steady noise behind the voice",
        "foreground noise around the voice",
        "the noisy layer",
        "the intrusive background",
    ],
    "reverb": [
        "{rir_label} reverberation",
        "room echo",
        "late reflections",
        "the distant room sound",
        "the echo tail",
        "excessive ambience",
        "the reverberant smear",
        "the roomy coloration",
        "the live-room feel",
        "the hollow space around the voice",
    ],
    "clip": [
        "{clip_label} distortion",
        "clipping artifacts",
        "flattened peaks",
        "harsh overload distortion",
        "crackly clipped edges",
        "peak distortion",
        "digital clipping",
        "the distorted transients",
        "the brittle overload sound",
        "the saturated speech edges",
    ],
    "lowpass": [
        "{lowpass_label} tone",
        "muffled bandwidth loss",
        "missing high-frequency detail",
        "dull speech coloration",
        "rolled-off treble",
        "closed-in voice quality",
        "low-pass filtering",
        "reduced brightness",
        "covered speech timbre",
        "softened consonant detail",
    ],
    "downsample": [
        "{downsample_label} quality",
        "low-resolution audio artifacts",
        "resampling damage",
        "narrowband speech quality",
        "missing bandwidth",
        "codec-like dullness",
        "coarse audio resolution",
        "thin low-rate speech",
        "telephone-like bandwidth loss",
        "upsampled low-rate artifacts",
    ],
    "dynamic_eq": [
        "{eq_label} frequency balance",
        "uneven tonal coloration",
        "unstable EQ changes",
        "frequency response swings",
        "boomy or thin coloration",
        "inconsistent spectral balance",
        "moving EQ artifacts",
        "colored speech timbre",
        "unbalanced voice tone",
        "unnatural frequency shaping",
    ],
    "codec": [
        "{codec_label} codec artifacts",
        "low-bitrate compression damage",
        "codec quantization noise",
        "compressed speech texture",
        "coding artifacts",
        "telephony codec damage",
        "lossy transmission artifacts",
        "coarse codec reconstruction",
        "compressed audio coloration",
        "low-rate coding distortion",
    ],
    "packet_loss": [
        "{packet_loss_label} packet loss",
        "missing transmission packets",
        "burst audio dropouts",
        "erased speech fragments",
        "network packet gaps",
        "intermittent missing audio",
        "dropped speech segments",
        "packet erasure artifacts",
        "short transmission gaps",
        "broken speech continuity",
    ],
    "microphone": [
        "{microphone_label} microphone coloration",
        "low-quality microphone response",
        "muffled capture-device tone",
        "cheap microphone distortion",
        "uneven capture response",
        "consumer microphone coloration",
        "narrow microphone bandwidth",
        "microphone resonance",
        "capture-device saturation",
        "colored microphone recording",
    ],
}

EFFECT_GOALS = {
    "noise": ["keep the speaker clear", "preserve the voice", "leave the speech natural", "avoid musical noise", "retain intelligibility"],
    "reverb": ["bring the voice closer", "keep the room natural", "preserve articulation", "avoid dry artifacts", "improve directness"],
    "clip": ["smooth the harsh edges", "recover natural peaks", "reduce crackle", "keep consonants intact", "avoid pumping"],
    "lowpass": ["restore clarity", "recover brightness", "improve consonant detail", "keep the tone natural", "avoid over-sharpening"],
    "downsample": ["restore bandwidth", "make the speech fuller", "recover natural detail", "reduce low-rate artifacts", "avoid synthetic texture"],
    "dynamic_eq": ["stabilize the tone", "restore a balanced voice", "avoid tonal pumping", "make the speech even", "keep the spectrum natural"],
    "codec": ["restore natural detail", "reduce coding texture", "recover bandwidth", "preserve intelligibility", "avoid synthetic artifacts"],
    "packet_loss": ["restore speech continuity", "recover missing phonemes", "keep the timing unchanged", "preserve speaker identity", "avoid audible seams"],
    "microphone": ["restore a balanced voice", "recover wideband clarity", "keep the tone natural", "reduce capture coloration", "preserve speaker identity"],
}

PRIMARY_VERBS = ["Remove", "Reduce", "Clean up", "Suppress", "Repair", "Restore", "Improve", "Fix", "Correct", "Soften", "Recover", "Enhance"]
ALT_PREFIXES = [
    "Please",
    "Can you",
    "Try to",
    "I want you to",
    "Make this recording",
    "Clean this up and",
    "For this clip,",
    "The voice should",
    "Help the speech",
    "Turn this into a version that",
]
ALT_ACTIONS = [
    "get rid of",
    "pull down",
    "take out",
    "clean away",
    "make less noticeable",
    "push back",
    "smooth out",
    "repair",
    "undo",
    "reduce",
    "tidy up",
    "make the model handle",
]
PRO_VERBS = [
    "Attenuate",
    "Suppress",
    "Mitigate",
    "Compensate for",
    "Correct",
    "Reduce",
    "Restore speech affected by",
    "Apply restoration for",
    "Improve robustness against",
    "Reconstruct speech detail lost to",
    "Dereverberate and compensate for",
    "Enhance the signal by reducing",
]
PRO_GOALS = [
    "while preserving speaker identity",
    "without introducing synthetic artifacts",
    "with stable speech timbre",
    "while maintaining phonetic detail",
    "and keep the reconstructed waveform natural",
    "while retaining transient clarity",
    "with minimal residual coloration",
    "while avoiding over-processing",
    "and preserve intelligibility",
    "with a clean wideband target",
]
OBJECTS = ["speech", "voice", "spoken audio", "utterance", "recording", "dialogue", "speech track", "vocal signal"]
FINISHES = [
    "sound clean and natural",
    "stay intelligible",
    "feel close and clear",
    "retain the original speaker",
    "avoid added artifacts",
    "keep the timing unchanged",
    "come through naturally",
    "sound like a clean recording",
]


def dedupe(seq: list[str]) -> list[str]:
    seen = set()
    out = []
    for item in seq:
        text = " ".join(item.split())
        if text and text not in seen:
            seen.add(text)
            out.append(text)
    return out


def repeat_to_min(items: list[str], minimum: int) -> list[str]:
    items = dedupe(items)
    if len(items) >= minimum:
        return items[:minimum]
    raise RuntimeError(f"Not enough unique prompts: got {len(items)}, need {minimum}")


def effect_phrase(effect: str) -> str:
    return EFFECT_TARGETS[effect][0]


def build_primary_for_effect(effect: str, minimum: int) -> list[str]:
    candidates = []
    for verb, target, goal, obj in product(PRIMARY_VERBS, EFFECT_TARGETS[effect], EFFECT_GOALS[effect], OBJECTS):
        candidates.append(f"{verb} {target} from the {obj} and {goal}.")
        candidates.append(f"{verb} the {obj} by reducing {target}; {goal}.")
    return repeat_to_min(candidates, minimum)


def build_alt_for_effect(effect: str, minimum: int) -> list[str]:
    candidates = []
    for prefix, action, target, finish, obj in product(ALT_PREFIXES, ALT_ACTIONS, EFFECT_TARGETS[effect], FINISHES, OBJECTS):
        if prefix.endswith(","):
            candidates.append(f"{prefix} {action} {target} so the {obj} can {finish}.")
        elif prefix in {"Make this recording", "Help the speech", "Clean this up and", "Turn this into a version that", "The voice should"}:
            candidates.append(f"{prefix} {action} {target} and {finish}.")
        else:
            candidates.append(f"{prefix} {action} {target} from the {obj} and make it {finish}.")
    return repeat_to_min(candidates, minimum)


def build_professional_for_effect(effect: str, minimum: int) -> list[str]:
    candidates = []
    for verb, target, goal, obj in product(PRO_VERBS, EFFECT_TARGETS[effect], PRO_GOALS, OBJECTS):
        candidates.append(f"{verb} {target} in the {obj} {goal}.")
        candidates.append(f"Perform speech restoration targeting {target} in the {obj} {goal}.")
    return repeat_to_min(candidates, minimum)


def build_for_combo(key: str, style: str, minimum: int) -> list[str]:
    effects = key.split("+")
    first, second = effects[0], effects[1]
    targets_a = EFFECT_TARGETS[first]
    targets_b = EFFECT_TARGETS[second]
    candidates = []

    if style == "primary":
        for verb, a, b, finish, obj in product(PRIMARY_VERBS, targets_a, targets_b, FINISHES, OBJECTS):
            candidates.append(f"{verb} {a} and {b} from the {obj}; make it {finish}.")
            candidates.append(f"Restore the {obj} by reducing {a} and {b}.")
    elif style == "alt":
        for prefix, action, a, b, finish, obj in product(ALT_PREFIXES, ALT_ACTIONS, targets_a, targets_b, FINISHES, OBJECTS):
            candidates.append(f"{prefix} {action} both {a} and {b} so the {obj} can {finish}.")
            candidates.append(f"{prefix} make the {obj} {finish} by handling {a} and {b}.")
    else:
        for verb, a, b, goal, obj in product(PRO_VERBS, targets_a, targets_b, PRO_GOALS, OBJECTS):
            candidates.append(f"{verb} combined {a} and {b} in the {obj} {goal}.")
            candidates.append(f"Perform restoration for {a} plus {b} in the {obj} {goal}.")
    return repeat_to_min(candidates, minimum)


def build_generic(style: str, minimum: int) -> list[str]:
    if style == "primary":
        bases = [
            "{word} the speech and make it {finish}.",
            "{word} the {obj} while keeping the speaker natural.",
            "{word} the degraded {obj} and preserve the voice.",
            "{word} a clean version of this {obj}.",
        ]
        words = PRIMARY_VERBS
    elif style == "alt":
        bases = [
            "Please {word} this {obj} so it can {finish}.",
            "Can you {word} this {obj} and make it {finish} without changing the speaker?",
            "I want this {obj} to {finish}; please {word} the degraded parts.",
            "Try to {word} this degraded {obj} into a cleaner version.",
        ]
        words = ALT_ACTIONS
    else:
        bases = [
            "{word} during general speech restoration on the {obj} {goal}.",
            "{word} in the degraded {obj} {goal}.",
            "{word} while reconstructing a clean speech target from the {obj} {goal}.",
            "{word} and optimize the {obj} for natural, intelligible speech {goal}.",
        ]
        words = PRO_VERBS

    candidates = []
    for base, obj, finish, word, goal in product(bases, OBJECTS, FINISHES, words, PRO_GOALS):
        candidates.append(base.format(obj=obj, finish=finish, word=word, goal=goal))
    return repeat_to_min(candidates, minimum)


def build_none(style: str, minimum: int) -> list[str]:
    if style == "primary":
        verbs = ["Preserve", "Keep", "Maintain", "Leave", "Retain", "Pass through", "Protect", "Hold", "Conserve", "Keep intact"]
        modifiers = ["already clean", "natural", "reference", "undamaged", "clear", "stable"]
        candidates = [f"{verb} the {mod} {obj} and keep it {finish}." for verb, mod, obj, finish in product(verbs, modifiers, OBJECTS, FINISHES)]
    elif style == "alt":
        bases = [
            "Please keep this {mod} {obj} natural; it should {finish}.",
            "Do not add restoration artifacts to this {mod} {obj}; let it {finish}.",
            "Can you preserve the {mod} {obj} so it continues to {finish}?",
            "Try not to change this {mod} {obj}; just let it {finish}.",
            "This one is already clean, so keep the {mod} {obj} able to {finish}.",
        ]
        modifiers = ["clean", "natural", "clear", "reference", "undamaged", "stable", "original", "unprocessed"]
        candidates = [p.format(mod=mod, obj=obj, finish=finish) for p, mod, obj, finish in product(bases, modifiers, OBJECTS, FINISHES)]
    else:
        bases = [
            "Maintain the {mod} {obj} {goal}.",
            "Preserve the {mod} {obj} {goal}.",
            "Avoid unnecessary processing on the {mod} {obj} {goal}.",
            "Keep the {mod} {obj} unchanged {goal}.",
            "Pass the {mod} {obj} through with minimal processing {goal}.",
        ]
        modifiers = ["already-clean", "reference-quality", "clean", "natural", "undamaged", "artifact-free", "stable", "original"]
        candidates = [p.format(mod=mod, obj=obj, goal=goal) for p, mod, obj, goal in product(bases, modifiers, OBJECTS, PRO_GOALS)]
    return repeat_to_min(candidates, minimum)


def build_multi(style: str, minimum: int) -> list[str]:
    candidates = []
    if style == "primary":
        for verb, finish, obj in product(PRIMARY_VERBS, FINISHES, OBJECTS):
            candidates.append(f"{verb} {{multi_effects}} from the {obj}; make it {finish}.")
            candidates.append(f"Restore the {obj} by reducing {{multi_effects}} so it can {finish}.")
    elif style == "alt":
        for prefix, action, finish, obj in product(ALT_PREFIXES, ALT_ACTIONS, FINISHES, OBJECTS):
            candidates.append(f"{prefix} {action} the mix of {{multi_effects}} so the {obj} can {finish}.")
            candidates.append(f"{prefix} make the {obj} {finish} by handling {{multi_effects}}.")
    else:
        for verb, goal, obj in product(PRO_VERBS, PRO_GOALS, OBJECTS):
            candidates.append(f"{verb} multiple degradations including {{multi_effects}} in the {obj} {goal}.")
            candidates.append(f"Perform restoration for {{multi_effects}} in the {obj} {goal}.")
    return repeat_to_min(candidates, minimum)


def build_library() -> dict:
    buckets = {}
    for key in ALL_BUCKETS:
        if key == "generic":
            buckets[key] = {
                "primary": build_generic("primary", PRIMARY_MIN),
                "alt": build_generic("alt", ALT_MIN),
                "professional": build_generic("professional", PROFESSIONAL_MIN),
            }
        elif key == "none":
            buckets[key] = {
                "primary": build_none("primary", PRIMARY_MIN),
                "alt": build_none("alt", ALT_MIN),
                "professional": build_none("professional", PROFESSIONAL_MIN),
            }
        elif key == "multi":
            buckets[key] = {
                "primary": build_multi("primary", PRIMARY_MIN),
                "alt": build_multi("alt", ALT_MIN),
                "professional": build_multi("professional", PROFESSIONAL_MIN),
            }
        elif key in SINGLE_EFFECTS:
            buckets[key] = {
                "primary": build_primary_for_effect(key, PRIMARY_MIN),
                "alt": build_alt_for_effect(key, ALT_MIN),
                "professional": build_professional_for_effect(key, PROFESSIONAL_MIN),
            }
        else:
            buckets[key] = {
                "primary": build_for_combo(key, "primary", PRIMARY_MIN),
                "alt": build_for_combo(key, "alt", ALT_MIN),
                "professional": build_for_combo(key, "professional", PROFESSIONAL_MIN),
            }

    stats = {
        key: {style: len(prompts) for style, prompts in value.items()}
        for key, value in buckets.items()
    }
    return {
        "version": 2,
        "description": "Generated restoration prompts for online degradation training. Prompts avoid numeric degradation parameters and may use scene placeholders filled from degrade_info paths.",
        "style_prob_recommendation": {
            "primary": 0.55,
            "alt": 0.25,
            "professional": 0.20,
        },
        "scene_aliases": SCENE_ALIASES,
        "stats": stats,
        "buckets": buckets,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate the degradation-aware prompt library.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--indent", type=int, default=2)
    args = parser.parse_args()

    library = build_library()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(library, indent=args.indent, ensure_ascii=False) + "\n", encoding="utf-8")
    total = sum(sum(styles.values()) for styles in library["stats"].values())
    print(f"wrote {args.output}")
    print(f"buckets={len(library['buckets'])} total_prompts={total}")
    print(f"per_bucket_min_alt={min(v['alt'] for v in library['stats'].values())}")
    print(f"per_bucket_min_professional={min(v['professional'] for v in library['stats'].values())}")


if __name__ == "__main__":
    main()
