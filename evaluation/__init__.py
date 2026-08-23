"""Speech enhancement evaluation metrics."""

__all__ = ["calculate_dnsmos_score", "calculate_nisqa_score", "calculate_utmos_score"]


def __getattr__(name):
    # Keep heavyweight metric dependencies lazy so importing evaluation is cheap.
    if name == "calculate_dnsmos_score":
        from .dnsmos import calculate_dnsmos_score

        return calculate_dnsmos_score
    if name == "calculate_nisqa_score":
        from .nisqa import calculate_nisqa_score

        return calculate_nisqa_score
    if name == "calculate_utmos_score":
        from .utmos import calculate_utmos_score

        return calculate_utmos_score
    raise AttributeError(name)
