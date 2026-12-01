"""Official SoccerNet calibration metrics (owner: Meiirim).

Wraps the evaluation code of https://github.com/SoccerNet/sn-calibration:
accuracy@5, completeness and their product.
"""


def evaluate_calibration(predictions_dir: str, annotations_dir: str, threshold_px: int = 5) -> dict:
    """Return {"accuracy@5": ..., "completeness": ..., "score": ...}."""
    raise NotImplementedError
