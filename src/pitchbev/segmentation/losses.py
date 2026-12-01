"""Loss functions for thin, imbalanced line classes (owner: Kenzhe)."""


def build_loss(name: str = "ce_dice"):
    """Return a loss module: "ce", "dice", "focal" or "ce_dice"."""
    raise NotImplementedError
