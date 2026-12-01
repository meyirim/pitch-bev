"""Model factory (owner: Kenzhe)."""


def build_model(arch: str = "Unet", encoder: str = "resnet34", encoder_weights: str = "imagenet"):
    """Create a segmentation_models_pytorch model with classes.NUM_CLASSES outputs.

    arch: "Unet" or "DeepLabV3Plus".
    """
    raise NotImplementedError
