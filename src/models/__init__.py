from .srnet import SRNet

# To add a new architecture later (SRCNN, a deeper EDSR, ...):
# write the class in its own file and register it here.
MODEL_REGISTRY = {
    "srnet": SRNet,
}


def build_model(name="srnet", **kwargs):
    if name not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model '{name}'. Available: {list(MODEL_REGISTRY)}")
    return MODEL_REGISTRY[name](**kwargs)
