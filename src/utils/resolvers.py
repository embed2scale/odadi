from omegaconf import OmegaConf


def register_resolvers() -> None:
    """Register project-specific OmegaConf resolvers."""
    if not OmegaConf.has_resolver("eval"):
        OmegaConf.register_new_resolver(
            "eval",
            lambda expression: eval(expression, {"__builtins__": {}}, {}),
        )
