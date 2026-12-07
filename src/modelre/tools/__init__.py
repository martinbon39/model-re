"""Tool modules. Importing this package registers every tool in modelre.registry.TOOLS."""


def load_all():
    from . import t_causal, t_data, t_eval, t_features, t_models, t_probes, t_weights  # noqa: F401
    from ..registry import TOOLS
    return TOOLS
