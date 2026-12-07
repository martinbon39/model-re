"""modelre: reverse-engineering tools for open-weight models, built for LLM agents."""
__version__ = "0.1.0"


def load_tools():
    """Import every tool module (registers them) and return the registry."""
    from .tools import load_all
    return load_all()
