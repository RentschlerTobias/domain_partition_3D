"""``dtoo_passage``: parameter vector -> closed periodic fluid passage solid + patch roles (canada, radMeridional;
gv / ru). CLI: ``python -m hexdp.blocks.dtoo_passage --machine canada --part ru PARAMS.json --out DIR`` and
``python -m hexdp.blocks.dtoo_passage sample --machine radmer --n 8 --seed 1 --out DIR``. See ``core``."""

from .core import ROLES, Passage, PassageError, run_passage  # noqa: F401


def adapter(machine: str):
    """Machine adapters are imported lazily (they need dtOO / OCC)."""
    if machine == "canada":
        from . import canada as m
    elif machine in ("radmer", "radmeridional"):
        from . import radmer as m
    else:
        raise ValueError(f"unknown machine {machine!r} (canada, radmer)")
    return m
