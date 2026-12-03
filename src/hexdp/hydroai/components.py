"""Components: how hexdp's dataset components map onto the components of a HydroAI design (axmach case).

A HydroAI case has the components guide_vane, runner, draft_tube and farfield; the hexdp datasets name the meshed
regions more finely (a round draft tube and one with diffuser rings are different topologies). A mesh only depends
on some parameters of the machine: the runner passage on the meridian and the runner, not on the guide vane. Those
parameters make up its identity (node id, cache) and the distance to a design.

The prefixes here are a first approximation; axmach knows the true dependencies and should provide them later
(then this table is only the fallback).
"""

# dataset component -> (HydroAI component, kind, parameter prefixes the mesh depends on)
DATASET = {
    "guide_vane": ("guide_vane", "cfd", ("meridian.", "guide_vane.")),
    "runner": ("runner", "cfd", ("meridian.", "runner.")),
    "runner_solid": ("runner", "mech", ("meridian.", "runner.")),
    "draft_tube_round": ("draft_tube", "cfd", ("meridian.", "draft_tube.")),
    "diffuser_rings": ("draft_tube", "cfd", ("meridian.", "draft_tube.", "farfield.")),
    "farfield": ("farfield", "cfd", ("meridian.", "draft_tube.", "farfield.")),
}
KINDS = ("cfd", "mech")


def hydroai_component(dataset_component):
    """(component, kind) of a dataset component; unknown names map onto themselves as a CFD mesh."""
    c, k, _ = DATASET.get(dataset_component, (dataset_component, "cfd", ()))
    return c, k


def relevant(dataset_component, params):
    """The parameters (name -> value) a mesh of this dataset component depends on."""
    _, _, prefixes = DATASET.get(dataset_component, (None, None, ()))
    if not prefixes:
        return dict(params)
    return {k: v for k, v in params.items() if k.startswith(prefixes)}
