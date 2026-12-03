"""HydroAI integration of hexdp (optional; hexdp works without it).

HydroAI finds this package through the entry point ``hydroai.plugins`` (``hexdp = "hexdp.hydroai"``) and reads
``hydroai-plugin.toml`` next to this file. Nothing here imports HydroAI: the modules are command-line tools that
read and write files, and ``ui/`` holds the browser modules HydroAI serves.

    node       provenance records (node.json): one node per result, edges to its inputs, id = hash of the inputs
    components hexdp dataset components -> HydroAI components, and the parameters each component depends on
    preview    hex / quad / block VTK -> compact web preview (.json + .bin): boundary faces, edges, block id, sJ
    library    index a workflow dataset (e.g. ui_data/cases/workflows) as nodes, with previews

Run them as ``python -m hexdp.hydroai.<module> --help``.
"""
