"""Mesh catalog of hexdp: provenance records, web previews and a searchable index of meshed datasets.

Command-line tools that only read and write files; useful on their own (reports, optimisation bookkeeping) and
read by front ends such as HydroAI (whose adapter for hexdp lives in the HydroAI repo).

    node       provenance records (node.json): one node per result, edges to its inputs, id = hash of the inputs
    components dataset components -> axmach case components, and the parameters each component depends on
    preview    hex / quad / block VTK -> compact web preview (.json + .bin): boundary faces, edges, block id, sJ
    library    index a workflow dataset (e.g. ui_data/cases/workflows) as nodes, with previews
    web/       meshbin.js: browser parser of the preview format (standalone ES module)

Run them as ``python -m hexdp.catalog.<module> --help``.
"""
