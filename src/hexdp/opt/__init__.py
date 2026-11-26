"""Block-structure optimisation (block_opt): the block nodes, the curves of the block edges and the node
distribution on the edges are optimised through a differentiable TFI of the block structure with a TMOP
objective (Knupp 2024; target-matrix optimisation paradigm). The topology is fixed.

    tfi_torch   differentiable Gordon-Hall TFI (torch), identical to hexdp.fill.tfi.tfi / hexdp.blocks.geom.tfi
    tmop        corner Jacobians, target matrices W, the weighted Jacobian functions mu(T), T = A W^-1
    dof         the degrees of freedom of a block structure with fine grids and its TFI fill
    block_opt   the optimiser and the op plugin ``block_opt``
    post        node-level TMOP smoothing of the fine mesh (comparison track B, not used by default)
"""
