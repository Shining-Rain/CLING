from psd2.layers import ShapeSpec

from .anchor_generator import ANCHOR_GENERATOR_REGISTRY, build_anchor_generator
from .meta_arch import META_ARCH_REGISTRY, build_model
from .proposal_generator import (
    PROPOSAL_GENERATOR_REGISTRY,
    RPN_HEAD_REGISTRY,
    build_proposal_generator,
    build_rpn_head,
)
from .roi_heads import FastRCNNOutputLayers, ROIHeads

# Importing the package registers the CLING model for configuration-based construction.
import cling

__all__ = [
    "ANCHOR_GENERATOR_REGISTRY", "META_ARCH_REGISTRY", "PROPOSAL_GENERATOR_REGISTRY",
    "RPN_HEAD_REGISTRY", "FastRCNNOutputLayers", "ROIHeads", "build_anchor_generator",
    "build_model", "build_proposal_generator", "build_rpn_head",
]
