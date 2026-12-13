"""Configuration and module construction shared by CLING's Res5 detection heads."""

from torch import nn

from psd2.config import configurable
from psd2.layers import ShapeSpec

from ..matcher import Matcher
from ..poolers import ROIPooler
from ..proposal_generator.proposal_utils import add_ground_truth_to_proposals
from .fast_rcnn import FastRCNNOutputLayers


class ROIHeads(nn.Module):
    @configurable
    def __init__(
        self, *, num_classes, batch_size_per_image, positive_fraction,
        proposal_matcher, proposal_append_gt=True,
    ):
        super().__init__()
        self.batch_size_per_image = batch_size_per_image
        self.positive_fraction = positive_fraction
        self.num_classes = num_classes
        self.proposal_matcher = proposal_matcher
        self.proposal_append_gt = proposal_append_gt

    @classmethod
    def from_config(cls, cfg):
        head = cfg.MODEL.ROI_HEADS
        return {
            "batch_size_per_image": head.BATCH_SIZE_PER_IMAGE,
            "positive_fraction": head.POSITIVE_FRACTION,
            "num_classes": head.NUM_CLASSES,
            "proposal_append_gt": head.PROPOSAL_APPEND_GT,
            "proposal_matcher": Matcher(
                head.IOU_THRESHOLDS, head.IOU_LABELS, allow_low_quality_matches=False
            ),
        }


class Res5ROIHeads(ROIHeads):
    @configurable
    def __init__(self, *, in_features, pooler, res5, box_predictor, **kwargs):
        super().__init__(**kwargs)
        self.in_features = in_features
        self.pooler = pooler
        self.res5 = nn.Sequential(*res5) if isinstance(res5, (list, tuple)) else res5
        self.box_predictor = box_predictor
        self.mask_on = False

    @classmethod
    def from_config(cls, cfg, input_shape):
        ret = super().from_config(cfg)
        in_features = cfg.MODEL.ROI_HEADS.IN_FEATURES
        if len(in_features) != 1 or cfg.MODEL.MASK_ON or cfg.MODEL.KEYPOINT_ON:
            raise ValueError("CLING expects one detection feature map and box-only RoI heads.")
        box = cfg.MODEL.ROI_BOX_HEAD
        ret["in_features"] = in_features
        ret["pooler"] = ROIPooler(
            output_size=box.POOLER_RESOLUTION,
            scales=(1.0 / input_shape[in_features[0]].stride,),
            sampling_ratio=box.POOLER_SAMPLING_RATIO,
            pooler_type=box.POOLER_TYPE,
        )
        ret["res5"], out_channels = cls._build_res5_block(cfg)
        # CLING replaces this predictor. Its initialization is part of the seeded model build.
        ret["box_predictor"] = FastRCNNOutputLayers(
            cfg, ShapeSpec(channels=out_channels, height=1, width=1)
        )
        return ret

    @classmethod
    def _build_res5_block(cls, cfg):
        raise NotImplementedError
