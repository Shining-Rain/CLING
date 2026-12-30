"""Training images and text descriptions for CUHK-SYSU and PRW."""
import re

import numpy as np
import torch
from PIL import Image

from psd2.structures import BoxMode, Boxes, Instances
from psd2.utils.file_io import PathManager
from psd2.utils.simple_tokenizer import SimpleTokenizer

from . import transforms as dT


_DIRECTION_WORD = re.compile(r"\b(?:left|right)\b", re.IGNORECASE)


_M_RGB2YUV = [
    [0.299, 0.587, 0.114],
    [-0.14713, -0.28886, 0.436],
    [0.615, -0.51499, -0.10001],
]

_EXIF_ORIENT = 274


def convert_PIL_to_numpy(image, format):
    """
    Convert PIL image to numpy array of target format.

    Args:
        image (PIL.Image): a PIL image
        format (str): the format of output image

    Returns:
        (np.ndarray): also see `read_image`
    """
    if format is not None:
        conversion_format = format
        if format in ["BGR", "YUV-BT.601"]:
            conversion_format = "RGB"
        image = image.convert(conversion_format)
    image = np.asarray(image)
    if format == "L":
        image = np.expand_dims(image, -1)

    elif format == "BGR":
        image = image[:, :, ::-1]
    elif format == "YUV-BT.601":
        image = image / 255.0
        image = np.dot(image, np.array(_M_RGB2YUV).T)

    return image


def _apply_exif_orientation(image):
    """
    Applies the exif orientation correctly.

    This code exists per the bug:
      https://github.com/python-pillow/Pillow/issues/3973
    with the function `ImageOps.exif_transpose`. The Pillow source raises errors with
    various methods, especially `tobytes`

    Function based on:
      https://github.com/wkentaro/labelme/blob/v4.5.4/labelme/utils/image.py
      https://github.com/python-pillow/Pillow/blob/7.1.2/src/PIL/ImageOps.py

    Args:
        image (PIL.Image): a PIL image

    Returns:
        (PIL.Image): the PIL image with exif orientation applied, if applicable
    """
    if not hasattr(image, "getexif"):
        return image

    try:
        exif = image.getexif()
    except Exception:
        exif = None

    if exif is None:
        return image

    orientation = exif.get(_EXIF_ORIENT)

    method = {
        2: Image.FLIP_LEFT_RIGHT,
        3: Image.ROTATE_180,
        4: Image.FLIP_TOP_BOTTOM,
        5: Image.TRANSPOSE,
        6: Image.ROTATE_270,
        7: Image.TRANSVERSE,
        8: Image.ROTATE_90,
    }.get(orientation)

    if method is not None:
        return image.transpose(method)
    return image


def read_image(file_name, format=None):
    """
    Read an image into the given format.
    Will apply rotation and flipping if the image has such exif information.

    Args:
        file_name (str): image file path
        format (str): one of the supported image modes in PIL, or "BGR" or "YUV-BT.601".

    Returns:
        image (np.ndarray):
            an HWC image in the given format, which is 0-255, uint8 for
            supported image modes in PIL or "BGR"; float (0-1 for Y) for YUV-BT.601.
    """
    with PathManager.open(file_name, "rb") as f:
        image = Image.open(f)

        image = _apply_exif_orientation(image)
        image = convert_PIL_to_numpy(image, format)
        return image


def _image_to_float_tensor(image: np.ndarray) -> torch.Tensor:
    """Convert HWC uint8/float numpy image to contiguous CHW float tensor in [0, 1]."""
    if image.ndim == 2:
        image = image[:, :, None]
    chw = np.ascontiguousarray(image.transpose(2, 0, 1))
    tensor = torch.from_numpy(chw)
    if tensor.dtype != torch.float32:
        tensor = tensor.float()
    return tensor.div_(255.0)


class SearchMapper(object):
    def __init__(self, cfg) -> None:
        self.in_fmt = cfg.INPUT.FORMAT
        self.resize = dT.ResizeShortestEdge(
            cfg.INPUT.MIN_SIZE_TRAIN,
            cfg.INPUT.MAX_SIZE_TRAIN,
            size_divisibility=1,
            sample_style="choice",
        )
        self.flip = dT.RandomFlip(prob=0.5, horizontal=True, vertical=False)
        self.totensor = _image_to_float_tensor

    def __call__(self, img_dict):
        img_path = img_dict["file_name"]
        img_arr = read_image(img_path, self.in_fmt)
        boxes = []
        ids = []
        for ann in img_dict["annotations"]:
            box_mode = ann["bbox_mode"]
            boxes.append(
                Boxes(ann["bbox"], box_mode)
                .convert_mode(BoxMode.XYXY_ABS, img_arr.shape[:2])
                .tensor[0]
                .tolist()
            )
            ids.append(ann["person_id"])
        descriptions = self._description_fields(img_dict["annotations"])
        org_boxes = np.array(boxes, dtype=np.float32)
        aug_input = dT.AugInput(image=img_arr.copy(), boxes=org_boxes.copy())
        self.resize(aug_input)
        # Draw once per image to preserve the RNG sequence for later samples.
        flip = self.flip.get_transform(aug_input.image)
        has_direction = any(
            _DIRECTION_WORD.search(text)
            for ann in img_dict["annotations"]
            for text in (ann.get("descriptions") or [])
        )
        if not has_direction:
            aug_input.transform(flip)
        aug_img = aug_input.image
        h, w = aug_img.shape[:2]
        aug_boxes = aug_input.boxes
        img_t = self.totensor(aug_img.copy())
        return {
            "image": img_t,
            "instances": Instances(
                (h, w),
                file_name=img_path,
                image_id=img_dict["image_id"],
                gt_boxes=Boxes(aug_boxes, BoxMode.XYXY_ABS),
                gt_pids=torch.tensor(ids, dtype=torch.int64),
                gt_classes=torch.zeros(len(ids), dtype=torch.int64),
                org_img_size=(img_arr.shape[0], img_arr.shape[1]),
                org_gt_boxes=Boxes(org_boxes, BoxMode.XYXY_ABS),
                **descriptions,
            ),
        }


class SearchMapperTextBased(SearchMapper):
    def __init__(self, cfg) -> None:
        super().__init__(cfg)
        self.tokenizer = SimpleTokenizer()

    def tokenize(self, caption: str, text_length=77, truncate=True) -> torch.LongTensor:
        sot = self.tokenizer.encoder["<|startoftext|>"]
        eot = self.tokenizer.encoder["<|endoftext|>"]
        tokens = [sot, *self.tokenizer.encode(caption), eot]
        if len(tokens) > text_length:
            if not truncate:
                raise RuntimeError(f"Input {caption} is too long for context length {text_length}")
            tokens = tokens[:text_length]
            tokens[-1] = eot
        result = torch.zeros(text_length, dtype=torch.long)
        result[:len(tokens)] = torch.as_tensor(tokens, dtype=torch.long)
        return result

    def _description_fields(self, annotations):
        descriptions = []
        for ann in annotations:
            # Keep one slot per box so later captions stay aligned with gt_pids.
            captions = ann.get("descriptions")
            texts = [] if captions is None else [self.tokenize(t) for t in captions if len(t.strip()) > 1]
            descriptions.append(texts)
        return {"descriptions": descriptions}


class CuhksysuTBPSMapper(SearchMapperTextBased):
    pass


class PrwTBPSMapper(SearchMapperTextBased):
    pass
