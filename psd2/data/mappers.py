"""Image, text-query and gallery records for CUHK-SYSU and PRW."""
import numpy as np
import torch
from PIL import Image

from psd2.structures import BoxMode, Boxes, Instances
from psd2.utils.file_io import PathManager
from psd2.utils.simple_tokenizer import SimpleTokenizer

from . import transforms as dT
from .cuhk_protocol import CuhkGallery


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
    def __init__(self, cfg, is_train) -> None:
        self.is_train = is_train
        self.in_fmt = cfg.INPUT.FORMAT
        if self.is_train:
            self.augs = dT.AugmentationList(
                [
                    dT.ResizeShortestEdge(
                        cfg.INPUT.MIN_SIZE_TRAIN,
                        cfg.INPUT.MAX_SIZE_TRAIN,
                        size_divisibility=1,
                        sample_style="choice",
                    ),
                    dT.RandomFlip(prob=0.5, horizontal=True, vertical=False),
                ]
            )
        else:
            self.augs = dT.ResizeShortestEdge(
                cfg.INPUT.MIN_SIZE_TEST,
                cfg.INPUT.MAX_SIZE_TEST,
                size_divisibility=1,
                sample_style="choice",
            )
        self.totensor = _image_to_float_tensor
        self.rea = trivial_rea

    def __call__(self, img_dict):
        """Transform a full image or a text query with its optional gallery."""
        if "query" in img_dict:
            rst = {}
            query_text_only = not self.is_train
            rst["query"] = self._transform_annotations(
                img_dict["query"], query_text_only=query_text_only
            )
            if isinstance(img_dict.get("gallery"), CuhkGallery):
                rst["gallery"] = img_dict["gallery"]
            elif "gallery" in img_dict:
                rst["gallery"] = []
                for gdict in img_dict["gallery"]:
                    gann = gdict["annotations"][0]
                    box_mode = gann["bbox_mode"]
                    boxes = gann["bbox"]
                    img_path = gdict["file_name"]
                    if box_mode != BoxMode.XYXY_ABS and boxes.size > 0:
                        img_arr = read_image(img_path, self.in_fmt)
                        boxes = Boxes(boxes, box_mode).convert_mode(
                            BoxMode.XYXY_ABS, img_arr.shape[:2]
                        )
                    else:
                        boxes = Boxes(boxes, BoxMode.XYXY_ABS)
                    g_instance = Instances(
                        None,
                        file_name=img_path,
                        image_id=gdict["image_id"],
                        org_gt_boxes=boxes,
                        gt_pids=torch.tensor([gann["person_id"]], dtype=torch.int)
                        if gann["person_id"] is not None
                        else None,
                    )
                    rst["gallery"].append(g_instance)
            return rst
        else:
            return self._transform_annotations(img_dict)

    def _can_skip_query_image(self, img_dict):
        return all(ann["bbox_mode"] == BoxMode.XYXY_ABS for ann in img_dict["annotations"])

    def _dummy_query_image_result(self, img_dict, boxes, ids, **extra_instance_fields):
        org_boxes = np.array(boxes, dtype=np.float32)
        if org_boxes.size == 0:
            org_boxes = org_boxes.reshape(0, 4)
        h = max(1, int(np.ceil(org_boxes[:, 3].max()))) if org_boxes.shape[0] else 1
        w = max(1, int(np.ceil(org_boxes[:, 2].max()))) if org_boxes.shape[0] else 1
        return {
            "image": torch.zeros((3, 1, 1), dtype=torch.float32),
            "height": h,
            "width": w,
            "instances": Instances(
                (h, w),
                file_name=img_dict["file_name"],
                image_id=img_dict["image_id"],
                gt_boxes=Boxes(org_boxes, BoxMode.XYXY_ABS),
                gt_pids=torch.tensor(ids, dtype=torch.int64),
                gt_classes=torch.zeros(len(ids), dtype=torch.int64),
                org_img_size=(h, w),
                org_gt_boxes=Boxes(org_boxes, BoxMode.XYXY_ABS),
                **extra_instance_fields,
            ),
        }

    def _description_fields(self, annotations):
        return {}

    def _transform_annotations(self, img_dict, query_text_only=False):
        if query_text_only and self._can_skip_query_image(img_dict):
            boxes = []
            ids = []
            for ann in img_dict["annotations"]:
                boxes.append(np.asarray(ann["bbox"], dtype=np.float32).tolist())
                ids.append(ann["person_id"])
            return self._dummy_query_image_result(
                img_dict, boxes, ids, **self._description_fields(img_dict["annotations"])
            )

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
        self.augs(aug_input)
        aug_img = aug_input.image
        h, w = aug_img.shape[:2]
        aug_boxes = aug_input.boxes
        img_t = self.totensor(aug_img.copy())
        self.rea(img_t, aug_boxes)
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


def trivial_rea(img, ins_boxes):
    pass


class SearchMapperTextBased(SearchMapper):
    def __init__(self, cfg, is_train) -> None:
        super().__init__(cfg, is_train)
        self.tokenizer = SimpleTokenizer()
        self.max_num_text = cfg.INPUT.MAX_QUERY_NUM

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
        descriptions, xi_descriptions = [], []
        for ann in annotations:
            if "descriptions" not in ann:
                continue
            texts = [self.tokenize(t) for t in ann["descriptions"] if len(t) > 1]
            descriptions.append(texts)
            remaining = self.max_num_text - len(texts)
            if remaining > 0 and "xi_descriptions" in ann:
                extra = [self.tokenize(t) for t in ann["xi_descriptions"] if len(t) > 1]
                if len(extra) > remaining:
                    indices = torch.randperm(len(extra))[:remaining].tolist()
                    extra = [extra[i] for i in indices]
                xi_descriptions.append(extra)
        return {"descriptions": descriptions, "xi_descriptions": xi_descriptions}


class CuhksysuMapper(SearchMapper):
    pass


class PrwMapper(SearchMapper):
    pass


class CuhksysuTBPSMapper(SearchMapperTextBased):
    pass


class PrwTBPSMapper(SearchMapperTextBased):
    pass
