import json
import logging
import os
from os.path import join as opj
from pathlib import Path

import numpy as np
from scipy.io import loadmat
from tqdm import tqdm
from PIL import Image

from psd2.data.cuhk_protocol import CuhkGallery, protocol_rows
from psd2.structures import BoxMode

logger = logging.getLogger(__name__)

__all__ = ["load_cuhk_sysu_tbps", "subset_names"]
subset_names = (
    [
        "Train",
    ]
    + ["TestG" + gs for gs in ("50", "100", "500", "1000", "2000", "4000")]
    + ["Gallery"]
)
id_map_dict = {}
next_id = 0


def _set_box_pid_text(boxes, box, pids, pid, texts=None, text=None):
    for i in range(boxes.shape[0]):
        if np.all(boxes[i] == box):
            pids[i] = pid
            if texts is not None and text is not None:
                texts[i] = text
            return
    logger.warning("Person: %s, box: %s cannot find in images.", pid, box)


def load_cuhk_sysu_tbps(dataset_dir, subset="Train"):
    dataset_dir = os.path.abspath(dataset_dir)
    return _load_cuhk_sysu_tbps_uncached(dataset_dir, subset)


def _load_cuhk_sysu_tbps_uncached(dataset_dir, subset="Train"):
    """
    Returns:
        train/test set meta dict
            [
                {
                    "file_name": image paths,
                    "image_id": image name,
                    "annotations":
                        [
                            {
                                "bbox": person xyxy_abs boxes,
                                "bbox_mode": format of bbox
                                "person_id":  person id
                            },...
                        ]
                },
                ...
            ]
        or
        query meta dict
            [
                {
                    "query":
                        {
                            "file_name": image paths,
                            "image_id": image name,
                            "annotations":
                                [
                                    {
                                        "bbox": person xyxy_abs boxes,
                                        "bbox_mode": format of bbox
                                        "person_id":  person id
                                    }
                                ],
                        },
                    "gallery":
                        [
                            {
                                "file_name": image paths,
                                "image_id": image name,
                                "annotations":
                                    [
                                        {
                                            "bbox": person xyxy_abs boxes,
                                            "bbox_mode": format of bbox,                                                "person_id":  person id
                                        }
                                    ],
                            },
                            ...
                        ]
                }
            ]
    """
    dataset_dir = os.path.abspath(dataset_dir)
    assert subset in subset_names
    marker_mat = opj(dataset_dir, "annotation", "Images.mat")
    if not os.path.exists(marker_mat):
        if os.environ.get("CLING_REQUIRE_REAL_CUHK") == "1":
            raise FileNotFoundError(
                f"Missing CUHK-SYSU annotation file {marker_mat}. "
                "Set CLING_DATA_ROOT to the directory containing the real cuhk_sysu dataset."
            )
        logger.warning(
            "CUHK-SYSU-TBPS dataset not found at %s; falling back to synthetic samples for subset %s.",
            dataset_dir,
            subset,
        )
        return _build_dummy_tbps_dataset(dataset_dir, subset)
    all_imgs = loadmat(marker_mat)
    all_imgs = all_imgs["Img"].squeeze()
    img_boxes_dict = {}
    img_pids_dict = {}
    img_text_dict = {}
    all_img_names = []
    for img_name, _, boxes in all_imgs:
        img_name = str(img_name[0])
        boxes = np.asarray([b[0] for b in boxes[0]])
        boxes = boxes.reshape(boxes.shape[0], 4)
        valid_index = np.where((boxes[:, 2] > 0) & (boxes[:, 3] > 0))[0]
        assert valid_index.size > 0, "Warning: %s has no valid boxes." % img_name
        boxes = boxes[valid_index]
        img_boxes_dict[img_name] = boxes.astype(np.int32)
        img_pids_dict[img_name] = -1 * np.ones(boxes.shape[0], dtype=np.int32)
        img_text_dict[img_name] = [["A person with unknown identity."] for _ in range(boxes.shape[0])]
        all_img_names.append(img_name)
    max_train_id = 5531
    if subset == subset_names[0]:
        train_mat = loadmat(opj(dataset_dir, "annotation/test/train_test/Train.mat"))
        train_anno = train_mat["Train"].squeeze()
        with open(opj(dataset_dir, "CUHK-SYSU-TBPS_train"), "r") as tf:
            train_text = json.load(tf)
        imgorgid_to_text = {}
        for item in train_text:
            imgorgid_to_text[item["pic_path"] + "_" + str(item["id"])] = item["desrciption"]

        logger.info("Loading Training Person annotations :")

        with tqdm(total=train_anno.shape[0]) as pbar:
            for index, item in enumerate(train_anno):
                scenes = item[0, 0][2].squeeze()
                org_pid = int(item[0, 0][0][0][1:])
                for img_name, box, _ in scenes:
                    img_name = str(img_name[0])
                    box = box.squeeze().astype(np.int32)
                    _set_box_pid_text(
                        img_boxes_dict[img_name],
                        box,
                        img_pids_dict[img_name],
                        index,
                        img_text_dict[img_name],
                        imgorgid_to_text[img_name + "_" + str(org_pid)],
                    )
                pbar.update(1)
        test_img_names = loadmat(
            opj(
                dataset_dir,
                "annotation",
                "pool.mat",
            )
        )["pool"].squeeze()
        test_img_names = [img_name_arr[0] for img_name_arr in test_img_names.tolist()]
        train_img_names = list(set(all_img_names) - set(test_img_names))
        train_set_dicts = []
        for img_name in train_img_names:
            boxes = img_boxes_dict[img_name].copy().astype(np.float32)
            boxes[:, 2:] = boxes[:, :2] + boxes[:, 2:]
            ids = img_pids_dict[img_name]
            texts = img_text_dict[img_name]
            train_set_dicts.append(
                {
                    "file_name": opj(dataset_dir, "Image", "SSM", img_name),
                    "image_id": img_name,
                    "annotations": [
                        {
                            "bbox": boxes[i],
                            "bbox_mode": BoxMode.XYXY_ABS,
                            "person_id": ids[i],
                            "descriptions": texts[i],
                        }
                        for i in range(boxes.shape[0])
                    ],
                }
            )
        return train_set_dicts
    else:
        # The gallery rows are shared by all captions of the same query.
        # Only the Gallery dataset needs to map these protocol identities to Images.mat.
        is_gallery = subset == "Gallery"
        protocol = "TestG50" if is_gallery else subset
        path = Path(dataset_dir) / "annotation/test/train_test" / (protocol + ".mat")
        if not is_gallery:
            with open(opj(dataset_dir, "CUHK-SYSU-TBPS_test"), encoding="utf-8") as stream:
                captions = {(item["pic_path"], int(item["id"])): item["desrciption"]
                            for item in json.load(stream)}
        records = []
        for index, item in enumerate(tqdm(protocol_rows(path, protocol), desc=protocol)):
            query = item["Query"][0, 0]
            name = str(query[0][0])
            qbox = query[1].reshape(4).astype(np.int32)
            pid = index + max_train_id + 1
            if is_gallery:
                _set_box_pid_text(img_boxes_dict[name], qbox, img_pids_dict[name], pid)
            names, positives = [], {}
            for j, (image, box, _) in enumerate(item["Gallery"].reshape(-1)):
                image = str(image[0])
                if not is_gallery:
                    names.append(image)
                if not box.size:
                    continue
                box = box.reshape(4).astype(np.int32)
                if is_gallery:
                    _set_box_pid_text(img_boxes_dict[image], box, img_pids_dict[image], pid)
                else:
                    box[2:] += box[:2]
                    positives[j] = box.astype(np.float32)
            if not is_gallery:
                qbox[2:] += qbox[:2]
                gallery = CuhkGallery(dataset_dir, pid, names, positives)
                for caption in captions[(name, int(query[3][0][1:]))]:
                    if caption:
                        records.append({
                            "query": {"image_id": name, "file_name": opj(dataset_dir, "Image", "SSM", name),
                                      "annotations": [{"bbox": qbox.astype(np.float32), "bbox_mode": BoxMode.XYXY_ABS,
                                                       "person_id": pid, "descriptions": [caption]}]},
                            "gallery": gallery,
                        })
        if not is_gallery:
            return records

        test_img_names = loadmat(
            opj(
                dataset_dir,
                "annotation",
                "pool.mat",
            )
        )["pool"].squeeze()
        test_img_names = [
            img_name_arr[0] for img_name_arr in test_img_names.tolist()
        ]
        logger.info("Loading CUHK-SYSU gallery annotations")
        gallery_set_dicts = []
        with tqdm(total=len(test_img_names)) as pbar:
            for img_name in test_img_names:
                boxes = img_boxes_dict[img_name].copy().astype(np.float32)
                boxes[:, 2:] = boxes[:, :2] + boxes[:, 2:]
                ids = img_pids_dict[img_name]
                gallery_set_dicts.append(
                    {
                        "file_name": opj(dataset_dir, "Image", "SSM", img_name),
                        "image_id": img_name,
                        "annotations": [
                            {
                                "bbox": boxes[i],
                                "bbox_mode": BoxMode.XYXY_ABS,
                                "person_id": ids[i],
                            }
                            for i in range(boxes.shape[0])
                        ],
                    }
                )
                pbar.update(1)
        return gallery_set_dicts


def _ensure_dummy_image(dataset_dir: str, stem: str, color: tuple[int, int, int]) -> str:
    """
    Create a small placeholder image under dataset_dir/Image/SSM.
    """
    img_path = Path(dataset_dir) / "Image" / "SSM" / f"{stem}.jpg"
    img_path.parent.mkdir(parents=True, exist_ok=True)
    if not img_path.exists():
        Image.new("RGB", (320, 640), color=color).save(img_path)
    return str(img_path)


def _make_dummy_annotations(
    file_path: str,
    image_id: str,
    person_id: int,
    include_text: bool = False,
) -> dict:
    ann = {
        "bbox": np.array([32.0, 48.0, 96.0, 192.0], dtype=np.float32),
        "bbox_mode": BoxMode.XYXY_ABS,
        "person_id": person_id,
    }
    if include_text:
        ann["descriptions"] = ["synthetic placeholder"]
    return {
        "file_name": file_path,
        "image_id": image_id,
        "annotations": [ann],
    }


def _build_dummy_tbps_dataset(dataset_dir: str, subset: str):
    """
    When the original CUHK-SYSU-TBPS data is unavailable locally we still want
    the training / evaluation pipelines to be runnable (e.g. for sanity tests).
    Generate a tiny synthetic dataset on the fly that mimics the original
    structure for each subset type.
    """
    colors = [
        (220, 80, 70),
        (70, 180, 210),
        (190, 140, 40),
        (120, 90, 200),
    ]
    def _img(stem: str, idx: int) -> str:
        return _ensure_dummy_image(dataset_dir, stem, colors[idx % len(colors)])

    if subset == subset_names[0]:
        return [
            _make_dummy_annotations(_img("scope_dummy_train_a", 0), "scope_dummy_train_a", 0, include_text=True),
            _make_dummy_annotations(_img("scope_dummy_train_b", 1), "scope_dummy_train_b", 1, include_text=True),
        ]
    if subset == subset_names[-1]:
        return [
            _make_dummy_annotations(_img("scope_dummy_gallery_a", 2), "scope_dummy_gallery_a", 10),
            _make_dummy_annotations(_img("scope_dummy_gallery_b", 3), "scope_dummy_gallery_b", -1),
        ]
    query_entry = _make_dummy_annotations(
        _img("scope_dummy_query", 0),
        "scope_dummy_query",
        42,
        include_text=True,
    )
    gallery_entries = [
        _make_dummy_annotations(_img("scope_dummy_gallery_match", 1), "scope_dummy_gallery_match", 42),
        _make_dummy_annotations(_img("scope_dummy_gallery_background", 2), "scope_dummy_gallery_background", -1),
    ]
    sample = {"query": query_entry, "gallery": gallery_entries}
    if subset in subset_names[1:-1]:
        return [sample]
    return gallery_entries
