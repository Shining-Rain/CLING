"""Read the original PRW-TBPS and CUHK-SYSU-TBPS training annotations."""

import json
from pathlib import Path

import numpy as np
from scipy.io import loadmat

from psd2.structures import BoxMode


def _captions(path):
    # Both releases spell the field "desrciption". One image/ID key may
    # legitimately describe several boxes. Never join on the image alone.
    result = {}
    with path.open(encoding="utf-8") as stream:
        for item in json.load(stream):
            key = (item["pic_path"], item["id"])
            texts = item["desrciption"]
            if key in result or not isinstance(texts, list) or not all(isinstance(t, str) for t in texts):
                raise ValueError(f"Duplicate or malformed caption record {key} in {path}")
            result[key] = [t for t in texts if len(t.strip()) > 1]
    return result


def _records(image_dir, scenes, identities, captions):
    # OIM rows are contiguous, while captions are keyed by original identity.
    pid_map = {pid: i for i, pid in enumerate(identities)}
    if len(pid_map) != len(identities) or any(pid <= 0 for pid in identities):
        raise ValueError("Training identities must be distinct positive IDs.")
    records, used = [], set()
    for name in sorted(scenes):
        image_path = image_dir / name
        if not image_path.is_file():
            raise FileNotFoundError(image_path)
        annotations = []
        for raw_id, xywh in scenes[name]:
            box = np.array(xywh, dtype=np.float32)
            if not np.isfinite(box).all() or (box[2:] <= 0).any():
                raise ValueError(f"Invalid training box in {name}: {box}")
            box[2:] += box[:2]
            pid, texts = -1, []
            if raw_id != -1:
                key = (name, raw_id)
                if raw_id not in pid_map or key not in captions:
                    raise ValueError(f"Missing training ID or caption mapping for {key}")
                used.add(key)
                pid, texts = pid_map[raw_id], captions[key]
            annotations.append(dict(bbox=box, bbox_mode=BoxMode.XYXY_ABS,
                                    person_id=pid, descriptions=texts))
        if not annotations:
            raise ValueError(f"No valid training boxes in {name}")
        records.append(dict(file_name=str(image_path), image_id=name, annotations=annotations))
    if used != captions.keys() or {pid for _, pid in used} != pid_map.keys():
        raise ValueError("Some training captions or identities have no corresponding box.")
    return records


def _prw(root):
    identities = sorted(map(int, loadmat(root / "ID_train.mat")["ID_train"].ravel()))
    frames = loadmat(root / "frame_train.mat")["img_index_train"].ravel()
    scenes = {}
    for frame in frames:
        name = str(frame.item()) + ".jpg"
        data = loadmat(root / "annotations" / (name + ".mat"))
        # PRW uses two alternative names for the N x 5 annotation matrix.
        boxes = data["box_new"] if "box_new" in data else data["anno_file"]
        if name in scenes or boxes.ndim != 2 or boxes.shape[1] != 5:
            raise ValueError(f"Duplicate or malformed PRW training frame {name}")
        scenes[name] = []
        for row in boxes:
            raw_id = int(row[0])
            if row[0] != raw_id or (raw_id <= 0 and raw_id != -2):
                raise ValueError(f"Invalid PRW identity {row[0]} in {name}")
            scenes[name].append((-1 if raw_id == -2 else raw_id, row[1:]))
    return _records(root / "frames", scenes, identities, _captions(root / "PRW-TBPS_train"))


def _cuhk(root):
    annotation = root / "annotation"
    train = loadmat(annotation / "test/train_test/Train.mat")["Train"].ravel()
    identities, owners = [], {}
    for person in train:
        person = person[0, 0]
        pid = int(person["idname"].item()[1:])
        identities.append(pid)  # Preserve the OIM row order in Train.mat.
        for scene in person["scene"].ravel():
            key = (str(scene["imname"].item()), tuple(scene["idlocate"].ravel()))
            if owners.setdefault(key, pid) != pid:
                raise ValueError(f"Conflicting CUHK identities for {key}")

    # The official split excludes pool.mat. Train.mat alone omits scenes
    # with only unidentified pedestrians, which still train the detector.
    gallery = {str(n.item()) for n in loadmat(annotation / "pool.mat")["pool"].ravel()}
    scenes = {}
    for image in loadmat(annotation / "Images.mat")["Img"].ravel():
        name = str(image["imname"].item())
        if name in gallery:
            continue
        if name in scenes:
            raise ValueError(f"Duplicate CUHK training frame {name}")
        scenes[name] = []
        for row in image["box"].ravel():
            box = tuple(row["idlocate"].ravel())
            if box[2] > 0 and box[3] > 0:
                # Match the first occurrence of a duplicate box, as in the
                # original loader. Repeated identical Train.mat rows are idempotent.
                scenes[name].append((owners.pop((name, box), -1), box))
    if owners:
        raise ValueError(f"Unmatched CUHK training box: {next(iter(owners))}")
    return _records(root / "Image/SSM", scenes, identities, _captions(root / "CUHK-SYSU-TBPS_train"))


def load_training_records(dataset, root):
    """Return image-ID-sorted mapper records. Root contains PRW/ and/or cuhk_sysu/."""
    root = Path(root).expanduser().resolve()
    if dataset == "prw":
        return _prw(root / "PRW")
    if dataset == "cuhk":
        return _cuhk(root / "cuhk_sysu")
    raise ValueError("dataset must be 'prw' or 'cuhk'")
