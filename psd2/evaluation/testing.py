import hashlib
import json
from pathlib import Path
import logging
import numpy as np
import pprint
import sys
from collections.abc import Mapping


def print_csv_format(results):
    """
    Print main metrics in a format similar to Detectron,
    so that they are easy to copypaste into a spreadsheet.

    Args:
        results (OrderedDict[dict]): task_name -> {metric -> score}
            unordered dict can also be printed, but in arbitrary order
    """
    assert isinstance(results, Mapping) or not len(results), results
    logger = logging.getLogger(__name__)
    for task, res in results.items():
        if isinstance(res, Mapping):
            important_res = [(k, v) for k, v in res.items() if "-" not in k]
            logger.info("copypaste: Task: {}".format(task))
            logger.info("copypaste: " + ",".join([k[0] for k in important_res]))
            logger.info("copypaste: " + ",".join(["{0:.4f}".format(k[1]) for k in important_res]))
        else:
            logger.info(f"copypaste: {task}={res}")


def verify_results(cfg, results):
    """
    Args:
        results (OrderedDict[dict]): task_name -> {metric -> score}

    Returns:
        bool: whether the verification succeeds or not
    """
    expected_results = cfg.TEST.EXPECTED_RESULTS
    if not len(expected_results):
        return True

    ok = True
    for task, metric, expected, tolerance in expected_results:
        actual = results[task].get(metric, None)
        if actual is None:
            ok = False
            continue
        if not np.isfinite(actual):
            ok = False
            continue
        diff = abs(actual - expected)
        if diff > tolerance:
            ok = False

    logger = logging.getLogger(__name__)
    if not ok:
        logger.error("Result verification failed!")
        logger.error("Expected Results: " + str(expected_results))
        logger.error("Actual Results: " + pprint.pformat(results))

        sys.exit(1)
    else:
        logger.info("Results verification passed.")
    return ok


def flatten_results_dict(results):
    """
    Expand a hierarchical dict of scalars into a flat dict of scalars.
    If results[k1][k2][k3] = v, the returned dict will have the entry
    {"k1/k2/k3": v}.

    Args:
        results (dict):
    """
    r = {}
    for k, v in results.items():
        if isinstance(v, Mapping):
            v = flatten_results_dict(v)
            for kk, vv in v.items():
                r[k + "/" + kk] = vv
        else:
            r[k] = v
    return r


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def protocol(cfg):
    roi = cfg["MODEL"]["ROI_HEADS"]
    return {
        "strict_iou": cfg["PERSON_SEARCH"]["REID"]["CLING"]["PAPER_STRICT_IOU"],
        "roi_score_threshold": roi["SCORE_THRESH_TEST"],
        "roi_nms_threshold": roi["NMS_THRESH_TEST"],
        "max_detections": cfg["TEST"]["DETECTIONS_PER_IMAGE"],
        "short_side": cfg["INPUT"]["MIN_SIZE_TEST"],
        "long_side": cfg["INPUT"]["MAX_SIZE_TEST"],
        "image_format": cfg["INPUT"]["FORMAT"],
    }


def paper_readout(cfg):
    reid = cfg["PERSON_SEARCH"]["REID"]
    cling = reid["CLING"]
    keys = ("PAPER_CUE_STRUCTURE_MIX", "PAPER_LAMBDA_G", "PAPER_LAMBDA_R")
    if not cling.get("PAPER_METHOD_ONLY") or "CWS" not in reid or not all(k in cling for k in keys):
        return None
    return {"cue_structure_mix": cling["PAPER_CUE_STRUCTURE_MIX"], "cws": reid["CWS"],
            "paper_lambda_g": cling["PAPER_LAMBDA_G"], "paper_lambda_r": cling["PAPER_LAMBDA_R"]}


def save_eval_record(cfg, results, *, checkpoint, checkpoint_iteration=None):
    """Save full-precision returned metrics with the actual file evaluated.

    Call on rank zero after eval-only. The evaluation process seed does not identify
    the seed that trained an imported checkpoint.
    """
    by_dataset = results
    if len(cfg.DATASETS.TEST) == 1:
        by_dataset = {cfg.DATASETS.TEST[0]: results}
    native = {name: {k: float(v) for k, v in values["search"].items()}
              for name, values in by_dataset.items() if "search" in values}
    if not native:
        return
    path = Path(checkpoint)
    record = {
        "format": "cling-checkpoint-evaluation-v1",
        "datasets": native, "protocol": protocol(cfg), "paper_readout": paper_readout(cfg),
        "paper_method_only": cfg["PERSON_SEARCH"]["REID"]["CLING"].get("PAPER_METHOD_ONLY"),
        "strict_base": cfg["PERSON_SEARCH"]["REID"]["CLING"].get("STRICT_BASE", False),
        "training_seed": None,
        "evaluation_seed": int(cfg.SEED),
        "checkpoint": {"name": path.name, "sha256": file_hash(path),
                       "iteration": checkpoint_iteration},
    }
    out = Path(cfg.OUTPUT_DIR) / "evaluation.json"
    temp = out.with_suffix(".json.tmp")
    temp.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(out)
