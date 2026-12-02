import os
from functools import partial
from pathlib import Path

from .. import mappers
from ..catalog import DatasetCatalog, MapperCatalog, MetadataCatalog
from .cuhk_sysu import load_cuhk_sysu, subset_names as cuhk_sysu_subsets
from .cuhk_sysu_tbps import load_cuhk_sysu_tbps
from .prw import load_prw, subsets as prw_subsets
from .prw_tbps import load_prw_tbps


def _register_splits(prefix, datadir, loader, mapper, splits):
    for split in splits:
        name = f"{prefix}_{split}"
        # GT aliases use the same loader split and differ only during evaluation.
        subset = split.removesuffix("GT")
        DatasetCatalog.register(name, partial(loader, datadir, subset))
        MapperCatalog.register(name, mapper)
        if not subset.startswith("Train"):
            evaluator = "det" if subset == "Gallery" else "query"
            MetadataCatalog.get(name).set(evaluator_type=evaluator)


def register_cuhk_sysu_all(datadir):
    splits = ("Train", "Gallery", "GalleryGT", "TestG50", "TestG50GT",
              "TestG100", "TestG100GT", "TestG4000", "TestG4000GT")
    _register_splits("CUHK-SYSU", datadir, load_cuhk_sysu, mappers.CuhksysuMapper, splits)


def register_cuhk_sysu_tbps_all(datadir):
    splits = ("Train", "Gallery", "GalleryGT", "TestG50", "TestG50GT",
              "TestG100", "TestG100GT", "TestG500", "TestG1000", "TestG2000",
              "TestG4000", "TestG4000GT")
    _register_splits("CUHK-SYSU_TBPS", datadir, load_cuhk_sysu_tbps, mappers.CuhksysuTBPSMapper, splits)


def register_prw_all(datadir):
    splits = ("Train", "Query", "QueryGT", "Gallery", "GalleryGT")
    _register_splits("PRW", datadir, load_prw, mappers.PrwMapper, splits)


def register_prw_tbps_all(datadir):
    splits = ("Train", "TrainXi", "Query", "QueryGT", "Gallery", "GalleryGT")
    _register_splits("PRW_TBPS", datadir, load_prw_tbps, mappers.PrwTBPSMapper, splits)


_repo_root = Path(__file__).resolve().parents[3]
_root = os.environ.get("CLING_DATA_ROOT", str(_repo_root / "Data"))
register_cuhk_sysu_all(os.path.join(_root, "cuhk_sysu"))
register_prw_all(os.path.join(_root, "PRW"))
register_cuhk_sysu_tbps_all(os.path.join(_root, "cuhk_sysu"))
register_prw_tbps_all(os.path.join(_root, "PRW"))
