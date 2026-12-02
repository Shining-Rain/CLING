"""Train CLING or evaluate a model trained with the selected configuration."""
import logging
import os
import re
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parent)
os.environ.setdefault("CLING_DATA_ROOT", os.path.join(_REPO_ROOT, "Data"))
os.environ.setdefault("CLING_CLIP_ROOT", os.path.join(_REPO_ROOT, "weights"))
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
import torch.multiprocessing as mp
mp.set_sharing_strategy("file_system")
os.environ.setdefault("TORCH_DISTRIBUTED_DEBUG", "OFF")
import psd2.utils.comm as comm
from psd2.checkpoint import DetectionCheckpointer
from psd2.config import get_cfg
from psd2.data import MetadataCatalog
from psd2.engine import (
    DefaultTrainer,
    default_argument_parser,
    default_setup,
    launch,
)
from psd2.evaluation import (
    InfDetEvaluator,
    PrwQueryEvaluator,
    CuhkQueryEvaluator,
    DatasetEvaluators,
    verify_results,
    PrwQueryEvaluatorP,
    CuhkQueryEvaluatorP,
)


def _install_cling_runtime_env(cfg, *, eval_only=False):
    """Install fixed runtime flags that do not alter CLING components."""
    os.environ["PSD2_OUTPUT_DIR"] = str(cfg.OUTPUT_DIR)
    os.environ["PSD2_EVAL_ONLY"] = "1" if eval_only else "0"
    os.environ["CLING_REQUIRE_REAL_CUHK"] = "1" if cfg.PERSON_SEARCH.REID.CLING.TRAIN_FROM_START else "0"


def _resolve_repo_path(path):
    """Resolve local relative paths against the repository root."""
    if not path or os.path.isabs(path) or "://" in path:
        return path
    return os.path.normpath(os.path.join(_REPO_ROOT, path))


def build_evaluator(cfg, dataset_name, output_folder=None):
    """
    Create evaluator(s) for a given dataset.
    This uses the special metadata "evaluator_type" associated with each builtin dataset.
    For your own dataset, you can simply create an evaluator manually in your
    script and do not have to worry about the hacky if-else logic here.
    """
    if output_folder is None:
        output_folder = os.path.join(cfg.OUTPUT_DIR, "inference")
    single_gpu = comm.get_world_size() == 1
    evaluator_list = []
    evaluator_type = MetadataCatalog.get(dataset_name).evaluator_type
    cling_cfg = cfg.PERSON_SEARCH.REID.CLING
    ranking_args = dict(
        strict_base=bool(cling_cfg.STRICT_BASE),
        lambda_g=float(cling_cfg.LAMBDA_G),
        lambda_r=float(cling_cfg.LAMBDA_R),
        paper_rank_mix=float(cling_cfg.PAPER_RANK_MIX),
        paper_additive=bool(cling_cfg.PAPER_ADDITIVE),
        paper_lambda_g=float(cling_cfg.PAPER_LAMBDA_G),
        paper_lambda_r=float(cling_cfg.PAPER_LAMBDA_R),
        paper_strict_iou=bool(cling_cfg.PAPER_STRICT_IOU),
    )
    if evaluator_type == "det":
        evaluator_list.append(
            InfDetEvaluator(
                dataset_name,
                distributed=not single_gpu,
                output_dir=output_folder,
                s_threds=cfg.TEST.DETECTION_SCORE_TS,
                topk=cfg.TEST.DETECTIONS_PER_IMAGE,
                paper_enabled=ranking_args["paper_rank_mix"] > 0,
                strict_base=ranking_args["strict_base"],
            )
        )
    elif evaluator_type == "query":
        fast_query = single_gpu or cling_cfg.PAPER_METHOD_ONLY or cling_cfg.STRICT_BASE
        if "CUHK-SYSU" in dataset_name:
            evaluator_list.append(
                CuhkQueryEvaluatorP(
                    dataset_name,
                    distributed=not single_gpu,
                    output_dir=output_folder,
                    s_threds=cfg.TEST.DETECTION_SCORE_TS,
                    **ranking_args,
                )
                if fast_query
                else CuhkQueryEvaluator(
                    dataset_name,
                    distributed=True,
                    output_dir=output_folder,
                    s_threds=cfg.TEST.DETECTION_SCORE_TS,
                    **ranking_args,
                )
            )
        elif "PRW" in dataset_name:
            evaluator_list.append(
                PrwQueryEvaluatorP(
                    dataset_name,
                    distributed=not single_gpu,
                    output_dir=output_folder,
                    s_threds=cfg.TEST.DETECTION_SCORE_TS,
                    **ranking_args,
                )
                if fast_query
                else PrwQueryEvaluator(
                    dataset_name,
                    distributed=True,
                    output_dir=output_folder,
                    s_threds=cfg.TEST.DETECTION_SCORE_TS,
                    **ranking_args,
                )
            )
        else:
            raise ValueError("Unknown dataset {}".format(dataset_name))
    if len(evaluator_list) == 0:
        raise NotImplementedError(
            "no Evaluator for the dataset {} with the type {}".format(
                dataset_name, evaluator_type
            )
        )
    elif len(evaluator_list) == 1:
        return evaluator_list[0]
    return DatasetEvaluators(evaluator_list)


class Trainer(DefaultTrainer):
    """
    We use the "DefaultTrainer" which contains pre-defined default logic for
    standard training workflow. They may not work for you, especially if you
    are working on a new research project. In that case you can write your
    own training loop. You can use "tools/plain_train_net.py" as an example.
    """

    @classmethod
    def build_evaluator(cls, cfg, dataset_name, output_folder=None):
        return build_evaluator(cfg, dataset_name, output_folder)

    @classmethod
    def build_train_loader(cls, cfg):
        from psd2.data.catalog import MapperCatalog
        from psd2.data.build import build_detection_train_loader

        mapper = MapperCatalog.get(cfg.DATASETS.TRAIN[0])(cfg, is_train=True)
        return build_detection_train_loader(cfg, mapper=mapper)

    @classmethod
    def build_test_loader(cls, cfg, dataset_name):
        from psd2.data.catalog import MapperCatalog
        from psd2.data.build import get_detection_dataset_dicts, trivial_batch_collator
        from psd2.data.common import DatasetFromList, MapDataset
        from psd2.data.samplers import InferenceSampler
        import torch.utils.data as torchdata

        dataset = get_detection_dataset_dicts(
            dataset_name,
            filter_empty=False,
            proposal_files=[
                cfg.DATASETS.PROPOSAL_FILES_TEST[list(cfg.DATASETS.TEST).index(x)]
                for x in dataset_name
            ]
            if cfg.MODEL.LOAD_PROPOSALS
            else None,
        )
        mapper = MapperCatalog.get(dataset_name)(cfg, is_train=False)
        if isinstance(dataset, list):
            dataset = DatasetFromList(dataset, copy=False)
        dataset = MapDataset(dataset, mapper)
        sampler = InferenceSampler(len(dataset))

        batch_sampler = torchdata.sampler.BatchSampler(
            sampler, cfg.TEST.IMS_PER_PROC, drop_last=False
        )
        import os
        test_num_workers = int(os.getenv("TEST_NUM_WORKERS", str(cfg.DATALOADER.NUM_WORKERS)))
        pin_memory = os.getenv("TEST_PIN_MEMORY", str(cfg.DATALOADER.PIN_MEMORY)).lower() in {"1", "true", "yes", "on"}
        persistent_workers = (
            test_num_workers > 0
            and os.getenv("TEST_PERSISTENT_WORKERS", str(cfg.DATALOADER.PERSISTENT_WORKERS)).lower()
            in {"1", "true", "yes", "on"}
        )
        prefetch_factor = int(os.getenv("TEST_PREFETCH_FACTOR", str(cfg.DATALOADER.PREFETCH_FACTOR)))
        worker_kwargs = {
            "num_workers": test_num_workers,
            "pin_memory": pin_memory,
        }
        if test_num_workers > 0:
            worker_kwargs["persistent_workers"] = persistent_workers
            if prefetch_factor > 0:
                worker_kwargs["prefetch_factor"] = prefetch_factor
        data_loader = torchdata.DataLoader(
            dataset,
            batch_sampler=batch_sampler,
            collate_fn=trivial_batch_collator,
            **worker_kwargs,
        )
        return data_loader

    @classmethod
    def build_optimizer(cls, cfg, model):
        from psd2.solver.build import maybe_add_gradient_clipping

        logger = logging.getLogger("psd2.trainer")
        frozen_params = []
        learn_param_keys = []
        param_groups = [{"params": [], "lr": cfg.SOLVER.BASE_LR}] + [
            {"params": [], "lr": cfg.SOLVER.BASE_LR * lf}
            for lf in cfg.SOLVER.LR_FACTORS
        ]
        bias_param_groups = [{"params": [], "lr": cfg.SOLVER.BASE_LR,"weight_decay":cfg.SOLVER.WEIGHT_DECAY_BIAS}] + [
            {"params": [], "lr": cfg.SOLVER.BASE_LR * lf,"weight_decay":cfg.SOLVER.WEIGHT_DECAY_BIAS}
            for lf in cfg.SOLVER.LR_FACTORS
        ]
        freeze_regex = [re.compile(reg) for reg in cfg.SOLVER.FREEZE_PARAM_REGEX]
        lr_group_regex = [re.compile(reg) for reg in cfg.SOLVER.LR_GROUP_REGEX]

        module_params = {}
        if logger.isEnabledFor(logging.INFO):
            for mn, md in model.named_children():
                if mn == "clip_model":
                    for mmn, mmd in md.named_children():
                        if mmn == "visual":
                            for mmmn, mmmd in mmd.named_children():
                                module_params["clip_model.visual." + mmmn] = sum(
                                    param.numel() for param in mmmd.parameters()
                                )
                        else:
                            module_params["clip_model." + mmn] = sum(
                                param.numel() for param in mmd.parameters()
                            )
                else:
                    module_params[mn] = sum(param.numel() for param in md.parameters())

        def _find_match(pkey, prob_regs):
            match_idx = -1
            for mi, mreg in enumerate(prob_regs):
                if re.match(mreg, pkey):
                    assert match_idx == -1, "Ambiguous matching of {}".format(pkey)
                    match_idx = mi
            return match_idx

        for key, value in model.named_parameters(recurse=True):
            match_freeze = _find_match(key, freeze_regex)
            if match_freeze > -1:
                value.requires_grad = False
            if not value.requires_grad:
                frozen_params.append(key)
                continue
            match_learn = _find_match(key, lr_group_regex)
            if match_learn > -1:
                if key.endswith("bias" ):
                    bias_param_groups[match_learn+1]["params"].append(value)
                else:
                    param_groups[match_learn+1]["params"].append(value)
            else:
                if key.endswith("bias" ):
                    bias_param_groups[0]["params"].append(value)
                else:
                    param_groups[0]["params"].append(value)
            learn_param_keys.append(key)
        bias_param_groups = [groups for groups in bias_param_groups if len(groups["params"])>0]
        param_groups=[groups for groups in param_groups if len(groups["params"])>0]+bias_param_groups
        if logger.isEnabledFor(logging.INFO):
            logger.info("Frozen parameters:\n{}".format("\n".join(frozen_params)))
            logger.info("Training parameters:\n{}".format("\n".join(learn_param_keys)))
            logger.info("Total parameters:{}".format(module_params))
        optim = cfg.SOLVER.OPTIM
        if optim == "SGD":
            return maybe_add_gradient_clipping(cfg, torch.optim.SGD)(
                param_groups,
                lr=cfg.SOLVER.BASE_LR,
                momentum=cfg.SOLVER.MOMENTUM,
                nesterov=cfg.SOLVER.NESTEROV,
                weight_decay=cfg.SOLVER.WEIGHT_DECAY,
            )
        elif optim == "Adam":
            return maybe_add_gradient_clipping(cfg, torch.optim.Adam)(
                param_groups,
                lr=cfg.SOLVER.BASE_LR,
                weight_decay=cfg.SOLVER.WEIGHT_DECAY,
            )
        elif optim == "AdamW":
            return maybe_add_gradient_clipping(cfg, torch.optim.AdamW)(
                param_groups,
                lr=cfg.SOLVER.BASE_LR,
                weight_decay=cfg.SOLVER.WEIGHT_DECAY,
            )
        else:
            raise ValueError("Unsupported optimizer {}".format(optim))
        


def _validate_training_start(cfg, args):
    cling = cfg.PERSON_SEARCH.REID.CLING
    if args.eval_only or not cling.TRAIN_FROM_START:
        return

    if args.resume:
        raise ValueError("Training from iteration 0 requires omitting --resume.")
    if cfg.MODEL.WEIGHTS:
        raise ValueError("Training from iteration 0 requires an empty MODEL.WEIGHTS.")
    if cling.PAPER_HEADS_ONLY:
        raise ValueError("Training from iteration 0 requires PAPER_HEADS_ONLY=False.")
    if cling.PAPER_STEP_OFFSET != 0:
        raise ValueError("Training from iteration 0 requires PAPER_STEP_OFFSET=0.")


def setup(args):
    """
    Create configs and perform basic setups.
    """
    cfg = get_cfg()
    cfg.merge_from_file(args.config_file)
    opts = args.opts
    cfg.merge_from_list(opts[1:] if opts[:1] == ["--"] else opts)
    _validate_training_start(cfg, args)
    cfg.OUTPUT_DIR = _resolve_repo_path(cfg.OUTPUT_DIR)
    cfg.MODEL.WEIGHTS = _resolve_repo_path(cfg.MODEL.WEIGHTS)
    _install_cling_runtime_env(cfg, eval_only=args.eval_only)
    cfg.freeze()
    default_setup(cfg, args)
    return cfg


def main(args):
    cfg = setup(args)

    if args.eval_only:
        model = Trainer.build_model(cfg)
        checkpointer = DetectionCheckpointer(model, save_dir=cfg.OUTPUT_DIR)
        path = (checkpointer.get_checkpoint_file() if args.resume and checkpointer.has_checkpoint()
                else cfg.MODEL.WEIGHTS)
        cling = cfg.PERSON_SEARCH.REID.CLING
        if (cling.PAPER_METHOD_ONLY or cling.STRICT_BASE) and not path:
            raise ValueError("Evaluation requires MODEL.WEIGHTS pointing to the trained model for this configuration.")
        state = checkpointer.resume_or_load(cfg.MODEL.WEIGHTS, resume=args.resume) or {}
        iteration = state.get("iteration")
        if iteration is None and isinstance(state.get("trainer"), dict):
            iteration = state["trainer"].get("iteration")
        del state
        res = Trainer.test(cfg, model)
        if comm.is_main_process():
            verify_results(cfg, res)
            if res and path:
                from psd2.evaluation.testing import save_eval_record
                save_eval_record(cfg, res, checkpoint=path, checkpoint_iteration=iteration)
        return res

    """
    If you'd like to do anything fancier than the standard training logic,
    consider writing your own training loop (see plain_train_net.py) or
    subclassing the trainer.
    """
    trainer = Trainer(cfg, model_find_unused_parameters=True)
    trainer.resume_or_load(resume=args.resume)
    return trainer.train()


if __name__ == "__main__":
    parser = default_argument_parser()
    parser.set_defaults(config_file=os.path.join(_REPO_ROOT, "configs", "cuhk.yaml"))
    args = parser.parse_args()
    launch(
            main,
            args.num_gpus,
            num_machines=args.num_machines,
            machine_rank=args.machine_rank,
            dist_url=args.dist_url,
            args=(args,),
        )
