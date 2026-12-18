import sys
from typing import Any, Dict, List, Tuple

import hydra
import lightning as L
import rootutils
from lightning import LightningDataModule, LightningModule, Trainer
from lightning.pytorch.loggers import Logger
from omegaconf import DictConfig

PROJECT_ROOT = rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)
sys.path.remove(str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT))
# ------------------------------------------------------------------------------------ #
# the setup_root above is equivalent to:
# - adding project root dir to PYTHONPATH
#       (so you don't need to force user to install project as a package)
#       (necessary before importing any local modules e.g. `from src import utils`)
# - setting up PROJECT_ROOT environment variable
#       (which is used as a base for paths in "configs/paths/default.yaml")
#       (this way all filepaths are the same no matter where you run the code)
# - loading environment variables from ".env" in root dir
#
# you can remove it if you:
# 1. either install project as a package or move entry files to project root dir
# 2. set `root_dir` to "." in "configs/paths/default.yaml"
#
# more info: https://github.com/ashleve/rootutils
# ------------------------------------------------------------------------------------ #

import json
from pathlib import Path

from omegaconf import open_dict

from src.data.disfor_datamodule import DISFORDataModule
from src.models.pretrained import load_pretrained, read_state_dict
from src.utils import (
    RankedLogger,
    instantiate_loggers,
    log_hyperparameters,
    register_resolvers,
)
from src.utils.operational_evaluation import evaluate_operational_checkpoint

register_resolvers()

log = RankedLogger(__name__, rank_zero_only=True)


def _run_evaluation_stage(
    *,
    trainer: Trainer,
    model: LightningModule,
    datamodule: LightningDataModule,
    evaluation_stage: str,
) -> None:
    if evaluation_stage == "test":
        log.info("Starting testing!")
        trainer.test(model=model, datamodule=datamodule)
    elif evaluation_stage == "validate":
        log.info("Starting validation!")
        trainer.validate(model=model, datamodule=datamodule)
    else:
        raise ValueError(
            f"evaluation_stage must be either 'test' or 'validate', got {evaluation_stage!r}."
        )


def _load_model(cfg: DictConfig) -> tuple[LightningModule, dict[str, Any] | None]:
    """Build the evaluated model and load its weights without running pickled code.

    Returns:
        The model and, for pretrained weights, the binary filter shipped with them.
    """
    pretrained = cfg.get("pretrained") or {}
    ckpt_path = cfg.get("ckpt_path")
    if pretrained.get("name"):
        assert ckpt_path is None, "Set either ckpt_path or pretrained.name, not both."
        log.info(f"Loading pretrained <{pretrained.name}> fold {pretrained.fold}")
        loaded = load_pretrained(
            str(pretrained.name),
            int(pretrained.fold),
            pretrained.get("revision"),
            repo_id=str(pretrained.repo_id),
        )
        with open_dict(cfg):
            cfg.model = loaded.config.model
        return loaded.model, loaded.binary_filter

    assert ckpt_path, "Set ckpt_path or pretrained.name to choose the evaluated weights."
    log.info(f"Instantiating model <{cfg.model._target_}>")
    model: LightningModule = hydra.utils.instantiate(cfg.model)
    model.load_state_dict(
        read_state_dict(ckpt_path, weights_only=cfg.get("checkpoint_weights_only", True))
    )
    return model, None


def _binary_filter_path(cfg: DictConfig, pretrained_filter: dict[str, Any] | None) -> Path | None:
    """Resolve ``cfg.binary_filter``: refit on train, or reuse saved thresholds.

    ``auto`` reuses the thresholds shipped with pretrained weights and refits them for
    any other checkpoint.
    """
    choice = str(cfg.get("binary_filter", "auto"))
    if choice == "auto":
        choice = "refit" if pretrained_filter is None else "pretrained"
    if choice == "refit":
        return None
    if choice == "pretrained":
        assert pretrained_filter is not None, "binary_filter=pretrained requires pretrained.name."
        path = Path(cfg.paths.output_dir) / "binary_filter" / "pretrained_binary_filter.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(pretrained_filter, indent=2), encoding="utf-8")
        return path
    path = Path(choice).expanduser()
    assert path.is_file(), (
        f"binary_filter must be auto, refit, pretrained or a file, got {choice!r}."
    )
    return path


def evaluate(cfg: DictConfig) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Evaluates given checkpoint on a datamodule testset.

    :param cfg: DictConfig configuration composed by Hydra.
    :return: Tuple[dict, dict] with metrics and dict with all instantiated objects.
    """
    # set seed for random number generators in pytorch, numpy and python.random
    if cfg.get("seed") is not None:
        L.seed_everything(cfg.seed, workers=True)

    log.info(f"Instantiating datamodule <{cfg.data._target_}>")
    datamodule: LightningDataModule = hydra.utils.instantiate(cfg.data)

    model, pretrained_filter = _load_model(cfg)

    log.info("Instantiating loggers...")
    logger: List[Logger] = instantiate_loggers(cfg.get("logger"))

    log.info(f"Instantiating trainer <{cfg.trainer._target_}>")
    trainer: Trainer = hydra.utils.instantiate(cfg.trainer, logger=logger)

    object_dict = {
        "cfg": cfg,
        "datamodule": datamodule,
        "model": model,
        "logger": logger,
        "trainer": trainer,
    }

    if logger:
        log.info("Logging hyperparameters!")
        log_hyperparameters(object_dict)

    if (
        cfg.get("evaluation_stage", "test") == "test"
        and isinstance(datamodule, DISFORDataModule)
        and datamodule.dataset_kind == "dense_timeseries"
    ):
        evaluate_operational_checkpoint(
            trainer,
            model,
            datamodule,
            cfg,
            ckpt_path=None,
            binary_filter_path=_binary_filter_path(cfg, pretrained_filter),
        )
    else:
        _run_evaluation_stage(
            trainer=trainer,
            model=model,
            datamodule=datamodule,
            evaluation_stage=cfg.get("evaluation_stage", "test"),
        )

    # for predictions use trainer.predict(...)
    # predictions = trainer.predict(model=model, dataloaders=dataloaders, ckpt_path=cfg.ckpt_path)

    metric_dict = trainer.callback_metrics

    return metric_dict, object_dict


@hydra.main(version_base="1.3", config_path="../configs", config_name="eval.yaml")
def main(cfg: DictConfig) -> None:
    """Main entry point for evaluation.

    :param cfg: DictConfig configuration composed by Hydra.
    """
    evaluate(cfg)


if __name__ == "__main__":
    main()
