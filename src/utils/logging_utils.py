from typing import Any, Dict

from lightning_utilities.core.rank_zero import rank_zero_only
from omegaconf import OmegaConf
from torch import nn
from torch.nn.parameter import UninitializedParameter

from src.utils import pylogger

log = pylogger.RankedLogger(__name__, rank_zero_only=True)


def _count_initialized_parameters(model: nn.Module) -> dict[str, int]:
    """Count model parameters without materializing lazy modules.

    Args:
        model: Module whose parameters should be counted.

    Returns:
        Counts for initialized total, trainable, non-trainable, and skipped lazy
        parameters.
    """
    counts = {
        "total": 0,
        "trainable": 0,
        "non_trainable": 0,
        "uninitialized": 0,
    }
    for parameter in model.parameters():
        if isinstance(parameter, UninitializedParameter):
            counts["uninitialized"] += 1
            continue

        num_parameters = parameter.numel()
        counts["total"] += num_parameters
        if parameter.requires_grad:
            counts["trainable"] += num_parameters
        else:
            counts["non_trainable"] += num_parameters

    return counts


@rank_zero_only
def log_hyperparameters(object_dict: Dict[str, Any]) -> None:
    """Controls which config parts are saved by Lightning loggers.

    Additionally saves:
        - Number of model parameters

    :param object_dict: A dictionary containing the following objects:
        - `"cfg"`: A DictConfig object containing the main config.
        - `"model"`: The Lightning model.
        - `"trainer"`: The Lightning trainer.
    """
    hparams = {}

    cfg = OmegaConf.to_container(object_dict["cfg"], resolve=True)
    model = object_dict["model"]
    trainer = object_dict["trainer"]

    if not trainer.logger:
        log.warning("Logger not found! Skipping hyperparameter logging...")
        return

    hparams["model"] = cfg["model"]

    # save number of initialized model parameters
    parameter_counts = _count_initialized_parameters(model)
    hparams["model/params/total"] = parameter_counts["total"]
    hparams["model/params/trainable"] = parameter_counts["trainable"]
    hparams["model/params/non_trainable"] = parameter_counts["non_trainable"]
    hparams["model/params/uninitialized"] = parameter_counts["uninitialized"]

    hparams["data"] = cfg["data"]
    hparams["trainer"] = cfg["trainer"]

    hparams["callbacks"] = cfg.get("callbacks")

    hparams["task_name"] = cfg.get("task_name")
    hparams["tags"] = cfg.get("tags")
    hparams["ckpt_path"] = cfg.get("ckpt_path")
    hparams["seed"] = cfg.get("seed")

    # send hparams to all loggers
    for logger in trainer.loggers:
        logger.log_hyperparams(hparams)
