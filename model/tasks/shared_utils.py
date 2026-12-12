import copy
import logging
import os
import os.path as osp
from os.path import join

import torch
from torch.utils.data import ConcatDataset, DataLoader

from utils.optimizer import create_optimizer
from utils.scheduler import create_scheduler

logger = logging.getLogger(__name__)


def get_media_types(datasources):
    """get the media types for for all the dataloaders.

    Args:
        datasources (List): List of dataloaders or datasets.

    Returns: List. The media_types.

    """
    if isinstance(datasources[0], DataLoader):
        datasets = [dataloader.dataset for dataloader in datasources]
    else:
        datasets = datasources
    media_types = [
        dataset.datasets[0].media_type
        if isinstance(dataset, ConcatDataset)
        else dataset.media_type
        for dataset in datasets
    ]

    return media_types


def setup_model(
    config, model_cls, find_unused_parameters=False
):
    logger.info("Creating model")
    config = copy.deepcopy(config)

    model = model_cls(config=config)

    model = model.to(torch.device(config.device))
    model_without_ddp = model
    auto_eval = config.evaluate and config.get('eval_auto_batch', False)
    if config.distributed and not auto_eval:
        model = torch.nn.parallel.DistributedDataParallel(
            model,
            device_ids=[config.gpu],
            find_unused_parameters=find_unused_parameters,  # `False` for image-only task
            gradient_as_bucket_view=True
        )
    optimizer = scheduler = scaler = None
    if not auto_eval:
        optimizer = create_optimizer(config.optimizer, model, config)
        scheduler = create_scheduler(config.scheduler, optimizer)
        scaler = torch.cuda.amp.GradScaler(enabled=config.optimizer.scaler_enable, growth_interval=100)

    start_epoch = 0
    global_step = 0

    # auto resume the latest checkpoint
    if config.get("auto_resume", False):
        logger.info("Auto resuming")
        model_latest = join(config.output_dir, "ckpt_latest.pth")
        model_best = join(config.output_dir, "ckpt_best.pth")
        large_num = -1
        for p in os.listdir(config.output_dir):
            if 'ckpt' in p:
                num = p.split('_')[1].split('.')[0]
                if str.isnumeric(num):
                    if int(num) > large_num:
                        large_num = int(num)
        if large_num != -1:
            model_latest = join(config.output_dir, f"ckpt_{large_num:02d}.pth")
        if osp.isfile(model_latest) and not config.pretrained_path:
            config.pretrained_path = model_latest
            config.resume = True
        elif osp.isfile(model_best) and not config.pretrained_path:
            config.pretrained_path = model_best
            config.resume = True
        else:
            logger.info(f"Not found checkpoint in {config.output_dir}")
    
    if osp.isfile(config.img_projector_path):
        img_projector_sd = torch.load(config.img_projector_path, map_location="cpu")
        msg = model_without_ddp.object_img_proj.load_state_dict(img_projector_sd)
        logger.info(f"Loaded pretrained image projector from {config.img_projector_path}.")

    if osp.isfile(config.pretrained_path):
        checkpoint = torch.load(config.pretrained_path, map_location="cpu")
        state_dict = checkpoint["model"]

        if config.resume:
            optimizer.load_state_dict(checkpoint["optimizer"])
            scheduler.load_state_dict(checkpoint["scheduler"])
            scaler.load_state_dict(checkpoint["scaler"])
            start_epoch = checkpoint["epoch"] + 1
            global_step = checkpoint["global_step"]
        model_state_dict = model_without_ddp.state_dict()
        keys_to_delete = []
        for name, param in state_dict.items():
            if name not in model_state_dict:
                continue
            target_param = model_state_dict[name]
            if param.size() != target_param.size():
                is_vocab_weight = name.endswith(
                    ("embed_tokens.weight", "lm_head.weight")
                )
                can_expand_vocab = (
                    is_vocab_weight
                    and param.ndim == 2
                    and target_param.ndim == 2
                    and param.shape[1:] == target_param.shape[1:]
                    and param.shape[0] < target_param.shape[0]
                )
                if can_expand_vocab:
                    expanded_param = target_param.detach().cpu().clone()
                    expanded_param[: param.shape[0]].copy_(
                        param.to(dtype=expanded_param.dtype)
                    )
                    state_dict[name] = expanded_param
                else:
                    keys_to_delete.append(name)
        logger.info("Checkpoint skipped shape-incompatible weights: %s", keys_to_delete)
        for key in keys_to_delete:
            del state_dict[key]
        msg = model_without_ddp.load_state_dict(state_dict, strict=False)
        logger.info(msg)
        logger.info(f"Loaded checkpoint from {config.pretrained_path}.")
    else:
        raise FileNotFoundError(f"Required initialization checkpoint missing: {config.pretrained_path}")

    eval_checkpoint = config.get("eval_checkpoint") or (config.get("sft_checkpoint") if config.evaluate else None)
    if eval_checkpoint:
        if not config.evaluate or config.resume:
            raise ValueError("eval_checkpoint requires evaluate=True and resume=False")
        checkpoint = torch.load(eval_checkpoint, map_location="cpu")
        state_dict = checkpoint["model"]
        required = {name for name, p in model_without_ddp.named_parameters() if p.requires_grad}
        missing = required.difference(state_dict)
        if missing:
            raise ValueError(f"Eval checkpoint is missing trainable tensors: {sorted(missing)}")
        incompatible = model_without_ddp.load_state_dict(state_dict, strict=False)
        if incompatible.unexpected_keys:
            raise ValueError(f"Unexpected eval checkpoint tensors: {incompatible.unexpected_keys}")
        start_epoch = int(checkpoint["epoch"]) + 1
        global_step = int(checkpoint["global_step"])
        logger.info("Loaded fine-tuned eval checkpoint %s (epoch=%s, step=%s)",
                    eval_checkpoint, start_epoch - 1, global_step)

    return (
        model,
        model_without_ddp,
        optimizer,
        scheduler,
        scaler,
        start_epoch,
        global_step,
    )
