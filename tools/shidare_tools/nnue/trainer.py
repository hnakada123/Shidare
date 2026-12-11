"""Shidare NNUE v3/v4 GPU 学習器（TrainConfig・名前付き param group・原子的自己記述チェックポイント）。"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import math
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F

from .. import sdata
from ..files import (atomic_temp_path, changed_sources, code_fingerprint, digest_file, digest_files,
                     frozen_manifest, write_json)
from .format import BUCKETS, EVAL_SCALE
from .model import KREL_FEATURES, KZONE_FEATURES, ShidareNnueV3, export
from .sidecars import SidecarBundle

LOG = '[train_nnue_gpu]'


@dataclass
class TrainConfig:
    data: list[str]
    output: str
    data_weights: list[float] | None = None
    checkpoint: str = ''
    resume: str = ''
    sdata_lib: str = ''
    l1_half: int = 256
    l2: int = 32
    activation: str = 'pairwise'
    epochs: int = 14
    warmup_epochs: int = 4
    batch_size: int = 4096
    base_lr: float = 4e-3
    lr: float = 8e-4
    min_lr: float = 2e-5
    eval_weight: float = 0.90
    endgame_eval_weight: float | None = None
    cp_loss_weight: float = 0.10
    loss_type: str = 'bce'
    val_percent: int = 5
    mirror_prob: int = 50
    no_factorizer: bool = False
    no_kzone: bool = False
    krel_wd: float = 0.08
    kzone_wd: float = 0.20
    spec_wd: float = 3.0
    spec_lr: float = 3e-4
    spec_eps: float = 1e-3
    spec_psqt_grad_scale: float = 1.0
    stage2_warmup_frac: float = 0.15
    l1_dropout: float = 0.0
    swa_epochs: int = 0
    patience: int = 4
    seed: int = 42
    device: str = 'cpu'
    td_sidecars: list[str] | None = None
    td_blend: float = 0.0
    summary_json: str = ''
    force: bool = False

    @classmethod
    def from_namespace(cls, args) -> TrainConfig:
        if isinstance(args, cls):
            return args
        data = vars(args)
        return cls(**{field: data[field] for field in cls.__dataclass_fields__ if field in data})


def search_eval_weight(buckets, opening, endgame):
    """Interpolate by the engine's material phase (0 at startpos, 7 at the highest phase)."""
    if endgame is None:
        return opening
    return opening + buckets.float() * ((endgame - opening) / (BUCKETS - 1))


def compute_loss(
    pred_logit: torch.Tensor,
    score_cp: torch.Tensor,
    game_wdl: torch.Tensor,
    eval_weight: float | torch.Tensor,
    cp_loss_weight: float,
    loss_type: str = 'bce',
) -> tuple[torch.Tensor, torch.Tensor]:
    eval_wdl = torch.sigmoid(score_cp / EVAL_SCALE)
    target = eval_weight * eval_wdl + (1.0 - eval_weight) * game_wdl
    if loss_type == 'sf25':
        pred_wdl = torch.sigmoid(pred_logit)
        main_loss = torch.pow((pred_wdl - target).abs() + 1e-7, 2.5).mean()
    elif loss_type == 'wdl_mse':
        pred_wdl = torch.sigmoid(pred_logit)
        main_loss = (pred_wdl - target).pow(2).mean()
    else:
        main_loss = F.binary_cross_entropy_with_logits(pred_logit, target)
    if cp_loss_weight > 0.0:
        cp_anchor = F.huber_loss(pred_logit, score_cp / EVAL_SCALE, delta=2.0)
        loss = main_loss + cp_loss_weight * cp_anchor
    else:
        loss = main_loss
    cp_mae = (pred_logit * EVAL_SCALE - score_cp).abs().mean()
    return loss, cp_mae


@dataclass
class Stage:
    name: str        # 'S1' (FT_spec frozen) or 'S2' (all weights)
    epochs: range    # 1-based epoch numbers
    use_spec: bool


def plan_stages(epochs, warmup_epochs):
    stages = [Stage('S1', range(1, min(warmup_epochs, epochs) + 1), False),
              Stage('S2', range(warmup_epochs + 1, epochs + 1), True)]
    return [stage for stage in stages if stage.epochs]


@dataclass
class Optimizers:
    main: torch.optim.Optimizer
    schedule: object
    spec: torch.optim.Optimizer | None = None
    spec_schedule: object | None = None

    def zero_grad(self):
        for optimizer in (self.main, self.spec):
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)

    def step(self):
        for optimizer in (self.main, self.spec):
            if optimizer is not None:
                optimizer.step()

    def advance_schedule(self):
        for schedule in (self.schedule, self.spec_schedule):
            if schedule is not None:
                schedule.step()

    def group_lr(self, name: str) -> float | None:
        for optimizer in (self.main, self.spec):
            if optimizer is None:
                continue
            for group in optimizer.param_groups:
                if group.get('name') == name:
                    return float(group['lr'])
        return None

    @property
    def lr(self) -> float:
        spec_lr = self.group_lr('ft_spec')
        if spec_lr is not None:
            return spec_lr
        return float(self.main.param_groups[0]['lr'])


def build_optimizers(model: ShidareNnueV3, stage: Stage, cfg: TrainConfig,
                     steps_per_epoch: int, warmup_epochs: int) -> Optimizers:
    shared, delta = model.shared_mlp_parameters(), model.delta_mlp_parameters()
    if stage.name == 'S1':
        main = torch.optim.AdamW(
            [
                {'name': 'factorizer', 'params': model.factorizer_parameters() + [model.ft_bias],
                 'lr': cfg.base_lr, 'weight_decay': 0.0},
                {'name': 'shared_mlp', 'params': shared, 'lr': cfg.base_lr * 0.6, 'weight_decay': 1e-5},
                {'name': 'delta_mlp', 'params': delta, 'lr': cfg.base_lr * 0.4, 'weight_decay': 1e-4},
            ],
            betas=(0.9, 0.999),
        )
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
            main, T_max=max(1, steps_per_epoch * warmup_epochs), eta_min=cfg.lr * 0.5
        )
        return Optimizers(main, schedule)

    joint_from_scratch = (warmup_epochs == 0) and (not cfg.resume)
    bias_lr = cfg.lr if joint_from_scratch else cfg.lr * 0.35
    shared_lr = cfg.lr * 0.6 if joint_from_scratch else cfg.lr * 0.35
    delta_lr = cfg.lr * 0.4 if joint_from_scratch else cfg.lr * 0.5
    fact_lr = cfg.lr if joint_from_scratch else cfg.lr * 0.20
    groups = [
        {'name': 'ft_bias', 'params': [model.ft_bias], 'lr': bias_lr, 'weight_decay': 0.0},
        {'name': 'shared_mlp', 'params': shared, 'lr': shared_lr, 'weight_decay': 1e-5},
        {'name': 'delta_mlp', 'params': delta, 'lr': delta_lr, 'weight_decay': 1e-4},
    ]
    if model.ft_base is not None:
        groups.append({'name': 'factorizer', 'params': model.factorizer_parameters(),
                       'lr': fact_lr, 'weight_decay': 0.0})
    main = torch.optim.AdamW(groups, betas=(0.9, 0.999))
    spec = torch.optim.AdamW(
        [{'name': 'ft_spec', 'params': [model.ft_spec.weight], 'lr': cfg.spec_lr, 'weight_decay': 0.0}],
        betas=(0.9, 0.999),
        eps=cfg.spec_eps,
    )
    total_steps = max(1, steps_per_epoch * max(1, cfg.epochs - warmup_epochs))
    warmup_steps = (int(steps_per_epoch * max(0.0, cfg.stage2_warmup_frac))
                    if (warmup_epochs > 0 or joint_from_scratch) else 0)
    min_ratio = cfg.min_lr / max(1e-12, cfg.lr)

    def lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return max(0.05, float(step + 1) / float(warmup_steps))
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        progress = min(1.0, max(0.0, progress))
        return min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * progress))

    return Optimizers(main, torch.optim.lr_scheduler.LambdaLR(main, lr_lambda),
                      spec, torch.optim.lr_scheduler.LambdaLR(spec, lr_lambda))


def to_device(batch, device):
    """(stm_idx, stm_off, nstm_idx, nstm_off, buckets, scores, wdls) as device tensors."""
    return tuple(torch.from_numpy(array).to(device, non_blocking=True) for array in batch)


def apply_decoupled_decay(model: ShidareNnueV3, optimizers: Optimizers, stage: Stage,
                          cfg: TrainConfig, steps: int):
    """L2 shrinkage of FT_krel / FT_kzone (and FT_spec in S2), using named optimizer groups."""
    with torch.no_grad():
        ft_lr = optimizers.group_lr('factorizer')
        if ft_lr is not None:
            if cfg.krel_wd > 0.0:
                model.ft_krel.weight[:KREL_FEATURES].mul_(max(0.0, 1.0 - steps * ft_lr * cfg.krel_wd))
            if model.ft_kzone is not None and cfg.kzone_wd > 0.0:
                model.ft_kzone.weight[:KZONE_FEATURES].mul_(max(0.0, 1.0 - steps * ft_lr * cfg.kzone_wd))
        spec_lr = optimizers.group_lr('ft_spec')
        if stage.use_spec and cfg.spec_wd > 0.0 and spec_lr is not None:
            model.ft_spec.weight.mul_(max(0.0, 1.0 - steps * spec_lr * cfg.spec_wd))


def train_epoch(model, reader, optimizers, stage, cfg: TrainConfig, device, sidecars: SidecarBundle | None = None):
    """One pass over the shuffled training set; returns (mean loss, mean cp MAE, positions)."""
    use_fact = model.ft_base is not None
    decay_every = max(1, 32768 // cfg.batch_size)
    model.train()
    loss_sum = mae_sum = 0.0
    count = 0
    for step, batch in enumerate(reader.batches(prefetch=4, reuse_buffers=True), 1):
        refs = batch[7] if len(batch) > 7 else None
        stm_i, stm_o, nstm_i, nstm_o, buckets, scores, wdls = to_device(batch[:7], device)
        train_scores = scores
        if sidecars and sidecars.enabled and refs is not None and cfg.td_blend > 0.0:
            td_np, td_mask_np = sidecars.gather(refs)
            td_mask = torch.from_numpy(td_mask_np).to(device, non_blocking=True)
            if td_mask.sum().item() > 0.5:
                td_t = torch.from_numpy(td_np).to(device, non_blocking=True)
                blend = float(cfg.td_blend) * td_mask
                train_scores = (1.0 - blend) * scores + blend * td_t
        optimizers.zero_grad()
        pred = model(stm_i, stm_o, nstm_i, nstm_o, buckets, use_spec=stage.use_spec, use_bucket_deltas=True)
        weight = search_eval_weight(buckets, cfg.eval_weight, cfg.endgame_eval_weight)
        loss, mae = compute_loss(pred, train_scores, wdls, weight, cfg.cp_loss_weight, cfg.loss_type)
        loss.backward()
        if (optimizers.spec is not None and stage.use_spec and cfg.spec_psqt_grad_scale != 1.0
                and model.ft_spec.weight.grad is not None):
            model.ft_spec.weight.grad[:, cfg.l1_half :].mul_(cfg.spec_psqt_grad_scale)
        optimizers.step()
        if step % decay_every == 0:
            if use_fact:
                apply_decoupled_decay(model, optimizers, stage, cfg, decay_every)
            model.clamp_weights_()
        optimizers.advance_schedule()
        n = len(batch[4])
        loss_sum += float(loss.item()) * n
        mae_sum += float(mae.item()) * n
        count += n
    model.clamp_weights_()
    return loss_sum / max(1, count), mae_sum / max(1, count), count


def evaluate(model, reader, use_spec, cfg: TrainConfig, device):
    """Mean validation (loss, cp MAE) in file order; (0, 0) without validation data."""
    if reader.count <= 0:
        return 0.0, 0.0
    reader.reset()
    model.eval()
    loss_sum = mae_sum = 0.0
    count = 0
    with torch.no_grad():
        for batch in reader.batches(prefetch=2, reuse_buffers=True):
            stm_i, stm_o, nstm_i, nstm_o, buckets, scores, wdls = to_device(batch[:7], device)
            pred = model(stm_i, stm_o, nstm_i, nstm_o, buckets, use_spec=use_spec, use_bucket_deltas=True)
            weight = search_eval_weight(buckets, cfg.eval_weight, cfg.endgame_eval_weight)
            loss, mae = compute_loss(pred, scores, wdls, weight, cfg.cp_loss_weight, cfg.loss_type)
            n = len(batch[4])
            loss_sum += float(loss.item()) * n
            mae_sum += float(mae.item()) * n
            count += n
    return loss_sum / max(1, count), mae_sum / max(1, count)


def cpu_state(model):
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def average_states(states):
    """Element-wise mean of floating-point tensors (SWA); other tensors come from the first state."""
    result = {}
    for key, first in states[0].items():
        if first.is_floating_point():
            total = first.double().clone()
            for state in states[1:]:
                total.add_(state[key].double())
            result[key] = (total / float(len(states))).to(first.dtype)
        else:
            result[key] = first.clone()
    return result


def atomic_save_checkpoint(path: Path, payload: dict):
    """自己記述チェックポイントを一意一時ファイル経由で原子的に保存する。"""
    with atomic_temp_path(path) as tmp_path:
        torch.save(payload, tmp_path)


def load_checkpoint(model: ShidareNnueV3, path: Path, device) -> dict:
    """チェックポイントのアーキテクチャ記述（l1_half/l2/activation/factorizer）を検証して strict=True で読む。"""
    ckpt = torch.load(path, map_location=device, weights_only=True)
    expected = model.architecture_metadata()
    for field, value in expected.items():
        if field in ckpt and ckpt[field] != value:
            raise ValueError(
                f'Checkpoint {path} architecture mismatch for {field}: '
                f'checkpoint has {ckpt[field]!r}, current model has {value!r}'
            )
    missing, unexpected = model.load_state_dict(ckpt['model'], strict=True)
    print(f'{LOG} resumed weights from {path} (missing={len(missing)}, unexpected={len(unexpected)})', flush=True)
    return ckpt


def provenance(cfg: TrainConfig, library: Path, sidecars: SidecarBundle, *, entry_file=__file__) -> dict:
    sources = digest_files([*cfg.data, library, *([cfg.resume] if cfg.resume else [])])
    sources.update(sidecars.provenance())
    sources.update(code_fingerprint(entry_file))
    settings = {k: v for k, v in asdict(cfg).items() if k != 'force'}
    settings.update(data=[str(Path(path).resolve()) for path in cfg.data], sdata_lib=str(Path(library).resolve()))
    if cfg.td_sidecars:
        settings['td_sidecars'] = sidecars.manifest_entries()
    return dict(schema_version=1, settings=settings, sources=sources,
                torch_version=torch.__version__, numpy_version=np.__version__)


def train(args, *, entry_file=__file__):
    cfg = TrainConfig.from_namespace(args)
    for weight in (cfg.eval_weight, cfg.endgame_eval_weight):
        if weight is not None and not 0.0 <= weight <= 1.0:
            raise ValueError('Search eval weights must be in [0, 1]')
    if not 0.0 <= cfg.td_blend <= 1.0:
        raise ValueError('--td-blend must be in [0, 1]')
    if cfg.data_weights is not None and (
            len(cfg.data_weights) != len(cfg.data)
            or not all(math.isfinite(w) and w >= 0.0 for w in cfg.data_weights)
            or not any(cfg.data_weights)):
        raise ValueError('--data-weights needs one nonnegative finite multiplier per file and positive total weight')

    sidecars = SidecarBundle(cfg.data, cfg.td_sidecars, dtype=np.int16, cols=1)
    output = Path(cfg.output)
    library = Path(cfg.sdata_lib) if cfg.sdata_lib else sdata.default_library()
    manifest = provenance(cfg, library, sidecars, entry_file=entry_file)
    manifest_path = output.with_name(output.name + '.manifest.json')
    if cfg.force:
        write_json(manifest_path, manifest)
    else:
        try:
            frozen_manifest(manifest_path, manifest)
        except ValueError as error:
            raise ValueError(f'{error}; choose a new --output or use --force') from None

    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    device = torch.device(cfg.device)
    if device.type == 'cuda':
        torch.backends.cudnn.benchmark = True
    use_fact = not cfg.no_factorizer
    use_kzone = use_fact and (not cfg.no_kzone)
    warmup_epochs = cfg.warmup_epochs if (use_fact and not cfg.resume) else 0

    lib = sdata.load_library(library)
    with sdata.SdataReader(lib, cfg.data, cfg.batch_size, False, cfg.val_percent, cfg.mirror_prob,
                           cfg.seed, weights=cfg.data_weights, return_refs=sidecars.enabled) as train_data, \
            sdata.SdataReader(lib, cfg.data, cfg.batch_size, True, cfg.val_percent, 0,
                              cfg.seed + 1, return_refs=False) as val_data:
        fact_desc = 'base+krel+kzone+king' if use_kzone else 'base+krel+king'
        print(
            f'{LOG} device={device} l1_half={cfg.l1_half} l2={cfg.l2} act={cfg.activation} '
            f'td={sidecars.enabled}({cfg.td_blend}) '
            f'factorizer={use_fact}({fact_desc}) '
            f'train={train_data.count:,} val={val_data.count:,} batch={cfg.batch_size} '
            f'epochs={cfg.epochs} (warmup={warmup_epochs}) base_lr={cfg.base_lr} lr={cfg.lr} '
            f'spec_lr={cfg.spec_lr} spec_eps={cfg.spec_eps} spec_wd={cfg.spec_wd} '
            f'eval_w={cfg.eval_weight} cp_w={cfg.cp_loss_weight} loss={cfg.loss_type} swa={cfg.swa_epochs}',
            flush=True,
        )
        if train_data.count == 0:
            raise RuntimeError('No training positions loaded!')

        model = ShidareNnueV3(
            l1_half=cfg.l1_half,
            use_factorizer=use_fact,
            l1_dropout=cfg.l1_dropout,
            use_kzone=use_kzone,
            l2=cfg.l2,
            activation=cfg.activation,
        ).to(device)
        if cfg.resume:
            load_checkpoint(model, Path(cfg.resume), device)

        def save(use_spec, epoch, val_loss, **extra):
            info = export(model, output, use_spec=use_spec, use_bucket_deltas=True)
            if cfg.checkpoint:
                atomic_save_checkpoint(
                    Path(cfg.checkpoint),
                    {
                        'schema_version': 2,
                        'model': model.state_dict(),
                        **model.architecture_metadata(),
                        'epoch': epoch,
                        'val_loss': val_loss,
                        'use_spec': use_spec,
                        'use_bucket_deltas': True,
                        **extra,
                    },
                )
            return info

        steps_per_epoch = max(1, (train_data.count + cfg.batch_size - 1) // cfg.batch_size)
        best_val_loss = float('inf')
        best_stage1_state = None
        swa_pool: list[tuple[float, dict]] = []
        history = []
        export_info = {}
        start = time.perf_counter()
        for stage in plan_stages(cfg.epochs, warmup_epochs):
            if stage.name == 'S2' and warmup_epochs > 0:
                if best_stage1_state is not None:
                    model.load_state_dict({k: v.to(device) for k, v in best_stage1_state.items()})
                    best_stage1_state = None
                    print(f'{LOG} Stage 2: restored best Stage 1 weights (val_loss={best_val_loss:.6f}) '
                          f'and unfroze HalfKA_hm FT_spec (eps={cfg.spec_eps}, lr={cfg.spec_lr})...', flush=True)
                else:
                    print(f'{LOG} Stage 2: unfreezing HalfKA_hm king-specific FT_spec...', flush=True)
            optimizers = build_optimizers(model, stage, cfg, steps_per_epoch, warmup_epochs)
            no_improve_epochs = 0
            for epoch in stage.epochs:
                epoch_start = time.perf_counter()
                train_data.shuffle(cfg.seed + epoch * 10007)
                train_loss, train_mae, trained = train_epoch(
                    model, train_data, optimizers, stage, cfg, device, sidecars)
                val_loss, val_mae = ((train_loss, train_mae) if val_data.count <= 0
                                     else evaluate(model, val_data, stage.use_spec, cfg, device))
                elapsed = time.perf_counter() - epoch_start
                pos_per_sec = trained / max(1e-6, elapsed)
                improved = val_loss < best_val_loss
                if stage.use_spec and cfg.swa_epochs >= 2:
                    if len(swa_pool) < cfg.swa_epochs or val_loss < swa_pool[-1][0]:
                        swa_pool.append((val_loss, cpu_state(model)))
                        swa_pool.sort(key=lambda item: item[0])
                        del swa_pool[cfg.swa_epochs:]
                if improved:
                    best_val_loss = val_loss
                    no_improve_epochs = 0
                    if not stage.use_spec:
                        best_stage1_state = cpu_state(model)
                    export_info = save(stage.use_spec, epoch, val_loss)
                elif stage.use_spec:
                    no_improve_epochs += 1

                history.append({'epoch': epoch, 'stage': stage.name, 'train_loss': train_loss,
                                'train_mae': train_mae, 'val_loss': val_loss, 'val_mae': val_mae,
                                'lr': optimizers.lr, 'pos_per_sec': pos_per_sec, 'best': improved})
                spec_ft_rms = float(model.ft_spec.weight[:, : cfg.l1_half].detach().pow(2).mean().sqrt().item())
                spec_psqt_rms = float(model.ft_spec.weight[:, cfg.l1_half :].detach().pow(2).mean().sqrt().item())
                print(
                    f'[{stage.name}] epoch {epoch:3d}/{cfg.epochs} '
                    f'train_loss={train_loss:.6f} (mae={train_mae:.1f}cp) '
                    f'val_loss={val_loss:.6f} (mae={val_mae:.1f}cp) '
                    f'spec_rms={spec_ft_rms:.4f}/{spec_psqt_rms:.4f} '
                    f'lr={optimizers.lr:.2e} {pos_per_sec:,.0f} pos/s ({elapsed:.1f}s)'
                    + (' *BEST*' if improved else ''),
                    flush=True,
                )
                if stage.use_spec and cfg.patience > 0 and no_improve_epochs >= cfg.patience:
                    print(f'{LOG} early stopping after {no_improve_epochs} Stage 2 epochs without val improvement',
                          flush=True)
                    break

        swa_used = False
        if len(swa_pool) >= 2:
            model.load_state_dict({k: v.to(device) for k, v in average_states([s for _, s in swa_pool]).items()})
            model.clamp_weights_()
            swa_val_loss, swa_val_mae = evaluate(model, val_data, True, cfg, device)
            print(f'[SWA] averaged top-{len(swa_pool)} epochs: val_loss={swa_val_loss:.6f} '
                  f'(mae={swa_val_mae:.1f}cp) vs best_single={best_val_loss:.6f}', flush=True)
            if swa_val_loss < best_val_loss:
                best_val_loss = swa_val_loss
                swa_used = True
                export_info = save(True, -len(swa_pool), swa_val_loss, swa=True)
                print(f'[SWA] *NEW BEST* exported SWA model -> {cfg.output}', flush=True)

        if not output.exists():
            export_info = export(model, output)
        total_time = time.perf_counter() - start
        changed = changed_sources({path: digest for path, digest in manifest['sources'].items()
                                   if not cfg.checkpoint or path != str(Path(cfg.checkpoint).resolve())})
        if changed:
            raise RuntimeError(f'Training inputs or code changed during training: {changed}')
        summary = {
            'output': cfg.output,
            'l1_half': cfg.l1_half,
            'l2': cfg.l2,
            'activation': cfg.activation,
            'train_positions': train_data.count,
            'train_positions_per_file': train_data.file_epoch_counts,
            'val_positions': val_data.count,
            'epochs': cfg.epochs,
            'best_val_loss': best_val_loss,
            'swa_used': swa_used,
            'total_seconds': total_time,
            'export': export_info,
            'history': history,
            'manifest': str(manifest_path),
            'model_sha256': digest_file(output),
        }
    print(
        f'{LOG} DONE in {total_time:.1f}s best_val_loss={best_val_loss:.6f} '
        f'bytes={export_info["bytes"]:,} clipped_ft={export_info["clipped_ft"]} '
        f'clipped_fc={export_info["clipped_fc"]}',
        flush=True,
    )
    if cfg.summary_json:
        write_json(Path(cfg.summary_json), summary)
    return summary


def argument_parser(description='Train Shidare NNUE v3/v4 on CUDA GPU'):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument('--data', nargs='+', required=True, help='One or more .sdata files')
    parser.add_argument('--data-weights', nargs='+', type=float,
                        help='Per-file training draws per epoch as multiples of training positions '
                             '(e.g. 0.5 1 2). Validation visits every held-out record once.')
    parser.add_argument('--output', required=True, help='Output .nnue (SHIDNN01 v3/v4) path')
    parser.add_argument('--checkpoint', default='', help='Optional .pt checkpoint output path')
    parser.add_argument('--resume', default='', help='Optional .pt checkpoint to resume from')
    parser.add_argument('--sdata-lib', default='', help='Path to libshidare_sdata.so')
    parser.add_argument('--l1-half', type=int, default=256, help='FT half width (64..1024, step 64)')
    parser.add_argument('--l2', type=int, default=32, choices=[32, 64], help='FC1 output width (32 or 64)')
    parser.add_argument('--activation', choices=['pairwise', 'screlu'], default='pairwise',
                        help='L1 activation (pairwise=v3, screlu=v4)')
    parser.add_argument('--epochs', type=int, default=14, help='Total training epochs')
    parser.add_argument('--warmup-epochs', type=int, default=4,
                        help='Stage 1 epochs (FT_base + FT_krel + FT_king + shared MLP)')
    parser.add_argument('--batch-size', type=int, default=4096, help='Mini-batch size')
    parser.add_argument('--base-lr', type=float, default=4e-3, help='Stage 1 LR')
    parser.add_argument('--lr', type=float, default=8e-4, help='Stage 2 LR')
    parser.add_argument('--min-lr', type=float, default=2e-5, help='Final cosine LR')
    parser.add_argument('--eval-weight', type=float, default=0.90, help='Blend weight on search eval vs WDL (0..1)')
    parser.add_argument('--endgame-eval-weight', type=float,
                        help='Search eval weight at material bucket 7, interpolated from --eval-weight at bucket 0')
    parser.add_argument('--cp-loss-weight', type=float, default=0.10, help='Huber CP anchor weight')
    parser.add_argument('--loss-type', choices=['bce', 'wdl_mse', 'sf25'], default='bce', help='Primary WDL loss')
    parser.add_argument('--val-percent', type=int, default=5, help='Percent of games held out for validation')
    parser.add_argument('--mirror-prob', type=int, default=50, help='Horizontal mirror augmentation %%')
    parser.add_argument('--no-factorizer', action='store_true', help='Disable virtual factorizers')
    parser.add_argument('--no-kzone', action='store_true', help='Disable FT_kzone virtual factorizer')
    parser.add_argument('--krel-wd', type=float, default=0.08, help='Decoupled L2 shrinkage on FT_krel')
    parser.add_argument('--kzone-wd', type=float, default=0.20, help='Decoupled L2 shrinkage on FT_kzone')
    parser.add_argument('--spec-wd', type=float, default=3.0, help='Decoupled L2 shrinkage on FT_spec')
    parser.add_argument('--spec-lr', type=float, default=3e-4, help='Stage 2 / joint LR for FT_spec')
    parser.add_argument('--spec-eps', type=float, default=1e-3, help='AdamW eps for FT_spec (frequency damping)')
    parser.add_argument('--spec-psqt-grad-scale', type=float, default=1.0,
                        help='Scale factor on FT_spec PSQT grad to match FT grad scale')
    parser.add_argument('--stage2-warmup-frac', type=float, default=0.15, help='Linear LR warmup fraction of 1 epoch')
    parser.add_argument('--l1-dropout', type=float, default=0.0, help='Dropout on Pairwise-CReLU L1 output')
    parser.add_argument('--swa-epochs', type=int, default=0,
                        help='Average top-K best validation checkpoints at end (0=disabled)')
    parser.add_argument('--patience', type=int, default=4, help='Early stopping patience in Stage 2 (0=disabled)')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--td-sidecars', nargs='+',
                        help='Per-file int16 Retrace TD(lambda) target sidecars ("-" to mask)')
    parser.add_argument('--td-blend', type=float, default=0.0,
                        help='Blend factor on TD(lambda) targets during training (0..1)')
    parser.add_argument('--summary-json', default='', help='Optional JSON summary output path')
    parser.add_argument('--force', action='store_true', help='Replace a frozen manifest with a different configuration')
    return parser
