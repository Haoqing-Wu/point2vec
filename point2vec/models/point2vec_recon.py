from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pytorch_lightning as pl
import torch
import torch.nn as nn
import torch.nn.functional as F
from pytorch_lightning.loggers import WandbLogger
from torch.utils.data import DataLoader

from point2vec.models.point2vec import Point2Vec


def chamfer_distance(pred: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
    """Pure-PyTorch chamfer distance (L2).

    Args:
        pred: (B, N, 3) predicted point cloud
        gt:   (B, M, 3) ground truth point cloud

    Returns:
        Scalar mean chamfer distance.
    """
    # (B, N, M)
    diff = pred.unsqueeze(2) - gt.unsqueeze(1)
    dist = (diff ** 2).sum(-1)
    # pred -> nearest gt, gt -> nearest pred
    d_pred = dist.min(dim=2).values.mean()
    d_gt = dist.min(dim=1).values.mean()
    return d_pred + d_gt


class Point2VecRecon(Point2Vec):
    """Point2Vec with an additional reconstruction decoder.

    A lightweight MLP head takes the **detached** decoder output at masked
    positions and predicts the local point coordinates for each masked patch.
    Chamfer distance against the ground-truth grouped points provides the
    reconstruction loss.  Because the input is detached, gradients flow only
    through the reconstruction head — the student/teacher networks are
    unaffected.
    """

    def __init__(
        self,
        tokenizer_num_groups: int = 64,
        tokenizer_group_size: int = 32,
        tokenizer_group_radius: float | None = None,
        d2v_masking_ratio: float = 0.65,
        d2v_masking_type: str = "rand",
        encoder_dim: int = 384,
        encoder_depth: int = 12,
        encoder_heads: int = 6,
        encoder_dropout: float = 0,
        encoder_attention_dropout: float = 0.05,
        encoder_drop_path_rate: float = 0.25,
        encoder_add_pos_at_every_layer: bool = True,
        decoder: bool = True,
        decoder_depth: int = 4,
        decoder_dropout: float = 0,
        decoder_attention_dropout: float = 0.05,
        decoder_drop_path_rate: float = 0.25,
        decoder_add_pos_at_every_layer: bool = True,
        d2v_target_layers: List[int] = [6, 7, 8, 9, 10, 11],
        d2v_target_layer_part: str = "final",
        d2v_target_layer_norm: Optional[str] = "layer",
        d2v_target_norm: Optional[str] = "layer",
        d2v_ema_tau_max: Optional[float] = 0.9998,
        d2v_ema_tau_min: Optional[float] = 0.99999,
        d2v_ema_tau_epochs: int = 200,
        loss: str = "smooth_l1",
        learning_rate: float = 1e-3,
        cls_ce_lambda: float = 0.5,
        cls_ce_temperature_s: float = 0.1,
        cls_ce_temperature_t: float = 0.04,
        cls_ce_scale_by_temperature_sq: bool = False,
        optimizer_adamw_weight_decay: float = 0.05,
        lr_scheduler_linear_warmup_epochs: int = 80,
        lr_scheduler_linear_warmup_start_lr: float = 1e-6,
        lr_scheduler_cosine_eta_min: float = 1e-6,
        train_transformations: List[str] = [
            "subsample",
            "scale",
            "center",
            "unit_sphere",
            "rotate",
        ],
        val_transformations: List[str] = ["subsample", "center", "unit_sphere"],
        transformation_subsample_points: int = 1024,
        transformation_scale_min: float = 0.8,
        transformation_scale_max: float = 1.2,
        transformation_scale_symmetries: Tuple[int, int, int] = (1, 0, 1),
        transformation_rotate_dims: List[int] = [1],
        transformation_rotate_degs: Optional[int] = None,
        teacher_view_rotation: bool = False,
        teacher_view_rotation_dims: Optional[List[int]] = None,
        teacher_view_rotation_degs: Optional[int] = None,
        transformation_translate: float = 0.2,
        transformation_height_normalize_dim: int = 1,
        svm_validation: Dict[str, pl.LightningDataModule] = {},
        svm_validation_C=0.012,
        fix_estimated_stepping_batches: Optional[int] = None,
        # ---- reconstruction head params ----
        recon_head_dim: int = 256,
        recon_loss_weight: float = 1.0,
    ) -> None:
        super().__init__(
            tokenizer_num_groups=tokenizer_num_groups,
            tokenizer_group_size=tokenizer_group_size,
            tokenizer_group_radius=tokenizer_group_radius,
            d2v_masking_ratio=d2v_masking_ratio,
            d2v_masking_type=d2v_masking_type,
            encoder_dim=encoder_dim,
            encoder_depth=encoder_depth,
            encoder_heads=encoder_heads,
            encoder_dropout=encoder_dropout,
            encoder_attention_dropout=encoder_attention_dropout,
            encoder_drop_path_rate=encoder_drop_path_rate,
            encoder_add_pos_at_every_layer=encoder_add_pos_at_every_layer,
            decoder=decoder,
            decoder_depth=decoder_depth,
            decoder_dropout=decoder_dropout,
            decoder_attention_dropout=decoder_attention_dropout,
            decoder_drop_path_rate=decoder_drop_path_rate,
            decoder_add_pos_at_every_layer=decoder_add_pos_at_every_layer,
            d2v_target_layers=d2v_target_layers,
            d2v_target_layer_part=d2v_target_layer_part,
            d2v_target_layer_norm=d2v_target_layer_norm,
            d2v_target_norm=d2v_target_norm,
            d2v_ema_tau_max=d2v_ema_tau_max,
            d2v_ema_tau_min=d2v_ema_tau_min,
            d2v_ema_tau_epochs=d2v_ema_tau_epochs,
            loss=loss,
            learning_rate=learning_rate,
            cls_ce_lambda=cls_ce_lambda,
            cls_ce_temperature_s=cls_ce_temperature_s,
            cls_ce_temperature_t=cls_ce_temperature_t,
            cls_ce_scale_by_temperature_sq=cls_ce_scale_by_temperature_sq,
            optimizer_adamw_weight_decay=optimizer_adamw_weight_decay,
            lr_scheduler_linear_warmup_epochs=lr_scheduler_linear_warmup_epochs,
            lr_scheduler_linear_warmup_start_lr=lr_scheduler_linear_warmup_start_lr,
            lr_scheduler_cosine_eta_min=lr_scheduler_cosine_eta_min,
            train_transformations=train_transformations,
            val_transformations=val_transformations,
            transformation_subsample_points=transformation_subsample_points,
            transformation_scale_min=transformation_scale_min,
            transformation_scale_max=transformation_scale_max,
            transformation_scale_symmetries=transformation_scale_symmetries,
            transformation_rotate_dims=transformation_rotate_dims,
            transformation_rotate_degs=transformation_rotate_degs,
            teacher_view_rotation=teacher_view_rotation,
            teacher_view_rotation_dims=teacher_view_rotation_dims,
            teacher_view_rotation_degs=teacher_view_rotation_degs,
            transformation_translate=transformation_translate,
            transformation_height_normalize_dim=transformation_height_normalize_dim,
            svm_validation=svm_validation,
            svm_validation_C=svm_validation_C,
            fix_estimated_stepping_batches=fix_estimated_stepping_batches,
        )
        self.save_hyperparameters()

        if not decoder:
            raise ValueError("Point2VecRecon requires decoder=True.")

        group_size = tokenizer_group_size
        self.recon_head = nn.Sequential(
            nn.Linear(encoder_dim, recon_head_dim),
            nn.GELU(),
            nn.Linear(recon_head_dim, group_size * 3),
        )

    def forward(
        self,
        embeddings: torch.Tensor,
        centers: torch.Tensor,
        mask: torch.Tensor,
        groups: torch.Tensor,
        teacher_embeddings: Optional[torch.Tensor] = None,
        teacher_centers: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Args:
            embeddings: (B, T, C) student patch tokens
            centers: (B, T, 3) patch center coordinates
            mask: (B, T) boolean mask
            groups: (B, T, K, 3) local point coordinates per patch (centred)
            teacher_embeddings: (B, T, C)
            teacher_centers: (B, T, 3)

        Returns:
            predictions, targets, cls_ce_loss, recon_loss, recon_pc
            where recon_pc contains world-space point clouds for logging.
        """
        if teacher_embeddings is None:
            teacher_embeddings = embeddings
        if teacher_centers is None:
            teacher_centers = centers

        w = mask.unsqueeze(-1).type_as(embeddings)
        corrupted_embeddings = (1 - w) * embeddings + w * self.mask_token

        B, _, C = embeddings.shape

        if self.hparams.decoder:  # type: ignore
            visible_embeddings = corrupted_embeddings[~mask].reshape(B, -1, C)
            masked_embeddings = corrupted_embeddings[mask].reshape(B, -1, C)

            pos = self.positional_encoding(centers)
            visible_pos = pos[~mask].reshape(B, -1, C)
            masked_pos = pos[mask].reshape(B, -1, C)

            # student encoder
            student_tokens, student_pos = self.append_cls_token(
                visible_embeddings, visible_pos
            )
            student_output = self.student(student_tokens, student_pos)
            student_encoded = student_output.last_hidden_state
            student_cls = student_encoded[:, 0]
            output_embeddings = student_encoded[:, 1:]

            # decoder
            decoder_output_tokens = self.decoder(
                torch.cat([output_embeddings, masked_embeddings], dim=1),
                torch.cat([visible_pos, masked_pos], dim=1),
            ).last_hidden_state

            num_masked = masked_embeddings.shape[1]
            masked_decoder_out = decoder_output_tokens[:, -num_masked:]

            # ssl regression
            predictions = self.regressor(masked_decoder_out.reshape(-1, C))

            # teacher targets
            teacher_pos = self.positional_encoding(teacher_centers)
            targets_full, teacher_cls = self.generate_targets(
                teacher_embeddings, teacher_pos
            )
            targets = targets_full[mask]
            cls_ce_loss = self.cls_distillation_loss(student_cls, teacher_cls)

            # ---- reconstruction (detached – no grad to student/teacher) ----
            K = groups.shape[2]
            gt_groups_masked = groups[mask].reshape(B * num_masked, K, 3)
            pred_points = self.recon_head(masked_decoder_out.detach())
            pred_points = pred_points.reshape(B * num_masked, K, 3)
            recon_loss = chamfer_distance(pred_points, gt_groups_masked)

            # world-space point clouds for wandb logging (first sample only)
            masked_centers = centers[mask].reshape(B, num_masked, 3)
            # (B, num_masked, K, 3) in world space
            pred_world = pred_points.reshape(B, num_masked, K, 3) + masked_centers.unsqueeze(2)
            gt_world = gt_groups_masked.reshape(B, num_masked, K, 3) + masked_centers.unsqueeze(2)
            # visible groups in world space
            visible_groups = groups[~mask].reshape(B, -1, K, 3)
            visible_centers = centers[~mask].reshape(B, -1, 3)
            visible_world = visible_groups + visible_centers.unsqueeze(2)
            recon_pc = {
                "pred_world": pred_world[0].detach(),      # (num_masked, K, 3)
                "gt_world": gt_world[0].detach(),           # (num_masked, K, 3)
                "visible_world": visible_world[0].detach(), # (num_visible, K, 3)
            }
        else:
            raise ValueError("Point2VecRecon requires decoder=True.")

        return predictions, targets, cls_ce_loss, recon_loss, recon_pc

    def _perform_step(
        self, inputs: torch.Tensor, apply_teacher_view: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        tokens, centers, center_idx = self.tokenizer(
            inputs, return_center_idx=True
        )
        mask = self.masking(centers)

        # get raw local point groups for reconstruction ground truth
        groups, _ = self.tokenizer.grouping(inputs, center_idx=center_idx)
        # groups: (B, T, K, 3) — local coords relative to each center

        teacher_points = self.build_teacher_points(inputs, apply_teacher_view)
        teacher_tokens, teacher_centers = self.tokenizer(
            teacher_points, center_idx=center_idx
        )
        return self.forward(
            tokens, centers, mask, groups, teacher_tokens, teacher_centers
        )

    def training_step(self, batch, batch_idx: int) -> torch.Tensor:
        points, _ = batch
        points = self.train_transformations(points)

        x, y, cls_ce_loss, recon_loss, _recon_pc = self._perform_step(
            points, apply_teacher_view=True
        )
        ssl_loss = self.loss_func(x, y)
        weighted_cls_ce_loss = self.weighted_cls_ce_loss(cls_ce_loss)
        weighted_recon_loss = self.hparams.recon_loss_weight * recon_loss  # type: ignore
        loss = ssl_loss + weighted_cls_ce_loss + weighted_recon_loss

        self.log("train/ssl_loss", ssl_loss, on_step=True, on_epoch=True, prog_bar=True)
        self.log(
            "train/cls_ce_loss",
            cls_ce_loss,
            on_step=True,
            on_epoch=True,
            prog_bar=True,
        )
        self.log(
            "train/weighted_cls_ce_loss",
            weighted_cls_ce_loss,
            on_step=True,
            on_epoch=True,
        )
        self.log(
            "train/recon_loss",
            recon_loss,
            on_step=True,
            on_epoch=True,
            prog_bar=True,
        )
        self.log("train/loss", loss, on_step=True, on_epoch=True, prog_bar=True)
        self.log("train/pred_std", self.token_std(x))
        self.log("train/target_std", self.token_std(y))
        return loss

    def validation_step(self, batch, batch_idx: int) -> None:
        points, _ = batch
        points = self.val_transformations(points)

        x, y, cls_ce_loss, recon_loss, recon_pc = self._perform_step(
            points, apply_teacher_view=False
        )
        ssl_loss = self.loss_func(x, y)
        weighted_cls_ce_loss = self.weighted_cls_ce_loss(cls_ce_loss)
        weighted_recon_loss = self.hparams.recon_loss_weight * recon_loss  # type: ignore
        loss = ssl_loss + weighted_cls_ce_loss + weighted_recon_loss

        self.log("val/ssl_loss", ssl_loss, on_epoch=True, prog_bar=True)
        self.log("val/cls_ce_loss", cls_ce_loss, on_epoch=True, prog_bar=True)
        self.log("val/recon_loss", recon_loss, on_epoch=True, prog_bar=True)
        self.log("val/loss", loss, on_epoch=True, prog_bar=True)
        self.log("val/pred_std", self.token_std(x))
        self.log("val/target_std", self.token_std(y))

        # log point clouds to wandb (first batch only per validation epoch)
        if batch_idx == 0:
            self._log_recon_point_clouds(recon_pc)

    def _log_recon_point_clouds(self, recon_pc: Dict[str, torch.Tensor]) -> None:
        import wandb

        logger = None
        for l in self.loggers:
            if isinstance(l, WandbLogger):
                logger = l
                break
        if logger is None:
            return

        # flatten patches -> (N, 3) numpy arrays
        pred_np = recon_pc["pred_world"].reshape(-1, 3).float().cpu().numpy()
        gt_np = recon_pc["gt_world"].reshape(-1, 3).float().cpu().numpy()
        visible_np = recon_pc["visible_world"].reshape(-1, 3).float().cpu().numpy()

        # build Nx6 arrays: [x, y, z, r, g, b]
        # visible = grey(180), gt masked = green, pred masked = red
        visible_rgb = np.broadcast_to(
            np.array([[180, 180, 180]], dtype=np.int32), (len(visible_np), 3)
        )
        gt_rgb = np.broadcast_to(
            np.array([[0, 200, 0]], dtype=np.int32), (len(gt_np), 3)
        )
        pred_rgb = np.broadcast_to(
            np.array([[200, 0, 0]], dtype=np.int32), (len(pred_np), 3)
        )

        gt_cloud = np.concatenate(
            [
                np.hstack([visible_np, visible_rgb]),
                np.hstack([gt_np, gt_rgb]),
            ],
            axis=0,
        )
        pred_cloud = np.concatenate(
            [
                np.hstack([visible_np, visible_rgb]),
                np.hstack([pred_np, pred_rgb]),
            ],
            axis=0,
        )

        logger.experiment.log(
            {
                "val/recon_gt": wandb.Object3D(gt_cloud),
                "val/recon_pred": wandb.Object3D(pred_cloud),
                "trainer/global_step": self.global_step,
            }
        )
