from typing import Dict, List, Optional, Tuple

import pytorch_lightning as pl
import torch
import torch.nn as nn
import torch.nn.functional as F

from point2vec.models.point2vec import Point2Vec
from point2vec.modules.EMA import EMA


class Point2VecDINO(Point2Vec):
    """Point2Vec with DINO-style distillation improvements:
    1. Separate student/teacher projection heads (teacher is EMA of student)
    2. Teacher centering to prevent mode collapse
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
        cls_ce_warmup_epochs: int = 0,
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
        # DINO projection head params
        cls_proj_hidden_dim: int = 2048,
        cls_proj_bottleneck_dim: int = 256,
        # Teacher centering params
        teacher_center_momentum: float = 0.99,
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
            cls_ce_warmup_epochs=cls_ce_warmup_epochs,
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

        # Replace the shared linear cls_head with a deeper student projection head
        del self.cls_head
        self.student_cls_head = nn.Sequential(
            nn.Linear(encoder_dim, cls_proj_hidden_dim),
            nn.GELU(),
            nn.Linear(cls_proj_hidden_dim, cls_proj_hidden_dim),
            nn.GELU(),
            nn.Linear(cls_proj_hidden_dim, cls_proj_bottleneck_dim),
        )

        self.teacher_center_momentum = teacher_center_momentum
        self.register_buffer(
            "teacher_cls_center", torch.zeros(cls_proj_bottleneck_dim)
        )

    def setup(self, stage: Optional[str] = None) -> None:
        super().setup(stage)
        # Build EMA copy of the student projection head for the teacher
        self.teacher_cls_head = EMA(
            self.student_cls_head,
            tau_min=self.hparams.d2v_ema_tau_min or 0,  # type: ignore
            tau_max=self.hparams.d2v_ema_tau_max or 1,  # type: ignore
            tau_steps=(
                self.hparams.fix_estimated_stepping_batches  # type: ignore
                or self.trainer.estimated_stepping_batches
            )
            * (self.hparams.d2v_ema_tau_epochs / self.trainer.max_epochs),  # type: ignore
            update_after_step=0,
            update_every=1,
        )

    def cls_distillation_loss(
        self,
        student_cls: torch.Tensor,
        teacher_cls: torch.Tensor,
    ) -> torch.Tensor:
        temperature_t = self.cls_ce_temperature_t
        temperature_s = self.cls_ce_temperature_s

        student_logits = self.student_cls_head(student_cls) / temperature_s

        with torch.no_grad():
            teacher_logits = self.teacher_cls_head(teacher_cls)
            # Subtract running center before sharpening (DINO centering)
            teacher_logits = (teacher_logits - self.teacher_cls_center) / temperature_t
            teacher_prob = F.softmax(teacher_logits, dim=-1)

        student_log_prob = F.log_softmax(student_logits, dim=-1)
        loss = -(teacher_prob * student_log_prob).sum(dim=-1).mean()

        if self.cls_ce_scale_by_temperature_sq:
            loss = loss * (temperature_s ** 2)

        # Update the running center with the batch mean of raw teacher projections
        with torch.no_grad():
            batch_center = self.teacher_cls_head(teacher_cls).mean(dim=0)
            self.teacher_cls_center = (
                self.teacher_center_momentum * self.teacher_cls_center
                + (1 - self.teacher_center_momentum) * batch_center
            )

        return loss

    def optimizer_step(self, *args, **kwargs) -> None:
        super().optimizer_step(*args, **kwargs)
        # Update teacher projection head EMA (encoder EMA is updated in super())
        self.teacher_cls_head.update()
