from typing import Dict, List, Optional, Tuple

import pytorch_lightning as pl
import torch

from point2vec.models.point2vec_dino_dv import Point2VecDINODualView
from point2vec.modules.masking import PointcloudMasking


class Point2VecDINODualViewAsym(Point2VecDINODualView):
    """Point2VecDINODualView with asymmetric masking:
    View 1 uses random uniform masking (sparse global coverage).
    View 2 uses block masking (dense local region, simulating occlusion).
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
        d2v_ema_tau_max: Optional[float] = 0.99999,
        d2v_ema_tau_min: Optional[float] = 0.9998,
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
        # Dual-view consistency params
        consistency_lambda: float = 0.5,
        consistency_warmup_epochs: int = 80,
        consistency_temperature: float = 0.1,
        # Cross-prediction params
        cross_prediction_lambda: float = 0.3,
        cross_prediction_warmup_epochs: int = 80,
        # Asymmetric masking params (view 2)
        view2_masking_ratio: float = 0.5,
        view2_masking_type: str = "block",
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
            cls_proj_hidden_dim=cls_proj_hidden_dim,
            cls_proj_bottleneck_dim=cls_proj_bottleneck_dim,
            teacher_center_momentum=teacher_center_momentum,
            consistency_lambda=consistency_lambda,
            consistency_warmup_epochs=consistency_warmup_epochs,
            consistency_temperature=consistency_temperature,
            cross_prediction_lambda=cross_prediction_lambda,
            cross_prediction_warmup_epochs=cross_prediction_warmup_epochs,
        )
        self.save_hyperparameters()

        # View 2 masking: block masking at lower ratio
        self.masking_view2 = PointcloudMasking(
            ratio=view2_masking_ratio, type=view2_masking_type
        )

    # ------------------------------------------------------------------
    # Override _perform_step: view1=rand, view2=block
    # ------------------------------------------------------------------

    def _perform_step(
        self, inputs: torch.Tensor, apply_teacher_view: bool = False
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        """Returns: (pred1, tgt1, pred2, tgt2, cross_loss, cls_ce_loss,
        consistency_loss)"""
        tokens, centers, center_idx = self.tokenizer(inputs, return_center_idx=True)
        B, _, C = tokens.shape

        mask1 = self.masking(centers)           # rand 65%
        mask2 = self.masking_view2(centers)     # block 50%

        pos = self.positional_encoding(centers)

        if self.hparams.decoder:  # type: ignore
            # -- Corrupt and split for view 1 (rand) --
            w1 = mask1.unsqueeze(-1).type_as(tokens)
            corrupted1 = (1 - w1) * tokens + w1 * self.mask_token
            vis_emb1 = corrupted1[~mask1].reshape(B, -1, C)
            msk_emb1 = corrupted1[mask1].reshape(B, -1, C)
            vis_pos1 = pos[~mask1].reshape(B, -1, C)
            msk_pos1 = pos[mask1].reshape(B, -1, C)

            # -- Corrupt and split for view 2 (block) --
            w2 = mask2.unsqueeze(-1).type_as(tokens)
            corrupted2 = (1 - w2) * tokens + w2 * self.mask_token
            vis_emb2 = corrupted2[~mask2].reshape(B, -1, C)
            msk_emb2 = corrupted2[mask2].reshape(B, -1, C)
            vis_pos2 = pos[~mask2].reshape(B, -1, C)
            msk_pos2 = pos[mask2].reshape(B, -1, C)

            # -- Encode both views (2 encoder passes) --
            enc1, cls1 = self._student_encode(vis_emb1, vis_pos1)
            enc2, cls2 = self._student_encode(vis_emb2, vis_pos2)

            # -- Self-decode (2 decoder passes) --
            pred_self1 = self._student_decode(enc1, msk_emb1, vis_pos1, msk_pos1)
            pred_self2 = self._student_decode(enc2, msk_emb2, vis_pos2, msk_pos2)

            # -- Cross-decode (2 decoder passes) --
            # enc1 (rand, sparse global) → predict block-masked positions
            pred_cross_1to2 = self._student_decode(enc1, msk_emb2, vis_pos1, msk_pos2)
            # enc2 (block, dense local) → predict rand-masked positions
            pred_cross_2to1 = self._student_decode(enc2, msk_emb1, vis_pos2, msk_pos1)

        else:
            # No decoder: no cross-prediction, just two encoder passes
            w1 = mask1.unsqueeze(-1).type_as(tokens)
            corrupted1 = (1 - w1) * tokens + w1 * self.mask_token
            tokens1, pos1 = self.append_cls_token(corrupted1, pos)
            out1 = self.student(tokens1, pos1)
            cls1 = out1.last_hidden_state[:, 0]
            pred_self1 = self.regressor(out1.last_hidden_state[:, 1:][mask1])

            w2 = mask2.unsqueeze(-1).type_as(tokens)
            corrupted2 = (1 - w2) * tokens + w2 * self.mask_token
            tokens2, pos2 = self.append_cls_token(corrupted2, pos)
            out2 = self.student(tokens2, pos2)
            cls2 = out2.last_hidden_state[:, 0]
            pred_self2 = self.regressor(out2.last_hidden_state[:, 1:][mask2])

            pred_cross_1to2 = None
            pred_cross_2to1 = None

        # -- Teacher targets (computed once on full unmasked input) --
        teacher_points = self.build_teacher_points(inputs, apply_teacher_view)
        teacher_tokens, teacher_centers = self.tokenizer(
            teacher_points, center_idx=center_idx
        )
        teacher_pos = self.positional_encoding(teacher_centers)
        targets_full, teacher_cls = self.generate_targets(teacher_tokens, teacher_pos)

        targets1 = targets_full[mask1]
        targets2 = targets_full[mask2]

        # -- Cross-prediction loss --
        if pred_cross_1to2 is not None:
            cross_loss = (
                self.loss_func(pred_cross_1to2, targets2)
                + self.loss_func(pred_cross_2to1, targets1)
            ) / 2
        else:
            cross_loss = torch.tensor(0.0, device=tokens.device)

        # -- CLS distillation (averaged, single center update) --
        cls_ce_loss = self._cls_distillation_both_views(cls1, cls2, teacher_cls)

        # -- Cross-view CLS consistency (InfoNCE) --
        consistency_loss = self._compute_consistency_loss(cls1, cls2)

        return (
            pred_self1,
            targets1,
            pred_self2,
            targets2,
            cross_loss,
            cls_ce_loss,
            consistency_loss,
        )
