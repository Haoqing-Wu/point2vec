from typing import Dict, List, Optional, Tuple

import pytorch_lightning as pl
import torch
import torch.nn.functional as F

from point2vec.models.point2vec_dino import Point2VecDINO


class Point2VecDINODualView(Point2VecDINO):
    """Point2VecDINO with dual-view consistency and cross-prediction:
    Two differently-masked views go through the shared student encoder.
    Both are distilled against the same teacher, plus:
    - Cosine CLS consistency between the two views
    - Cross-prediction: enc(view1) predicts masked targets of view2 and vice versa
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
        )
        self.save_hyperparameters()

    # ------------------------------------------------------------------
    # Encoder: visible tokens → encoded patches + CLS
    # ------------------------------------------------------------------

    def _student_encode(
        self,
        visible_embeddings: torch.Tensor,
        visible_pos: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Run student encoder on visible tokens.

        Returns:
            output_embeddings: encoded patch tokens (B, V, C)
            student_cls: CLS token (B, C)
        """
        student_tokens, student_pos = self.append_cls_token(
            visible_embeddings, visible_pos
        )
        student_output = self.student(student_tokens, student_pos)
        student_encoded = student_output.last_hidden_state
        student_cls = student_encoded[:, 0]
        output_embeddings = student_encoded[:, 1:]
        return output_embeddings, student_cls

    # ------------------------------------------------------------------
    # Decoder: encoder output + mask tokens → predictions
    # ------------------------------------------------------------------

    def _student_decode(
        self,
        output_embeddings: torch.Tensor,
        masked_embeddings: torch.Tensor,
        visible_pos: torch.Tensor,
        masked_pos: torch.Tensor,
    ) -> torch.Tensor:
        """Run decoder and regressor on encoder output + masked tokens.

        Returns:
            predictions: regressor output for masked positions (B*M, C)
        """
        C = output_embeddings.shape[-1]
        decoder_output = self.decoder(
            torch.cat([output_embeddings, masked_embeddings], dim=1),
            torch.cat([visible_pos, masked_pos], dim=1),
        ).last_hidden_state
        predictions = self.regressor(
            decoder_output[:, -masked_embeddings.shape[1] :].reshape(-1, C)
        )
        return predictions

    # ------------------------------------------------------------------
    # CLS distillation for both views with a single center update
    # ------------------------------------------------------------------

    def _cls_distillation_both_views(
        self,
        student_cls1: torch.Tensor,
        student_cls2: torch.Tensor,
        teacher_cls: torch.Tensor,
    ) -> torch.Tensor:
        temperature_t = self.cls_ce_temperature_t
        temperature_s = self.cls_ce_temperature_s

        # Teacher side — computed once, shared by both views
        with torch.no_grad():
            teacher_logits = self.teacher_cls_head(teacher_cls)
            teacher_logits_centered = (
                teacher_logits - self.teacher_cls_center
            ) / temperature_t
            teacher_prob = F.softmax(teacher_logits_centered, dim=-1)

        # View 1
        s_logits1 = self.student_cls_head(student_cls1) / temperature_s
        loss1 = -(teacher_prob * F.log_softmax(s_logits1, dim=-1)).sum(-1).mean()

        # View 2
        s_logits2 = self.student_cls_head(student_cls2) / temperature_s
        loss2 = -(teacher_prob * F.log_softmax(s_logits2, dim=-1)).sum(-1).mean()

        loss = (loss1 + loss2) / 2

        if self.cls_ce_scale_by_temperature_sq:
            loss = loss * (temperature_s ** 2)

        # Single center update per step
        if self.training:
            with torch.no_grad():
                batch_center = teacher_logits.mean(dim=0)
                self.teacher_cls_center = (
                    self.teacher_center_momentum * self.teacher_cls_center
                    + (1 - self.teacher_center_momentum) * batch_center
                )

        return loss

    # ------------------------------------------------------------------
    # Cross-view contrastive consistency (InfoNCE)
    # ------------------------------------------------------------------

    def _compute_consistency_loss(
        self,
        cls1: torch.Tensor,
        cls2: torch.Tensor,
    ) -> torch.Tensor:
        z1 = F.normalize(cls1, dim=-1)
        z2 = F.normalize(cls2, dim=-1)
        sim = z1 @ z2.T / self.hparams.consistency_temperature  # type: ignore
        labels = torch.arange(sim.shape[0], device=sim.device)
        return (F.cross_entropy(sim, labels) + F.cross_entropy(sim.T, labels)) / 2

    # ------------------------------------------------------------------
    # Loss weighting with linear warmup
    # ------------------------------------------------------------------

    def _weighted_consistency_loss(
        self, consistency_loss: torch.Tensor
    ) -> torch.Tensor:
        warmup: int = self.hparams.consistency_warmup_epochs  # type: ignore
        if warmup > 0 and self.current_epoch < warmup:
            ramp = self.current_epoch / warmup
        else:
            ramp = 1.0
        return self.hparams.consistency_lambda * ramp * consistency_loss  # type: ignore

    def _weighted_cross_prediction_loss(
        self, cross_loss: torch.Tensor
    ) -> torch.Tensor:
        warmup: int = self.hparams.cross_prediction_warmup_epochs  # type: ignore
        if warmup > 0 and self.current_epoch < warmup:
            ramp = self.current_epoch / warmup
        else:
            ramp = 1.0
        return self.hparams.cross_prediction_lambda * ramp * cross_loss  # type: ignore

    # ------------------------------------------------------------------
    # Override _perform_step: two masks, encode/decode split, cross-pred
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

        mask1 = self.masking(centers)
        mask2 = self.masking(centers)

        pos = self.positional_encoding(centers)

        if self.hparams.decoder:  # type: ignore
            # -- Corrupt and split for view 1 --
            w1 = mask1.unsqueeze(-1).type_as(tokens)
            corrupted1 = (1 - w1) * tokens + w1 * self.mask_token
            vis_emb1 = corrupted1[~mask1].reshape(B, -1, C)
            msk_emb1 = corrupted1[mask1].reshape(B, -1, C)
            vis_pos1 = pos[~mask1].reshape(B, -1, C)
            msk_pos1 = pos[mask1].reshape(B, -1, C)

            # -- Corrupt and split for view 2 --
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
            # enc1 context → predict mask2 targets
            pred_cross_1to2 = self._student_decode(enc1, msk_emb2, vis_pos1, msk_pos2)
            # enc2 context → predict mask1 targets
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

    # ------------------------------------------------------------------
    # training / validation steps
    # ------------------------------------------------------------------

    def training_step(self, batch, batch_idx: int) -> torch.Tensor:
        points, _ = batch
        points = self.train_transformations(points)

        (
            pred1, tgt1, pred2, tgt2,
            cross_loss, cls_ce_loss, consistency_loss,
        ) = self._perform_step(points, apply_teacher_view=True)

        ssl_loss = (self.loss_func(pred1, tgt1) + self.loss_func(pred2, tgt2)) / 2
        weighted_cls_ce_loss = self.weighted_cls_ce_loss(cls_ce_loss)
        weighted_consistency_loss = self._weighted_consistency_loss(consistency_loss)
        weighted_cross_loss = self._weighted_cross_prediction_loss(cross_loss)
        loss = (
            ssl_loss
            + weighted_cls_ce_loss
            + weighted_consistency_loss
            + weighted_cross_loss
        )

        self.log("train/ssl_loss", ssl_loss, on_step=True, on_epoch=True, prog_bar=True)
        self.log(
            "train/cls_ce_loss", cls_ce_loss, on_step=True, on_epoch=True, prog_bar=True
        )
        self.log(
            "train/weighted_cls_ce_loss",
            weighted_cls_ce_loss,
            on_step=True,
            on_epoch=True,
        )
        self.log(
            "train/consistency_loss",
            consistency_loss,
            on_step=True,
            on_epoch=True,
        )
        self.log(
            "train/weighted_consistency_loss",
            weighted_consistency_loss,
            on_step=True,
            on_epoch=True,
        )
        self.log(
            "train/cross_loss",
            cross_loss,
            on_step=True,
            on_epoch=True,
            prog_bar=True,
        )
        self.log(
            "train/weighted_cross_loss",
            weighted_cross_loss,
            on_step=True,
            on_epoch=True,
        )
        self.log(
            "train/cls_to_ssl_ratio",
            weighted_cls_ce_loss.detach() / ssl_loss.detach().clamp_min(1e-8),
            on_step=True,
            on_epoch=True,
        )
        self.log("train/loss", loss, on_step=True, on_epoch=True, prog_bar=True)
        self.log("train/pred_std", self.token_std(pred1))
        self.log("train/target_std", self.token_std(tgt1))
        return loss

    def validation_step(self, batch, batch_idx: int) -> None:
        points, _ = batch
        points = self.val_transformations(points)

        (
            pred1, tgt1, pred2, tgt2,
            cross_loss, cls_ce_loss, consistency_loss,
        ) = self._perform_step(points, apply_teacher_view=False)

        ssl_loss = (self.loss_func(pred1, tgt1) + self.loss_func(pred2, tgt2)) / 2
        weighted_cls_ce_loss = self.weighted_cls_ce_loss(cls_ce_loss)
        weighted_consistency_loss = self._weighted_consistency_loss(consistency_loss)
        weighted_cross_loss = self._weighted_cross_prediction_loss(cross_loss)
        loss = (
            ssl_loss
            + weighted_cls_ce_loss
            + weighted_consistency_loss
            + weighted_cross_loss
        )

        self.log("val/ssl_loss", ssl_loss, on_epoch=True, prog_bar=True)
        self.log("val/cls_ce_loss", cls_ce_loss, on_epoch=True, prog_bar=True)
        self.log("val/weighted_cls_ce_loss", weighted_cls_ce_loss, on_epoch=True)
        self.log("val/consistency_loss", consistency_loss, on_epoch=True)
        self.log("val/weighted_consistency_loss", weighted_consistency_loss, on_epoch=True)
        self.log("val/cross_loss", cross_loss, on_epoch=True, prog_bar=True)
        self.log("val/weighted_cross_loss", weighted_cross_loss, on_epoch=True)
        self.log(
            "val/cls_to_ssl_ratio",
            weighted_cls_ce_loss.detach() / ssl_loss.detach().clamp_min(1e-8),
            on_epoch=True,
        )
        self.log("val/loss", loss, on_epoch=True, prog_bar=True)
        self.log("val/pred_std", self.token_std(pred1))
        self.log("val/target_std", self.token_std(tgt1))
