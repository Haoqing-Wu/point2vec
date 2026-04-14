from typing import Dict, List, Optional, Tuple

import pytorch_lightning as pl
import torch
import torch.nn.functional as F

from point2vec.models.point2vec import Point2Vec


class Point2VecRelation(Point2Vec):
    """Point2Vec variant that distills masked-to-visible cross-relation matrices
    from the teacher instead of (or in addition to) individual token embeddings.

    The teacher computes a (M, V) similarity matrix between its masked and visible
    token representations.  The student must match that relational structure from
    its own decoded masked tokens and encoded visible tokens.
    """

    def __init__(
        self,
        # --- all base Point2Vec params (passed through) ---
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
        # --- relation distillation params ---
        relation_lambda: float = 1.0,
        relation_temperature: float = 0.1,
        ssl_lambda: float = 1.0,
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

        self.relation_lambda = relation_lambda
        self.relation_temperature = relation_temperature
        self.ssl_lambda = ssl_lambda

    def relation_distillation_loss(
        self,
        student_masked: torch.Tensor,  # (B, M, C)
        student_visible: torch.Tensor,  # (B, V, C)
        teacher_masked: torch.Tensor,  # (B, M, C)
        teacher_visible: torch.Tensor,  # (B, V, C)
    ) -> torch.Tensor:
        tau = self.relation_temperature

        # L2-normalize so dot product = cosine similarity
        s_m = F.normalize(student_masked, dim=-1)
        s_v = F.normalize(student_visible, dim=-1)
        t_m = F.normalize(teacher_masked, dim=-1)
        t_v = F.normalize(teacher_visible, dim=-1)

        # Cross-relation matrices: (B, M, V)
        student_logits = torch.bmm(s_m, s_v.transpose(1, 2)) / tau
        with torch.no_grad():
            teacher_logits = torch.bmm(t_m, t_v.transpose(1, 2)) / tau
            teacher_prob = F.softmax(teacher_logits, dim=-1)

        student_log_prob = F.log_softmax(student_logits, dim=-1)
        # KL per masked-token row, averaged over batch and masked tokens
        loss = -(teacher_prob * student_log_prob).sum(dim=-1).mean()
        return loss

    def forward(
        self,
        embeddings: torch.Tensor,
        centers: torch.Tensor,
        mask: torch.Tensor,
        teacher_embeddings: Optional[torch.Tensor] = None,
        teacher_centers: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if teacher_embeddings is None:
            teacher_embeddings = embeddings
        if teacher_centers is None:
            teacher_centers = centers

        w = mask.unsqueeze(-1).type_as(embeddings)
        corrupted_embeddings = (1 - w) * embeddings + w * self.mask_token

        if self.hparams.decoder:  # type: ignore
            B, _, C = embeddings.shape
            visible_embeddings = corrupted_embeddings[~mask].reshape(B, -1, C)
            masked_embeddings = corrupted_embeddings[mask].reshape(B, -1, C)

            pos = self.positional_encoding(centers)
            visible_pos = pos[~mask].reshape(B, -1, C)
            masked_pos = pos[mask].reshape(B, -1, C)

            # Student encoder: visible tokens + CLS
            student_tokens, student_pos = self.append_cls_token(visible_embeddings, visible_pos)
            student_output = self.student(student_tokens, student_pos)
            student_encoded = student_output.last_hidden_state
            student_cls = student_encoded[:, 0]
            student_visible_out = student_encoded[:, 1:]  # (B, V, C)

            # Student decoder: visible + masked -> full sequence
            decoder_output = self.decoder(
                torch.cat([student_visible_out, masked_embeddings], dim=1),
                torch.cat([visible_pos, masked_pos], dim=1),
            ).last_hidden_state

            num_masked = masked_embeddings.shape[1]
            student_masked_out = decoder_output[:, -num_masked:]  # (B, M, C)

            # Token-level regression (original d2v loss)
            predictions = self.regressor(student_masked_out.reshape(-1, C))

            # Teacher targets
            teacher_pos = self.positional_encoding(teacher_centers)
            targets_full, teacher_cls = self.generate_targets(teacher_embeddings, teacher_pos)
            targets = targets_full[mask]

            # Split teacher into visible / masked using same mask
            teacher_visible_out = targets_full[~mask].reshape(B, -1, C)
            teacher_masked_out = targets_full[mask].reshape(B, -1, C)

            # Relation distillation: masked-to-visible cross-similarity
            relation_loss = self.relation_distillation_loss(
                student_masked_out, student_visible_out,
                teacher_masked_out, teacher_visible_out,
            )

            cls_ce_loss = self.cls_distillation_loss(student_cls, teacher_cls)

        else:
            pos = self.positional_encoding(centers)

            student_tokens, student_pos = self.append_cls_token(corrupted_embeddings, pos)
            student_output = self.student(student_tokens, student_pos)
            student_encoded = student_output.last_hidden_state
            student_cls = student_encoded[:, 0]
            student_all = student_encoded[:, 1:]  # (B, T, C)

            B, _, C = student_all.shape
            student_visible_out = student_all[~mask].reshape(B, -1, C)
            student_masked_out = student_all[mask].reshape(B, -1, C)

            predictions = self.regressor(student_masked_out.reshape(-1, C))

            teacher_pos = self.positional_encoding(teacher_centers)
            targets_full, teacher_cls = self.generate_targets(teacher_embeddings, teacher_pos)
            targets = targets_full[mask]

            teacher_visible_out = targets_full[~mask].reshape(B, -1, C)
            teacher_masked_out = targets_full[mask].reshape(B, -1, C)

            relation_loss = self.relation_distillation_loss(
                student_masked_out, student_visible_out,
                teacher_masked_out, teacher_visible_out,
            )

            cls_ce_loss = self.cls_distillation_loss(student_cls, teacher_cls)

        return predictions, targets, cls_ce_loss, relation_loss

    def _perform_step(
        self, inputs: torch.Tensor, apply_teacher_view: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        tokens, centers, center_idx = self.tokenizer(inputs, return_center_idx=True)
        mask = self.masking(centers)
        teacher_points = self.build_teacher_points(inputs, apply_teacher_view)
        teacher_tokens, teacher_centers = self.tokenizer(
            teacher_points, center_idx=center_idx
        )
        return self.forward(tokens, centers, mask, teacher_tokens, teacher_centers)

    def training_step(self, batch, batch_idx: int) -> torch.Tensor:
        points, _ = batch
        points = self.train_transformations(points)

        x, y, cls_ce_loss, relation_loss = self._perform_step(points, apply_teacher_view=True)
        ssl_loss = self.loss_func(x, y)
        weighted_cls_ce_loss = self.weighted_cls_ce_loss(cls_ce_loss)
        loss = (
            self.ssl_lambda * ssl_loss
            + weighted_cls_ce_loss
            + self.relation_lambda * relation_loss
        )

        self.log("train/ssl_loss", ssl_loss, on_step=True, on_epoch=True, prog_bar=True)
        self.log("train/cls_ce_loss", cls_ce_loss, on_step=True, on_epoch=True)
        self.log("train/weighted_cls_ce_loss", weighted_cls_ce_loss, on_step=True, on_epoch=True)
        self.log("train/relation_loss", relation_loss, on_step=True, on_epoch=True, prog_bar=True)
        self.log(
            "train/relation_to_ssl_ratio",
            (self.relation_lambda * relation_loss).detach() / ssl_loss.detach().clamp_min(1e-8),
            on_step=True, on_epoch=True,
        )
        self.log("train/loss", loss, on_step=True, on_epoch=True, prog_bar=True)
        self.log("train/pred_std", self.token_std(x))
        self.log("train/target_std", self.token_std(y))
        return loss

    def validation_step(self, batch, batch_idx: int) -> None:
        points, _ = batch
        points = self.val_transformations(points)

        x, y, cls_ce_loss, relation_loss = self._perform_step(points, apply_teacher_view=False)
        ssl_loss = self.loss_func(x, y)
        weighted_cls_ce_loss = self.weighted_cls_ce_loss(cls_ce_loss)
        loss = (
            self.ssl_lambda * ssl_loss
            + weighted_cls_ce_loss
            + self.relation_lambda * relation_loss
        )

        self.log("val/ssl_loss", ssl_loss, on_epoch=True, prog_bar=True)
        self.log("val/cls_ce_loss", cls_ce_loss, on_epoch=True)
        self.log("val/weighted_cls_ce_loss", weighted_cls_ce_loss, on_epoch=True)
        self.log("val/relation_loss", relation_loss, on_epoch=True, prog_bar=True)
        self.log(
            "val/relation_to_ssl_ratio",
            (self.relation_lambda * relation_loss).detach() / ssl_loss.detach().clamp_min(1e-8),
            on_epoch=True,
        )
        self.log("val/loss", loss, on_epoch=True, prog_bar=True)
        self.log("val/pred_std", self.token_std(x))
        self.log("val/target_std", self.token_std(y))
