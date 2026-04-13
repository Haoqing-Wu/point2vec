from typing import Any, Dict, List, Optional, Tuple

import pytorch_lightning as pl
import torch
import torch.nn as nn
import torch.nn.functional as F
from pl_bolts.optimizers.lr_scheduler import LinearWarmupCosineAnnealingLR
from pytorch_lightning.loggers import WandbLogger
from sklearn.svm import SVC
from torch.utils.data import DataLoader

from point2vec.modules.EMA import EMA
from point2vec.modules.masking import PointcloudMasking
from point2vec.modules.pointnet import PointcloudTokenizer
from point2vec.modules.transformer import TransformerEncoder, TransformerEncoderOutput
from point2vec.utils import transforms


class Point2Vec(pl.LightningModule):
    def __init__(
        self,
        tokenizer_num_groups: int = 64,
        tokenizer_group_size: int = 32,
        tokenizer_group_radius: float | None = None,
        d2v_masking_ratio: float = 0.65,
        d2v_masking_type: str = "rand",  # rand, block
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
        d2v_target_layer_part: str = "final",  # ffn, final
        d2v_target_layer_norm: Optional[str] = "layer",  # instance, layer, group, batch
        d2v_target_norm: Optional[str] = "layer",  # instance, layer, group, batch
        d2v_ema_tau_max: Optional[float] = 0.99999,
        d2v_ema_tau_min: Optional[float] = 0.9998,
        d2v_ema_tau_epochs: int = 200,
        loss: str = "smooth_l1",  # smooth_l1, mse
        learning_rate: float = 1e-3,
        cls_ce_lambda: float = 0.5, # Update_3
        cls_ce_temperature_s: float = 0.1, # Update_3
        cls_ce_temperature_t: float = 0.04, # Update_3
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
        ],  # subsample, scale, center, unit_sphere, rotate, translate, height_norm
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
        svm_validation_C=0.012,  # C=0.012 copied from Point-M2AE code
        fix_estimated_stepping_batches: Optional[int] = None,  # multi GPU bug fix
    ) -> None:
        super().__init__()
        self.save_hyperparameters()

        def build_transformation(name: str) -> transforms.Transform:
            if name == "subsample":
                return transforms.PointcloudSubsampling(transformation_subsample_points)
            elif name == "scale":
                return transforms.PointcloudScaling(
                    min=transformation_scale_min, max=transformation_scale_max
                )
            elif name == "center":
                return transforms.PointcloudCentering()
            elif name == "unit_sphere":
                return transforms.PointcloudUnitSphere()
            elif name == "rotate":
                return transforms.PointcloudRotation(
                    dims=transformation_rotate_dims, deg=transformation_rotate_degs
                )
            elif name == "translate":
                return transforms.PointcloudTranslation(transformation_translate)
            elif name == "height_norm":
                return transforms.PointcloudHeightNormalization(
                    transformation_height_normalize_dim
                )
            else:
                raise RuntimeError(f"No such transformation: {name}")

        self.train_transformations = transforms.Compose(
            [build_transformation(name) for name in train_transformations]
        )
        self.val_transformations = transforms.Compose(
            [build_transformation(name) for name in val_transformations]
        )
        teacher_rotate_dims = (
            transformation_rotate_dims
            if teacher_view_rotation_dims is None
            else teacher_view_rotation_dims
        )
        teacher_rotate_degs = (
            transformation_rotate_degs
            if teacher_view_rotation_degs is None
            else teacher_view_rotation_degs
        )
        self.teacher_view_transform = (
            transforms.PointcloudRotation(
                dims=teacher_rotate_dims,
                deg=teacher_rotate_degs,
            )
            if teacher_view_rotation
            else None
        )

        self.positional_encoding = nn.Sequential(
            nn.Linear(3, 128),
            nn.GELU(),
            nn.Linear(128, encoder_dim),
        )

        self.tokenizer = PointcloudTokenizer(
            num_groups=tokenizer_num_groups,
            group_size=tokenizer_group_size,
            group_radius=tokenizer_group_radius,
            token_dim=encoder_dim,
        )

        self.masking = PointcloudMasking(ratio=d2v_masking_ratio, type=d2v_masking_type)

        init_std = 0.02
        self.mask_token = nn.Parameter(torch.zeros(encoder_dim))
        nn.init.trunc_normal_(
            self.mask_token, mean=0, std=init_std, a=-init_std, b=init_std
        )
        # Update_3: add cls token for ViT like architecture---------
        self.cls_token = nn.Parameter(torch.zeros(encoder_dim))
        nn.init.trunc_normal_(self.cls_token, mean=0, std=init_std, a=-init_std, b=init_std)

        self.cls_pos = nn.Parameter(torch.zeros(encoder_dim))
        nn.init.trunc_normal_(self.cls_pos, mean=0, std=init_std, a=-init_std, b=init_std)
        self.cls_head = nn.Linear(encoder_dim, encoder_dim)
        #-----------------------------------------------------------
        dpr = [
            x.item() for x in torch.linspace(0, encoder_drop_path_rate, encoder_depth)
        ]
        decoder_dpr = [
            x.item() for x in torch.linspace(0, decoder_drop_path_rate, decoder_depth)
        ]
        self.student = TransformerEncoder(
            embed_dim=encoder_dim,
            depth=encoder_depth,
            num_heads=encoder_heads,
            qkv_bias=True,
            drop_rate=encoder_dropout,
            attn_drop_rate=encoder_attention_dropout,
            drop_path_rate=dpr,
            add_pos_at_every_layer=encoder_add_pos_at_every_layer,
        )
        if decoder:
            self.decoder = TransformerEncoder(
                embed_dim=encoder_dim,
                depth=decoder_depth,
                num_heads=encoder_heads,
                qkv_bias=True,
                drop_rate=decoder_dropout,
                attn_drop_rate=decoder_attention_dropout,
                drop_path_rate=decoder_dpr,
                add_pos_at_every_layer=decoder_add_pos_at_every_layer,
            )

        if decoder:
            self.regressor = nn.Linear(encoder_dim, encoder_dim)
        else:
            self.regressor = nn.Sequential(
                nn.Linear(encoder_dim, encoder_dim),
                nn.GELU(),
                nn.Linear(encoder_dim, encoder_dim),
            )

        match loss:
            case "mse":
                self.loss_func = nn.MSELoss()
            case "smooth_l1":
                self.loss_func = nn.SmoothL1Loss(beta=2)
            case _:
                raise ValueError(f"Unknown loss: {loss}")
            
        # Update_3: keep separate student and teacher temperatures for cls distillation.
        self.cls_ce_lambda = cls_ce_lambda
        self.cls_ce_temperature_s = cls_ce_temperature_s
        self.cls_ce_temperature_t = cls_ce_temperature_t
        self.cls_ce_scale_by_temperature_sq = cls_ce_scale_by_temperature_sq
        self.cls_ce_warmup_epochs = cls_ce_warmup_epochs
    
    def setup(self, stage: Optional[str] = None) -> None:
        self.teacher = EMA(
            self.student,
            tau_min=0
            if self.hparams.d2v_ema_tau_min is None  # type: ignore
            else self.hparams.d2v_ema_tau_min,  # type: ignore
            tau_max=1
            if self.hparams.d2v_ema_tau_max is None  # type: ignore
            else self.hparams.d2v_ema_tau_max,  # type: ignore
            tau_steps=(
                self.hparams.fix_estimated_stepping_batches  # type: ignore
                or self.trainer.estimated_stepping_batches
            )
            * (self.hparams.d2v_ema_tau_epochs / self.trainer.max_epochs),  # type: ignore
            update_after_step=0,
            update_every=1,
        )
        # Note: there is a bug in Lightning 1.7.7 that causes `self.trainer.estimated_stepping_batches` to crash when using multiple GPUs
        # see: https://github.com/Lightning-AI/lightning/issues/12317
        # Because of that, we allow to workaround this crash by manually setting this value with `fix_estimated_stepping_batches`.

        svm_validation: Dict[str, pl.LightningDataModule] = self.hparams.svm_validation  # type: ignore
        for dataset_name, datamodule in svm_validation.items():
            datamodule.setup("fit")
            for logger in self.loggers:
                if isinstance(logger, WandbLogger):
                    logger.experiment.define_metric("train/*", step_metric="trainer/global_step")
                    logger.experiment.define_metric("val/*", step_metric="trainer/global_step")
                    logger.experiment.define_metric(
                        f"svm_train_acc_{dataset_name}", summary="last,max"
                    )
                    logger.experiment.define_metric(
                        f"svm_val_acc_{dataset_name}", summary="last,max"
                    )

        for logger in self.loggers:
            if isinstance(logger, WandbLogger):
                logger.watch(self)

    # Update_3: prepend cls token and its positional embedding for ViT-like encoding.
    def append_cls_token(
        self,
        tokens: torch.Tensor,
        pos: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B, _, C = tokens.shape
        cls_token = self.cls_token.reshape(1, 1, C).expand(B, -1, -1)
        cls_pos = self.cls_pos.reshape(1, 1, C).expand(B, -1, -1)
        tokens = torch.cat([cls_token, tokens], dim=1)
        pos = torch.cat([cls_pos, pos], dim=1)
        return tokens, pos

    # Update_3: use asymmetric temperatures to sharpen teacher targets and smooth student logits.
    def cls_distillation_loss(
        self,
        student_cls: torch.Tensor,
        teacher_cls: torch.Tensor,
    ) -> torch.Tensor:
        temperature_t = self.cls_ce_temperature_t
        temperature_s = self.cls_ce_temperature_s

        student_logits = self.cls_head(student_cls) / temperature_s
        with torch.no_grad():
            teacher_logits = self.cls_head(teacher_cls) / temperature_t
            teacher_prob = F.softmax(teacher_logits, dim=-1)

        student_log_prob = F.log_softmax(student_logits, dim=-1)
        loss = -(teacher_prob * student_log_prob).sum(dim=-1).mean()
        if self.cls_ce_scale_by_temperature_sq:
            loss = loss * (temperature_s ** 2)
        return loss

    def weighted_cls_ce_loss(self, cls_ce_loss: torch.Tensor) -> torch.Tensor:
        warmup = self.cls_ce_warmup_epochs
        if warmup > 0 and self.current_epoch < warmup:
            ramp = self.current_epoch / warmup
        else:
            ramp = 1.0
        return self.cls_ce_lambda * ramp * cls_ce_loss

    def forward(
        self,
        embeddings: torch.Tensor,
        centers: torch.Tensor,
        mask: torch.Tensor,
        teacher_embeddings: Optional[torch.Tensor] = None,
        teacher_centers: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # tokens: (B, T, C)
        # centers: (B, T, 3)
        # mask: (B, T)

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
            # student encoder output
            student_tokens, student_pos = self.append_cls_token(visible_embeddings, visible_pos)
            student_output = self.student(student_tokens, student_pos)
            student_encoded = student_output.last_hidden_state
            student_cls = student_encoded[:, 0]
            output_embeddings = student_encoded[:, 1:]

            # oringinal Point2Vec masked-token branch
            decoder_output_tokens = self.decoder(
                torch.cat([output_embeddings, masked_embeddings], dim=1),
                torch.cat([visible_pos, masked_pos], dim=1),
            ).last_hidden_state

            predictions = self.regressor(
                decoder_output_tokens[:, -masked_embeddings.shape[1] :].reshape(-1, C)
            )
            # Update_3: keep masked-token regression and add cls-token distillation.
            teacher_pos = self.positional_encoding(teacher_centers)
            targets_full, teacher_cls = self.generate_targets(
                teacher_embeddings, teacher_pos
            )
            targets = targets_full[mask]
            cls_ce_loss = self.cls_distillation_loss(student_cls, teacher_cls)

        else:  # no decoder => like data2vec
            pos = self.positional_encoding(centers)
            student_tokens, student_pos = self.append_cls_token(corrupted_embeddings, pos)
            student_output = self.student(student_tokens, student_pos)
            student_encoded = student_output.last_hidden_state
            student_cls = student_encoded[:, 0]
            output_embeddings = student_encoded[:, 1:]  # (B, T, C)

            predictions = self.regressor(output_embeddings[mask])
            # Update_3: use teacher cls token as the distillation target.
            teacher_pos = self.positional_encoding(teacher_centers)
            targets_full, teacher_cls = self.generate_targets(
                teacher_embeddings, teacher_pos
            )
            targets = targets_full[mask]
            cls_ce_loss = self.cls_distillation_loss(student_cls, teacher_cls)


        return predictions, targets, cls_ce_loss

    def build_teacher_points(self, inputs: torch.Tensor, apply_teacher_view: bool) -> torch.Tensor:
        teacher_points = inputs.clone()
        if apply_teacher_view and self.teacher_view_transform is not None:
            teacher_points = self.teacher_view_transform(teacher_points)
        return teacher_points

    def _perform_step(
        self, inputs: torch.Tensor, apply_teacher_view: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # inputs: (B, N, 3)
        tokens, centers, center_idx = self.tokenizer(
            inputs, return_center_idx=True
        )  # (B, T, C), (B, T, 3), (B, T)
        mask = self.masking(centers)  # (B, T)
        teacher_points = self.build_teacher_points(inputs, apply_teacher_view)
        teacher_tokens, teacher_centers = self.tokenizer(
            teacher_points, center_idx=center_idx
        )
        return self.forward(tokens, centers, mask, teacher_tokens, teacher_centers)

    def training_step(self, batch, batch_idx: int) -> torch.Tensor:
        # inputs: (B, N, 3)
        points, _ = batch
        points = self.train_transformations(points)

        # Update_3: combine original ssl loss with cls CE loss.
        x, y, cls_ce_loss = self._perform_step(points, apply_teacher_view=True)
        ssl_loss = self.loss_func(x, y)
        weighted_cls_ce_loss = self.weighted_cls_ce_loss(cls_ce_loss)
        loss = ssl_loss + weighted_cls_ce_loss


        self.log("train/ssl_loss", ssl_loss, on_step=True, on_epoch=True, prog_bar=True)
        self.log("train/cls_ce_loss", cls_ce_loss, on_step=True, on_epoch=True, prog_bar=True)
        self.log(
            "train/weighted_cls_ce_loss",
            weighted_cls_ce_loss,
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

        self.log("train/pred_std", self.token_std(x))
        self.log("train/target_std", self.token_std(y))
        #-------------------------------------------------------------------------#
        return loss

    def validation_step(
        self, batch, batch_idx: int
    ) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
        # inputs: (B, N, 3)
        points, _ = batch
        points = self.val_transformations(points)

        # Update_3: validate with the new cls-token distillation objective.
        x, y, cls_ce_loss = self._perform_step(points, apply_teacher_view=False)
        ssl_loss = self.loss_func(x, y)
        weighted_cls_ce_loss = self.weighted_cls_ce_loss(cls_ce_loss)
        loss = ssl_loss + weighted_cls_ce_loss

        self.log("val/ssl_loss", ssl_loss, on_epoch=True, prog_bar=True)
        self.log("val/cls_ce_loss", cls_ce_loss, on_epoch=True, prog_bar=True)
        self.log("val/weighted_cls_ce_loss", weighted_cls_ce_loss, on_epoch=True)
        self.log(
            "val/cls_to_ssl_ratio",
            weighted_cls_ce_loss.detach() / ssl_loss.detach().clamp_min(1e-8),
            on_epoch=True,
        )
        self.log("val/loss", loss, on_epoch=True, prog_bar=True)

        self.log("val/pred_std", self.token_std(x))
        self.log("val/target_std", self.token_std(y))

    def validation_epoch_end(
        self, outputs: List[Tuple[torch.Tensor, torch.Tensor]]
    ) -> None:
        print(">>> entered validation_epoch_end")
        print(">>> svm_validation keys:", list(self.hparams.svm_validation.keys()))
        svm_validation: Dict[str, pl.LightningDataModule] = self.hparams.svm_validation  # type: ignore
        for dataset_name, datamodule in svm_validation.items():
            svm_train_acc, svm_val_acc = self.svm_validation(datamodule)
            self.log(f"svm_train_acc_{dataset_name}", svm_train_acc)
            self.log(f"svm_val_acc_{dataset_name}", svm_val_acc)

    def svm_validation(self, datamodule: pl.LightningDataModule) -> Tuple[float, float]:
        # Lightning controls the `training` and `grad_enabled` state. Don't want to mess with it, but make sure it's correct.
        print(">>> starting svm validation")
        assert not self.training
        assert not torch.is_grad_enabled()

        def xy(
            dataloader: DataLoader,
        ) -> Tuple[torch.Tensor, torch.Tensor]:
            x_list = []
            label_list = []
            for (points, label) in iter(dataloader):
                points: torch.Tensor = points.cuda()
                label: torch.Tensor = label.cuda()
                points = self.val_transformations(points)
                embeddings, centers = self.tokenizer(points)
                pos = self.positional_encoding(centers)
                # Update_3: mirror pretraining and use cls + mean + max pooled patch features.
                tokens, pos = self.append_cls_token(embeddings, pos)
                output = self.student(tokens, pos)
                encoded = output.last_hidden_state
                cls_feature = output.cls_hidden_state
                assert cls_feature is not None
                patch_tokens = encoded[:, 1:]
                max_feature = patch_tokens.max(dim=1).values
                mean_feature = patch_tokens.mean(dim=1)
                x = torch.cat([cls_feature, max_feature, mean_feature], dim=-1)
                x_list.append(x.cpu())
                label_list.append(label.cpu())

            x = torch.cat(x_list, dim=0)  # (N, 3C)
            y = torch.cat(label_list, dim=0)  # (N,)
            return x, y

        x_train, y_train = xy(datamodule.train_dataloader())  # type: ignore
        x_val, y_val = xy(datamodule.val_dataloader())  # type: ignore

        svm_C: float = self.hparams.svm_validation_C  # type: ignore
        svm = SVC(C=svm_C, kernel="linear")
        svm.fit(x_train, y_train)  # type: ignore
        train_acc: float = svm.score(x_train, y_train)  # type: ignore
        val_acc: float = svm.score(x_val, y_val)  # type: ignore
        print(">>> finished svm validation")
        return train_acc, val_acc

    # https://github.com/Lightning-AI/lightning/issues/11688#issuecomment-1026688558
    def optimizer_step(self, *args, **kwargs) -> None:
        super().optimizer_step(*args, **kwargs)
        self.teacher.update()
        self.log("ema_decay", self.teacher.get_current_decay())

    @torch.no_grad()
    def generate_targets(
        self,
        tokens: torch.Tensor,
        pos: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        assert self.teacher.ema_model is not None  # always false
        self.teacher.ema_model.eval()
        d2v_target_layers: List[int] = self.hparams.d2v_target_layers  # type: ignore
        d2v_target_layer_part: str = self.hparams.d2v_target_layer_part  # type: ignore
        # Update_3: teacher sees full tokens with cls token for distillation.
        tokens, pos = self.append_cls_token(tokens, pos)
        output: TransformerEncoderOutput = self.teacher(
            tokens,
            pos,
            return_hidden_states=d2v_target_layer_part == "final",
            return_ffns=d2v_target_layer_part == "ffn",
        )
        if d2v_target_layer_part == "ffn":
            assert output.ffns is not None
            target_layers = output.ffns
        elif d2v_target_layer_part == "final":
            assert output.hidden_states is not None
            target_layers = output.hidden_states
        else:
            raise ValueError()
        target_layers = [
            target_layers[i] for i in d2v_target_layers
        ]  # [(B, T, C)]

        # pre norm

        target_layer_norm = self.hparams.d2v_target_layer_norm  # type: ignore
        if target_layer_norm == "instance":
            target_layers = [
                F.instance_norm(target.transpose(1, 2)).transpose(1, 2)
                for target in target_layers
            ]
        elif target_layer_norm == "layer":
            target_layers = [
                F.layer_norm(target, target.shape[-1:]) for target in target_layers
            ]
        elif target_layer_norm == "group":
            target_layers = [
                F.layer_norm(target, target.shape[-2:]) for target in target_layers
            ]
        elif target_layer_norm == "batch":
            target_layers = [
                F.batch_norm(
                    target.transpose(1, 2),
                    running_mean=None,
                    running_var=None,
                    training=True,
                ).transpose(1, 2)
                for target in target_layers
            ]
        elif target_layer_norm is not None:
            raise ValueError()

        # Average top K blocks
        targets = torch.stack(target_layers, dim=0).mean(0)  # (B, 1 + T, C)

        # post norm

        target_norm = self.hparams.d2v_target_norm  # type: ignore
        if target_norm == "instance":
            targets = F.instance_norm(targets.transpose(1, 2)).transpose(1, 2)
        elif target_norm == "layer":
            targets = F.layer_norm(targets, targets.shape[-1:])
        elif target_norm == "group":
            targets = F.layer_norm(targets, targets.shape[-2:])
        elif target_norm == "batch":
            targets = F.batch_norm(
                targets.transpose(1, 2),
                running_mean=None,
                running_var=None,
                training=True,
            ).transpose(1, 2)
        elif target_norm is not None:
            raise ValueError()

        # Update_3: split cls token from patch tokens after target normalization.
        teacher_cls = F.layer_norm(targets[:, 0], targets[:, 0].shape[-1:])
        targets = targets[:, 1:]

        return targets, teacher_cls

    @staticmethod
    def token_std(tokens: torch.Tensor) -> torch.Tensor:
        # tokens: (B, T, C)
        return tokens.reshape(-1, tokens.shape[-1]).std(0).mean()

    def configure_optimizers(self):
        assert self.trainer is not None

        if self.hparams.fix_estimated_stepping_batches is not None:  # type: ignore
            # check that the correct value for the multi GPU fix was provided
            assert self.trainer.estimated_stepping_batches == self.hparams.fix_estimated_stepping_batches  # type: ignore

        opt = torch.optim.AdamW(
            params=self.parameters(),
            lr=self.hparams.learning_rate,  # type: ignore
            weight_decay=self.hparams.optimizer_adamw_weight_decay,  # type: ignore
        )

        sched = LinearWarmupCosineAnnealingLR(
            opt,
            warmup_epochs=self.hparams.lr_scheduler_linear_warmup_epochs,  # type: ignore
            max_epochs=self.trainer.max_epochs,
            warmup_start_lr=self.hparams.lr_scheduler_linear_warmup_start_lr,  # type: ignore
            eta_min=self.hparams.lr_scheduler_cosine_eta_min,  # type: ignore
        )

        return [opt], [sched]

    def on_save_checkpoint(self, checkpoint: Dict[str, Any]) -> None:
        # This is a bit of a hack. We want to avoid saving the datasets in the svm_validation dict,
        # as this would store the entire dataset inside the checkpoint, blowing it up to multiple GBs.
        checkpoint["hyper_parameters"]["svm_validation"] = {}
