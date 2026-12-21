"""Optional DuoRT dual-system CUDA-Graph runtime for PredictiveWorldPolicy."""

from __future__ import annotations

import copy
import math
import threading
import time
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from psi.data.predictive_world.contracts import (
    NativeActionBatch,
    ObservedHistory,
    assert_observed_only,
)
from psi.data.predictor_pretrain.state_adapter import StateSchemaAdapter
from psi.models.action_aligned_vlm_features import VLM_TARGET_TOKENS
from psi.models.predictive_world.action_expert import (
    TemporalNativeActionExpert,
    _time_embedding,
    committed_action_prefix_lengths,
)
from psi.models.predictive_world.history import PredictiveHistoryEncoder, _time_features
from psi.models.predictive_world.latent_transition import (
    LatentNormalizer,
    TemporalLatentTransition,
)
from psi.models.predictive_world.observation import FrozenQwenObservationEncoder
from psi.models.predictive_world.policy import ObservationFeatures, PredictiveWorldPolicy
from psi.models.predictive_world.temporal_attention import (
    additive_attention_bias,
    prefix_visibility,
)

DUORT_MODES = ("sync", "async")


def _require_duort() -> dict[str, Any]:
    try:
        from duort import (
            DualSystemDeployment,
            Engine,
            FastHead,
            SemanticStateView,
            SlowBackbone,
            SlowCaptureContext,
            TemporalChannel,
            mark_sliceable,
        )
    except ImportError as error:
        raise ImportError(
            "DuoRT backend requires the optional 'duort' package "
            "(install with 'pip install duort' or build against your local PyTorch "
            "with 'pip install --no-deps --no-binary duort --no-build-isolation duort')."
        ) from error
    return {
        "DualSystemDeployment": DualSystemDeployment,
        "Engine": Engine,
        "FastHead": FastHead,
        "SemanticStateView": SemanticStateView,
        "SlowBackbone": SlowBackbone,
        "SlowCaptureContext": SlowCaptureContext,
        "TemporalChannel": TemporalChannel,
        "mark_sliceable": mark_sliceable,
    }


def _clone_module_sharing_tensors(
    module: nn.Module, *, bf16_autocast_linears: bool = False
) -> nn.Module:
    """Clone module wrapper structure so torch.compile hooks do not mutate caller modules."""
    live_tensors = list(module.parameters()) + list(module.buffers())
    memo = {id(tensor): tensor for tensor in live_tensors}
    cloned = copy.deepcopy(module, memo=memo)
    if bf16_autocast_linears:
        fp32_math_skip: set[nn.Module] = set()
        for sub in cloned.modules():
            if getattr(sub, "fp32_math", False):
                fp32_math_skip.add(sub)
                if hasattr(sub, "out_proj"):
                    fp32_math_skip.add(sub.out_proj)
        with torch.no_grad():
            for sub in cloned.modules():
                if sub in fp32_math_skip:
                    continue
                if isinstance(sub, nn.Linear):
                    attrs = ("weight", "bias")
                elif isinstance(sub, nn.MultiheadAttention):
                    attrs = ("in_proj_weight", "in_proj_bias")
                elif type(sub).__name__ == "CategorySpecificLinear":
                    attrs = ("W", "b")
                else:
                    continue
                for attr in attrs:
                    param = getattr(sub, attr, None)
                    if isinstance(param, nn.Parameter) and param.dtype == torch.float32:
                        setattr(
                            sub,
                            attr,
                            nn.Parameter(
                                param.detach().to(dtype=torch.bfloat16), requires_grad=False
                            ),
                        )
    return cloned


def _pack_observation_features(
    qwen_context: Tensor,
    current_visual: Tensor,
    context_valid: Tensor,
    image_mask: Tensor | None,
    *,
    channel_dim: int,
    meta_rows: int,
) -> Tensor:
    batch, ctx_len, ctx_dim = qwen_context.shape
    vis_dim = current_visual.shape[-1]
    ctx_bf16 = qwen_context.to(dtype=torch.bfloat16)
    if ctx_dim < channel_dim:
        ctx_bf16 = F.pad(ctx_bf16, (0, channel_dim - ctx_dim))
    vis_bf16 = current_visual.to(dtype=torch.bfloat16)
    if vis_dim < channel_dim:
        vis_bf16 = F.pad(vis_bf16, (0, channel_dim - vis_dim))
    img_bf16 = (
        torch.zeros_like(context_valid, dtype=torch.bfloat16)
        if image_mask is None
        else image_mask.to(dtype=torch.bfloat16)
    )
    flags = torch.cat((context_valid.to(dtype=torch.bfloat16), img_bf16), dim=1)
    pad_flags = meta_rows * channel_dim - flags.shape[1]
    if pad_flags > 0:
        flags = F.pad(flags, (0, pad_flags))
    flags = flags.reshape(batch, meta_rows, channel_dim)
    return torch.cat((ctx_bf16, vis_bf16, flags), dim=1).contiguous()


def _unpack_observation_features(
    packed: Tensor,
    *,
    max_context_len: int,
    qwen_dim: int,
    visual_dim: int,
    include_image_mask: bool,
) -> tuple[Tensor, Tensor, Tensor, Tensor | None]:
    batch = packed.shape[0]
    qwen_context = packed[:, :max_context_len, :qwen_dim]
    current_visual = packed[
        :, max_context_len : max_context_len + VLM_TARGET_TOKENS, :visual_dim
    ]
    flags = packed[:, max_context_len + VLM_TARGET_TOKENS :, :].reshape(batch, -1)
    context_valid = flags[:, :max_context_len] > 0.5
    image_mask = (
        flags[:, max_context_len : 2 * max_context_len] > 0.5
        if include_image_mask
        else None
    )
    return qwen_context, current_visual, context_valid, image_mask


def _compute_overlap_weights(
    box: list[float],
    merged_h: int,
    merged_w: int,
    *,
    factor: int,
    output_grid: tuple[int, int],
    device: torch.device,
) -> tuple[Tensor, Tensor]:
    top, left, bottom, right = (float(v) for v in box)
    if not (0 <= top < bottom <= merged_h * factor and 0 <= left < right <= merged_w * factor):
        raise ValueError("image content bounds lie outside the Qwen canvas")

    def axis_weights(start: float, end: float, cells: int, outputs: int) -> Tensor:
        edges = torch.linspace(
            start / factor, end / factor, outputs + 1, device=device, dtype=torch.float32
        )
        cells_start = torch.arange(cells, device=device, dtype=torch.float32)
        weights = (
            torch.minimum(edges[1:, None], cells_start[None, :] + 1)
            - torch.maximum(edges[:-1, None], cells_start[None, :])
        ).clamp_min(0)
        return weights / weights.sum(dim=1, keepdim=True)

    return (
        axis_weights(top, bottom, merged_h, output_grid[0]),
        axis_weights(left, right, merged_w, output_grid[1]),
    )


def _build_slow_classes(duort_symbols: dict[str, Any]) -> tuple[type, type]:
    SlowBackbone = duort_symbols["SlowBackbone"]
    SlowCaptureContext = duort_symbols["SlowCaptureContext"]
    TemporalChannel = duort_symbols["TemporalChannel"]
    mark_sliceable = duort_symbols["mark_sliceable"]

    class Zeta0QwenSlowBackbone(SlowBackbone):
        """CUDA-Graph-clean System 2 wrapper around FrozenQwenObservationEncoder."""

        def __init__(
            self,
            encoder: FrozenQwenObservationEncoder,
            *,
            grid_thw_cpu: Tensor,
            pixel_values_shape: tuple[int, int],
            primary_index: int,
            image_content_boxes_cpu: Tensor | None,
            max_context_len: int,
            channel_dim: int,
            meta_rows: int,
            device: torch.device,
        ) -> None:
            super().__init__()
            self.vlm_model = _clone_module_sharing_tensors(encoder.vlm_model).eval()
            self.feature_spec = encoder.feature_spec
            self.include_image_mask = bool(encoder.include_image_mask)
            self.max_context_len = int(max_context_len)
            self.channel_dim = int(channel_dim)
            self.meta_rows = int(meta_rows)
            self._qwen_dim = int(
                getattr(self.vlm_model.config, "text_config", self.vlm_model.config).hidden_size
            )
            self.qwen_dim = self._qwen_dim
            self.visual_dim = int(self.feature_spec.output_hidden_size)
            self.image_token_id = int(self.vlm_model.config.image_token_id)
            self.vision_start_token_id = int(self.vlm_model.config.vision_start_token_id)
            self._rope_cache: dict[tuple[Any, ...], Tensor] = {}
            pad_id = getattr(
                getattr(self.vlm_model.config, "text_config", self.vlm_model.config),
                "pad_token_id",
                None,
            )
            self.pad_token_id = 0 if pad_id is None else int(pad_id)

            visual = self.vlm_model.model.visual
            lm = self.vlm_model.model.language_model
            visual.config._attn_implementation = "sdpa"
            lm.config._attn_implementation = "sdpa"

            mark_sliceable(visual.patch_embed)
            for blk in visual.blocks:
                mark_sliceable(blk)
            mark_sliceable(visual.merger)
            for layer in lm.layers:
                mark_sliceable(layer.self_attn)
                mark_sliceable(layer.mlp)
                mark_sliceable(layer)

            merge = int(self.feature_spec.spatial_merge_size)
            grid_list = grid_thw_cpu.tolist()
            raw_counts: list[int] = []
            merged_counts: list[int] = []
            merged_grids: list[tuple[int, int]] = []
            for temporal, raw_h, raw_w in grid_list:
                t_val, h_val, w_val = int(temporal), int(raw_h), int(raw_w)
                if t_val != 1 or h_val <= 0 or w_val <= 0 or h_val % merge or w_val % merge:
                    raise ValueError("observed Qwen images must be static and merge-aligned")
                raw_counts.append(h_val * w_val)
                mh, mw = h_val // merge, w_val // merge
                merged_counts.append(mh * mw)
                merged_grids.append((mh, mw))

            if sum(raw_counts) != pixel_values_shape[0]:
                raise ValueError("pixel_values patch count disagrees with image_grid_thw")
            if not 0 <= primary_index < len(merged_counts):
                raise ValueError("primary current image index is outside observed images")

            self._raw_counts_per_sample = tuple(raw_counts)
            self._n_patches = int(pixel_values_shape[0])
            self._patch_width = int(pixel_values_shape[1])
            self._n_merged = int(sum(merged_counts))
            self._prim_start = int(sum(merged_counts[:primary_index]))
            self._prim_end = self._prim_start + int(merged_counts[primary_index])
            self._prim_mh, self._prim_mw = merged_grids[primary_index]
            self._grid_thw_cpu = grid_thw_cpu.detach().cpu().long()
            self._primary_index = int(primary_index)
            self._boxes_cpu = (
                None
                if image_content_boxes_cpu is None
                else image_content_boxes_cpu.detach().cpu().float()
            )
            if self._boxes_cpu is not None:
                if self._boxes_cpu.shape != (len(merged_counts), 4) or not bool(
                    torch.isfinite(self._boxes_cpu).all()
                ):
                    raise ValueError(
                        "image_content_boxes must be finite with shape [num_images, 4]"
                    )

            with torch.no_grad():
                grid_gpu = self._grid_thw_cpu.to(device=device)
                pos_embeds = visual.fast_pos_embed_interpolate(grid_gpu).detach()
                rotary_pos_emb = visual.rot_pos_emb(grid_gpu).reshape(self._n_patches, -1)
                emb = torch.cat((rotary_pos_emb, rotary_pos_emb), dim=-1)
                vis_cos = emb.cos().detach()
                vis_sin = emb.sin().detach()

            self.register_buffer("_vis_pos_embeds", pos_embeds, persistent=False)
            self.register_buffer("_vis_cos", vis_cos, persistent=False)
            self.register_buffer("_vis_sin", vis_sin, persistent=False)

            if self._boxes_cpu is not None:
                factor = int(self.feature_spec.vision_patch_size * merge)
                wh, ww = _compute_overlap_weights(
                    self._boxes_cpu[primary_index].tolist(),
                    self._prim_mh,
                    self._prim_mw,
                    factor=factor,
                    output_grid=self.feature_spec.output_grid,
                    device=device,
                )
                self.register_buffer("_overlap_wh", wh, persistent=False)
                self.register_buffer("_overlap_ww", ww, persistent=False)
            else:
                self._overlap_wh = None
                self._overlap_ww = None

            seq_len = self.max_context_len + VLM_TARGET_TOKENS + self.meta_rows
            self.channel = TemporalChannel(
                hidden_dim=self.channel_dim,
                seq_len=seq_len,
                mode="hidden",
            )
            self.obs_shape = (self._n_patches, self._patch_width)

            self._init_prompt_ring(
                prompt_len=1,
                embed_dim=4,
                default_seq_len=seq_len,
                device=device,
            )
            slots = 4
            self.register_buffer(
                "slot_input_ids",
                torch.full((slots, self.max_context_len), self.pad_token_id, dtype=torch.long, device=device),
                persistent=False,
            )
            self.register_buffer(
                "slot_attn_mask",
                torch.ones((slots, self.max_context_len), dtype=torch.bool, device=device),
                persistent=False,
            )
            self.register_buffer(
                "slot_position_ids",
                torch.zeros((3, slots, self.max_context_len), dtype=torch.long, device=device),
                persistent=False,
            )
            default_img_pos = torch.arange(self._n_merged, dtype=torch.long, device=device).unsqueeze(0).repeat(slots, 1)
            self.register_buffer("slot_img_positions", default_img_pos, persistent=False)
            self.register_buffer(
                "slot_image_mask",
                torch.zeros((slots, self.max_context_len), dtype=torch.bool, device=device),
                persistent=False,
            )
            idx_1d = torch.arange(self.max_context_len, dtype=torch.long, device=device)
            self.register_buffer("_q_idx", idx_1d[None, None, :, None], persistent=False)
            self.register_buffer("_k_idx", idx_1d[None, None, None, :], persistent=False)
            self.register_buffer("_cache_position", idx_1d, persistent=False)
            self._cu_seqlens_cache: dict[int, Tensor] = {}

        def _cu_seqlens_cpu(self, batch: int) -> Tensor:
            cached = self._cu_seqlens_cache.get(batch)
            if cached is None:
                lengths = torch.tensor(self._raw_counts_per_sample * batch, dtype=torch.int32)
                cached = F.pad(lengths.cumsum(dim=0, dtype=torch.int32), (1, 0), value=0)
                self._cu_seqlens_cache[batch] = cached
            return cached

        @torch.no_grad()
        def prepare_prompt_payload(
            self, qwen_inputs: dict[str, Any]
        ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
            input_ids = qwen_inputs["input_ids"]
            attn_mask = qwen_inputs["attention_mask"]
            grid_thw = qwen_inputs["image_grid_thw"]
            if input_ids.ndim != 2 or input_ids.shape[0] != 1 or attn_mask.shape != input_ids.shape:
                raise ValueError("DuoRT Qwen adapter expects batch-1 [1,L] input_ids and attention_mask")
            seq_len = int(input_ids.shape[1])
            if seq_len > self.max_context_len:
                raise ValueError(
                    f"Tokenized Qwen prompt length {seq_len} exceeds max_context_len={self.max_context_len}"
                )
            grid_cpu = grid_thw.detach().cpu().long()
            if not torch.equal(grid_cpu, self._grid_thw_cpu):
                raise ValueError("Observed camera image_grid_thw changed after DuoRT calibration")
            counts = qwen_inputs.get("image_counts")
            if counts is not None:
                counts_cpu = torch.as_tensor(counts).detach().cpu().long()
                if counts_cpu.shape != (1,) or int(counts_cpu[0]) != len(
                    self._raw_counts_per_sample
                ):
                    raise ValueError("Observed image_counts changed after DuoRT calibration")
            prim = qwen_inputs.get("primary_current_image_indices")
            prim_cpu = (
                torch.zeros(1, dtype=torch.long)
                if prim is None
                else torch.as_tensor(prim).detach().cpu().long()
            )
            if prim_cpu.shape != (1,) or int(prim_cpu[0]) != self._primary_index:
                raise ValueError("Observed primary camera index changed after DuoRT calibration")
            boxes = qwen_inputs.get("image_content_boxes")
            if (boxes is None) != (self._boxes_cpu is None):
                raise ValueError("Observed image_content_boxes presence changed after DuoRT calibration")
            if boxes is not None:
                boxes_cpu = torch.as_tensor(boxes).detach().cpu().float()
                if (
                    boxes_cpu.shape != self._boxes_cpu.shape
                    or not bool(torch.isfinite(boxes_cpu).all())
                    or not torch.allclose(boxes_cpu, self._boxes_cpu, atol=1e-4, rtol=0.0)
                ):
                    raise ValueError("Observed image_content_boxes changed after DuoRT calibration")

            ids_cpu = input_ids.detach().cpu().long()
            mask_cpu = attn_mask.detach().cpu().bool()
            if not bool(mask_cpu.any()):
                raise ValueError("Qwen observation requires at least one valid token")
            pad_len = self.max_context_len - seq_len
            if pad_len > 0:
                ids_padded = F.pad(ids_cpu, (0, pad_len), value=self.pad_token_id)
                mask_padded = F.pad(mask_cpu, (0, pad_len), value=False)
            else:
                ids_padded = ids_cpu
                mask_padded = mask_cpu

            img_mask = (ids_padded == self.image_token_id) & mask_padded
            img_positions = torch.nonzero(img_mask[0], as_tuple=False).squeeze(-1)
            if int(img_positions.numel()) != self._n_merged:
                raise ValueError(
                    f"Expected {self._n_merged} image placeholder tokens, got {int(img_positions.numel())}"
                )
            vis_starts = torch.nonzero(
                (ids_padded[0] == self.vision_start_token_id) & mask_padded[0], as_tuple=False
            ).squeeze(-1)
            rope_key = (
                seq_len,
                bytes(mask_padded[0].numpy().tobytes()),
                bytes(img_positions.numpy().tobytes()),
                bytes(vis_starts.numpy().tobytes()),
            )
            pos_cached = self._rope_cache.get(rope_key)
            if pos_cached is None:
                position_ids, _ = self.vlm_model.model.get_rope_index(
                    ids_padded,
                    image_grid_thw=self._grid_thw_cpu,
                    video_grid_thw=None,
                    attention_mask=mask_padded.long(),
                )
                pos_cached = position_ids[:, 0, :].long().contiguous()
                if len(self._rope_cache) >= 16:
                    self._rope_cache.clear()
                self._rope_cache[rope_key] = pos_cached
            return (
                ids_padded[0],
                mask_padded[0],
                pos_cached,
                img_positions.long(),
                img_mask[0],
            )

        @torch.no_grad()
        def set_prompt(
            self,
            prompt: Any,
            *,
            stream_id: int = 0,
            busy_rows: tuple[int, int] = (-1, -1),
        ) -> None:
            ids_1d, mask_1d, pos_3d, img_pos_1d, img_mask_1d = prompt
            base_row = 4 * int(stream_id)
            cur_seq, cur_row = self._stream_prompt_meta[stream_id]
            target_row = base_row
            for offset in range(4):
                cand = base_row + offset
                if cand != cur_row and cand not in busy_rows:
                    target_row = cand
                    break
            dev = self.slot_input_ids.device
            self.slot_input_ids[target_row].copy_(ids_1d.to(device=dev, non_blocking=True))
            self.slot_attn_mask[target_row].copy_(mask_1d.to(device=dev, non_blocking=True))
            self.slot_position_ids[:, target_row, :].copy_(pos_3d.to(device=dev, non_blocking=True))
            self.slot_img_positions[target_row].copy_(img_pos_1d.to(device=dev, non_blocking=True))
            self.slot_image_mask[target_row].copy_(img_mask_1d.to(device=dev, non_blocking=True))
            self._stream_prompt_meta[stream_id] = (cur_seq, target_row)

        def forward(self, obs: Tensor, ctx: SlowCaptureContext) -> Tensor:
            batch = int(obs.size(0))
            dev = obs.device
            visual = self.vlm_model.model.visual
            lm = self.vlm_model.model.language_model

            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                flat_px = obs.reshape(batch * self._n_patches, self._patch_width)
                vis_hidden = visual.patch_embed(flat_px)
                pos_embeds = (
                    self._vis_pos_embeds
                    if batch == 1
                    else self._vis_pos_embeds.repeat(batch, 1)
                )
                vis_hidden = vis_hidden + pos_embeds.to(dtype=vis_hidden.dtype)
                pos_emb_pair = (
                    (self._vis_cos, self._vis_sin)
                    if batch == 1
                    else (self._vis_cos.repeat(batch, 1), self._vis_sin.repeat(batch, 1))
                )
                cu_seqlens = self._cu_seqlens_cpu(batch)

                deepstack_features: list[Tensor] = []
                ds_indexes = list(visual.deepstack_visual_indexes)
                for layer_num, blk in enumerate(visual.blocks):
                    vis_hidden = blk(
                        vis_hidden,
                        cu_seqlens=cu_seqlens,
                        position_embeddings=pos_emb_pair,
                    )
                    if layer_num in ds_indexes:
                        ds_idx = ds_indexes.index(layer_num)
                        deepstack_features.append(visual.deepstack_merger_list[ds_idx](vis_hidden))

                merged_tokens = visual.merger(vis_hidden).reshape(batch, self._n_merged, self.visual_dim)
                prim_tokens = merged_tokens[:, self._prim_start : self._prim_end, :]
                field = prim_tokens.transpose(1, 2).reshape(
                    batch, self.visual_dim, self._prim_mh, self._prim_mw
                )
                if self._overlap_wh is None:
                    pooled = F.adaptive_avg_pool2d(field, self.feature_spec.output_grid)
                else:
                    with torch.autocast(device_type="cuda", enabled=False):
                        pooled = torch.einsum(
                            "oh,bchw,pw->bcop",
                            self._overlap_wh,
                            field.float(),
                            self._overlap_ww,
                        ).to(dtype=field.dtype)
                current_visual = pooled.flatten(2).transpose(1, 2).contiguous()

                rows = (
                    torch.zeros(batch, dtype=torch.long, device=dev)
                    if ctx.prompt_slot_ids is None
                    else ctx.prompt_slot_ids.to(dtype=torch.long)
                )
                input_ids = self.slot_input_ids.index_select(0, rows)
                attn_mask_2d = self.slot_attn_mask.index_select(0, rows)
                pos_ids = self.slot_position_ids.index_select(1, rows)
                img_pos = self.slot_img_positions.index_select(0, rows)
                img_mask = self.slot_image_mask.index_select(0, rows)

                inputs_embeds = lm.embed_tokens(input_ids)
                scatter_idx = img_pos.unsqueeze(-1).expand(-1, -1, inputs_embeds.size(-1))
                inputs_embeds = inputs_embeds.scatter(
                    1, scatter_idx, merged_tokens.to(dtype=inputs_embeds.dtype)
                )

                causal = (self._k_idx <= self._q_idx) & attn_mask_2d[:, None, None, :]
                causal = causal | ((self._k_idx == self._q_idx) & (~attn_mask_2d[:, None, :, None]))
                attn_mask_4d = torch.zeros(
                    (batch, 1, self.max_context_len, self.max_context_len),
                    dtype=inputs_embeds.dtype,
                    device=dev,
                ).masked_fill(~causal, torch.finfo(inputs_embeds.dtype).min)

                position_embeddings = lm.rotary_emb(inputs_embeds, pos_ids)
                text_pos_ids = pos_ids[0]
                hidden_states = inputs_embeds
                for layer_idx, decoder_layer in enumerate(lm.layers):
                    hidden_states = decoder_layer(
                        hidden_states,
                        attention_mask=attn_mask_4d,
                        position_ids=text_pos_ids,
                        past_key_values=None,
                        use_cache=False,
                        cache_position=self._cache_position,
                        position_embeddings=position_embeddings,
                    )
                    if layer_idx < len(deepstack_features):
                        ds_batch = (
                            deepstack_features[layer_idx]
                            .reshape(batch, self._n_merged, -1)
                            .to(dtype=hidden_states.dtype)
                        )
                        hidden_states = hidden_states.scatter_add(1, scatter_idx, ds_batch)

                qwen_context = lm.norm(hidden_states)
                packed = _pack_observation_features(
                    qwen_context,
                    current_visual,
                    attn_mask_2d,
                    img_mask if self.include_image_mask else None,
                    channel_dim=self.channel_dim,
                    meta_rows=self.meta_rows,
                )
            ctx.write_hidden_state(packed)
            return packed

    class Zeta0PassthroughSlowBackbone(SlowBackbone):
        """Pass pre-extracted ObservationFeatures into DuoRT's TemporalChannel."""

        def __init__(self, *, seq_len: int, channel_dim: int) -> None:
            super().__init__()
            self.channel = TemporalChannel(
                hidden_dim=int(channel_dim),
                seq_len=int(seq_len),
                mode="hidden",
            )
            self.obs_shape = (int(seq_len), int(channel_dim))
            self.register_buffer("_anchor", torch.zeros(1, dtype=torch.bfloat16), persistent=False)

        def forward(self, obs: Tensor, ctx: SlowCaptureContext) -> Tensor:
            packed = obs.to(dtype=torch.bfloat16).contiguous()
            ctx.write_hidden_state(packed)
            return packed

    return Zeta0QwenSlowBackbone, Zeta0PassthroughSlowBackbone


def _build_fast_class(duort_symbols: dict[str, Any]) -> type:
    FastHead = duort_symbols["FastHead"]
    SemanticStateView = duort_symbols["SemanticStateView"]
    TemporalChannel = duort_symbols["TemporalChannel"]

    class Zeta0FastHead(FastHead):
        """CUDA-Graph-clean System 1.5 + System 1 head preserving exact Zeta0 math."""

        fast_obs_is_noise = False
        rtc_conditioning_supported = False

        def __init__(
            self,
            policy: PredictiveWorldPolicy,
            *,
            state_schema_id: str,
            action_protocol_id: str,
            padded_state_dim: int,
            padded_action_dim: int,
            max_context_len: int,
            qwen_dim: int,
            visual_dim: int,
            channel_dim: int,
            include_image_mask: bool,
            num_slots: int,
            step_dt_ms: float,
            device: torch.device,
        ) -> None:
            super().__init__()
            if state_schema_id not in policy.history_state_adapters.adapters:
                raise KeyError(f"unknown state schema {state_schema_id!r}")
            self.state_schema_id = str(state_schema_id)
            self.action_protocol_id = str(action_protocol_id)
            self.history_state_adapter: StateSchemaAdapter = _clone_module_sharing_tensors(
                policy.history_state_adapters.adapters[self.state_schema_id],
                bf16_autocast_linears=True,
            ).eval()
            self.history_encoder: PredictiveHistoryEncoder = _clone_module_sharing_tensors(
                policy.history_encoder,
                bf16_autocast_linears=True,
            ).eval()
            self.latent_transition: TemporalLatentTransition = _clone_module_sharing_tensors(
                policy.latent_transition,
                bf16_autocast_linears=True,
            ).eval()
            self.latent_normalizer: LatentNormalizer = _clone_module_sharing_tensors(
                policy.latent_normalizer
            ).eval()
            self.student: nn.Module = _clone_module_sharing_tensors(
                policy.student,
                bf16_autocast_linears=True,
            ).eval()

            self.latent_prediction_space = str(policy.latent_prediction_space)
            if self.latent_prediction_space == "whitened" and not bool(self.latent_normalizer.fitted):
                raise RuntimeError("latent normalizer has not been fitted/published")
            if self.latent_transition.output_affine and not bool(
                self.latent_transition.output_calibrated
            ):
                raise RuntimeError("post-training latent coordinates must be calibrated before prediction")

            self.solver_steps = int(policy.action_solver_steps)
            self.state_history_count = int(self.history_encoder.state_history_count)
            self.padded_state_dim = int(padded_state_dim)
            self.padded_action_dim = int(padded_action_dim)
            self.max_context_len = int(max_context_len)
            self.qwen_dim = int(qwen_dim)
            self.visual_dim = int(visual_dim)
            self.channel_dim = int(channel_dim)
            self.include_image_mask = bool(include_image_mask)
            self._is_native_expert = isinstance(self.student, TemporalNativeActionExpert)
            if not self._is_native_expert and type(self.student).__name__ != "Gr00tN1d7ActionExpert":
                raise TypeError(
                    f"Unsupported student action expert {type(self.student).__name__!r}"
                )

            if self.action_protocol_id not in self.latent_transition.action_adapters:
                raise ValueError(f"unknown transition action protocol {self.action_protocol_id!r}")
            if self.action_protocol_id not in self.student.adapters:
                raise ValueError(f"unknown student action protocol {self.action_protocol_id!r}")

            self.expected_raw_state_dim = int(self.history_state_adapter.raw_dim)
            if self.padded_state_dim < self.expected_raw_state_dim:
                raise ValueError("padded_state_dim is smaller than state schema raw_dim")
            if self._is_native_expert:
                if self.state_schema_id not in self.student.state_adapters.adapters:
                    raise KeyError(f"unknown student state schema {self.state_schema_id!r}")
                if (
                    int(self.student.state_adapters.adapters[self.state_schema_id].raw_dim)
                    != self.expected_raw_state_dim
                ):
                    raise ValueError("student and history state schema dimensions disagree")
            else:
                if self.padded_state_dim != int(self.student.state_statistics.dim):
                    raise ValueError("GR00T student requires state width equal to state_statistics.dim")
                if self.padded_state_dim > int(self.student.head.config.max_state_dim):
                    raise ValueError("padded_state_dim exceeds GR00T head max_state_dim")
                if self.padded_action_dim > int(self.student.head.config.max_action_dim):
                    raise ValueError("padded_action_dim exceeds GR00T head max_action_dim")

            self.native_action_dim = int(self.student.adapters[self.action_protocol_id].dim)
            if self.padded_action_dim < self.native_action_dim:
                raise ValueError("padded_action_dim is smaller than native protocol dim")
            self.expected_action_space = str(
                self.student.adapters[self.action_protocol_id].normalization_space
            )
            if (
                str(self.latent_transition.action_adapters[self.action_protocol_id].expected_space)
                != self.expected_action_space
            ):
                raise ValueError("transition and student action normalization spaces disagree")

            self.action_dim = self.padded_action_dim
            self.chunk_size = int(self.student.action_steps)
            self.obs_shape = (2,)
            self.step_dt_ms = float(step_dt_ms)
            self.max_q_len = max(64, self.chunk_size)
            self.max_q_heads = 32

            self.register_buffer(
                "_buf_raw_states",
                torch.zeros(
                    (num_slots, self.state_history_count, self.padded_state_dim),
                    dtype=torch.float32,
                    device=device,
                ),
                persistent=False,
            )
            self.register_buffer(
                "_buf_state_valid",
                torch.ones(
                    (num_slots, self.state_history_count, self.padded_state_dim),
                    dtype=torch.bool,
                    device=device,
                ),
                persistent=False,
            )
            self.register_buffer(
                "_buf_state_times",
                torch.zeros((num_slots, self.state_history_count), dtype=torch.float32, device=device),
                persistent=False,
            )
            self.register_buffer(
                "_buf_prefix_values",
                torch.zeros(
                    (num_slots, self.chunk_size, self.padded_action_dim),
                    dtype=torch.float32,
                    device=device,
                ),
                persistent=False,
            )
            self.register_buffer(
                "_buf_prefix_valid",
                torch.zeros(
                    (num_slots, self.chunk_size, self.padded_action_dim),
                    dtype=torch.bool,
                    device=device,
                ),
                persistent=False,
            )
            self.register_buffer(
                "_buf_prefix_times",
                torch.zeros((num_slots, self.chunk_size), dtype=torch.float32, device=device),
                persistent=False,
            )
            self.register_buffer(
                "_buf_noise",
                torch.zeros(
                    (num_slots, self.chunk_size, self.padded_action_dim),
                    dtype=torch.float32,
                    device=device,
                ),
                persistent=False,
            )
            self.register_buffer(
                "_buf_out_fp32",
                torch.zeros(
                    (num_slots, self.chunk_size, self.padded_action_dim),
                    dtype=torch.float32,
                    device=device,
                ),
                persistent=False,
            )
            first_tok = torch.zeros((1, self.max_context_len), dtype=torch.bool, device=device)
            first_tok[0, 0] = True
            self.register_buffer("_first_tok_mask", first_tok, persistent=False)

            action_valid_1 = torch.zeros(
                (1, self.chunk_size, self.padded_action_dim), dtype=torch.bool, device=device
            )
            action_valid_1[:, :, : self.native_action_dim] = True
            self.register_buffer("_action_valid_template", action_valid_1, persistent=False)
            self.register_buffer(
                "_schedule",
                torch.linspace(1.0, 0.0, self.solver_steps + 1, device=device, dtype=torch.float32),
                persistent=False,
            )
            self.register_buffer(
                "_transition_proto_idx",
                torch.tensor(
                    [self.latent_transition.protocol_to_index[self.action_protocol_id]],
                    dtype=torch.long,
                    device=device,
                ),
                persistent=False,
            )
            if self._is_native_expert:
                self.register_buffer(
                    "_student_proto_idx",
                    torch.tensor(
                        [self.student.protocol_to_index[self.action_protocol_id]],
                        dtype=torch.long,
                        device=device,
                    ),
                    persistent=False,
                )

        def validate_channel(self, channel: TemporalChannel) -> None:
            if channel.mode != "hidden" or channel.feature_dim != self.channel_dim:
                raise ValueError("Zeta0FastHead channel mismatch")

        def _resample_context(self, resampler: nn.Module, context: Tensor, valid: Tensor) -> Tensor:
            clean = torch.where(valid[:, :, None], context, torch.zeros_like(context))
            projected = resampler.input_projection(clean)
            query = resampler.queries[None].expand(context.shape[0], -1, -1)
            update = resampler.attention(
                resampler.query_norm(query),
                projected,
                projected,
                key_padding_mask=~valid,
                need_weights=False,
            )[0]
            return resampler.output_norm(query + update)

        def _adapt_state(
            self, adapter: StateSchemaAdapter, raw_states: Tensor, state_valid: Tensor, time_valid: Tensor
        ) -> Tensor:
            raw = raw_states[..., : adapter.raw_dim]
            mask = state_valid[..., : adapter.raw_dim]
            normalized = (raw.float() - adapter.mean) / adapter.std
            normalized = torch.where(mask, normalized, torch.zeros_like(normalized))
            features = torch.cat((normalized, mask.to(dtype=normalized.dtype)), dim=-1)
            adapted = adapter.projection(features.to(dtype=adapter.projection[0].weight.dtype))
            return adapted * time_valid[:, :, None].to(dtype=adapted.dtype)

        def _forward_history(
            self,
            qwen_context: Tensor,
            context_valid: Tensor,
            current_visual: Tensor,
            raw_states: Tensor,
            state_valid: Tensor,
            state_times: Tensor,
            time_valid: Tensor,
        ) -> Tensor:
            batch = qwen_context.shape[0]
            dev = qwen_context.device
            H = self.history_encoder
            adapted_states = self._adapt_state(
                self.history_state_adapter, raw_states, state_valid, time_valid
            )
            clean_states = torch.where(
                time_valid[:, :, None], adapted_states, torch.zeros_like(adapted_states)
            )
            state_tokens = H.state_projection(clean_states)
            safe_times = torch.where(time_valid, state_times, torch.zeros_like(state_times))
            state_tokens = state_tokens + H.state_time_projection(
                _time_features(safe_times, H.hidden_dim)
            ).reshape_as(state_tokens)
            state_tokens = state_tokens + H.state_history_position[None]
            null = H.null_state.expand(batch, -1, -1).to(dtype=state_tokens.dtype)
            state_tokens = torch.cat((null, state_tokens), dim=1)
            state_key_valid = torch.cat(
                (torch.ones(batch, 1, device=dev, dtype=torch.bool), time_valid), dim=1
            )
            state_query = H.state_query.expand(batch, -1, -1).to(dtype=state_tokens.dtype)
            state_summary = H.state_attention(
                H.state_norm(state_query),
                state_tokens,
                state_tokens,
                key_padding_mask=~state_key_valid,
                need_weights=False,
            )[0][:, 0]
            state_present = time_valid.any(dim=1)
            state_summary = state_summary * state_present[:, None].to(dtype=state_summary.dtype)

            context = self._resample_context(H.context_resampler, qwen_context, context_valid)
            queries = H.visual_projection(current_visual) + H.visual_position[None]
            context_mask = torch.ones(context.shape[:2], device=dev, dtype=torch.bool)
            for block in H.blocks:
                queries = block(
                    queries, context, state_summary, context_mask, state_present=state_present
                )
            return H.output_norm(queries)

        def _forward_transition(
            self,
            condition: Tensor,
            prefix_values: Tensor,
            prefix_valid: Tensor,
            prefix_times: Tensor,
        ) -> Tensor:
            batch = condition.shape[0]
            dev = condition.device
            F_mod = self.latent_transition
            context_valid = torch.ones(condition.shape[:2], device=dev, dtype=torch.bool)
            context_tokens = F_mod.context_projection(condition)
            dtype = context_tokens.dtype

            act_adapter = F_mod.action_adapters[self.action_protocol_id]
            w = act_adapter.dim
            val_w = prefix_values[..., :w]
            msk_w = prefix_valid[..., :w]
            clean_w = torch.where(msk_w, val_w, torch.zeros_like(val_w)).float()
            norm_w = torch.where(msk_w, (clean_w - act_adapter.mean) / act_adapter.std, torch.zeros_like(clean_w))
            act_feat = torch.cat((norm_w, msk_w.float()), dim=-1)
            encoded = act_adapter.projection(act_feat.to(dtype=act_adapter.projection[0].weight.dtype)).to(dtype=dtype)

            action_step_valid = msk_w.any(dim=-1)
            safe_action_times = torch.where(
                action_step_valid, prefix_times, torch.zeros_like(prefix_times)
            )
            encoded = encoded + F_mod.action_time(
                F_mod._time_embedding(safe_action_times, F_mod.hidden_dim).to(dtype=dtype)
            ).reshape_as(encoded)
            proto_emb = F_mod.protocol_embedding(self._transition_proto_idx.expand(batch))[:, None].to(dtype=dtype)
            encoded = encoded + proto_emb
            null = F_mod.null_action.to(device=dev, dtype=dtype).expand(batch, -1, -1)
            action_tokens = torch.cat((null, encoded), dim=1)

            slots = F_mod.initial_slots[None].expand(batch, -1, -1).to(dtype=dtype)
            memory = slots + F_mod.initial_attention(
                slots, context_tokens, context_tokens, key_padding_mask=~context_valid, need_weights=False
            )[0]
            groups, slot_count, _ = F_mod.latent_shape
            lower = torch.cat((F_mod.group_ends_s.new_zeros(1), F_mod.group_ends_s[:-1]))
            times = torch.cat(
                (
                    F_mod._time_embedding(F_mod.group_ends_s, F_mod.hidden_dim),
                    F_mod._time_embedding(F_mod.group_ends_s - lower, F_mod.hidden_dim),
                ),
                dim=-1,
            ).to(dtype=dtype)
            hidden = memory[:, None] + F_mod.segment_time(times)[None, :, None]
            hidden = hidden + F_mod.mode_embedding[0].to(dtype=hidden.dtype)
            hidden = hidden.reshape(batch, groups * slot_count, F_mod.hidden_dim)

            group_ids = torch.arange(groups, device=dev).repeat_interleave(slot_count)
            self_visible = prefix_visibility(group_ids, group_ids)
            self_bias = additive_attention_bias(self_visible, dtype=hidden.dtype)
            ends = F_mod.group_ends_s.repeat_interleave(slot_count)
            visible = (
                action_step_valid[:, None, :]
                & (prefix_times[:, None, :] >= 0)
                & (prefix_times[:, None, :] < ends[None, :, None])
            )
            visible = torch.cat(
                (torch.ones(batch, groups * slot_count, 1, device=dev, dtype=torch.bool), visible),
                dim=-1,
            )
            bias = additive_attention_bias(visible, dtype=hidden.dtype)
            bias = bias[:, None].expand(-1, F_mod.num_heads, -1, -1).reshape(
                batch * F_mod.num_heads, groups * slot_count, action_tokens.shape[1]
            )
            for block in F_mod.blocks:
                hidden = block(hidden, context_tokens, context_valid, action_tokens, self_bias, bias)
            output = F_mod.output_projection(F_mod.process_norm(hidden)).float()
            latent = output.reshape(batch, groups, slot_count, -1)
            if F_mod.output_affine:
                latent = latent * F_mod.output_scale + F_mod.output_shift
            if self.latent_prediction_space == "raw":
                return latent
            return latent.float() * self.latent_normalizer.std + self.latent_normalizer.mean

        def _sample_native_student(
            self,
            qwen_context: Tensor,
            context_valid: Tensor,
            raw_states: Tensor,
            state_valid: Tensor,
            state_times: Tensor,
            time_valid: Tensor,
            latent_raw: Tensor,
            prefix_clean: Tensor,
            prefix_valid_full: Tensor,
            noise: Tensor,
        ) -> Tensor:
            batch = qwen_context.shape[0]
            dev = qwen_context.device
            G: TemporalNativeActionExpert = self.student  # type: ignore[assignment]
            action_valid = self._action_valid_template.expand(batch, -1, -1)

            state_adapter = G.state_adapters.adapters[self.state_schema_id]
            eff_valid = state_valid & time_valid[:, :, None]
            adapted_states = self._adapt_state(state_adapter, raw_states, eff_valid, time_valid)
            state_tokens = G.state_projection(adapted_states)
            safe_state_times = torch.where(time_valid, state_times, torch.zeros_like(state_times))
            state_tokens = state_tokens + G.state_time_projection(
                _time_embedding(safe_state_times, G.hidden_dim)
            ).reshape_as(state_tokens)
            state_tokens = state_tokens + G.state_position[None]

            context_tokens = self._resample_context(G.context_resampler, qwen_context, context_valid)
            latent_tokens = G.latent_projection(latent_raw)
            latent_tokens = latent_tokens + G.latent_group_position[None, :, None]
            latent_tokens = latent_tokens + G.latent_slot_position[None, None]
            latent_tokens = latent_tokens.flatten(1, 2)

            protocol = G.protocol_embedding(self._student_proto_idx.expand(batch))
            context_tokens = context_tokens + G.condition_type[0] + protocol[:, None]
            state_tokens = state_tokens + G.condition_type[1] + protocol[:, None]
            latent_tokens = latent_tokens + G.condition_type[2] + protocol[:, None]

            prefix_tokens = torch.cat((context_tokens, state_tokens, latent_tokens), dim=1)
            action_step_valid = action_valid.any(dim=-1)
            key_padding = torch.cat(
                (
                    torch.zeros(context_tokens.shape[:2], device=dev, dtype=torch.bool),
                    ~time_valid,
                    torch.zeros(
                        (batch, G.latent_shape[0] * G.latent_shape[1]), device=dev, dtype=torch.bool
                    ),
                    ~action_step_valid,
                ),
                dim=1,
            )

            act_adapter = G.adapters[self.action_protocol_id]
            w = act_adapter.dim
            valid_w = action_valid[..., :w]
            prefix_step_valid = prefix_valid_full.any(dim=-1)

            value = torch.where(prefix_valid_full, prefix_clean, noise.float())
            for step_idx in range(self.solver_steps):
                sigma = self._schedule[step_idx].expand(batch, self.chunk_size)
                sigma = torch.where(prefix_step_valid, torch.zeros_like(sigma), sigma)
                value = torch.where(prefix_valid_full, prefix_clean, value)

                clean_actions = torch.where(action_valid, value, torch.zeros_like(value))
                features = torch.cat((clean_actions[..., :w], valid_w.to(dtype=clean_actions.dtype)), dim=-1)
                action_tokens = act_adapter.input(
                    features.to(dtype=act_adapter.input[0].weight.dtype)
                ).to(dtype=context_tokens.dtype)
                action_time = G.flow_time(
                    _time_embedding(sigma, G.hidden_dim).to(dtype=action_tokens.dtype)
                ).reshape_as(action_tokens)
                action_tokens = (
                    action_tokens + action_time + G.action_position[None] + protocol[:, None] + G.condition_type[3]
                )

                hidden = torch.cat((prefix_tokens, action_tokens), dim=1)
                for block in G.blocks:
                    hidden = block(hidden, src_key_padding_mask=key_padding)
                action_hidden = G.final_norm(hidden[:, -self.chunk_size :])
                vel_w = act_adapter.output(action_hidden).float()
                if w < self.padded_action_dim:
                    vel_full = F.pad(vel_w, (0, self.padded_action_dim - w))
                else:
                    vel_full = vel_w
                velocity = vel_full * action_valid.to(dtype=torch.float32)
                value = value + (self._schedule[step_idx + 1] - self._schedule[step_idx]) * velocity
                value = torch.where(prefix_valid_full, prefix_clean, value)

            return value

        def _sample_gr00t_student(
            self,
            qwen_context: Tensor,
            context_valid: Tensor,
            image_mask: Tensor | None,
            raw_states: Tensor,
            state_valid: Tensor,
            time_valid: Tensor,
            latent_raw: Tensor,
            prefix_clean: Tensor,
            prefix_valid_full: Tensor,
            noise: Tensor,
        ) -> Tensor:
            from transformers.feature_extraction_utils import BatchFeature

            batch = qwen_context.shape[0]
            dev = qwen_context.device
            G = self.student
            head = G.head
            config = head.config
            head_dtype = next(head.parameters()).dtype

            clean_ctx = torch.where(
                context_valid[:, :, None], qwen_context.to(dtype=head_dtype), torch.zeros_like(qwen_context, dtype=head_dtype)
            )
            observed = head.process_backbone_output(
                BatchFeature(
                    data={
                        "backbone_features": clean_ctx,
                        "backbone_attention_mask": context_valid,
                    }
                )
            )["backbone_features"]
            future = (G.future_projection(latent_raw) + G.future_position).flatten(1, 2).to(dtype=observed.dtype)
            fut_valid = torch.ones((batch, future.shape[1]), dtype=torch.bool, device=dev)
            features = torch.cat((observed, future, future), dim=1)
            attention = torch.cat((context_valid, fut_valid, fut_valid), dim=1)
            eff_img_mask = torch.zeros_like(context_valid) if image_mask is None else image_mask
            images = torch.cat(
                (eff_img_mask, torch.ones_like(fut_valid), torch.zeros_like(fut_valid)), dim=1
            )

            st_valid = state_valid & time_valid[:, :, None]
            st_raw = torch.where(st_valid, raw_states, torch.zeros_like(raw_states))
            st_norm = torch.where(
                st_valid,
                (st_raw - G.state_statistics.mean) / G.state_statistics.std,
                torch.zeros_like(st_raw),
            )
            st_padded = F.pad(st_norm, (0, config.max_state_dim - st_norm.shape[-1]))
            embodiment = torch.zeros(batch, dtype=torch.long, device=dev)
            state_features = head.state_encoder(st_padded.to(dtype=head_dtype), embodiment)
            state_features = state_features * time_valid[:, :, None]

            action_valid = self._action_valid_template.expand(batch, -1, -1)
            native_valid = F.pad(action_valid, (0, config.max_action_dim - self.padded_action_dim))
            action_tokens_valid = native_valid.any(dim=-1)
            hidden_valid = torch.cat((time_valid, action_tokens_valid), dim=1)
            pos_embed = (
                head.position_embedding(torch.arange(self.chunk_size, device=dev))[None]
                if config.add_pos_embed
                else None
            )
            dit_kwargs = (
                {"image_mask": images, "backbone_attention_mask": attention}
                if config.use_alternate_vl_dit
                else {}
            )

            value = torch.where(prefix_valid_full, prefix_clean, noise.float())
            for step_idx in range(self.solver_steps):
                value = torch.where(prefix_valid_full, prefix_clean, value)
                sigma = self._schedule[step_idx].expand(batch)
                t_bucket = ((1.0 - sigma.float()) * head.num_timestep_buckets).long()
                clean_act = torch.where(action_valid, value, torch.zeros_like(value))
                padded_act = F.pad(clean_act, (0, config.max_action_dim - self.padded_action_dim))
                action_features = head.action_encoder(padded_act.to(dtype=head_dtype), t_bucket, embodiment)
                if pos_embed is not None:
                    action_features = action_features + pos_embed
                action_features = action_features * action_tokens_valid[..., None]
                output = head.model(
                    hidden_states=torch.cat((state_features, action_features), dim=1),
                    encoder_hidden_states=features,
                    encoder_attention_mask=attention,
                    timestep=t_bucket,
                    hidden_attention_mask=hidden_valid,
                    **dit_kwargs,
                )
                native_vel = head.action_decoder(output, embodiment)[:, -self.chunk_size :, : self.padded_action_dim]
                velocity = -native_vel.float() * action_valid.to(dtype=torch.float32)
                value = value + (self._schedule[step_idx + 1] - self._schedule[step_idx]) * velocity
                value = torch.where(prefix_valid_full, prefix_clean, value)

            return value

        def forward(
            self, fast_obs: Tensor, state: SemanticStateView, _frozen_prefix: Tensor
        ) -> Tensor:
            slots = fast_obs[:, 0].to(dtype=torch.long)
            raw_states = self._buf_raw_states.index_select(0, slots)
            state_valid = self._buf_state_valid.index_select(0, slots)
            state_times = self._buf_state_times.index_select(0, slots)
            prefix_values = self._buf_prefix_values.index_select(0, slots)
            prefix_valid = self._buf_prefix_valid.index_select(0, slots)
            prefix_times = self._buf_prefix_times.index_select(0, slots)
            noise = self._buf_noise.index_select(0, slots)

            packed, _delta_s = state.read_hidden()
            qwen_context, current_visual, context_valid, image_mask = _unpack_observation_features(
                packed,
                max_context_len=self.max_context_len,
                qwen_dim=self.qwen_dim,
                visual_dim=self.visual_dim,
                include_image_mask=self.include_image_mask,
            )
            has_any_ctx = context_valid.any(dim=1, keepdim=True)
            safe_ctx_valid = context_valid | (self._first_tok_mask & (~has_any_ctx))

            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                time_valid = state_valid.any(dim=-1)
                condition = self._forward_history(
                    qwen_context,
                    safe_ctx_valid,
                    current_visual,
                    raw_states,
                    state_valid,
                    state_times,
                    time_valid,
                )
                latent_raw = self._forward_transition(
                    condition, prefix_values, prefix_valid, prefix_times
                )

                act_adapter = self.student.adapters[self.action_protocol_id]
                w = act_adapter.dim
                pref_val_w = prefix_values[..., :w]
                pref_msk_w = prefix_valid[..., :w]
                pref_norm_w = torch.where(
                    pref_msk_w,
                    (torch.where(pref_msk_w, pref_val_w, torch.zeros_like(pref_val_w)).float() - act_adapter.mean)
                    / act_adapter.std,
                    torch.zeros_like(pref_val_w, dtype=torch.float32),
                )
                if w < self.padded_action_dim:
                    prefix_clean = F.pad(pref_norm_w, (0, self.padded_action_dim - w))
                    prefix_valid_full = F.pad(pref_msk_w, (0, self.padded_action_dim - w))
                else:
                    prefix_clean = pref_norm_w
                    prefix_valid_full = pref_msk_w

                if self._is_native_expert:
                    norm_out = self._sample_native_student(
                        qwen_context,
                        safe_ctx_valid,
                        raw_states,
                        state_valid,
                        state_times,
                        time_valid,
                        latent_raw,
                        prefix_clean,
                        prefix_valid_full,
                        noise,
                    )
                else:
                    norm_out = self._sample_gr00t_student(
                        qwen_context,
                        safe_ctx_valid,
                        image_mask,
                        raw_states,
                        state_valid,
                        time_valid,
                        latent_raw,
                        prefix_clean,
                        prefix_valid_full,
                        noise,
                    )

            denorm_w = norm_out[..., :w].float() * act_adapter.std + act_adapter.mean
            if w < self.padded_action_dim:
                actions_fp32 = F.pad(denorm_w, (0, self.padded_action_dim - w))
            else:
                actions_fp32 = denorm_w
            self._buf_out_fp32.index_copy_(0, slots, actions_fp32)
            return actions_fp32.to(dtype=torch.bfloat16)

    return Zeta0FastHead


class DuoRTPolicyRunner(nn.Module):
    """Drop-in CUDA-Graph + DuoRT execution wrapper around PredictiveWorldPolicy."""

    def __init__(
        self,
        policy: PredictiveWorldPolicy,
        *,
        device: str | torch.device | None = None,
        mode: str = "sync",
        max_context_len: int = 512,
        action_hz: float = 30.0,
        slow_rate_hz: float = 5.0,
        fast_rate_hz: float = 30.0,
        max_slice_ms: float = 4.0,
        compile_fast: bool = True,
    ) -> None:
        super().__init__()
        if not isinstance(policy, PredictiveWorldPolicy):
            raise TypeError("DuoRTPolicyRunner requires a PredictiveWorldPolicy instance")
        if mode not in DUORT_MODES:
            raise ValueError(f"mode must be one of {DUORT_MODES}, got {mode!r}")
        if max_context_len <= 0 or action_hz <= 0 or slow_rate_hz <= 0 or fast_rate_hz <= 0 or max_slice_ms <= 0:
            raise ValueError("DuoRT lengths, rates, and slice budgets must be positive")

        resolved_device = (
            next(policy.parameters()).device if device is None else torch.device(device)
        )
        if resolved_device.type != "cuda":
            raise ValueError("DuoRTPolicyRunner requires a CUDA device")
        if resolved_device.index is None:
            resolved_device = torch.device("cuda", torch.cuda.current_device())

        self._duort = _require_duort()
        self.policy = policy.to(resolved_device).eval()
        self.device = resolved_device
        self.mode = mode
        self.max_context_len = int(max_context_len)
        self.action_hz = float(action_hz)
        self.slow_rate_hz = float(slow_rate_hz)
        self.fast_rate_hz = float(fast_rate_hz)
        self.max_slice_ms = float(max_slice_ms)
        self.compile_fast = bool(compile_fast)

        self._lock = threading.Lock()
        self._engine: Any = None
        self._slow_module: Any = None
        self._fast_module: Any = None
        self._uses_qwen_slow: bool = False
        self._parity: int = 0

    @property
    def student(self) -> nn.Module:
        return self.policy.student

    @property
    def history_encoder(self) -> PredictiveHistoryEncoder:
        return self.policy.history_encoder

    @property
    def action_solver_steps(self) -> int:
        return self.policy.action_solver_steps

    @property
    def calibration_info(self) -> dict[str, Any] | None:
        return None if self._engine is None else self._engine.calibration_info

    def reset(self) -> None:
        """Clear cross-request Slow/Fast ring state before a new session or episode."""
        with self._lock:
            if self._engine is not None:
                self._engine.reset()
            self._parity = 0

    def close(self) -> None:
        with self._lock:
            if self._engine is not None:
                self._engine.stop()
                self._engine = None

    def __enter__(self) -> DuoRTPolicyRunner:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    @staticmethod
    def _validate_passthrough_features(
        features: ObservationFeatures,
        *,
        max_context_len: int,
        expected_qwen_dim: int | None = None,
        expected_visual_dim: int | None = None,
        expected_image_mask: bool | None = None,
    ) -> int:
        if features.kv_cache is not None or features.kv_attention_mask is not None:
            raise ValueError("Layered KV-cache hosts are not yet wired in DuoRTPolicyRunner")
        if features.qwen_context.ndim != 3 or int(features.qwen_context.shape[0]) != 1:
            raise ValueError("Observation qwen_context must have shape [1, L, qwen_dim]")
        ctx_len = int(features.qwen_context.shape[1])
        if ctx_len <= 0 or ctx_len > max_context_len:
            raise ValueError(
                f"Observation context length {ctx_len} exceeds max_context_len={max_context_len}"
            )
        if features.context_valid.shape != (1, ctx_len) or not bool(features.context_valid.any()):
            raise ValueError("Observation requires at least one valid context token")
        if (
            features.current_visual.ndim != 3
            or features.current_visual.shape[:2] != (1, VLM_TARGET_TOKENS)
        ):
            raise ValueError(
                f"Observation current_visual must have shape [1, {VLM_TARGET_TOKENS}, visual_dim]"
            )
        if expected_qwen_dim is not None and int(features.qwen_context.shape[2]) != expected_qwen_dim:
            raise ValueError("Observation qwen_context width changed after DuoRT calibration")
        if (
            expected_visual_dim is not None
            and int(features.current_visual.shape[2]) != expected_visual_dim
        ):
            raise ValueError("Observation current_visual width changed after DuoRT calibration")
        if expected_image_mask is not None and (features.image_mask is not None) != expected_image_mask:
            raise ValueError("Observation image_mask presence changed after DuoRT calibration")
        if features.image_mask is not None and features.image_mask.shape != (1, ctx_len):
            raise ValueError("Observation image_mask must match qwen_context [1, L]")
        return ctx_len

    def _ensure_calibrated(self, observed: ObservedHistory, action_noise: Tensor) -> None:
        if self._engine is not None:
            return
        with torch.inference_mode(False), torch.no_grad():
            QwenSlow, PassthroughSlow = _build_slow_classes(self._duort)
            FastCls = _build_fast_class(self._duort)
            DualSystemDeployment = self._duort["DualSystemDeployment"]
            Engine = self._duort["Engine"]

            obs_enc = self.policy.observation_encoder
            dev_idx = int(self.device.index or 0)
            step_dt_ms = 1000.0 / self.action_hz

            if isinstance(obs_enc, FrozenQwenObservationEncoder):
                inputs = {
                    k: (v.clone() if isinstance(v, Tensor) else v)
                    for k, v in observed.qwen_inputs.items()
                }
                required = {"input_ids", "attention_mask", "pixel_values", "image_grid_thw"}
                missing = sorted(required - inputs.keys())
                if missing:
                    raise ValueError(f"Qwen observed inputs are missing: {missing}")
                seq_len = int(inputs["input_ids"].shape[1])
                if seq_len <= 0 or seq_len > self.max_context_len:
                    raise ValueError(
                        f"Tokenized Qwen prompt length {seq_len} exceeds max_context_len={self.max_context_len}"
                    )
                eff_max_ctx = self.max_context_len
                qwen_dim = int(
                    getattr(obs_enc.vlm_model.config, "text_config", obs_enc.vlm_model.config).hidden_size
                )
                visual_dim = int(obs_enc.feature_spec.output_hidden_size)
                channel_dim = ((max(qwen_dim, visual_dim, 4) + 3) // 4) * 4
                meta_rows = math.ceil((2 * eff_max_ctx) / channel_dim)

                grid_cpu = inputs["image_grid_thw"].detach().cpu().long()
                if grid_cpu.ndim != 2 or grid_cpu.shape[1] != 3 or grid_cpu.shape[0] <= 0:
                    raise ValueError("image_grid_thw must have shape [num_images, 3]")
                counts = inputs.get("image_counts")
                counts_cpu = (
                    torch.tensor([int(grid_cpu.shape[0])], dtype=torch.long)
                    if counts is None
                    else torch.as_tensor(counts).detach().cpu().long()
                )
                if (
                    counts_cpu.shape != (1,)
                    or int(counts_cpu[0]) <= 0
                    or int(counts_cpu[0]) != int(grid_cpu.shape[0])
                ):
                    raise ValueError("image_counts must match observed image_grid_thw count")
                prim = inputs.get("primary_current_image_indices")
                prim_cpu = (
                    torch.zeros(1, dtype=torch.long)
                    if prim is None
                    else torch.as_tensor(prim).detach().cpu().long()
                )
                if prim_cpu.shape != (1,):
                    raise ValueError("primary_current_image_indices must have shape [1]")
                prim_idx = int(prim_cpu[0])
                boxes = inputs.get("image_content_boxes")
                px = inputs["pixel_values"]
                if px.ndim != 2:
                    raise ValueError("Qwen pixel_values must be 2-D [num_patches, patch_width]")

                slow = QwenSlow(
                    obs_enc,
                    grid_thw_cpu=grid_cpu,
                    pixel_values_shape=(int(px.shape[0]), int(px.shape[1])),
                    primary_index=prim_idx,
                    image_content_boxes_cpu=None if boxes is None else torch.as_tensor(boxes).clone(),
                    max_context_len=eff_max_ctx,
                    channel_dim=channel_dim,
                    meta_rows=meta_rows,
                    device=self.device,
                )
                init_payload = slow.prepare_prompt_payload(inputs)
                for slot_row in range(4):
                    slow.slot_input_ids[slot_row].copy_(init_payload[0].to(self.device))
                    slow.slot_attn_mask[slot_row].copy_(init_payload[1].to(self.device))
                    slow.slot_position_ids[:, slot_row, :].copy_(init_payload[2].to(self.device))
                    slow.slot_img_positions[slot_row].copy_(init_payload[3].to(self.device))
                    slow.slot_image_mask[slot_row].copy_(init_payload[4].to(self.device))
                include_image_mask = bool(obs_enc.include_image_mask)
                self._uses_qwen_slow = True
            else:
                calib_obs = ObservedHistory(
                    qwen_inputs={
                        k: (v.clone() if isinstance(v, Tensor) else v)
                        for k, v in observed.qwen_inputs.items()
                    },
                    raw_states=observed.raw_states.clone(),
                    state_valid=observed.state_valid.clone(),
                    state_times=observed.state_times.clone(),
                    state_schema_ids=observed.state_schema_ids,
                    action_protocol_ids=observed.action_protocol_ids,
                    action_native_dims=observed.action_native_dims.clone(),
                    action_normalization_spaces=observed.action_normalization_spaces,
                    committed_actions=None,
                )
                features: ObservationFeatures = obs_enc(calib_obs)
                self._validate_passthrough_features(
                    features, max_context_len=self.max_context_len
                )
                eff_max_ctx = self.max_context_len
                qwen_dim = int(features.qwen_context.shape[-1])
                visual_dim = int(features.current_visual.shape[-1])
                channel_dim = ((max(qwen_dim, visual_dim, 4) + 3) // 4) * 4
                meta_rows = math.ceil((2 * eff_max_ctx) / channel_dim)
                include_image_mask = features.image_mask is not None
                slow = PassthroughSlow(
                    seq_len=eff_max_ctx + VLM_TARGET_TOKENS + meta_rows,
                    channel_dim=channel_dim,
                ).to(self.device)
                self._uses_qwen_slow = False

            fast = FastCls(
                self.policy,
                state_schema_id=observed.state_schema_ids[0],
                action_protocol_id=observed.action_protocol_ids[0],
                padded_state_dim=int(observed.raw_states.shape[-1]),
                padded_action_dim=int(action_noise.shape[-1]),
                max_context_len=self.max_context_len,
                qwen_dim=qwen_dim,
                visual_dim=visual_dim,
                channel_dim=channel_dim,
                include_image_mask=include_image_mask,
                num_slots=2,
                step_dt_ms=step_dt_ms,
                device=self.device,
            ).to(self.device)

            deployment = DualSystemDeployment(
                channel=slow.channel,
                slow_replicas=[[slow]],
                fast_shards=[fast],
                action_dim=fast.action_dim,
                chunk_size=fast.chunk_size,
                slow_obs_shape=slow.obs_shape,
                fast_obs_shape=fast.obs_shape,
                fast_obs_is_noise=False,
                rtc_conditioning_supported=False,
                step_dt_ms=step_dt_ms,
                max_q_len=fast.max_q_len,
                max_q_heads=fast.max_q_heads,
            )
            deadline_ms = min(25.0, 1000.0 / self.fast_rate_hz)
            self._engine = Engine(
                deployment=deployment,
                num_streams=1,
                slow_devices=dev_idx,
                fast_devices=dev_idx,
                slow_rate_hz=self.slow_rate_hz,
                fast_rate_hz=self.fast_rate_hz,
                deadline_ms=deadline_ms,
                max_slice_ms=self.max_slice_ms,
                slow_batch_size=1,
                buckets=(1,),
                compile_fast=self.compile_fast,
                rtc_inpaint=False,
                interpolate_actions=False,
                auto_start=True,
            )
            self._slow_module = slow
            self._fast_module = fast

    def warmup(self, observed: ObservedHistory, *, action_noise: Tensor | None = None) -> Tensor:
        """Compile, calibrate, and run one full warmup pass for ``observed``."""
        if action_noise is None:
            dim = int(observed.action_native_dims[0].item())
            action_noise = torch.zeros(
                (1, self.policy.student.action_steps, dim),
                dtype=torch.float32,
                device=self.device,
            )
        return self.sample(observed, action_noise=action_noise)

    @torch.inference_mode()
    def sample(
        self,
        observed: ObservedHistory,
        *,
        action_noise: Tensor,
        stage_timings: dict[str, float] | None = None,
    ) -> Tensor:
        observed = assert_observed_only(observed)
        profile = stage_timings is not None
        t0 = time.perf_counter() if profile else 0.0

        batch = int(observed.raw_states.shape[0])
        if batch != 1:
            raise ValueError(f"DuoRTPolicyRunner currently supports batch_size=1, got {batch}")
        horizon = int(self.policy.student.action_steps)
        observed.validate(
            batch_size=1,
            state_count=self.policy.history_encoder.state_history_count,
            action_horizon=horizon,
        )
        if action_noise.ndim != 3 or action_noise.shape[:2] != (1, horizon):
            raise ValueError("action_noise must have shape [1, action_steps, Dmax]")
        if not torch.isfinite(action_noise).all():
            raise ValueError("action_noise must be finite")

        schema_id = observed.state_schema_ids[0]
        if schema_id not in self.policy.history_state_adapters.adapters:
            raise KeyError(f"unknown state schema {schema_id!r}")
        raw_state_dim = int(self.policy.history_state_adapters.adapters[schema_id].raw_dim)
        if int(observed.raw_states.shape[-1]) < raw_state_dim:
            raise ValueError("observed raw_states width is smaller than state schema raw_dim")
        if int(observed.raw_states.shape[-1]) > raw_state_dim and bool(
            observed.state_valid[..., raw_state_dim:].any()
        ):
            raise ValueError("padded state dimensions beyond schema raw_dim cannot be marked valid")

        proto_id = observed.action_protocol_ids[0]
        if (
            proto_id not in self.policy.student.adapters
            or proto_id not in self.policy.latent_transition.action_adapters
        ):
            raise ValueError(f"unknown action protocol {proto_id!r}")
        student_adapter = self.policy.student.adapters[proto_id]
        trans_adapter = self.policy.latent_transition.action_adapters[proto_id]
        expected_dim = int(student_adapter.dim)
        expected_space = str(student_adapter.normalization_space)
        native_dim = int(observed.action_native_dims[0].item())
        if native_dim != expected_dim:
            raise ValueError("native action dimension differs from protocol")
        if (
            observed.action_normalization_spaces[0] != expected_space
            or str(trans_adapter.expected_space) != expected_space
        ):
            raise ValueError("action normalization space differs from protocol adapter")
        if action_noise.shape[-1] < native_dim:
            raise ValueError("action_noise width is smaller than native action dimension")

        committed: NativeActionBatch | None = observed.committed_actions
        if committed is not None:
            if (
                committed.protocol_ids[0] != proto_id
                or int(committed.native_dims[0].item()) != expected_dim
                or committed.normalization_spaces[0] != expected_space
            ):
                raise ValueError("committed_actions protocol/dim/space differs from observation")
            committed_action_prefix_lengths(committed)

        t_validated = time.perf_counter() if profile else 0.0

        with self._lock:
            self._ensure_calibrated(observed, action_noise)
            assert self._engine is not None and self._fast_module is not None

            if (
                observed.state_schema_ids[0] != self._fast_module.state_schema_id
                or observed.action_protocol_ids[0] != self._fast_module.action_protocol_id
                or int(observed.raw_states.shape[-1]) != self._fast_module.padded_state_dim
                or int(action_noise.shape[-1]) != self._fast_module.padded_action_dim
            ):
                raise ValueError("Observation schema/protocol/width changed after DuoRT calibration")

            slot = self._parity
            self._parity ^= 1

            self._fast_module._buf_raw_states[slot].copy_(
                observed.raw_states[0].to(device=self.device, dtype=torch.float32), non_blocking=True
            )
            self._fast_module._buf_state_valid[slot].copy_(
                observed.state_valid[0].to(device=self.device, dtype=torch.bool), non_blocking=True
            )
            self._fast_module._buf_state_times[slot].copy_(
                observed.state_times[0].to(device=self.device, dtype=torch.float32), non_blocking=True
            )
            if committed is not None:
                pref_w = int(committed.values.shape[-1])
                if pref_w > self._fast_module.padded_action_dim:
                    raise ValueError("committed prefix width exceeds action_noise width")
                self._fast_module._buf_prefix_values[slot].zero_()
                self._fast_module._buf_prefix_valid[slot].zero_()
                self._fast_module._buf_prefix_values[slot, :, :pref_w].copy_(
                    committed.values[0].to(device=self.device, dtype=torch.float32), non_blocking=True
                )
                self._fast_module._buf_prefix_valid[slot, :, :pref_w].copy_(
                    committed.valid[0].to(device=self.device, dtype=torch.bool), non_blocking=True
                )
                self._fast_module._buf_prefix_times[slot].copy_(
                    committed.times[0].to(device=self.device, dtype=torch.float32), non_blocking=True
                )
            else:
                self._fast_module._buf_prefix_values[slot].zero_()
                self._fast_module._buf_prefix_valid[slot].zero_()
                self._fast_module._buf_prefix_times[slot].zero_()

            self._fast_module._buf_noise[slot].copy_(
                action_noise[0].to(device=self.device, dtype=torch.float32), non_blocking=True
            )

            wait_slow = self.mode == "sync"
            has_slow = bool(self._engine.scheduler.stream_has_slow(0))
            need_slow_push = wait_slow or (not has_slow) or self._engine.should_refresh_slow(0)

            if self._uses_qwen_slow:
                slow_obs: Tensor | None = None
                if need_slow_push:
                    qwen_in = dict(observed.qwen_inputs)
                    payload = self._slow_module.prepare_prompt_payload(qwen_in)
                    self._engine.set_prompt(payload, stream_id=0)
                    slow_obs = qwen_in["pixel_values"]
            else:
                slow_obs = None
                if need_slow_push:
                    feats: ObservationFeatures = self.policy.observation_encoder(observed)
                    ctx_len = self._validate_passthrough_features(
                        feats,
                        max_context_len=self.max_context_len,
                        expected_qwen_dim=self._fast_module.qwen_dim,
                        expected_visual_dim=self._fast_module.visual_dim,
                        expected_image_mask=self._fast_module.include_image_mask,
                    )
                    q_ctx = feats.qwen_context
                    c_val = feats.context_valid
                    i_msk = feats.image_mask
                    pad_c = self.max_context_len - ctx_len
                    if pad_c > 0:
                        q_ctx = F.pad(q_ctx, (0, 0, 0, pad_c))
                        c_val = F.pad(c_val, (0, pad_c), value=False)
                        if i_msk is not None:
                            i_msk = F.pad(i_msk, (0, pad_c), value=False)
                    packed = _pack_observation_features(
                        q_ctx,
                        feats.current_visual,
                        c_val,
                        i_msk,
                        channel_dim=self._fast_module.channel_dim,
                        meta_rows=math.ceil((2 * self.max_context_len) / self._fast_module.channel_dim),
                    )
                    slow_obs = packed[0]

            torch.cuda.current_stream(self.device).synchronize()
            fast_obs = torch.tensor([float(slot), 0.0], dtype=torch.bfloat16, device=self.device)
            t_exec = time.perf_counter() if profile else 0.0
            self._engine.infer_chunk(
                slow_obs=slow_obs,
                fast_obs=fast_obs,
                stream_id=0,
                wait_slow=wait_slow,
                cpu=False,
            )
            result = self._fast_module._buf_out_fp32[slot : slot + 1].clone()
            if profile:
                torch.cuda.synchronize(self.device)
                now = time.perf_counter()
                assert stage_timings is not None
                stage_timings["validate_s"] = t_validated - t0
                stage_timings["duort_engine_s"] = now - t_exec
                stage_timings["total_s"] = now - t0
            return result


__all__ = ["DUORT_MODES", "DuoRTPolicyRunner"]
