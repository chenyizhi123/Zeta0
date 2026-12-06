from __future__ import annotations

import math
import sys

import pytest
import torch
from torch import nn

from psi.data.predictive_world.contracts import NativeActionBatch, ObservedHistory
from psi.data.predictor_pretrain.state_adapter import StateAdapterBank
from psi.deploy.duort_runtime import (
    DuoRTPolicyRunner,
    _clone_module_sharing_tensors,
    _pack_observation_features,
    _require_duort,
    _unpack_observation_features,
)
from psi.models.predictive_world.action_expert import TemporalNativeActionExpert
from psi.models.predictive_world.history import PredictiveHistoryEncoder
from psi.models.predictive_world.latent_transition import (
    LatentNormalizer,
    TemporalLatentTransition,
)
from psi.models.predictive_world.policy import ObservationFeatures, PredictiveWorldPolicy


def _has_cuda_and_duort() -> bool:
    if not torch.cuda.is_available():
        return False
    try:
        from duort import channel

        channel._load_ext()
        return True
    except Exception:
        return False


def _make_synthetic_policy(
    device: torch.device,
    *,
    latent_space: str = "raw",
    observation_encoder: nn.Module | None = None,
    qwen_dim: int = 64,
    visual_dim: int = 64,
) -> tuple[PredictiveWorldPolicy, ObservedHistory]:
    torch.manual_seed(7)
    protocols = {
        "toy_proto": {
            "dim": 12,
            "mean": [0.25] * 12,
            "std": [1.5] * 12,
            "normalization_space": "native",
        }
    }
    state_dims = {"toy_state": 8}
    state_stats = {"toy_state": (torch.full((8,), -0.1), torch.full((8,), 2.0))}

    if observation_encoder is None:
        feats = ObservationFeatures(
            qwen_context=torch.randn(1, 20, qwen_dim, device=device),
            context_valid=torch.tensor(
                [[True] * 14 + [False] * 6], dtype=torch.bool, device=device
            ),
            current_visual=torch.randn(1, 16, visual_dim, device=device),
        )

        class _StaticEncoder(nn.Module):
            def forward(self, _obs: ObservedHistory) -> ObservationFeatures:
                return feats

        observation_encoder = _StaticEncoder()

    adapters = StateAdapterBank(state_dims, statistics=state_stats)
    history = PredictiveHistoryEncoder(
        qwen_dim=qwen_dim,
        visual_dim=visual_dim,
        state_history_count=1,
        output_tokens=16,
        context_tokens=8,
        hidden_dim=64,
        num_blocks=2,
        num_heads=4,
        ff_dim=128,
    )
    transition = TemporalLatentTransition(
        protocols,
        context_dim=64,
        latent_shape=(3, 4, 32),
        group_ends_s=(0.2, 0.4, 0.6),
        hidden_dim=64,
        num_blocks=2,
        num_heads=4,
        ff_dim=128,
    )
    with torch.no_grad():
        nn.init.normal_(transition.output_projection[-1].weight, std=0.05)
        nn.init.normal_(transition.output_projection[-1].bias, std=0.05)

    normalizer = LatentNormalizer((3, 4, 32))
    if latent_space == "whitened":
        normalizer.fit(
            torch.randn(8, 3, 4, 32),
            torch.ones(8, 3, dtype=torch.bool),
        )

    student = TemporalNativeActionExpert(
        protocols,
        state_dims,
        state_statistics=state_stats,
        qwen_dim=qwen_dim,
        context_tokens=8,
        latent_dim=32,
        latent_groups=3,
        latent_slots=4,
        state_history_count=1,
        action_steps=30,
        hidden_dim=64,
        num_blocks=2,
        num_heads=4,
        ff_dim=128,
    )
    policy = (
        PredictiveWorldPolicy(
            observation_encoder=observation_encoder,
            history_state_adapters=adapters,
            history_encoder=history,
            latent_transition=transition,
            latent_normalizer=normalizer,
            student=student,
            action_solver_steps=4,
            latent_prediction_space=latent_space,
        )
        .to(device)
        .eval()
    )
    observed = ObservedHistory(
        qwen_inputs={},
        raw_states=torch.randn(1, 1, 8, device=device),
        state_valid=torch.ones(1, 1, 8, dtype=torch.bool, device=device),
        state_times=torch.tensor([[-0.01]], dtype=torch.float32, device=device),
        state_schema_ids=("toy_state",),
        action_protocol_ids=("toy_proto",),
        action_native_dims=torch.tensor([12], device=device),
        action_normalization_spaces=("native",),
    )
    return policy, observed


def test_pack_and_unpack_observation_features_roundtrip():
    torch.manual_seed(3)
    ctx = torch.randn(2, 18, 60, dtype=torch.bfloat16)
    vis = torch.randn(2, 16, 60, dtype=torch.bfloat16)
    valid = torch.tensor(
        [[True] * 12 + [False] * 6, [True] * 18], dtype=torch.bool
    )
    img_mask = torch.zeros_like(valid)
    img_mask[:, 2:8] = True
    channel_dim = 64
    meta_rows = math.ceil((2 * 18) / channel_dim)

    packed = _pack_observation_features(
        ctx, vis, valid, img_mask, channel_dim=channel_dim, meta_rows=meta_rows
    )
    assert packed.shape == (2, 18 + 16 + meta_rows, channel_dim)
    assert packed.dtype == torch.bfloat16

    u_ctx, u_vis, u_valid, u_img = _unpack_observation_features(
        packed,
        max_context_len=18,
        qwen_dim=60,
        visual_dim=60,
        include_image_mask=True,
    )
    assert torch.equal(u_ctx, ctx)
    assert torch.equal(u_vis, vis)
    assert torch.equal(u_valid, valid)
    assert u_img is not None and torch.equal(u_img, img_mask)


def test_clone_module_shares_parameter_storage_without_mutating_source():
    linear = nn.Sequential(nn.Linear(8, 8), nn.LayerNorm(8))
    cloned = _clone_module_sharing_tensors(linear)
    assert cloned is not linear
    for src_p, dst_p in zip(linear.parameters(), cloned.parameters()):
        assert src_p.data_ptr() == dst_p.data_ptr()
    cloned[0].forward = lambda x: x * 0.0  # type: ignore[method-assign]
    sample = torch.ones(2, 8)
    assert not torch.allclose(linear(sample), torch.zeros_like(sample))


def test_duort_runner_rejects_cpu_and_missing_dependency(monkeypatch):
    policy, _ = _make_synthetic_policy(torch.device("cpu"))
    with pytest.raises(ValueError, match="CUDA device"):
        DuoRTPolicyRunner(policy, device="cpu")
    with pytest.raises(ValueError, match="mode must be one of"):
        DuoRTPolicyRunner(policy, device="cpu", mode="invalid")

    monkeypatch.setitem(sys.modules, "duort", None)
    with pytest.raises(ImportError, match="pip install duort"):
        _require_duort()


@pytest.mark.skipif(not _has_cuda_and_duort(), reason="Requires CUDA GPU and compiled duort")
@pytest.mark.parametrize("latent_space", ["raw", "whitened"])
def test_duort_runner_numerical_equivalence_and_rtc_prefix(latent_space: str):
    device = torch.device("cuda:0")
    policy, observed = _make_synthetic_policy(device, latent_space=latent_space)
    noise = torch.randn(1, 30, 12, device=device)

    prefix_vals = torch.zeros(1, 30, 12, device=device)
    prefix_mask = torch.zeros(1, 30, 12, dtype=torch.bool, device=device)
    prefix_times = torch.zeros(1, 30, device=device)
    prefix_vals[0, :6] = torch.linspace(-0.5, 0.7, 6 * 12, device=device).reshape(6, 12)
    prefix_mask[0, :6] = True
    prefix_times[0, :6] = torch.arange(1, 7, device=device, dtype=torch.float32) / 50.0
    observed_rtc = ObservedHistory(
        **{
            **observed.__dict__,
            "committed_actions": NativeActionBatch(
                values=prefix_vals,
                valid=prefix_mask,
                times=prefix_times,
                protocol_ids=("toy_proto",),
                native_dims=torch.tensor([12], device=device),
                normalization_spaces=("native",),
            ),
        }
    )

    with DuoRTPolicyRunner(
        policy, device=device, mode="sync", max_context_len=32, action_hz=50.0
    ) as runner:
        for case in (observed, observed_rtc):
            expected = policy.sample(case, action_noise=noise)
            actual = runner.sample(case, action_noise=noise)
            assert actual.shape == expected.shape == (1, 30, 12)
            cos = torch.nn.functional.cosine_similarity(
                actual.flatten(), expected.flatten(), dim=0
            ).item()
            assert cos > 0.9999
            torch.testing.assert_close(actual, expected, atol=5e-3, rtol=5e-3)
            if case.committed_actions is not None:
                torch.testing.assert_close(
                    actual[:, :6], prefix_vals[:, :6], atol=1e-6, rtol=1e-6
                )

        bad_obs = ObservedHistory(
            **{**observed.__dict__, "state_times": torch.tensor([[0.05]], device=device)}
        )
        with pytest.raises(ValueError, match="cannot be later"):
            runner.sample(bad_obs, action_noise=noise)

        bad_space = ObservedHistory(
            **{**observed.__dict__, "action_normalization_spaces": ("quantile",)}
        )
        with pytest.raises(ValueError, match="normalization space"):
            runner.sample(bad_space, action_noise=noise)

        padded_raw = torch.zeros(1, 1, 10, device=device)
        padded_valid = torch.ones(1, 1, 10, dtype=torch.bool, device=device)
        bad_padded = ObservedHistory(
            **{
                **observed.__dict__,
                "raw_states": padded_raw,
                "state_valid": padded_valid,
            }
        )
        with pytest.raises(ValueError, match="padded state dimensions"):
            runner.sample(bad_padded, action_noise=noise)

    with DuoRTPolicyRunner(
        policy, device=device, mode="sync", max_context_len=8, action_hz=50.0
    ) as small_ctx_runner:
        with pytest.raises(ValueError, match="exceeds max_context_len"):
            small_ctx_runner.sample(observed, action_noise=noise)


@pytest.mark.skipif(not _has_cuda_and_duort(), reason="Requires CUDA GPU and compiled duort")
def test_duort_async_reset_clears_previous_session_slow_state():
    device = torch.device("cuda:0")
    current_feats: list[ObservationFeatures] = []

    class _DynamicEncoder(nn.Module):
        def forward(self, _obs: ObservedHistory) -> ObservationFeatures:
            return current_feats[0]

    torch.manual_seed(101)
    feat_ep1 = ObservationFeatures(
        qwen_context=torch.randn(1, 16, 64, device=device),
        context_valid=torch.ones(1, 16, dtype=torch.bool, device=device),
        current_visual=torch.randn(1, 16, 64, device=device),
    )
    feat_ep2 = ObservationFeatures(
        qwen_context=torch.randn(1, 16, 64, device=device),
        context_valid=torch.ones(1, 16, dtype=torch.bool, device=device),
        current_visual=torch.randn(1, 16, 64, device=device),
    )
    current_feats.append(feat_ep1)
    policy, observed = _make_synthetic_policy(device, observation_encoder=_DynamicEncoder())
    with torch.no_grad():
        nn.init.normal_(policy.student.adapters["toy_proto"].output[-1].weight, std=0.05)
    noise = torch.randn(1, 30, 12, device=device)

    with DuoRTPolicyRunner(
        policy,
        device=device,
        mode="async",
        max_context_len=16,
        action_hz=50.0,
        slow_rate_hz=0.5,
    ) as runner:
        out_ep1 = runner.sample(observed, action_noise=noise)
        assert out_ep1.shape == (1, 30, 12)
        # Reset outside torch.inference_mode() must succeed and force the next
        # episode's initial /infer to block for fresh S2 features.
        assert not torch.is_inference_mode_enabled()
        runner.reset()
        current_feats[0] = feat_ep2
        expected_ep2 = policy.sample(observed, action_noise=noise)
        actual_ep2 = runner.sample(observed, action_noise=noise)
        torch.testing.assert_close(actual_ep2, expected_ep2, atol=5e-3, rtol=5e-3)
        assert not torch.allclose(actual_ep2, out_ep1, atol=1e-2)


@pytest.mark.skipif(not _has_cuda_and_duort(), reason="Requires CUDA GPU and compiled duort")
def test_duort_qwen_slow_backbone_equivalence():
    transformers = pytest.importorskip("transformers")
    from psi.models.predictive_world.observation import FrozenQwenObservationEncoder

    device = torch.device("cuda:0")
    torch.manual_seed(11)
    cfg = transformers.Qwen3VLConfig(
        vision_config={
            "model_type": "qwen3_vl",
            "depth": 2,
            "hidden_size": 1024,
            "intermediate_size": 2048,
            "num_heads": 16,
            "patch_size": 16,
            "spatial_merge_size": 2,
            "temporal_patch_size": 2,
            "out_hidden_size": 2048,
            "num_position_embeddings": 256,
            "deepstack_visual_indexes": [0, 1],
        },
        text_config={
            "model_type": "qwen3_vl_text",
            "vocab_size": 256,
            "hidden_size": 2048,
            "intermediate_size": 4096,
            "num_hidden_layers": 2,
            "num_attention_heads": 16,
            "num_key_value_heads": 8,
            "head_dim": 128,
            "pad_token_id": 0,
            "rope_scaling": {"rope_type": "default", "mrope_section": [24, 20, 20]},
        },
        image_token_id=151,
        video_token_id=152,
        vision_start_token_id=153,
        vision_end_token_id=154,
    )
    cfg._attn_implementation = "sdpa"
    vlm = transformers.Qwen3VLForConditionalGeneration(cfg).to(device=device, dtype=torch.bfloat16).eval()
    obs_encoder = FrozenQwenObservationEncoder(vlm, include_image_mask=False)

    policy, base_obs = _make_synthetic_policy(
        device,
        observation_encoder=obs_encoder,
        qwen_dim=2048,
        visual_dim=2048,
    )
    grid_thw = torch.tensor([[1, 8, 8], [1, 8, 8]], dtype=torch.long, device=device)
    patch_dim = 3 * 2 * 16 * 16
    pixel_values = torch.randn(128, patch_dim, device=device, dtype=torch.bfloat16)
    ids = torch.tensor(
        [[10, 11, 153] + [151] * 16 + [154, 12, 153] + [151] * 16 + [154, 13, 14]],
        dtype=torch.long,
        device=device,
    )
    attn_mask = torch.ones_like(ids)
    boxes = torch.tensor(
        [[0.0, 0.0, 128.0, 128.0], [16.0, 0.0, 112.0, 128.0]],
        dtype=torch.float32,
        device=device,
    )
    qwen_obs = ObservedHistory(
        **{
            **base_obs.__dict__,
            "qwen_inputs": {
                "input_ids": ids,
                "attention_mask": attn_mask,
                "pixel_values": pixel_values,
                "image_grid_thw": grid_thw,
                "image_counts": torch.tensor([2], device=device),
                "primary_current_image_indices": torch.tensor([0], device=device),
                "image_content_boxes": boxes,
            },
        }
    )
    noise = torch.randn(1, 30, 12, device=device)

    expected = policy.sample(qwen_obs, action_noise=noise)
    with DuoRTPolicyRunner(
        policy, device=device, mode="sync", max_context_len=64, action_hz=50.0
    ) as runner:
        actual = runner.sample(qwen_obs, action_noise=noise)
    cos = torch.nn.functional.cosine_similarity(
        actual.flatten(), expected.flatten(), dim=0
    ).item()
    assert cos > 0.9995
    torch.testing.assert_close(actual, expected, atol=1.5e-2, rtol=1.5e-2)


@pytest.mark.skipif(not _has_cuda_and_duort(), reason="Requires CUDA GPU and compiled duort")
def test_duort_gr00t_n1d7_student_equivalence():
    from psi.models.predictive_world.gr00t import Gr00tN1d7ActionExpert, native_types

    try:
        config_type, head_type = native_types()
    except ValueError:
        pytest.skip("Pinned Isaac-GR00T source is not checked out")

    device = torch.device("cuda:0")
    torch.manual_seed(19)
    native_cfg = config_type(
        action_horizon=16,
        max_state_dim=32,
        max_action_dim=32,
        max_num_embodiments=1,
        state_history_length=1,
        backbone_embedding_dim=128,
        hidden_size=128,
        input_embedding_dim=128,
        strict_action_padding_mask=True,
        strict_vl_padding_mask=True,
        use_vlln=True,
        use_alternate_vl_dit=True,
        attend_text_every_n_blocks=2,
        vl_self_attention_cfg={
            "num_attention_heads": 4,
            "attention_head_dim": 32,
            "num_layers": 2,
            "dropout": 0.0,
            "final_dropout": True,
            "positional_embeddings": None,
        },
        diffusion_model_cfg={
            "num_attention_heads": 4,
            "attention_head_dim": 32,
            "num_layers": 2,
            "output_dim": 128,
            "dropout": 0.0,
            "final_dropout": True,
            "norm_type": "ada_norm",
            "interleave_self_attention": True,
            "positional_embeddings": None,
        },
    )
    head = head_type(native_cfg)
    protocols = {
        "toy_proto": {
            "dim": 12,
            "mean": [0.1] * 12,
            "std": [1.2] * 12,
            "normalization_space": "native",
        }
    }
    state_dims = {"toy_state": 8}
    state_stats = {"toy_state": (torch.zeros(8), torch.ones(8))}
    student = Gr00tN1d7ActionExpert(
        head,
        protocols,
        state_dims,
        state_statistics=state_stats,
        latent_shape=(3, 4, 32),
    )

    feats = ObservationFeatures(
        qwen_context=torch.randn(1, 20, 128, device=device, dtype=torch.bfloat16),
        context_valid=torch.tensor(
            [[True] * 16 + [False] * 4], dtype=torch.bool, device=device
        ),
        current_visual=torch.randn(1, 16, 128, device=device, dtype=torch.bfloat16),
        image_mask=torch.tensor(
            [[False] * 2 + [True] * 8 + [False] * 10], dtype=torch.bool, device=device
        ),
    )

    class _Gr00tStaticEncoder(nn.Module):
        def forward(self, _obs: ObservedHistory) -> ObservationFeatures:
            return feats

    adapters = StateAdapterBank(state_dims, statistics=state_stats)
    history = PredictiveHistoryEncoder(
        qwen_dim=128,
        visual_dim=128,
        state_history_count=1,
        output_tokens=16,
        context_tokens=8,
        hidden_dim=64,
        num_blocks=2,
        num_heads=4,
        ff_dim=128,
    )
    transition = TemporalLatentTransition(
        protocols,
        context_dim=64,
        latent_shape=(3, 4, 32),
        group_ends_s=(0.2, 0.4, 0.6),
        hidden_dim=64,
        num_blocks=2,
        num_heads=4,
        ff_dim=128,
    )
    with torch.no_grad():
        nn.init.normal_(transition.output_projection[-1].weight, std=0.05)
    policy = (
        PredictiveWorldPolicy(
            observation_encoder=_Gr00tStaticEncoder(),
            history_state_adapters=adapters,
            history_encoder=history,
            latent_transition=transition,
            latent_normalizer=LatentNormalizer((3, 4, 32)),
            student=student,
            action_solver_steps=4,
            latent_prediction_space="raw",
        )
        .to(device)
        .eval()
    )
    prefix_vals = torch.zeros(1, 16, 12, device=device)
    prefix_mask = torch.zeros(1, 16, 12, dtype=torch.bool, device=device)
    prefix_times = torch.zeros(1, 16, device=device)
    prefix_vals[0, :4] = 0.35
    prefix_mask[0, :4] = True
    prefix_times[0, :4] = torch.arange(1, 5, device=device, dtype=torch.float32) / 30.0
    observed = ObservedHistory(
        qwen_inputs={},
        raw_states=torch.randn(1, 1, 8, device=device),
        state_valid=torch.ones(1, 1, 8, dtype=torch.bool, device=device),
        state_times=torch.tensor([[-0.01]], dtype=torch.float32, device=device),
        state_schema_ids=("toy_state",),
        action_protocol_ids=("toy_proto",),
        action_native_dims=torch.tensor([12], device=device),
        action_normalization_spaces=("native",),
        committed_actions=NativeActionBatch(
            values=prefix_vals,
            valid=prefix_mask,
            times=prefix_times,
            protocol_ids=("toy_proto",),
            native_dims=torch.tensor([12], device=device),
            normalization_spaces=("native",),
        ),
    )
    noise = torch.randn(1, 16, 12, device=device)

    expected = policy.sample(observed, action_noise=noise)
    with DuoRTPolicyRunner(
        policy, device=device, mode="sync", max_context_len=32, action_hz=30.0
    ) as runner:
        actual = runner.sample(observed, action_noise=noise)
    cos = torch.nn.functional.cosine_similarity(
        actual.flatten(), expected.flatten(), dim=0
    ).item()
    assert cos > 0.9999
    torch.testing.assert_close(actual, expected, atol=5e-3, rtol=5e-3)
    torch.testing.assert_close(actual[:, :4], prefix_vals[:, :4], atol=1e-6, rtol=1e-6)

