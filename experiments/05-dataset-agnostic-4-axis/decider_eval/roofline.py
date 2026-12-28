"""Analytical H100 Roofline latency & active-byte energy model for Qwen3-14B (Imai et al. Eq. 4 + Token-Energy Law)."""

from __future__ import annotations

from dataclasses import dataclass

# Qwen3-14B specs matching Thesis-Repo/create_dataset.py on 1x NVIDIA H100 SXM (BF16)
H100_TFLOPS = 989.5e12       # BF16 Tensor Core peak FLOP/s
H100_HBM_BW = 3.07e12        # HBM3 peak bandwidth (Bytes/s)
N_PARAMS = 14.768e9
N_LAYERS = 40
D_MODEL = 5120
N_HEADS = 40
N_KV_HEADS = 8
HEAD_DIM = D_MODEL // N_HEADS  # 128
BYTES_PER_PARAM = 2.0        # BF16
WEIGHT_BYTES = N_PARAMS * BYTES_PER_PARAM
# KV cache bytes per token across all 40 layers (K + V, BF16): 2 * 40 * 8 * 128 * 2 = 163,840 B/tok
KV_BYTES_PER_TOK = 2 * N_LAYERS * N_KV_HEADS * HEAD_DIM * BYTES_PER_PARAM


@dataclass
class RooflineEstimate:
    prefill_ms: float
    decode_ms: float
    total_ms: float
    prefill_bytes_gb: float
    decode_bytes_gb: float
    total_bytes_gb: float
    phase_energy_j: float


def estimate_qwen3_14b_h100(l_in: float, l_out: float, batch: int = 1) -> RooflineEstimate:
    """
    Analytical Roofline prefill + decode latency (ms), HBM active bytes (GB),
    and phase-aware GPU energy estimate (J) for Qwen3-14B on 1x NVIDIA H100 SXM (BF16).

    Follows Imai et al. (Appendix A.2 Eq. 4) summing decode steps over i = l_in .. l_in + l_out
    and tracks weight + KV-cache active bytes per the Token-Energy Law (Niu et al., 2026).
    """
    l_in = max(1.0, float(l_in))
    l_out = max(1.0, float(l_out))
    b = max(1, int(batch))

    # Prefill phase: FLOPs = 2*N*B*L_in (projections/FFN) + 4*L*B*L_in^2*D (attention)
    pref_flops = 2.0 * N_PARAMS * b * l_in + 4.0 * N_LAYERS * b * (l_in ** 2) * D_MODEL
    pref_bytes = WEIGHT_BYTES + b * l_in * KV_BYTES_PER_TOK
    t_pref_s = max(pref_flops / H100_TFLOPS, pref_bytes / H100_HBM_BW)

    # Decode phase: exact sum over step i = l_in .. l_in + l_out - 1
    # Average attended history length across L_out decode steps is (l_in + (l_out - 1)/2)
    avg_hist = l_in + 0.5 * max(0.0, l_out - 1.0)
    step_flops = 2.0 * N_PARAMS * b + 4.0 * N_LAYERS * b * avg_hist * D_MODEL
    step_bytes = WEIGHT_BYTES + b * avg_hist * KV_BYTES_PER_TOK
    t_dec_step_s = max(step_flops / H100_TFLOPS, step_bytes / H100_HBM_BW)
    t_dec_s = l_out * t_dec_step_s

    total_s = t_pref_s + t_dec_s
    pref_gb = pref_bytes / 1e9
    dec_gb = (l_out * step_bytes) / 1e9

    # Phase-aware power proxy (H100 SXM: compute-bound prefill ~600W; memory-bound decode scales with batch)
    # Note: per-request amortized energy divides batch GPU energy by batch size b
    p_pref_w = 600.0
    p_dec_w = 260.0 if b == 1 else min(580.0, 260.0 + 5.0 * b)
    energy_j_per_req = (t_pref_s * p_pref_w + t_dec_s * p_dec_w) / float(b)

    return RooflineEstimate(
        prefill_ms=t_pref_s * 1000.0,
        decode_ms=t_dec_s * 1000.0,
        total_ms=total_s * 1000.0,
        prefill_bytes_gb=pref_gb / float(b),
        decode_bytes_gb=dec_gb / float(b),
        total_bytes_gb=(pref_gb + dec_gb) / float(b),
        phase_energy_j=energy_j_per_req,
    )


def dynamollm_output_bucket(l_out: float) -> str:
    """DynamoLLM (Stojkovic et al., Table IV) output-length pool buckets."""
    if l_out < 100.0:
        return "short"
    if l_out < 350.0:
        return "medium"
    return "long"
