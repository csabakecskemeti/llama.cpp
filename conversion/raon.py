from __future__ import annotations

import math

from typing import Iterable, TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from torch import Tensor

from .base import ModelBase, TextModel, LazyTorchTensor, gguf, logger


@ModelBase.register("Raon1NanoForCausalLM")
@ModelBase.example("KRAFTON/Raon-1-nano")
class Raon1NanoModel(TextModel):
    """Raon-1-nano: RDA (gated delta rule) + NoPE gated MLA layers on an mHC residual, with per-layer embeddings."""
    model_arch = gguf.MODEL_ARCH.RAON1_NANO

    _MHC_KEYS = ("phi_pre", "phi_post", "alpha_pre", "alpha_post", "b_pre", "b_post",
                 "res.phi_z", "res.alpha_z", "res.b_z", "res.eta")

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._mhc: dict[str, dict[str, Tensor]] = {}

    def set_vocab(self):
        self._set_vocab_gpt2()

    def _mla_layers(self) -> set[int]:
        # rda_config layer indices are 1-based
        return {i - 1 for i in self.hparams["rda_config"]["mla_layers"]}

    def set_gguf_parameters(self):
        hp  = self.hparams
        rda = hp["rda_config"]

        if not hp.get("mla_use_nope", True):
            raise ValueError("Raon-1-nano conversion expects NoPE MLA")
        if not hp.get("mla_use_output_gate", True):
            raise ValueError("Raon-1-nano conversion expects the MLA output gate")
        if hp.get("per_layer_embedding_layout_version", 2) != 2 or not hp.get("per_layer_embedding_dim"):
            raise ValueError("Raon-1-nano conversion expects per-layer embedding layout version 2")
        if rda.get("gate_lower_bound") is None:
            raise ValueError("Raon-1-nano conversion expects a gate_lower_bound (sigmoid decay)")
        if not rda.get("full_rank_gate", True):
            raise ValueError("Raon-1-nano conversion expects a full-rank RDA output gate")

        super().set_gguf_parameters()

        n_layer    = hp["num_hidden_layers"]
        mla_layers = self._mla_layers()

        # RDA layers: n_head_kv == 0 marks them recurrent; MLA layers are MQA over the compressed latent
        self.gguf_writer.add_head_count([hp["num_attention_heads"] if il in mla_layers else rda["num_heads"] for il in range(n_layer)])
        self.gguf_writer.add_head_count_kv([1 if il in mla_layers else 0 for il in range(n_layer)])

        kv_lora_rank = hp["kv_lora_rank"]
        qk_rope      = hp["qk_rope_head_dim"]
        self.gguf_writer.add_q_lora_rank(hp["q_lora_rank"])
        self.gguf_writer.add_kv_lora_rank(kv_lora_rank)
        self.gguf_writer.add_key_length(kv_lora_rank + qk_rope)
        self.gguf_writer.add_value_length(kv_lora_rank)
        self.gguf_writer.add_key_length_mla(hp["qk_nope_head_dim"] + qk_rope)
        self.gguf_writer.add_value_length_mla(hp["v_head_dim"])
        self.gguf_writer.add_rope_dimension_count(qk_rope)

        self.gguf_writer.add_ssm_conv_kernel(rda["conv_kernel_size"])
        self.gguf_writer.add_kda_head_dim(rda["head_dim"])
        self.gguf_writer.add_kda_gate_lower_bound(float(rda["gate_lower_bound"]))

        self.gguf_writer.add_hyper_connection_count(hp.get("raon_mhc_streams") or 4)
        self.gguf_writer.add_hyper_connection_epsilon(hp.get("raon_mhc_selector_eps") or 1e-5)
        self.gguf_writer.add_hyper_connection_magnitude(hp.get("raon_mhc_post_factor") or 2.0)

        self.gguf_writer.add_embedding_length_per_layer_input(hp["per_layer_embedding_dim"])
        self.gguf_writer.add_vocab_size(hp["vocab_size"])

    @staticmethod
    def _helmert(n: int) -> Tensor:
        # orthonormal Q [n, n-1] with Q^T 1 = 0, as in the reference implementation
        q = torch.zeros(n, n - 1, dtype=torch.float64)
        for k in range(1, n):
            q[:k, k - 1] = 1.0
            q[k, k - 1] = -float(k)
            q[:, k - 1] /= math.sqrt(k * (k + 1.0))
        return q

    def _fold_mhc(self, p: dict[str, Tensor]) -> tuple[Tensor, Tensor]:
        """Fold one Raon_mHC site into a selector `fn` [2n + 2n^2, n*C] and `base` [2n + 3n^2].

        Reference: t = alpha * (phi @ x) / rms(x) + b, pre = sigmoid(t_pre), post = f * sigmoid(t_post),
        E = Q Z Q^T (Z = t_z as (n-1)x(n-1)), rho = max(0, max(-E/B)), H = (1-g) I + g (B + E/(1+rho)),
        B = (I + 11^T/n)/2, g = sigmoid(eta). E is affine in x, so its rows fold into the selector.
        Rows: [pre | post | g*E | -E/B], base adds their biases then (1-g) I + g B.
        E rows are stored transposed (index i + n*j holds H[i, j]) to match ggml_dsv4_hc_post's comb layout.
        """
        # small tensors: materialize the lazy ones, the chart math mixes them with eager constants
        f64 = {k: LazyTorchTensor.to_eager(v).to(torch.float64) for k, v in p.items()}
        n = f64["phi_pre"].shape[0]

        q   = self._helmert(n)
        kqq = torch.kron(q, q)                              # [n*n, (n-1)^2], E_flat = kqq @ Z_flat
        eye = torch.eye(n, dtype=torch.float64)
        b   = 0.5 * (eye + torch.full_like(eye, 1.0 / n))
        g   = torch.sigmoid(f64["res.eta"].reshape(()))

        r_pre  = f64["alpha_pre"].reshape(())  * f64["phi_pre"]
        r_post = f64["alpha_post"].reshape(()) * f64["phi_post"]
        r_e    = kqq @ (f64["res.alpha_z"].reshape(()) * f64["res.phi_z"])
        b_e    = kqq @ f64["res.b_z"]

        perm   = torch.tensor([n * (r % n) + r // n for r in range(n * n)])
        r_e, b_e = r_e[perm], b_e[perm]
        b_flat = b.reshape(-1)[perm]

        fn = torch.cat([r_pre, r_post, g * r_e, -r_e / b_flat[:, None]], dim=0)
        base = torch.cat([
            f64["b_pre"], f64["b_post"], g * b_e, -b_e / b_flat,
            ((1.0 - g) * eye + g * b).reshape(-1)[perm],
        ])
        return fn.to(torch.float32), base.to(torch.float32)

    def tensor_force_quant(self, name, new_name, bid, n_dims):
        if ".hc_" in new_name:
            return gguf.GGMLQuantizationType.F32
        return super().tensor_force_quant(name, new_name, bid, n_dims)

    def modify_tensors(self, data_torch: Tensor, name: str, bid: int | None) -> Iterable[tuple[str, Tensor]]:
        T = gguf.MODEL_TENSOR

        # tied to embed_tokens
        if name == "lm_head.weight":
            return

        if name == "model.per_layer_inputs.table":
            yield (self.format_tensor_name(T.PER_LAYER_TOKEN_EMBD), data_torch)
            return
        if name == "model.per_layer_inputs.embedding_projection":
            yield (self.format_tensor_name(T.PER_LAYER_MODEL_PROJ), data_torch)
            return
        if name == "model.per_layer_inputs.projection_norm.weight":
            yield (self.format_tensor_name(T.PER_LAYER_PROJ_NORM), data_torch)
            return

        if bid is None:
            yield from super().modify_tensors(data_torch, name, bid)
            return

        prefix = f"model.layers.{bid}."
        assert name.startswith(prefix), name
        sub = name[len(prefix):]

        # mHC sites: buffer the ten parameters, emit the folded selector once complete
        for site, (t_fn, t_base) in (("self_attn_raon_mhc.", (T.HC_ATTN_FN, T.HC_ATTN_BASE)),
                                     ("mlp_raon_mhc.",       (T.HC_FFN_FN,  T.HC_FFN_BASE))):
            if sub.startswith(site):
                key = f"{bid}.{site}"
                parts = self._mhc.setdefault(key, {})
                parts[sub[len(site):]] = data_torch
                if len(parts) == len(self._MHC_KEYS):
                    fn, base = self._fold_mhc(parts)
                    del self._mhc[key]
                    yield (self.format_tensor_name(t_fn,   bid), fn)
                    yield (self.format_tensor_name(t_base, bid), base)
                return

        is_mla = bid in self._mla_layers()

        direct = {
            "input_layernorm.weight":                   T.ATTN_NORM,
            "post_attention_layernorm.weight":          T.FFN_NORM,
            "mlp.gate_proj.weight":                     T.FFN_GATE,
            "mlp.up_proj.weight":                       T.FFN_UP,
            "mlp.down_proj.weight":                     T.FFN_DOWN,
            "per_layer_input_gate.gate":                T.PER_LAYER_INP_GATE,
            "per_layer_input_gate.projection":          T.PER_LAYER_PROJ,
            "per_layer_input_gate.output_norm.weight":  T.PER_LAYER_POST_NORM,
            "self_attn.o_proj.weight":                  T.ATTN_OUT,
        }
        if is_mla:
            direct.update({
                "self_attn.q_a_proj.weight":            T.ATTN_Q_A,
                "self_attn.q_a_layernorm.weight":       T.ATTN_Q_A_NORM,
                "self_attn.q_b_proj.weight":            T.ATTN_Q_B,
                "self_attn.kv_a_proj_with_mqa.weight":  T.ATTN_KV_A_MQA,
                "self_attn.kv_a_layernorm.weight":      T.ATTN_KV_A_NORM,
                "self_attn.g_proj.weight":              T.ATTN_GATE,
            })
        else:
            direct.update({
                "self_attn.q_proj.weight":              T.ATTN_Q,
                "self_attn.k_proj.weight":              T.ATTN_K,
                "self_attn.v_proj.weight":              T.ATTN_V,
                "self_attn.f_a_proj.weight":            T.SSM_F_A,
                "self_attn.f_b_proj.weight":            T.SSM_F_B,
                "self_attn.b_proj.weight":              T.SSM_BETA,
                "self_attn.rda_w_proj.weight":          T.SSM_BETA_W,
                "self_attn.g_proj.weight":              T.SSM_G,
                "self_attn.o_norm.weight":              T.SSM_NORM,
            })

        if sub in direct:
            yield (self.format_tensor_name(direct[sub], bid), data_torch)
            return

        if not is_mla:
            conv = {"self_attn.q_conv1d.weight": T.SSM_CONV1D_Q,
                    "self_attn.k_conv1d.weight": T.SSM_CONV1D_K,
                    "self_attn.v_conv1d.weight": T.SSM_CONV1D_V}
            if sub in conv:
                # [d_inner, d_conv] -> ggml ne [d_conv, 1, d_inner, 1]
                d_inner, d_conv = data_torch.shape
                yield (self.format_tensor_name(conv[sub], bid), data_torch.reshape(1, d_inner, 1, d_conv))
                return
            if sub == "self_attn.A_log":
                # the graph multiplies by exp(A_log)
                yield (self.format_tensor_name(T.SSM_A, bid, suffix=""), torch.exp(data_torch.float()))
                return
            if sub == "self_attn.dt_bias":
                yield (self.format_tensor_name(T.SSM_DT, bid, suffix=".bias"), data_torch.float())
                return
        elif sub == "self_attn.kv_b_proj.weight":
            # split for the absorbed MLA cache, k_b transposed
            n_head  = self.hparams["num_attention_heads"]
            qk_nope = self.hparams["qk_nope_head_dim"]
            v_dim   = self.hparams["v_head_dim"]
            kv_b = data_torch.view(n_head, qk_nope + v_dim, data_torch.shape[-1])
            k_b, v_b = torch.split(kv_b, [qk_nope, v_dim], dim=1)
            yield (self.format_tensor_name(T.ATTN_K_B, bid), k_b.transpose(1, 2))
            yield (self.format_tensor_name(T.ATTN_V_B, bid), v_b)
            return

        raise ValueError(f"Unexpected tensor {name}")

    def prepare_tensors(self):
        super().prepare_tensors()
        if self._mhc:
            raise ValueError(f"Incomplete mHC sites: {list(self._mhc)}")
        logger.info("Raon-1-nano: mHC charts folded into hc_*_fn / hc_*_base")
