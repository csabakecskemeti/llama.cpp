#include "models.h"

#include "llama-memory-recurrent.h"

//
// Raon-1-nano (KRAFTON): hybrid RDA (gated delta rule, KDA-style) + NoPE gated MLA layers,
// wired through an n_hc-stream mHC residual, with per-layer token embeddings (PLE).
//
// Each attention and MLP sub-block is one mHC site. The converter folds the site's chart into
// hc_*_fn / hc_*_base so that the graph only needs:
//   mixes = hc_fn @ rms_norm(streams) + base[0 : n_mix]
//   pre   = sigmoid(mixes[0 : n])                    branch input weights
//   post  = magnitude * sigmoid(mixes[n : 2n])       branch write-back weights
//   gE    = mixes[2n : 2n + n*n]                     gamma * E, E = Q Z Q^T (Helmert chart)
//   nEB   = mixes[2n + n*n : 2n + 2*n*n]             -E / B
//   comb  = base[n_mix : n_mix + n*n] + gE / (1 + max(0, max(nEB)))
// where base[n_mix:] holds (1 - gamma) I + gamma B, so comb == (1 - gamma) I + gamma (B + E / (1 + rho))
//

void llama_model_raon1_nano::load_arch_hparams(llama_model_loader & ml) {
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps);
    ml.get_key(LLM_KV_ATTENTION_KEY_LENGTH_MLA,    hparams.n_embd_head_k_mla_impl);
    ml.get_key(LLM_KV_ATTENTION_VALUE_LENGTH_MLA,  hparams.n_embd_head_v_mla_impl);
    ml.get_key(LLM_KV_ATTENTION_Q_LORA_RANK,       hparams.n_lora_q);
    ml.get_key(LLM_KV_ATTENTION_KV_LORA_RANK,      hparams.n_lora_kv);
    ml.get_key(LLM_KV_SSM_CONV_KERNEL,             hparams.ssm_d_conv);
    ml.get_key(LLM_KV_KDA_HEAD_DIM,                hparams.n_embd_head_kda);
    ml.get_key(LLM_KV_KDA_GATE_LOWER_BOUND,        hparams.kda_gate_lower_bound);
    ml.get_key(LLM_KV_HYPER_CONNECTION_COUNT,      hparams.dsv4_hc_mult);
    ml.get_key(LLM_KV_HYPER_CONNECTION_EPSILON,    hparams.dsv4_hc_eps);
    ml.get_key(LLM_KV_HYPER_CONNECTION_MAGNITUDE,  hparams.hc_magnitude);
    ml.get_key(LLM_KV_EMBEDDING_LENGTH_PER_LAYER,  hparams.n_embd_altup);

    // the MLA cache holds the compressed latent
    hparams.n_embd_head_v_full = hparams.n_lora_kv;

    // n_head_kv == 0 marks an RDA (recurrent) layer
    for (uint32_t i = 0; i < hparams.n_layer(); ++i) {
        hparams.is_recr_impl[i] = hparams.n_head_kv(i) == 0;
    }

    switch (hparams.n_layer()) {
        case 24: type = LLM_TYPE_3B; break; // Raon-1-nano
        default: type = LLM_TYPE_UNKNOWN;
    }
}

void llama_model_raon1_nano::load_arch_tensors(llama_model_loader &) {
    LLAMA_LOAD_LOCALS;

    const int64_t n_hc       = hparams.dsv4_hc_mult;
    const int64_t n_hc_mix   = 2*n_hc + 2*n_hc*n_hc;
    const int64_t n_embd_ple = hparams.n_embd_altup;
    const int64_t head_dim   = hparams.n_embd_head_kda;
    const int64_t d_conv     = hparams.ssm_d_conv;

    tok_embd = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), {n_embd, n_vocab}, 0);

    output_norm = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM, "weight"), {n_embd}, 0);
    output      = create_tensor(tn(LLM_TENSOR_OUTPUT,      "weight"), {n_embd, n_vocab}, TENSOR_NOT_REQUIRED);
    if (output == NULL) {
        output = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), {n_embd, n_vocab}, TENSOR_DUPLICATED);
    }

    per_layer_tok_embd   = create_tensor(tn(LLM_TENSOR_PER_LAYER_TOKEN_EMBD, "weight"), {n_embd_ple * n_layer, n_vocab}, 0);
    // these are tagged as repeating layer tensors, so they need a (dummy) layer number
    per_layer_model_proj = create_tensor(tn(LLM_TENSOR_PER_LAYER_MODEL_PROJ, "weight", 0), {n_embd, n_embd_ple * n_layer}, 0);
    per_layer_proj_norm  = create_tensor(tn(LLM_TENSOR_PER_LAYER_PROJ_NORM,  "weight", 0), {n_embd_ple}, 0);

    for (int i = 0; i < n_layer; ++i) {
        auto & layer = layers[i];

        const int64_t n_head_l = hparams.n_head(i);

        layer.attn_norm = create_tensor(tn(LLM_TENSOR_ATTN_NORM, "weight", i), {n_embd}, 0);
        layer.ffn_norm  = create_tensor(tn(LLM_TENSOR_FFN_NORM,  "weight", i), {n_embd}, 0);

        layer.hc_attn_fn   = create_tensor(tn(LLM_TENSOR_HC_ATTN_FN,   "weight", i), {n_hc * n_embd, n_hc_mix}, 0);
        layer.hc_attn_base = create_tensor(tn(LLM_TENSOR_HC_ATTN_BASE, "weight", i), {n_hc_mix + n_hc*n_hc}, 0);
        layer.hc_ffn_fn    = create_tensor(tn(LLM_TENSOR_HC_FFN_FN,    "weight", i), {n_hc * n_embd, n_hc_mix}, 0);
        layer.hc_ffn_base  = create_tensor(tn(LLM_TENSOR_HC_FFN_BASE,  "weight", i), {n_hc_mix + n_hc*n_hc}, 0);

        if (hparams.is_recr(i)) {
            const int64_t d_inner = head_dim * n_head_l;

            // conv1d may be stored 4D [d_conv, 1, d_inner, 1] or 3D (quantization drops the trailing 1)
            auto conv = [&](llm_tensor tid) {
                ggml_tensor * t = create_tensor(tn(tid, "weight", i), {d_conv, 1, d_inner, 1}, TENSOR_NOT_REQUIRED);
                return t ? t : create_tensor(tn(tid, "weight", i), {d_conv, 1, d_inner}, 0);
            };
            layer.ssm_q_conv = conv(LLM_TENSOR_SSM_CONV1D_Q);
            layer.ssm_k_conv = conv(LLM_TENSOR_SSM_CONV1D_K);
            layer.ssm_v_conv = conv(LLM_TENSOR_SSM_CONV1D_V);

            create_tensor_qkv(layer, i, n_embd, d_inner, d_inner, d_inner, 0);

            layer.ssm_f_a    = create_tensor(tn(LLM_TENSOR_SSM_F_A,    "weight", i), {n_embd, head_dim}, 0);
            layer.ssm_f_b    = create_tensor(tn(LLM_TENSOR_SSM_F_B,    "weight", i), {head_dim, d_inner}, 0);
            layer.ssm_beta   = create_tensor(tn(LLM_TENSOR_SSM_BETA,   "weight", i), {n_embd, n_head_l}, 0);
            layer.ssm_beta_w = create_tensor(tn(LLM_TENSOR_SSM_BETA_W, "weight", i), {n_embd, n_head_l}, 0);
            layer.ssm_a      = create_tensor(tn(LLM_TENSOR_SSM_A_NOSCAN, i),          {n_head_l}, 0);
            layer.ssm_dt_b   = create_tensor(tn(LLM_TENSOR_SSM_DT,     "bias",   i), {d_inner}, 0);
            layer.ssm_g      = create_tensor(tn(LLM_TENSOR_SSM_G,      "weight", i), {n_embd, d_inner}, 0);
            layer.ssm_o_norm = create_tensor(tn(LLM_TENSOR_SSM_NORM,   "weight", i), {head_dim}, 0);
            layer.wo         = create_tensor(tn(LLM_TENSOR_ATTN_OUT,   "weight", i), {d_inner, n_embd}, 0);
        } else {
            const int64_t q_lora_rank      = hparams.n_lora_q;
            const int64_t kv_lora_rank     = hparams.n_lora_kv;
            const int64_t n_embd_head_k    = hparams.n_embd_head_k_mla();
            const int64_t n_embd_head_v    = hparams.n_embd_head_v_mla();
            const int64_t qk_rope_head_dim = hparams.n_rot();
            const int64_t qk_nope_head_dim = n_embd_head_k - qk_rope_head_dim;

            layer.wq_a          = create_tensor(tn(LLM_TENSOR_ATTN_Q_A,      "weight", i), {n_embd, q_lora_rank}, 0);
            layer.attn_q_a_norm = create_tensor(tn(LLM_TENSOR_ATTN_Q_A_NORM, "weight", i), {q_lora_rank}, 0);
            layer.wq_b          = create_tensor(tn(LLM_TENSOR_ATTN_Q_B,      "weight", i), {q_lora_rank, n_head_l * n_embd_head_k}, 0);

            layer.wkv_a_mqa      = create_tensor(tn(LLM_TENSOR_ATTN_KV_A_MQA,  "weight", i), {n_embd, kv_lora_rank + qk_rope_head_dim}, 0);
            layer.attn_kv_a_norm = create_tensor(tn(LLM_TENSOR_ATTN_KV_A_NORM, "weight", i), {kv_lora_rank}, 0);
            layer.wk_b           = create_tensor(tn(LLM_TENSOR_ATTN_K_B,       "weight", i), {qk_nope_head_dim, kv_lora_rank, n_head_l}, 0);
            layer.wv_b           = create_tensor(tn(LLM_TENSOR_ATTN_V_B,       "weight", i), {kv_lora_rank, n_embd_head_v, n_head_l}, 0);

            layer.wqkv_gate = create_tensor(tn(LLM_TENSOR_ATTN_GATE, "weight", i), {n_embd, n_head_l * n_embd_head_v}, 0);
            layer.wo        = create_tensor(tn(LLM_TENSOR_ATTN_OUT,  "weight", i), {n_head_l * n_embd_head_v, n_embd}, 0);
        }

        layer.ffn_gate = create_tensor(tn(LLM_TENSOR_FFN_GATE, "weight", i), {n_embd, n_ff}, 0);
        layer.ffn_up   = create_tensor(tn(LLM_TENSOR_FFN_UP,   "weight", i), {n_embd, n_ff}, 0);
        layer.ffn_down = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "weight", i), {n_ff, n_embd}, 0);

        layer.per_layer_inp_gate  = create_tensor(tn(LLM_TENSOR_PER_LAYER_INP_GATE,  "weight", i), {n_embd, n_embd_ple}, 0);
        layer.per_layer_proj      = create_tensor(tn(LLM_TENSOR_PER_LAYER_PROJ,      "weight", i), {n_embd_ple, n_embd}, 0);
        layer.per_layer_post_norm = create_tensor(tn(LLM_TENSOR_PER_LAYER_POST_NORM, "weight", i), {n_embd}, 0);
    }
}

std::unique_ptr<llm_graph_context> llama_model_raon1_nano::build_arch_graph(const llm_graph_params & params) const {
    return std::make_unique<graph>(params);
}

//
// mHC
//

llama_model_raon1_nano::graph::hc_route llama_model_raon1_nano::graph::build_hc_route(
        ggml_tensor * x, ggml_tensor * fn, ggml_tensor * base, int il) const {
    const int64_t n_hc   = hparams.dsv4_hc_mult;
    const int64_t n_comb = n_hc * n_hc;
    const int64_t n_mix  = 2*n_hc + 2*n_comb;
    const int64_t n_tok  = x->ne[2];

    // the selector reads the n_hc streams as one row; rms scaling commutes with the matmul
    ggml_tensor * flat  = ggml_reshape_2d(ctx0, x, x->ne[0] * n_hc, n_tok);
    ggml_tensor * mixes = ggml_mul_mat(ctx0, fn, ggml_rms_norm(ctx0, flat, hparams.dsv4_hc_eps));
    mixes = ggml_add(ctx0, mixes, ggml_view_1d(ctx0, base, n_mix, 0));
    cb(mixes, "hc_mixes", il);

    auto rows = [&](int64_t n, int64_t off) {
        return ggml_cont(ctx0, ggml_view_2d(ctx0, mixes, n, n_tok, mixes->nb[1], off * ggml_element_size(mixes)));
    };

    hc_route r;
    r.pre  = ggml_sigmoid(ctx0, rows(n_hc, 0));
    r.post = ggml_scale(ctx0, ggml_sigmoid(ctx0, rows(n_hc, n_hc)), hparams.hc_magnitude);

    // rho = max(0, max_ij(-E_ij / B_ij)) keeps B + E/(1 + rho) entrywise non-negative
    ggml_tensor * ge  = rows(n_comb, 2*n_hc);
    ggml_tensor * neb = rows(n_comb, 2*n_hc + n_comb);
    ggml_tensor * rho = ggml_relu(ctx0, ggml_pool_1d(ctx0, neb, GGML_OP_POOL_MAX, n_comb, n_comb, 0)); // [1, n_tok]

    ggml_tensor * comb = ggml_div(ctx0, ge, ggml_scale_bias(ctx0, rho, 1.0f, 1.0f));
    comb = ggml_add(ctx0, comb, ggml_view_1d(ctx0, base, n_comb, n_mix * ggml_element_size(base)));
    r.comb = ggml_reshape_3d(ctx0, comb, n_hc, n_hc, n_tok);
    cb(r.comb, "hc_comb", il);

    return r;
}

// x: [n_embd, n_hc, n_tokens] -> [n_embd, n_tokens]
ggml_tensor * llama_model_raon1_nano::graph::build_stream_mean(ggml_tensor * x) const {
    const int64_t n_hc = x->ne[1];

    ggml_tensor * sum = nullptr;
    for (int64_t s = 0; s < n_hc; ++s) {
        ggml_tensor * v = ggml_view_2d(ctx0, x, x->ne[0], x->ne[2], x->nb[2], s * x->nb[1]);
        sum = sum ? ggml_add(ctx0, sum, v) : ggml_cont(ctx0, v);
    }
    return ggml_scale(ctx0, sum, 1.0f / n_hc);
}

//
// per-layer embedding: sqrt(d) * T[token], as [n_embd_ple, n_layer, n_tokens]
//

ggml_tensor * llama_model_raon1_nano::graph::build_inp_per_layer() {
    const int64_t n_embd_ple = hparams.n_embd_altup;
    const float   scale      = sqrtf((float) n_embd_ple);

    ggml_tensor * inp_per_layer;
    if (ubatch.token) {
        auto inp = std::make_unique<llm_graph_input_embd>(n_embd);
        inp->tokens = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, ubatch.n_tokens);
        ggml_set_input(inp->tokens);
        res->t_inp_tokens = inp->tokens;

        inp_per_layer = ggml_get_rows(ctx0, model.per_layer_tok_embd, inp->tokens);
        inp_per_layer = ggml_reshape_3d(ctx0, inp_per_layer, n_embd_ple, n_layer, n_tokens);
        res->add_input(std::move(inp));
    } else {
        // embedding input has no token id: fall back to the row of token 0
        ggml_tensor * row = ggml_view_1d(ctx0, model.per_layer_tok_embd, model.per_layer_tok_embd->ne[0], 0);
        inp_per_layer = ggml_cast(ctx0, row, GGML_TYPE_F32);
        inp_per_layer = ggml_reshape_3d(ctx0, inp_per_layer, n_embd_ple, n_layer, 1);
    }
    inp_per_layer = ggml_scale(ctx0, inp_per_layer, scale);
    cb(inp_per_layer, "inp_per_layer_selected", -1);

    return inp_per_layer;
}

//
// RDA layer
//

// causal conv1d over one of Q/K/V, `qkv` selects which third of the conv state row is used
ggml_tensor * llama_model_raon1_nano::graph::build_rda_conv1d(
        llm_graph_input_rs * inp_rs, ggml_tensor * conv_states_all, ggml_tensor * conv_state_all,
        int64_t qkv, ggml_tensor * x, ggml_tensor * proj_w, ggml_tensor * conv_w,
        int64_t n_head_rda, int64_t n_seq_tokens, int64_t n_seqs) {
    const int64_t head_dim        = hparams.n_embd_head_kda;
    const int64_t d_conv          = hparams.ssm_d_conv;
    const int64_t d_inner         = head_dim * n_head_rda;
    const int64_t conv_state_size = (d_conv - 1) * d_inner;
    const int64_t n_embd_r_total  = 3 * conv_state_size;

    ggml_tensor * conv_state_x = ggml_view_3d(ctx0, conv_state_all, d_conv - 1, d_inner, n_seqs,
        (d_conv - 1)   * ggml_element_size(conv_state_all),
        n_embd_r_total * ggml_element_size(conv_state_all),
        qkv * conv_state_size * ggml_element_size(conv_state_all));

    ggml_tensor * x_proj = ggml_mul_mat(ctx0, proj_w, x);
    ggml_tensor * x_3d   = ggml_reshape_3d(ctx0, x_proj, d_inner, n_seq_tokens, n_seqs);
    ggml_tensor * conv_x = ggml_concat(ctx0, conv_state_x, ggml_transpose(ctx0, x_3d), 0);

    build_conv_state_store(inp_rs, conv_states_all, conv_x, d_conv - 1,
        ggml_row_size(conv_states_all->type, qkv * conv_state_size));

    ggml_tensor * conv_weight = ggml_reshape_2d(ctx0, conv_w, d_conv, d_inner);
    ggml_tensor * Xcur = ggml_ssm_conv(ctx0, conv_x, conv_weight);
    Xcur = ggml_reshape_2d(ctx0, Xcur, d_inner, n_tokens);
    Xcur = ggml_silu(ctx0, Xcur);

    return ggml_reshape_4d(ctx0, Xcur, head_dim, n_head_rda, n_seq_tokens, n_seqs);
}

ggml_tensor * llama_model_raon1_nano::graph::build_rda_layer(
        ggml_tensor * cur, const llama_layer & layer, llm_graph_input_rs * inp_rs, int il) {
    const int64_t n_head_rda   = hparams.n_head(il);
    const int64_t head_dim     = hparams.n_embd_head_kda;
    const int64_t d_inner      = head_dim * n_head_rda;
    const int64_t n_seqs       = ubatch.n_seqs;
    const int64_t n_seq_tokens = ubatch.n_seq_tokens;

    const auto * mctx_cur = inp_rs->mctx;

    ggml_tensor * conv_states_all = mctx_cur->get_r_l(il);
    ggml_tensor * conv_state_all  = build_rs(inp_rs, conv_states_all, hparams.n_embd_r(), n_seqs);

    ggml_tensor * Qcur = build_rda_conv1d(inp_rs, conv_states_all, conv_state_all, 0, cur, layer.wq, layer.ssm_q_conv, n_head_rda, n_seq_tokens, n_seqs);
    ggml_tensor * Kcur = build_rda_conv1d(inp_rs, conv_states_all, conv_state_all, 1, cur, layer.wk, layer.ssm_k_conv, n_head_rda, n_seq_tokens, n_seqs);
    ggml_tensor * Vcur = build_rda_conv1d(inp_rs, conv_states_all, conv_state_all, 2, cur, layer.wv, layer.ssm_v_conv, n_head_rda, n_seq_tokens, n_seqs);
    cb(Qcur, "rda_q_conv", il);
    cb(Kcur, "rda_k_conv", il);
    cb(Vcur, "rda_v_conv", il);

    // log decay g = lower_bound * sigmoid(exp(A_log) * (f_b(f_a(x)) + dt_bias)), ssm_a holds exp(A_log)
    ggml_tensor * g1 = ggml_mul_mat(ctx0, layer.ssm_f_b, ggml_mul_mat(ctx0, layer.ssm_f_a, cur));
    g1 = ggml_add(ctx0, g1, layer.ssm_dt_b);
    g1 = ggml_reshape_3d(ctx0, g1, head_dim, n_head_rda, n_tokens);
    g1 = ggml_mul(ctx0, g1, ggml_reshape_3d(ctx0, layer.ssm_a, 1, n_head_rda, 1));
    g1 = ggml_scale(ctx0, ggml_sigmoid(ctx0, g1), hparams.kda_gate_lower_bound);
    g1 = ggml_reshape_4d(ctx0, g1, head_dim, n_head_rda, n_seq_tokens, n_seqs);
    cb(g1, "rda_g1", il);

    // erase gate sigmoid(b), write gate sigmoid(b + w): the write gate is applied as a value scale
    // sigmoid(b + w) / sigmoid(b) = exp(softplus(-b) - softplus(-(b + w)))
    ggml_tensor * b_raw = ggml_mul_mat(ctx0, layer.ssm_beta,   cur);
    ggml_tensor * w_raw = ggml_mul_mat(ctx0, layer.ssm_beta_w, cur);

    ggml_tensor * ratio = ggml_sub(ctx0,
        ggml_softplus(ctx0, ggml_scale(ctx0, b_raw, -1.0f)),
        ggml_softplus(ctx0, ggml_scale(ctx0, ggml_add(ctx0, b_raw, w_raw), -1.0f)));
    ratio = ggml_exp(ctx0, ratio);
    ratio = ggml_reshape_4d(ctx0, ratio, 1, n_head_rda, n_seq_tokens, n_seqs);
    Vcur  = ggml_mul(ctx0, Vcur, ratio);
    cb(Vcur, "rda_v_scaled", il);

    ggml_tensor * beta = ggml_sigmoid(ctx0, b_raw);
    beta = ggml_reshape_4d(ctx0, beta, 1, n_head_rda, n_seq_tokens, n_seqs);
    cb(beta, "rda_beta", il);

    ggml_tensor * ssm_states_all = mctx_cur->get_s_l(il);
    ggml_tensor * state = build_rs(inp_rs, ssm_states_all, hparams.n_embd_s(), n_seqs);
    state = ggml_reshape_4d(ctx0, state, head_dim, head_dim, n_head_rda, n_seqs);

    // q is scaled by head_dim^-0.5 inside the delta net op
    Qcur = build_gdn_l2_norm(ctx0, Qcur, hparams.f_norm_rms_eps);
    Kcur = build_gdn_l2_norm(ctx0, Kcur, hparams.f_norm_rms_eps);

    ggml_tensor * output = build_recurrent_attn(inp_rs, ssm_states_all, Qcur, Kcur, Vcur, g1, beta, state, il);
    output = ggml_cont(ctx0, output);
    cb(output, "rda_scan_out", il);

    // per-head RMSNorm, then the sigmoid output gate
    ggml_tensor * g2 = ggml_mul_mat(ctx0, layer.ssm_g, cur);
    g2 = ggml_reshape_3d(ctx0, g2, head_dim, n_head_rda, n_tokens);

    ggml_tensor * o = ggml_reshape_3d(ctx0, output, head_dim, n_head_rda, n_tokens);
    o = build_norm(o, layer.ssm_o_norm, nullptr, LLM_NORM_RMS, il);
    o = ggml_mul(ctx0, o, ggml_sigmoid(ctx0, g2));
    cb(o, "rda_gated", il);

    o   = ggml_cont_2d(ctx0, o, d_inner, n_tokens);
    cur = ggml_mul_mat(ctx0, layer.wo, o);
    cb(cur, "rda_out", il);

    return cur;
}

//
// MLA layer: no RoPE, the 64 "rope" key channels are shared across heads, sigmoid output gate
//

ggml_tensor * llama_model_raon1_nano::graph::build_mla_layer(
        ggml_tensor * cur, const llama_layer & layer, llm_graph_input_attn_k * inp_attn, int il) {
    const int64_t n_head_l            = hparams.n_head(il);
    const int64_t n_embd_head_k_mla   = hparams.n_embd_head_k_mla();
    const int64_t kv_lora_rank        = hparams.n_lora_kv;
    const int64_t n_embd_head_qk_rope = hparams.n_rot();
    const int64_t n_embd_head_qk_nope = n_embd_head_k_mla - n_embd_head_qk_rope;
    const float   kq_scale            = 1.0f / sqrtf((float) n_embd_head_k_mla);

    ggml_tensor * inp_gate = cur;

    ggml_tensor * Qcur = ggml_mul_mat(ctx0, layer.wq_a, cur);
    Qcur = build_norm(Qcur, layer.attn_q_a_norm, nullptr, LLM_NORM_RMS, il);
    Qcur = ggml_mul_mat(ctx0, layer.wq_b, Qcur);

    ggml_tensor * kv_cmpr_pe = ggml_mul_mat(ctx0, layer.wkv_a_mqa, cur);

    ggml_tensor * kv_cmpr = ggml_view_2d(ctx0, kv_cmpr_pe, kv_lora_rank, n_tokens,
        ggml_row_size(kv_cmpr_pe->type, kv_lora_rank + n_embd_head_qk_rope), 0);
    ggml_tensor * k_pe = ggml_view_3d(ctx0, kv_cmpr_pe, n_embd_head_qk_rope, 1, n_tokens,
        ggml_row_size(kv_cmpr_pe->type, kv_lora_rank + n_embd_head_qk_rope),
        ggml_row_size(kv_cmpr_pe->type, kv_lora_rank + n_embd_head_qk_rope),
        ggml_row_size(kv_cmpr_pe->type, kv_lora_rank));

    kv_cmpr = build_norm(kv_cmpr, layer.attn_kv_a_norm, nullptr, LLM_NORM_RMS, il);

    ggml_tensor * q_nope = ggml_view_3d(ctx0, Qcur, n_embd_head_qk_nope, n_head_l, n_tokens,
        ggml_row_size(Qcur->type, n_embd_head_k_mla),
        ggml_row_size(Qcur->type, n_embd_head_k_mla) * n_head_l, 0);
    ggml_tensor * q_pe = ggml_view_3d(ctx0, Qcur, n_embd_head_qk_rope, n_head_l, n_tokens,
        ggml_row_size(Qcur->type, n_embd_head_k_mla),
        ggml_row_size(Qcur->type, n_embd_head_k_mla) * n_head_l,
        ggml_row_size(Qcur->type, n_embd_head_qk_nope));

    // absorb k_b into the query: {kv_lora_rank, n_head, n_tokens}
    q_nope = ggml_permute(ctx0, q_nope, 0, 2, 1, 3);
    ggml_tensor * q_nope_absorbed = ggml_mul_mat(ctx0, layer.wk_b, q_nope);
    q_nope_absorbed = ggml_permute(ctx0, q_nope_absorbed, 0, 2, 1, 3);

    ggml_tensor * Q = ggml_concat(ctx0, q_nope_absorbed, q_pe, 0);
    ggml_tensor * kv_cmpr_3d = ggml_reshape_3d(ctx0, kv_cmpr, kv_lora_rank, 1, n_tokens);
    ggml_tensor * K = ggml_concat(ctx0, kv_cmpr_3d, k_pe, 0);
    ggml_tensor * V = kv_cmpr_3d;
    cb(Q, "mla_q", il);
    cb(K, "mla_k", il);

    // wo == NULL: the output projection is applied after the gate below
    ggml_tensor * out = build_attn(inp_attn, nullptr, NULL, nullptr, Q, K, V, nullptr, nullptr, layer.wv_b, kq_scale, il);

    out = ggml_mul(ctx0, out, ggml_sigmoid(ctx0, ggml_mul_mat(ctx0, layer.wqkv_gate, inp_gate)));
    cb(out, "mla_gated", il);

    out = ggml_mul_mat(ctx0, layer.wo, out);
    cb(out, "mla_out", il);

    return out;
}

//
// graph
//

llama_model_raon1_nano::graph::graph(const llm_graph_params & params) :
    llm_build_delta_net_base(params) {
    GGML_ASSERT(hparams.is_mla());

    const int64_t n_hc       = hparams.dsv4_hc_mult;
    const int64_t n_embd_ple = hparams.n_embd_altup;

    GGML_ASSERT(ubatch.n_seqs != 0);
    GGML_ASSERT(ubatch.equal_seqs());
    GGML_ASSERT(ubatch.n_tokens == ubatch.n_seq_tokens * ubatch.n_seqs);

    ggml_tensor * inpL = build_inp_embd(model.tok_embd);
    cb(inpL, "inp_embd", -1);

    // per-layer inputs: (rms_norm(W_mp e) + sqrt(d) T[token]) / sqrt(2), as [n_embd_ple, n_tokens, n_layer]
    ggml_tensor * inp_pl = build_inp_per_layer();
    {
        ggml_tensor * proj = ggml_mul_mat(ctx0, model.per_layer_model_proj, inpL);
        proj = ggml_reshape_3d(ctx0, proj, n_embd_ple, n_layer, n_tokens);
        proj = build_norm(proj, model.per_layer_proj_norm, NULL, LLM_NORM_RMS, -1);

        inp_pl = ggml_scale(ctx0, ggml_add(ctx0, proj, inp_pl), 1.0f / sqrtf(2.0f));
        inp_pl = ggml_cont(ctx0, ggml_permute(ctx0, inp_pl, 0, 2, 1, 3));
        cb(inp_pl, "inp_per_layer", -1);
    }

    auto * inp_mem  = build_inp_mem_hybrid_k();
    auto * inp_rs   = inp_mem->get_recr();
    auto * inp_attn = inp_mem->get_attn();

    ggml_tensor * inp_out_ids = build_inp_out_ids();

    // every stream starts as the token embedding: [n_embd, n_hc, n_tokens]
    ggml_tensor * x = ggml_repeat_4d(ctx0, ggml_reshape_3d(ctx0, inpL, n_embd, 1, n_tokens), n_embd, n_hc, n_tokens, 1);

    for (int il = 0; il < n_layer; ++il) {
        const auto & layer = model.layers[il];

        // attention site
        hc_route r = build_hc_route(x, layer.hc_attn_fn, layer.hc_attn_base, il);

        ggml_tensor * cur = ggml_dsv4_hc_pre(ctx0, x, r.pre);
        cur = build_norm(cur, layer.attn_norm, NULL, LLM_NORM_RMS, il);
        cb(cur, "attn_norm", il);

        if (hparams.is_recr(il)) {
            cur = build_rda_layer(cur, layer, inp_rs, il);
        } else {
            cur = build_mla_layer(cur, layer, inp_attn, il);
        }

        x = ggml_dsv4_hc_post(ctx0, cur, x, r.post, r.comb);
        cb(x, "attn_post", il);

        // MLP site
        r = build_hc_route(x, layer.hc_ffn_fn, layer.hc_ffn_base, il);

        cur = ggml_dsv4_hc_pre(ctx0, x, r.pre);
        cur = build_norm(cur, layer.ffn_norm, NULL, LLM_NORM_RMS, il);
        cb(cur, "ffn_norm", il);

        cur = build_ffn(cur,
                layer.ffn_up,   NULL, NULL,
                layer.ffn_gate, NULL, NULL,
                layer.ffn_down, NULL, NULL,
                NULL, LLM_FFN_SILU, LLM_FFN_PAR, il);
        cb(cur, "ffn_out", il);

        x = ggml_dsv4_hc_post(ctx0, cur, x, r.post, r.comb);
        cb(x, "ffn_post", il);

        // per-layer input, read from the stream mean and added to every stream
        ggml_tensor * pl = ggml_view_2d(ctx0, inp_pl, n_embd_ple, n_tokens, inp_pl->nb[1], il * inp_pl->nb[2]);

        cur = ggml_mul_mat(ctx0, layer.per_layer_inp_gate, build_stream_mean(x));
        cur = ggml_mul(ctx0, ggml_gelu(ctx0, cur), pl);
        cur = ggml_mul_mat(ctx0, layer.per_layer_proj, cur);
        cur = build_norm(cur, layer.per_layer_post_norm, NULL, LLM_NORM_RMS, il);
        cb(cur, "per_layer_out", il);

        x = ggml_add(ctx0, x, ggml_reshape_3d(ctx0, cur, n_embd, 1, n_tokens));
        cb(x, "l_out", il);
    }

    ggml_tensor * cur = build_stream_mean(x);
    if (inp_out_ids) {
        cur = ggml_get_rows(ctx0, cur, inp_out_ids);
    }

    cur = build_norm(cur, model.output_norm, NULL, LLM_NORM_RMS, -1);
    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    cur = ggml_mul_mat(ctx0, model.output, cur);
    cb(cur, "result_output", -1);
    res->t_logits = cur;
}
