/*=============================================================================
  Written by   devdongin@gmail.com
  Checkpoint   data/ckpts/vlaadapter/LIBERO-Spatial-Pro/model.safetensors, from
               huggingface.co/VLA-Adapter/LIBERO-Spatial-Pro: the language model's
               tensors sit under "language_model.model.".
=============================================================================*/

#ifndef EXPERIMENTAL_VLAADAPTER_LLM_WEIGHTS_H
#define EXPERIMENTAL_VLAADAPTER_LLM_WEIGHTS_H

#include "llm.h"
#include "vai/engine/weights.h"
#include <string>


namespace model::experimental::vlaadapter {


// Weights at wDt, norm scales at Fp32. The token embedding is not here: the input
// embeddings come in assembled, and the head tied to them is unused.
inline void loadLlmWeights(Llm& llm, const vai::Checkpoint& ckpt, vai::Dtype wDt,
                           const std::string& root = "language_model.model.")
{
    const vai::Dtype normDt = vai::Dtype::Fp32;

    auto loadLin = [&](auto& lin, const std::string& key, bool withBias) {
        lin["weight"] = vai::Tensor(ckpt[key + ".weight"], wDt);
        if (withBias)
            lin["bias"] = vai::Tensor(ckpt[key + ".bias"], wDt);
    };
    auto loadNorm = [&](auto& norm, const std::string& key) { norm["scale"] = vai::Tensor(ckpt[key], normDt); };

    for (uint32_t i = 0; i < llm.cfg.nBlocks; ++i)
    {
        const std::string p = root + "layers." + std::to_string(i) + ".";
        auto& block = llm.decoder.blocks[i];

        loadNorm(block.norm1, p + "input_layernorm.weight");
        loadNorm(block.norm2, p + "post_attention_layernorm.weight");

        // Qwen2.5 biases Q, K and V; the output projection has none.
        loadLin(block.mhAttn.projQ, p + "self_attn.q_proj", true);
        loadLin(block.mhAttn.projK, p + "self_attn.k_proj", true);
        loadLin(block.mhAttn.projV, p + "self_attn.v_proj", true);
        loadLin(block.mhAttn.projOut, p + "self_attn.o_proj", false);

        // SwiGLU: gate and up are one projection, gate rows first.
        block.ffn.gateValue["weight"] =
            vai::concat({ ckpt[p + "mlp.gate_proj.weight"], ckpt[p + "mlp.up_proj.weight"] }, wDt);
        loadLin(block.ffn.out, p + "mlp.down_proj", false);
    }

    loadNorm(llm.finalNorm, root + "norm.weight");
}


}   // namespace model::experimental::vlaadapter

#endif   // EXPERIMENTAL_VLAADAPTER_LLM_WEIGHTS_H
