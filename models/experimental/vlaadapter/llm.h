/*=============================================================================
  Written by   devdongin@gmail.com
  Model        VLA-Adapter's language model, Qwen2.5-0.5B
=============================================================================*/

#ifndef EXPERIMENTAL_VLAADAPTER_LLM_H
#define EXPERIMENTAL_VLAADAPTER_LLM_H

#include "vai/groups/transformer.h"
#include "vai/nodes/rms-norm.h"
#include <cstdio>
#include <string>


namespace model::experimental::vlaadapter {


// Qwen2.5-0.5B, as the checkpoint's text_config gives it. Plain RoPE (no scaling),
// biases on Q, K and V only, embeddings tied to the head the policy does not use.
constexpr vai::TransformerConfig qwen25_0_5b()
{
    return {
        .nBlocks = 24,
        .embedDim = 896,
        .headDim = 64,
        .numQHeads = 14,
        .numKVHeads = 2,
        .ffnHiddenDim = 4864,
        .ffnActType = vai::ActType::Silu,
        .normEps = 1e-6f,
        .finalNorm = false,   // Llm keeps its own: the stack's is in place, over the last block's output
        .ropeCfg = vai::RopeConfig{ .base = 1000000.0f },
    };
}


// The name of hidden state i, as the reference dump and the policy see it: "hidden.07".
inline std::string hiddenSlot(uint32_t i)
{
    char name[16];
    std::snprintf(name, sizeof(name), "hidden.%02u", i);
    return name;
}


/////////////////////////////////////////////////////////////////////////////////////////
// Llm - the decoder over the assembled input embeddings, every hidden state out
// Input:  in0 [1, T, 896] the input embeddings (text, image patches, action queries)
// Output: hidden.01 .. hidden.24 [1, T, 896], what HuggingFace's hidden_states
//         holds past its first entry: block i's output, the last one after the
//         final norm. hidden.00 is in0 itself.
//
// One forward over the whole prompt, causal, no KV cache: the policy reads the
// hidden states and nothing is decoded after them.
/////////////////////////////////////////////////////////////////////////////////////////
struct Llm : public vai::NodeGroup
{
    using Decoder = vai::group::Transformer<vai::TransformerType::Default, vai::QkvLayout::Separate>;

    vai::TransformerConfig cfg;
    Decoder decoder;
    vai::node::RmsNorm finalNorm;   // out of place: hidden.23 stays readable

    explicit Llm(const vai::TransformerConfig& cfg = qwen25_0_5b())
    : cfg(cfg)
    , decoder({ .base = cfg })
    , finalNorm({ .eps = cfg.normEps })
    {
        // clang-format off
        decoder - finalNorm;
        // clang-format on

        defineSlot("in0", decoder.slot("in0"));
        for (uint32_t i = 0; i + 1 < cfg.nBlocks; ++i)
            defineSlot(hiddenSlot(i + 1), decoder.blocks[i].slot("out0"));
        defineSlot(hiddenSlot(cfg.nBlocks), finalNorm.slot("out0"));
    }

    void setCausalMask(eva::Buffer buffer) { decoder.setCausalMask(buffer); }
};


}   // namespace model::experimental::vlaadapter

#endif   // EXPERIMENTAL_VLAADAPTER_LLM_H
