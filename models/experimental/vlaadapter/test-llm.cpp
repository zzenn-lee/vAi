/*=============================================================================
  Written by   devdongin@gmail.com
  Test         test-vlaadapter-llm [fp32|w16|fp16]: the language model over the
               reference dump's input embeddings, every hidden state checked
               against the dump (A4).
                 fp32  FP32 weights and activations (default; the match criterion)
                 w16   FP16 weights, FP32 activations
                 fp16  FP16 weights and activations

  Needs data/ckpts/vlaadapter/LIBERO-Spatial-Pro/model.safetensors and the
  reference dump in data/ckpts/vlaadapter/golden/ (see vla-adapter-notes/B1-dump.md).
=============================================================================*/

#include "compare.h"
#include "llm-weights.h"
#include "vai/engine/neural-net.h"
#include "vai/nodes/attention.h"
#include "vai/utils/time-checker.h"
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace va = model::experimental::vlaadapter;


/////////////////////////////////////////////////////////////////////////////////////////
// The language model alone: input embeddings in, the 24 hidden states out.
/////////////////////////////////////////////////////////////////////////////////////////
struct LlmNet : public vai::NeuralNet
{
    va::Llm llm;
    eva::Buffer causalMask;

    explicit LlmNet(const vai::NeuralNetConfig& cfg)
    : NeuralNet(cfg)
    {
        // clang-format off
        input("inputsEmbeds") - llm;
        // clang-format on
        // The outputs at the net's working dtype: an output writes Fp32 by default, and so then
        // would the block feeding it, for the next block too.
        for (uint32_t i = 1; i <= llm.cfg.nBlocks; ++i)
        {
            const std::string slot = va::hiddenSlot(i);
            // clang-format off
            llm/slot - output("llm." + slot, cfg.oDefaultDtype);
            // clang-format on
        }

        causalMask = vai::createCausalMask(device(), 1);
        llm.setCausalMask(causalMask);
    }
};


int main(int argc, char** argv)
{
    std::setvbuf(stdout, nullptr, _IONBF, 0);

    const std::string mode = argc > 1 ? argv[1] : "fp32";
    if (mode != "fp32" && mode != "w16" && mode != "fp16")
    {
        std::printf("usage: test-vlaadapter-llm [fp32|w16|fp16]\n");
        return 2;
    }
    const vai::Dtype wDt = mode == "fp32" ? vai::Dtype::Fp32 : vai::Dtype::Fp16;
    const vai::Dtype oDt = mode == "fp16" ? vai::Dtype::Fp16 : vai::Dtype::Fp32;
    // FP32 activations are held to the match line; FP16 ones are measured against a looser one.
    const va::CompareTolerance tol = { .minCosine = oDt == vai::Dtype::Fp16 ? 0.999f : 0.9999f };

    const std::string root = VAI_DATA_DIR "/ckpts/vlaadapter/";
    const vai::Checkpoint golden(root + "golden");

    LlmNet net({ .wDefaultDtype = wDt, .oDefaultDtype = oDt });
    {
        vai::utils::TimeChecker t("Weights loaded in {}ms");
        va::loadLlmWeights(net.llm, vai::Checkpoint(root + "LIBERO-Spatial-Pro"), wDt);
    }

    // The input embeddings and the mask as the dump holds them. The mask is all ones
    // (no padding), so the causal mask alone is the whole of it.
    vai::Tensor embeds(golden["llm.inputs_embeds"], oDt);
    {
        vai::Tensor mask(golden["llm.attention_mask"], vai::Dtype::Fp32);
        const float* m = (const float*)mask.hostData();
        for (size_t i = 0; i < mask.numElements(); ++i)
            if (m[i] != 1.0f)
            {
                std::printf("the dump's attention mask has a 0 at %zu: padding is not handled here\n", i);
                return 1;
            }
    }
    const uint32_t L = net.llm.cfg.nBlocks;
    std::vector<vai::Tensor> hidden(L + 1);
    vai::TensorRefDict outputs;
    for (uint32_t i = 1; i <= L; ++i)
        outputs.emplace("llm." + va::hiddenSlot(i), &hidden[i]);

    std::printf("forward over %u tokens, mode %s\n", embeds.shape()[1], mode.c_str());
    for (int run = 0; run < 2; ++run)   // the first run builds the pipelines
    {
        vai::utils::TimeChecker t(run ? "forward (warm) {}ms" : "forward (cold) {}ms");
        net({ { "inputsEmbeds", embeds } }, outputs);
        net.sync();
    }

    int failures = 0;
    for (uint32_t i = 1; i <= L; ++i)
    {
        const std::string name = "llm." + va::hiddenSlot(i);
        failures += va::compare(name, hidden[i], golden, tol).pass ? 0 : 1;
    }

    std::printf("\n%s: %d of %u hidden states off\n", failures ? "FAILED" : "PASSED", failures, L);
    return failures ? 1 : 0;
}
