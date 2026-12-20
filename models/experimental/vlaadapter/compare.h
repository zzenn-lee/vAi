/*=============================================================================
  Written by   devdongin@gmail.com
  Compare      Checks a vAi tensor against a reference tensor dumped from the
               PyTorch original, and prints one line per check:

                 [PASS] llm.hidden.12  cos=0.999987  maxAbs=3.1e-04  meanAbs=2.0e-05  nan=0  [1,577,896]

               The reference is read at FP32 whatever its stored dtype (F32, F16
               or BF16). The vAi tensor may be FP32 or FP16, a forward output on
               the GPU or a host tensor. Shapes match when they agree once their
               size-1 axes are dropped, so a leading batch axis of 1 is allowed.

                 vai::Checkpoint golden(dir);
                 auto r = compare("llm.hidden.12", hidden12, golden);
=============================================================================*/

#ifndef EXPERIMENTAL_VLAADAPTER_COMPARE_H
#define EXPERIMENTAL_VLAADAPTER_COMPARE_H

#include "vai/engine/tensor.h"
#include "vai/engine/weights.h"
#include <cmath>
#include <cstdio>
#include <string>
#include <string_view>
#include <vector>


namespace model::experimental::vlaadapter {


struct CompareTolerance
{
    float minCosine = 0.9999f;   // the pass line for cosine similarity
    float maxAbs = -1.0f;        // the largest absolute error allowed; negative: not checked
};


struct CompareResult
{
    double cosine = 0.0;
    double maxAbs = 0.0;
    double meanAbs = 0.0;
    size_t nanCount = 0;      // NaN or Inf in either tensor
    size_t worstIndex = 0;    // the flat index of maxAbs
    double worstExpected = 0.0;   // the reference value there
    double maxRef = 0.0;      // the largest |reference|: maxAbs / maxRef is the relative error
    bool shapeMatch = false;
    bool pass = false;
};


namespace detail {

// The axes that are not 1.
inline std::vector<uint32_t> squeezed(const std::vector<uint32_t>& shape)
{
    std::vector<uint32_t> out;
    for (uint32_t d : shape)
        if (d != 1)
            out.push_back(d);
    return out;
}

inline std::string shapeString(const std::vector<uint32_t>& shape)
{
    std::string s = "[";
    for (size_t i = 0; i < shape.size(); ++i)
        s += (i ? "," : "") + std::to_string(shape[i]);
    return s + "]";
}

// The tensor's values at FP32 on the host: read back from the GPU when it is a
// forward output, taken from its host copy otherwise.
inline std::vector<float> hostFloats(vai::Tensor& t)
{
    const size_t n = t.numElements();
    const void* src = t.gpuBufferBound() ? t.getData<uint8_t>() : t.hostData();
    VAI_ASSERT(src && "compare(): the tensor has neither a GPU output nor host data");

    std::vector<float> out(n);
    vai::convertDtype(src, t.dtype(), out.data(), vai::Dtype::Fp32, n);
    return out;
}

}   // namespace detail


/////////////////////////////////////////////////////////////////////////////////////////
// compare - one check of `actual` against `expected`, printed under `name`
/////////////////////////////////////////////////////////////////////////////////////////
inline CompareResult compare(std::string_view name, vai::Tensor& actual, vai::Tensor& expected,
                             const CompareTolerance& tol = {})
{
    CompareResult r;
    r.shapeMatch = actual.numElements() == expected.numElements()
                && detail::squeezed(actual.shape()) == detail::squeezed(expected.shape());

    if (r.shapeMatch)
    {
        const std::vector<float> a = detail::hostFloats(actual);
        const std::vector<float> e = detail::hostFloats(expected);

        // Double accumulators keep the sums exact enough over millions of elements.
        double dot = 0.0, normA = 0.0, normE = 0.0, sumAbs = 0.0;
        for (size_t i = 0; i < a.size(); ++i)
        {
            if (!std::isfinite(a[i]) || !std::isfinite(e[i]))
            {
                ++r.nanCount;
                continue;
            }
            const double x = a[i], y = e[i];
            dot += x * y;
            normA += x * x;
            normE += y * y;
            const double d = std::fabs(x - y);
            sumAbs += d;
            if (d > r.maxAbs)
            {
                r.maxAbs = d;
                r.worstIndex = i;
                r.worstExpected = y;
            }
            r.maxRef = std::fmax(r.maxRef, std::fabs(y));
        }

        if (normA == 0.0 && normE == 0.0)
            r.cosine = 1.0;   // both all zero: the same
        else if (normA == 0.0 || normE == 0.0)
            r.cosine = 0.0;
        else
            r.cosine = dot / (std::sqrt(normA) * std::sqrt(normE));

        const size_t counted = a.size() - r.nanCount;
        r.meanAbs = counted ? sumAbs / double(counted) : 0.0;

        r.pass = r.nanCount == 0 && r.cosine >= tol.minCosine && (tol.maxAbs < 0.0f || r.maxAbs <= tol.maxAbs);
    }

    if (r.shapeMatch)
    {
        // Where the largest error sits, as [row, column] over the last axis.
        const auto& shape = expected.shape();
        const size_t cols = shape.empty() ? 1 : shape.back();
        std::printf("[%s] %.*s  cos=%.6f  maxAbs=%.1e  meanAbs=%.1e  rel=%.1e  nan=%zu  %s  worst [%zu,%zu] ref=%.4g\n",
                    r.pass ? "PASS" : "FAIL", int(name.size()), name.data(), r.cosine, r.maxAbs, r.meanAbs,
                    r.maxRef > 0.0 ? r.maxAbs / r.maxRef : 0.0, r.nanCount, detail::shapeString(actual.shape()).c_str(),
                    r.worstIndex / cols, r.worstIndex % cols, r.worstExpected);
    }
    else
        std::printf("[FAIL] %.*s  shape mismatch: vAi %s, reference %s\n", int(name.size()), name.data(),
                    detail::shapeString(actual.shape()).c_str(), detail::shapeString(expected.shape()).c_str());

    return r;
}


// The reference is the tensor of the same name in the dumped checkpoint.
inline CompareResult compare(std::string_view name, vai::Tensor& actual, const vai::Checkpoint& golden,
                             const CompareTolerance& tol = {})
{
    if (!golden.contains(name))
    {
        std::printf("[FAIL] %.*s  missing from the reference dump\n", int(name.size()), name.data());
        return {};
    }
    vai::Tensor expected(golden[name], vai::Dtype::Fp32);
    return compare(name, actual, expected, tol);
}


}   // namespace model::experimental::vlaadapter

#endif   // EXPERIMENTAL_VLAADAPTER_COMPARE_H
