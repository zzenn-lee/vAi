/*=============================================================================
  Written by   devdongin@gmail.com
  Task         Self-test of compare.h — writes a small reference dump
               (F32, F16 and BF16 tensors) to a temporary folder, then checks
               that compare() passes what matches and fails what does not.
  Assets       none
=============================================================================*/

#include "compare.h"
#include "vai/engine/neural-net.h"
#include "vai/nodes/activation.h"
#include <bit>
#include <cstdint>
#include <cstring>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

using namespace vai;
namespace va = model::experimental::vlaadapter;


/////////////////////////////////////////////////////////////////////////////////////////
// A minimal safetensors writer: an 8-byte header length, the JSON header padded
// to 8 bytes, then the raw little-endian data of every tensor in order.
/////////////////////////////////////////////////////////////////////////////////////////
struct DumpEntry
{
    std::string name;
    std::string dtype;   // "F32", "F16" or "BF16"
    std::vector<uint32_t> shape;
    std::vector<uint8_t> bytes;
};

static void writeSafetensors(const std::filesystem::path& path, const std::vector<DumpEntry>& entries)
{
    std::string header = "{";
    size_t offset = 0;
    for (size_t i = 0; i < entries.size(); ++i)
    {
        const auto& e = entries[i];
        std::string shape;
        for (size_t d = 0; d < e.shape.size(); ++d)
            shape += (d ? "," : "") + std::to_string(e.shape[d]);
        header += (i ? "," : "") + std::string("\"") + e.name + "\":{\"dtype\":\"" + e.dtype + "\",\"shape\":["
                + shape + "],\"data_offsets\":[" + std::to_string(offset) + ","
                + std::to_string(offset + e.bytes.size()) + "]}";
        offset += e.bytes.size();
    }
    header += "}";
    header.resize((header.size() + 7) / 8 * 8, ' ');

    std::ofstream out(path, std::ios::binary);
    const uint64_t headerSize = header.size();
    out.write(reinterpret_cast<const char*>(&headerSize), 8);
    out.write(header.data(), std::streamsize(header.size()));
    for (const auto& e : entries)
        out.write(reinterpret_cast<const char*>(e.bytes.data()), std::streamsize(e.bytes.size()));
}

static std::vector<uint8_t> f32Bytes(const std::vector<float>& v)
{
    std::vector<uint8_t> b(v.size() * 4);
    std::memcpy(b.data(), v.data(), b.size());
    return b;
}

// BF16 keeps the top half of the FP32 bits (round to nearest even).
static std::vector<uint8_t> bf16Bytes(const std::vector<float>& v)
{
    std::vector<uint8_t> b;
    for (float f : v)
    {
        uint32_t u = std::bit_cast<uint32_t>(f);
        u += 0x7FFF + ((u >> 16) & 1);
        const uint16_t h = uint16_t(u >> 16);
        b.push_back(uint8_t(h & 0xFF));
        b.push_back(uint8_t(h >> 8));
    }
    return b;
}

// Values that FP16 holds exactly, so an F16 entry is written by hand.
static std::vector<uint8_t> f16Bytes(const std::vector<uint16_t>& halves)
{
    std::vector<uint8_t> b;
    for (uint16_t h : halves)
    {
        b.push_back(uint8_t(h & 0xFF));
        b.push_back(uint8_t(h >> 8));
    }
    return b;
}


/////////////////////////////////////////////////////////////////////////////////////////
// A one-node graph, so a check also runs on a forward output read back from the GPU.
/////////////////////////////////////////////////////////////////////////////////////////
struct ReluNet : public vai::NeuralNet
{
    vai::node::Activation relu{ { .actType = vai::ActType::Relu } };

    explicit ReluNet(const vai::NeuralNetConfig& cfg)
    : NeuralNet(cfg)
    {
        input("in0") - relu - output("out0", cfg.oDefaultDtype);   // an output is Fp32 unless told
    }
};


/////////////////////////////////////////////////////////////////////////////////////////
// Checks
/////////////////////////////////////////////////////////////////////////////////////////
static int failures = 0;

static void expect(bool cond, const char* what)
{
    if (!cond)
    {
        std::printf("  !! unexpected: %s\n", what);
        ++failures;
    }
}


static void runChecks(const Checkpoint& golden, const std::vector<float>& ref,
                      const std::vector<float>& refHalfAsFloat)
{
    std::printf("1. identical values pass with cos 1 and no error\n");
    {
        Tensor t = Tensor({ 2, 3 }).setFloats(ref);   // no batch axis: [2,3] against [1,2,3]
        auto r = va::compare("f32", t, golden);
        expect(r.pass && r.cosine > 0.999999 && r.maxAbs == 0.0, "identical FP32 must pass exactly");
    }

    std::printf("2. a small error passes and is measured\n");
    {
        std::vector<float> v = ref;
        v[2] += 1e-4f;
        Tensor t = Tensor({ 1, 2, 3 }).setFloats(v);
        auto r = va::compare("f32", t, golden);
        expect(r.pass && std::fabs(r.maxAbs - 1e-4) < 1e-6, "maxAbs must be about 1e-4");
        auto strict = va::compare("f32", t, golden, { .maxAbs = 1e-5f });
        expect(!strict.pass, "a maxAbs bound below the error must fail");
    }

    std::printf("3. NaN fails\n");
    {
        std::vector<float> v = ref;
        v[4] = std::numeric_limits<float>::quiet_NaN();
        Tensor t = Tensor({ 2, 3 }).setFloats(v);
        auto r = va::compare("f32", t, golden);
        expect(!r.pass && r.nanCount == 1, "one NaN must fail and be counted");
    }

    std::printf("4. opposite values fail\n");
    {
        std::vector<float> v = ref;
        for (float& x : v)
            x = -x;
        Tensor t = Tensor({ 2, 3 }).setFloats(v);
        auto r = va::compare("f32", t, golden);
        expect(!r.pass && r.cosine < -0.999, "negated values must give cos -1");
    }

    std::printf("5. a different shape with the same count fails\n");
    {
        Tensor t = Tensor({ 3, 2 }).setFloats(ref);
        auto r = va::compare("f32", t, golden);
        expect(!r.pass && !r.shapeMatch, "[3,2] against [1,2,3] must be a shape mismatch");
    }

    std::printf("6. an FP16 vAi tensor against an F16 reference\n");
    {
        Tensor t = Tensor({ 2, 3 }, Dtype::Fp16).setFloats(refHalfAsFloat);
        auto r = va::compare("f16", t, golden);
        expect(r.pass && r.maxAbs == 0.0, "exact FP16 values must match exactly");
    }

    std::printf("7. a BF16 reference is read at FP32\n");
    {
        Tensor t = Tensor({ 2, 3 }).setFloats(ref);   // every value here is exact in BF16
        auto r = va::compare("bf16", t, golden);
        expect(r.pass && r.maxAbs == 0.0, "BF16-exact values must match exactly");
    }

    std::printf("8. a missing name fails\n");
    {
        Tensor t = Tensor({ 2, 3 }).setFloats(ref);
        auto r = va::compare("llm.hidden.99", t, golden);
        expect(!r.pass, "a name absent from the dump must fail");
    }

    std::printf("9. a GPU forward output, FP16, read back and compared\n");
    {
        ReluNet net({ .oDefaultDtype = Dtype::Fp16 });
        Tensor in = Tensor({ 2, 3 }).setFloats(ref);
        Tensor out;
        net({ { "in0", in } }, { { "out0", &out } });
        expect(out.dtype() == Dtype::Fp16, "the output must be FP16 for this case to mean anything");
        auto r = va::compare("relu", out, golden);
        expect(r.pass && r.maxAbs == 0.0, "ReLU of FP16-exact values must match exactly");
    }
}


int main()
{
    std::setvbuf(stdout, nullptr, _IONBF, 0);   // a crash must not swallow the lines before it

    const std::vector<float> ref = { 0.5f, -1.25f, 2.0f, 0.0f, 3.5f, -0.75f };
    // 1.0, -2.0, 0.5, 0.0, 4.0, -0.25 in FP16
    const std::vector<uint16_t> refHalf = { 0x3C00, 0xC000, 0x3800, 0x0000, 0x4400, 0xB400 };
    const std::vector<float> refHalfAsFloat = { 1.0f, -2.0f, 0.5f, 0.0f, 4.0f, -0.25f };

    const auto dir = std::filesystem::temp_directory_path() / "vlaadapter-compare-test";
    std::filesystem::create_directories(dir);
    writeSafetensors(dir / "golden.safetensors",
                     {
                         { "f32", "F32", { 1, 2, 3 }, f32Bytes(ref) },
                         { "f16", "F16", { 2, 3 }, f16Bytes(refHalf) },
                         { "bf16", "BF16", { 2, 3 }, bf16Bytes(ref) },
                         { "relu", "F32", { 2, 3 }, f32Bytes({ 0.5f, 0.0f, 2.0f, 0.0f, 3.5f, 0.0f }) },
                     });
    {
        // The checkpoint keeps its file open, so it closes before the folder goes.
        const Checkpoint golden(dir.string());
        runChecks(golden, ref, refHalfAsFloat);
    }

    std::error_code ec;
    std::filesystem::remove_all(dir, ec);

    std::printf("\n%s (%d unexpected)\n", failures ? "SELF-TEST FAILED" : "SELF-TEST PASSED", failures);
    return failures ? 1 : 0;
}
