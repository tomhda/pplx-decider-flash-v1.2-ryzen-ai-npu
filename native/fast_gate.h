// Lookup the SDK's BF16 activation and multiply it into the attention output.
#pragma once
#include <algorithm>
#include <cstdint>
#include <exception>
#include <immintrin.h>
#include <intrin.h>
#include <mutex>
#include <new>
#include <onnxruntime_cxx_api.h>
#include <stdexcept>
#include <vector>

namespace {
// Each job reads two consecutive ranges and writes only those rows.
constexpr int64_t GateBlock = 32 * 4096;
struct GateWork {
    const uint16_t *raw, *values;
    const float *table;
    uint16_t *out;
    int64_t n;
    static void apply(void *p, size_t id) noexcept {
        const auto &w = *static_cast<const GateWork *>(p);
        const auto *raw = w.raw, *values = w.values;
        const auto *table = w.table;
        auto *out = w.out;
        const int64_t start = id * GateBlock;
        const int64_t end = (std::min)(start + GateBlock, w.n);
        // A BF16 product fits in FP32. Round once to nearest BF16, ties to even.
        for (int64_t i = start; i < end; i += 16) {
            const auto idx =
                _mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(raw + i)));
            const auto value_bits =
                _mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(values + i)));
            const auto activation = _mm512_i32gather_ps(idx, table, 4);
            const auto product =
                _mm512_mul_ps(activation, _mm512_castsi512_ps(_mm512_slli_epi32(value_bits, 16)));
            const auto bits = _mm512_castps_si512(product);
            const auto lsb = _mm512_and_si512(_mm512_srli_epi32(bits, 16), _mm512_set1_epi32(1));
            const auto sum = _mm512_add_epi32(bits, _mm512_add_epi32(_mm512_set1_epi32(0x7fff), lsb));
            // Do not turn a NaN payload into a finite value by rounding.
            const auto nan = _mm512_cmp_ps_mask(product, product, _CMP_UNORD_Q);
            const auto rounded = _mm512_mask_mov_epi32(sum, nan, _mm512_set1_epi32(0x7fc00000));
            _mm256_storeu_si256(reinterpret_cast<__m256i *>(out + i),
                                _mm512_cvtepi32_epi16(_mm512_srli_epi32(rounded, 16)));
        }
    }
};
struct FastGate {
    OrtStatusPtr ComputeV2(OrtKernelContext *ctx) noexcept {
        try {
            Ort::KernelContext c(ctx);
            auto gate = c.GetInput(0), value = c.GetInput(1), lookup = c.GetInput(2);
            auto shape = gate.GetTensorTypeAndShapeInfo().GetShape();
            if (shape.size() != 3 || shape[0] != 1 || shape[1] < 1 || shape[1] > 4096 || shape[2] != 4096 ||
                value.GetTensorTypeAndShapeInfo().GetShape() != shape ||
                lookup.GetTensorTypeAndShapeInfo().GetShape() != std::vector<int64_t>{65536})
                throw std::invalid_argument(
                    "FastGate expects two [1,S,4096] tensors and a 65536-entry table");
            const auto *raw = gate.GetTensorData<uint16_t>();
            const auto *values = value.GetTensorData<uint16_t>();
            const auto *table = lookup.GetTensorData<float>();
            auto *out = c.GetOutput(0, shape).GetTensorMutableData<uint16_t>();
            GateWork work{raw, values, table, out, shape[1] * 4096};
            c.ParallelFor(GateWork::apply, (work.n + GateBlock - 1) / GateBlock, 0, &work);
            return nullptr;
        } catch (const std::exception &e) {
            return Ort::GetApi().CreateStatus(ORT_FAIL, e.what());
        } catch (...) {
            return Ort::GetApi().CreateStatus(ORT_FAIL, "FastGate failed");
        }
    }
};

struct FastGateOp : Ort::CustomOpBase<FastGateOp, FastGate, true> {
    FastGateOp() {
        // The two loads precede the store, so ORT may reuse the value buffer.
        GetMayInplace = [](int **in, int **out) -> size_t {
            static int input = 1, output = 0;
            *in = &input;
            *out = &output;
            return 1;
        };
        ReleaseMayInplace = [](int *, int *) {}; // static, process-lifetime map
    }
    const char *GetName() const { return "FastGate"; }
    size_t GetInputTypeCount() const { return 3; }
    size_t GetOutputTypeCount() const { return 1; }
    ONNXTensorElementDataType GetInputType(size_t i) const {
        return i == 2 ? ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT : ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16;
    }
    ONNXTensorElementDataType GetOutputType(size_t) const { return ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16; }
    OrtStatusPtr CreateKernelV2(const OrtApi &api, const OrtKernelInfo *, void **ptr) const noexcept {
        int cpu[4];
        __cpuid(cpu, 1);
        if (!(cpu[2] & (1 << 27)) || (_xgetbv(0) & 0xe6) != 0xe6)
            return api.CreateStatus(ORT_FAIL, "FastGate needs OS support for AVX-512");
        __cpuidex(cpu, 7, 0);
        constexpr int required = (1 << 16) | (1 << 30);
        if ((cpu[1] & required) != required)
            return api.CreateStatus(ORT_FAIL, "FastGate requires AVX-512F and AVX-512BW");
        *ptr = new (std::nothrow) FastGate;
        return *ptr ? nullptr : api.CreateStatus(ORT_FAIL, "Cannot create FastGate kernel");
    }
};
} // namespace
