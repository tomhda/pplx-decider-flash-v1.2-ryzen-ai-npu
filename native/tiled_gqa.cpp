// XDNA 2 Decider prefill. Only the query rows are split. Every tile sees
// all keys and values, including tokens on both sides of each query.
#define ORT_API_MANUAL_INIT
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <exception>
#include <immintrin.h>
#include <memory>
#include <mutex>
#include <onnxruntime_cxx_api.h>
#include <stdexcept>
#include <vector>

#include "fast_gate.h"

namespace {
using Half = uint16_t;
constexpr int D = 256, H = 16, G = 4;
constexpr unsigned char model[] = {
#include "tile_model.inc"
};
inline void decode(const Half *a, float *b) {
    for (int i = 0; i < D; i += 8)
        _mm256_storeu_ps(b + i, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(a + i))));
}
inline void encode(const float *a, Half *b) {
    for (int i = 0; i < D; i += 8)
        _mm_storeu_si128((__m128i *)(b + i),
                         _mm256_cvtps_ph(_mm256_loadu_ps(a + i), _MM_FROUND_TO_NEAREST_INT));
}
struct Tile {
    Ort::Env env{ORT_LOGGING_LEVEL_ERROR, "pplx"};
    Ort::MemoryInfo cpu = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    Ort::Session session{nullptr};
    // Use the same FP32 operations as the CPU fallback. Parallelism belongs
    // to the outer session so each tile executes on just one worker.
    Tile() {
        Ort::SessionOptions so;
        so.SetIntraOpNumThreads(1).SetInterOpNumThreads(1).EnableCpuMemArena();
        so.AddConfigEntry("session.intra_op.allow_spinning", "0");
        session = Ort::Session(env, model, sizeof(model), so);
    }
    Ort::Value tensor(float *a, int n) {
        int64_t dims[] = {n, D};
        return Ort::Value::CreateTensor<float>(cpu, a, static_cast<size_t>(n) * D, dims, 2);
    }
    void run(const Half *q, float *k, float *v, Half *y, int rows, int s) {
        // One scratch buffer per worker, reused across layers and requests.
        thread_local std::vector<float> buf;
        if (buf.size() < 2 * rows * D)
            buf.resize(2 * rows * D);
        float *a = buf.data();
        float *b = a + rows * D;
        for (int i = 0; i < rows; ++i)
            decode(q + i * H * D, a + i * D);
        Ort::Value in[] = {tensor(a, rows), tensor(k, s), tensor(v, s)};
        auto out = tensor(b, rows);
        const char *names[] = {"q", "k", "v"};
        const char *onames[] = {"out"};
        session.Run(Ort::RunOptions{nullptr}, names, in, 3, onames, &out, 1);
        for (int i = 0; i < rows; ++i)
            encode(b + i * D, y + i * H * D);
    }
};
// The input and context use [sequence, heads, D]. Cache outputs use
// [kv_heads, sequence, D]. Expand each shared KV head to FP32 only once.
struct Work {
    Tile &tile;
    const Half *q, *k, *v;
    Half *y, *pk, *pv;
    float *fk, *fv;
    int s, queries, pieces;
    std::mutex mutex;
    std::exception_ptr err;
    static void pack(void *raw, size_t id) noexcept {
        auto &a = *static_cast<Work *>(raw);
        int j = int(id) % G;
        int start = int(id) / G * 128;
        for (int i = start; i < std::min(start + 128, a.s); i++) {
            size_t src = (i * G + j) * D, dst = (j * a.s + i) * D;
            memcpy(a.pk + dst, a.k + src, D * 2);
            memcpy(a.pv + dst, a.v + src, D * 2);
            decode(a.k + src, a.fk + dst);
            decode(a.v + src, a.fv + dst);
        }
    }
    static void compute(void *raw, size_t id) noexcept {
        auto &a = *static_cast<Work *>(raw);
        try {
            int head = int(id) % H, block = int(id) / H;
            // Balance the tiles to avoid a final singleton matrix-vector op.
            int start = (block * a.queries) / a.pieces;
            int rows = ((block + 1) * a.queries) / a.pieces - start;
            size_t offset = (start * H + head) * D, kv = (head / (H / G)) * a.s * D;
            a.tile.run(a.q + offset, a.fk + kv, a.fv + kv, a.y + offset, rows, a.s);
        } catch (...) {
            std::lock_guard lock(a.mutex);
            if (!a.err)
                a.err = std::current_exception();
        }
    }
};
struct Kernel {
    Tile tile;
    int size;
    bool readout;
    Kernel(const OrtKernelInfo *info, bool readout) : readout(readout) {
        size = static_cast<int>(Ort::ConstKernelInfo(info).GetAttribute<int64_t>("tile_size"));
        if (size < 32 || size > 4096)
            throw std::invalid_argument("invalid tile size");
    }
    OrtStatusPtr ComputeV2(OrtKernelContext *ctx) noexcept {
        try {
            Ort::KernelContext c(ctx);
            auto shape = c.GetInput(0).GetTensorTypeAndShapeInfo().GetShape();
            if (shape.size() != 3 || shape[0] != 1 || shape[2] != H * D || shape[1] < 1 ||
                shape[1] > 4096)
                throw std::invalid_argument("expected [1,S,4096]");
            // The last layer may have gathered the marker queries after RoPE.
            // The bounds, cache and softmax still cover the entire sequence.
            int queries = int(shape[1]);
            auto key_shape = c.GetInput(1).GetTensorTypeAndShapeInfo().GetShape();
            if (key_shape.size() != 3 || key_shape[1] < 1 || key_shape[1] > 4096 ||
                (!readout && key_shape[1] != queries))
                throw std::invalid_argument("unexpected GQA shape");
            int s = int(key_shape[1]);
            auto input = [&](size_t i, std::vector<int64_t> dims) {
                auto x = c.GetInput(i);
                if (x.GetTensorTypeAndShapeInfo().GetShape() != dims)
                    throw std::invalid_argument("unexpected GQA shape");
                return static_cast<const Half *>(x.GetTensorRawData());
            };
            auto output = [&](size_t i, std::vector<int64_t> dims) {
                return static_cast<Half *>(c.GetOutput(i, dims).GetTensorMutableRawData());
            };
            input(3, {1, G, 0, D});
            input(4, {1, G, 0, D});
            if (c.GetInput(5).GetTensorTypeAndShapeInfo().GetElementCount() != 1 ||
                c.GetInput(6).GetTensorTypeAndShapeInfo().GetElementCount() != 1 ||
                *c.GetInput(5).GetTensorData<int32_t>() != s - 1 ||
                *c.GetInput(6).GetTensorData<int32_t>() != s)
                throw std::invalid_argument("requires one unpadded sequence");
            thread_local std::vector<float> kv;
            if (kv.size() < 2 * G * D * s)
                kv.resize(2 * G * D * s);
            Work w{tile,
                   input(0, shape),
                   input(1, {1, s, G * D}),
                   input(2, {1, s, G * D}),
                   output(0, shape),
                   output(1, {1, G, s, D}),
                   output(2, {1, G, s, D}),
                   kv.data(),
                   kv.data() + G * D * s,
                   s,
                   queries,
                   (queries + size - 1) / size};
            c.ParallelFor(Work::pack, ((s + 127) / 128) * G, 0, &w);
            c.ParallelFor(Work::compute, w.pieces * H, 0, &w);
            if (w.err)
                std::rethrow_exception(w.err);
            return nullptr;
        } catch (const std::exception &e) {
            return Ort::GetApi().CreateStatus(ORT_FAIL, e.what());
        } catch (...) {
            return Ort::GetApi().CreateStatus(ORT_FAIL, "CPU attention failed");
        }
    }
};
struct Op : Ort::CustomOpBase<Op, Kernel, true> {
    bool readout;
    explicit Op(bool readout = false) : readout(readout) {}
    const char *GetName() const { return readout ? "ReadoutGQA" : "TiledGQA"; }
    size_t GetInputTypeCount() const { return 7; }
    size_t GetOutputTypeCount() const { return 3; }
    ONNXTensorElementDataType GetInputType(size_t i) const {
        return i < 5 ? ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16 : ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32;
    }
    ONNXTensorElementDataType GetOutputType(size_t) const {
        return ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16;
    }
    OrtStatusPtr CreateKernelV2(const OrtApi &api, const OrtKernelInfo *info,
                                void **ptr) const noexcept {
        try {
            *ptr = new Kernel(info, readout);
            return nullptr;
        } catch (const std::exception &e) {
            return api.CreateStatus(ORT_FAIL, e.what());
        } catch (...) {
            return api.CreateStatus(ORT_FAIL, "failed to create CPU kernel");
        }
    }
};
} // namespace
extern "C" __declspec(dllexport) OrtStatusPtr ORT_API_CALL
RegisterCustomOps(OrtSessionOptions *opts, const OrtApiBase *base) {
    auto *api = base->GetApi(ORT_API_VERSION);
    if (!api)
        return base->GetApi(1)->CreateStatus(ORT_FAIL,
                                             "Rebuild attention against this ONNX Runtime version");
    Ort::InitApi(api);
    try {
        static Op op;
        static Op readout(true);
        static FastGateOp gate;
        static Ort::CustomOpDomain dom("pplx.cpu");
        static std::once_flag init;
        std::call_once(init, [] {
            dom.Add(&op);
            dom.Add(&readout);
            dom.Add(&gate);
        });
        return api->AddCustomOpDomain(opts, dom);
    } catch (const std::exception &e) {
        return api->CreateStatus(ORT_FAIL, e.what());
    } catch (...) {
        return api->CreateStatus(ORT_FAIL, "Cannot register CPU attention");
    }
}
