// Direct comparison against the actual stock CPU_REPACK MUL_MAT path.
#include "ggml.h"
#include "ggml-cpu.h"
#include "ggml-backend.h"
#include "ggml-alloc.h"
#include <algorithm>
#include <cmath>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>

ggml_backend_buffer_type_t ggml_backend_cpu_repack_buffer_type();
extern "C" bool nm_q4_repack_supported(const ggml_tensor *);
extern "C" void nm_q4_repack_gemv(const ggml_tensor *, const void *, float *, int, int);
extern "C" void nm_q4_repack_raw_row(const ggml_tensor *, int64_t, void *);

static void require(bool ok, const char * message) {
    if (!ok) throw std::runtime_error(message);
}

int main() {
    if (!ggml_cpu_has_avx2()) { std::puts("requires AVX2"); return 77; }
    auto backend = ggml_backend_cpu_init();
    for (const int width : {256, 1024}) {
        for (const int rows : {40, 512, 3072}) {
            auto wctx = ggml_init({ggml_tensor_overhead()*2, nullptr, true});
            auto w = ggml_new_tensor_2d(wctx, GGML_TYPE_Q4_K, width, rows);
            ggml_set_name(w, "fixture.q4_k");
            auto wbuf = ggml_backend_alloc_ctx_tensors_from_buft(wctx, ggml_backend_cpu_repack_buffer_type());
            require(wbuf && nm_q4_repack_supported(w), "invalid repack allocation");
            std::vector<float> values(size_t(width)*rows), input(width);
            for (size_t i=0; i<values.size(); ++i) values[i] = 0.05f*std::sin(i*0.11)+0.03f*std::cos(i*0.09);
            for (int i=0; i<width; ++i) input[i] = std::sin(i*0.13f) + 0.3f*std::cos(i*0.043f);
            std::vector<uint8_t> raw(ggml_nbytes(w)), inverse(w->nb[1]), q8(ggml_row_size(GGML_TYPE_Q8_K,width));
            require(ggml_quantize_chunk(GGML_TYPE_Q4_K, values.data(), raw.data(), 0, rows, width, nullptr) == raw.size(), "quantization length");
            ggml_backend_tensor_set(w, raw.data(), 0, raw.size());
            for (int r=0; r<rows; ++r) {
                nm_q4_repack_raw_row(w,r,inverse.data());
                require(std::memcmp(inverse.data(),raw.data()+r*w->nb[1],w->nb[1])==0, "inverse Q4_K row differs");
            }
            auto ctx = ggml_init({ggml_tensor_overhead()*8+ggml_graph_overhead(),nullptr,true});
            auto x = ggml_new_tensor_1d(ctx, GGML_TYPE_F32,width);
            auto y = ggml_mul_mat(ctx,w,x);
            auto graph = ggml_new_graph(ctx);
            ggml_build_forward_expand(graph,y);
            auto buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
            require(buf != nullptr, "graph buffer allocation");
            ggml_backend_tensor_set(x,input.data(),0,width*sizeof(float));
            ggml_backend_cpu_set_n_threads(backend,3);
            require(ggml_backend_graph_compute(backend,graph)==GGML_STATUS_SUCCESS,"stock graph failed");
            std::vector<float> expected(rows), actual(rows);
            ggml_backend_tensor_get(y,expected.data(),0,rows*sizeof(float));
            ggml_get_type_traits_cpu(GGML_TYPE_Q8_K)->from_float(input.data(),q8.data(),width);
            float max_error=0;
            for (int workers : {1,3,8,64}) {
                std::fill(actual.begin(),actual.end(),NAN);
                for (int i=0;i<workers;++i) nm_q4_repack_gemv(w,q8.data(),actual.data(),i,workers);
                for (int r=0;r<rows;++r) {
                    require(std::isfinite(actual[r]),"missing row");
                    max_error=std::max(max_error,std::abs(actual[r]-expected[r]));
                    require(std::abs(actual[r]-expected[r]) <= 1e-6f,"stock GEMV mismatch");
                }
            }
            std::printf("width=%d rows=%d roundtrip=exact stock_max_abs_diff=%.9g\n",width,rows,max_error);
            if (width == 1024 && rows == 3072) {
                // Synthetic single-thread kernel-only comparison. Not a model decode benchmark.
                auto raw_dot = ggml_get_type_traits_cpu(GGML_TYPE_Q4_K)->vec_dot;
                auto time = [&](bool packed) {
                    const auto start=std::chrono::steady_clock::now();
                    for (int repeat=0; repeat<20; ++repeat) {
                        if (packed) nm_q4_repack_gemv(w,q8.data(),actual.data(),0,1);
                        else for (int r=0;r<rows;++r) raw_dot(width,actual.data()+r,0,
                            raw.data()+r*w->nb[1],0,q8.data(),0,1);
                    }
                    return std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-start).count()/20;
                };
                std::vector<double> raw_times, packed_times;
                for (int i=0;i<7;++i) {
                    if (i%2) { packed_times.push_back(time(true)); raw_times.push_back(time(false)); }
                    else { raw_times.push_back(time(false)); packed_times.push_back(time(true)); }
                }
                std::sort(raw_times.begin(),raw_times.end()); std::sort(packed_times.begin(),packed_times.end());
                std::printf("synthetic single-thread raw_median_us=%.3f packed_median_us=%.3f ratio=%.3f\n",
                    raw_times[3],packed_times[3],raw_times[3]/packed_times[3]);
            }
            ggml_backend_buffer_free(buf); ggml_free(ctx);
            ggml_backend_buffer_free(wbuf); ggml_free(wctx);
        }
    }
    ggml_backend_free(backend);
}
