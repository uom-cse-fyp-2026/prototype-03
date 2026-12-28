// End-to-end custom GGML graph vs the corresponding ordinary stock MUL_MAT,
// including real GGUF sidecar loading, scheduler workers and actual GGML
// activation packing. Test the production runtime, not a replacement kernel.
#include "multi.hpp"
#include "inspector.hpp"
#include "weight_variants.hpp"
#include "ggml.h"
#include "ggml-cpu.h"
#include "ggml-backend.h"
#include "ggml-alloc.h"
#include "gguf.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <vector>

ggml_backend_buffer_type_t ggml_backend_cpu_repack_buffer_type();

namespace {
using namespace nm_llm::multi;
constexpr int width=1024, rows=3072;
constexpr const char * identity="stock-mul-mat-fixture";
struct Temp {
    std::filesystem::path path;
    Temp() {
        char pattern[]="/tmp/nm-stock-runtime-XXXXXX";
        const char * dir=mkdtemp(pattern);
        if (!dir) throw std::runtime_error("mkdtemp failed");
        path=dir;
    }
    ~Temp() { std::error_code ec; std::filesystem::remove_all(path,ec); }
};

void require(bool value,const char * message) {
    if (!value) throw std::runtime_error(message);
}

struct Graph {
    ggml_context * ctx;
    ggml_tensor * input;
    ggml_tensor * up=nullptr,*gate=nullptr;
    ggml_cgraph * graph;
    ggml_backend_buffer_t buffer=nullptr;
    Graph(ggml_backend_t backend,ggml_tensor * wup,ggml_tensor * wgate,bool adaptive) {
        ctx=ggml_init({ggml_tensor_overhead()*32+ggml_graph_overhead(),nullptr,true});
        input=ggml_new_tensor_1d(ctx,GGML_TYPE_F32,width);
        if (adaptive) {
            append_ffn(ctx,input,wup,wgate,0,up,gate);
        } else {
            up=ggml_mul_mat(ctx,wup,input);
            gate=ggml_mul_mat(ctx,wgate,input);
        }
        require(up && gate,"FFN graph missing outputs");
        graph=ggml_new_graph(ctx);
        ggml_build_forward_expand(graph,up);
        ggml_build_forward_expand(graph,gate);
        buffer=ggml_backend_alloc_ctx_tensors(ctx,backend);
        require(buffer,"failed to allocate graph buffers");
    }
    ~Graph() { ggml_backend_buffer_free(buffer); ggml_free(ctx); }
    void compute(ggml_backend_t backend,const std::vector<float> & x) {
        ggml_backend_tensor_set(input,x.data(),0,width*sizeof(float));
        require(ggml_backend_graph_compute(backend,graph)==GGML_STATUS_SUCCESS,"graph compute failed");
    }
};

void compare(ggml_tensor * a,ggml_tensor * b) {
    std::vector<float> x(rows),y(rows);
    ggml_backend_tensor_get(a,x.data(),0,rows*sizeof(float));
    ggml_backend_tensor_get(b,y.data(),0,rows*sizeof(float));
    for (int i=0;i<rows;++i) {
        if (!std::isfinite(x[i]) || x[i]!=y[i]) {
            std::fprintf(stderr,"row %d: stock %.9g adaptive %.9g\n",i,x[i],y[i]);
            throw std::runtime_error("adaptive output differs from stock MUL_MAT");
        }
    }
}
}

int main() {
    if (!ggml_cpu_has_avx2()) return 77;
    Temp tmp;
    auto backend=ggml_backend_cpu_init();
    auto wc=ggml_init({ggml_tensor_overhead()*4,nullptr,true});
    auto up=ggml_new_tensor_2d(wc,GGML_TYPE_Q4_K,width,rows);
    auto gate=ggml_new_tensor_2d(wc,GGML_TYPE_Q4_K,width,rows);
    ggml_set_name(up,"blk.0.ffn_up.weight"); ggml_set_name(gate,"blk.0.ffn_gate.weight");
    auto wb=ggml_backend_alloc_ctx_tensors_from_buft(wc,ggml_backend_cpu_repack_buffer_type());
    require(wb,"repacked buffer allocation failed");

    // Write the FP32 checkpoint used by the production sidecar exporter.
    auto fc=ggml_init({2*(ggml_tensor_overhead()+size_t(width)*rows*sizeof(float)+64),nullptr,false});
    auto fup=ggml_new_tensor_2d(fc,GGML_TYPE_F32,width,rows);
    auto fgate=ggml_new_tensor_2d(fc,GGML_TYPE_F32,width,rows);
    ggml_set_name(fup,ggml_get_name(up)); ggml_set_name(fgate,ggml_get_name(gate));
    auto gguf=gguf_init_empty();
    std::vector<unsigned char> data(ggml_nbytes(up));
    for (int p=0;p<2;++p) {
        auto * f=p ? fgate : fup;
        auto * w=static_cast<float *>(f->data);
        for (size_t i=0;i<size_t(width)*rows;++i)
            w[i]=p ? .06f*std::cos(.09*i)+.01f*std::sin(.15*i) : .04f*std::sin(.11*i)+.02f*std::cos(.07*i);
        gguf_add_tensor(gguf,f);
        ggml_quantize_chunk(GGML_TYPE_Q4_K,w,data.data(),0,rows,width,nullptr);
        ggml_backend_tensor_set(p ? gate : up,data.data(),0,data.size());
    }
    require(gguf_write_to_file(gguf,(tmp.path/"fp32.gguf").c_str(),false),"failed to write fixture");
    gguf_free(gguf); ggml_free(fc);
    pack_variants(tmp.path/"fp32.gguf",tmp.path/"variants",identity,{0},width,rows);

    const std::pair<Weight,const char *> precisions[]={
        {Weight::w2,"w2-a8"}, {Weight::w3,"w3-a8"}, {Weight::w4,"w4-a8"},
        {Weight::w6,"w6-a8"}, {Weight::w8,"w8-a8"}, {Weight::fp32,"wfp32-afp32"}};
    size_t total=0;
    for (const auto & [weight,name]:precisions) {
        Options o{}; o.mode=Mode::forced; o.precision=name; o.stress="clean";
        o.width=width; o.rows=rows; o.budget=256*1024*1024; o.error_budget=.1;
        o.all_layers=true; o.native_only=true; o.stock_optimized=true;
        o.variant_dir=tmp.path/"variants"; o.variant_id=identity;
        configure(o,{0});
        WeightRegistry reference;
        ggml_context * sc=nullptr;
        ggml_backend_buffer_t sb=nullptr;
        ggml_tensor * su=up,*sg=gate;
        if (weight!=Weight::w4) {
            require(reference.load(o.variant_dir,identity,weight,{0},width,rows,o.budget),"missing sidecar");
            sc=ggml_init({ggml_tensor_overhead()*4,nullptr,true});
            auto type=weight_format(weight).type;
            su=ggml_new_tensor_2d(sc,type,width,rows);
            sg=ggml_new_tensor_2d(sc,type,width,rows);
            sb=ggml_backend_alloc_ctx_tensors(sc,backend);
            require(sb,"stock sidecar buffer allocation failed");
            ggml_backend_tensor_set(su,reference.get(0,0,weight).data,0,ggml_nbytes(su));
            ggml_backend_tensor_set(sg,reference.get(0,1,weight).data,0,ggml_nbytes(sg));
        }
        for (int threads:{1,2,4,8}) {
            ggml_backend_cpu_set_n_threads(backend,threads);
            Graph stock(backend,su,sg,false), adaptive(backend,up,gate,true);
            std::vector<float> x(width);
            for (int run=0;run<3;++run) {
                for (int i=0;i<width;++i) x[i]=std::sin(.09*i+run)*float(1+i%5);
                begin_token(run);
                stock.compute(backend,x);
                adaptive.compute(backend,x);
                require_coverage(1);
                compare(stock.up,adaptive.up);
                compare(stock.gate,adaptive.gate);
                total+=2;
            }
        }
        std::printf("%s: exact stock output, 24 covered projections (1/2/4/8 threads)\n",name);
        if (sb) ggml_backend_buffer_free(sb);
        if (sc) ggml_free(sc);
    }
    std::printf("PASS: all six stock CPU MUL_MAT precision paths, %zu projections\n",total);
    // Exercise distinct selected precisions within one adaptive graph. The
    // existing activation mode is a deterministic idle-hardware fixture,
    // avoiding dependence on the real monitor's 250 ms sampling cadence.
    // This controls the hardware state only; selection and executors are real.
    nm_llm::configure(nm_llm::Mode::activation,{0},4,{});
    auto policy=tmp.path/"mixed-policy.txt";
    {
        std::ofstream f(policy);
        f << "nm-multi-v3-ggml-dot mixed-fixture 1 peak_rms 0.1\n";
        for (int p=0;p<2;++p) {
            f << "0 " << p << " wfp32-afp32 0 16 0 999 0 0 0 0 0 0 0 100 0 0 0\n";
            f << "0 " << p << (p ? " w6-a8" : " w4-a8") << " 0 16 0 999 0 0 0 0 0 .01 0 1 0 0 0\n";
        }
    }
    Options o{}; o.mode=Mode::scored; o.stress="clean"; o.width=width; o.rows=rows;
    o.budget=256*1024*1024; o.error_budget=.1; o.all_layers=true; o.native_only=true; o.stock_optimized=true;
    o.variant_dir=tmp.path/"variants"; o.variant_id=identity;
    o.policy=policy; o.policy_key="mixed-fixture";
    configure(o,{0});
    {
        WeightRegistry reference;
        require(reference.load(o.variant_dir,identity,Weight::w6,{0},width,rows,o.budget),"missing W6 fixture");
        auto mc=ggml_init({ggml_tensor_overhead()*3,nullptr,true});
        auto mg=ggml_new_tensor_2d(mc,GGML_TYPE_Q6_K,width,rows);
        auto mb=ggml_backend_alloc_ctx_tensors(mc,backend);
        require(mb,"mixed stock buffer allocation failed");
        ggml_backend_tensor_set(mg,reference.get(0,1,Weight::w6).data,0,ggml_nbytes(mg));
        ggml_backend_cpu_set_n_threads(backend,4);
        {
            Graph stock(backend,up,mg,false), adaptive(backend,up,gate,true);
            std::vector<float> x(width);
            for (int run=0;run<3;++run) {
                for (int i=0;i<width;++i) x[i]=std::sin(.08*i+run);
                begin_token(run);
                stock.compute(backend,x);
                adaptive.compute(backend,x);
                require_coverage(1);
                compare(stock.up,adaptive.up);
                compare(stock.gate,adaptive.gate);
            }
        }
        ggml_backend_buffer_free(mb); ggml_free(mc);
    }
    std::puts("scored W4 up + W6 gate: exact mixed stock graph (synthetic idle state)");

    ggml_backend_buffer_free(wb); ggml_free(wc); ggml_backend_free(backend);
}
