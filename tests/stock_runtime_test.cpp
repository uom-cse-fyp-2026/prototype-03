// Integration check of the real adaptive custom GGML graph, using repacked model tensors.
#include "multi.hpp"
#include "ggml.h"
#include "ggml-cpu.h"
#include "ggml-backend.h"
#include "ggml-alloc.h"
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <vector>
ggml_backend_buffer_type_t ggml_backend_cpu_repack_buffer_type();
int main(){
    if (!ggml_cpu_has_avx2()) return 77;
    using namespace nm_llm::multi;
    constexpr int width=1024,rows=3072;
    Options o{}; o.mode=Mode::forced; o.precision="w4-a8"; o.stress="clean";
    o.width=width;o.rows=rows;o.budget=0;o.error_budget=.1;o.all_layers=true;o.native_only=true;o.stock_optimized=true;
    configure(o,{0});
    auto backend=ggml_backend_cpu_init();
    ggml_backend_cpu_set_n_threads(backend,4);
    auto wc=ggml_init({ggml_tensor_overhead()*4,nullptr,true});
    auto up=ggml_new_tensor_2d(wc,GGML_TYPE_Q4_K,width,rows);
    auto gate=ggml_new_tensor_2d(wc,GGML_TYPE_Q4_K,width,rows);
    ggml_set_name(up,"blk.0.ffn_up.weight");ggml_set_name(gate,"blk.0.ffn_gate.weight");
    auto wb=ggml_backend_alloc_ctx_tensors_from_buft(wc,ggml_backend_cpu_repack_buffer_type());
    std::vector<float> w(width*rows),x(width);std::vector<unsigned char> data(ggml_nbytes(up));
    for(size_t i=0;i<w.size();++i)w[i]=.04f*std::sin(.11*i)+.02f*std::cos(.07*i);
    ggml_quantize_chunk(GGML_TYPE_Q4_K,w.data(),data.data(),0,rows,width,nullptr);
    ggml_backend_tensor_set(up,data.data(),0,data.size());
    for(size_t i=0;i<w.size();++i)w[i]=.06f*std::cos(.09*i)+.01f*std::sin(.15*i);
    ggml_quantize_chunk(GGML_TYPE_Q4_K,w.data(),data.data(),0,rows,width,nullptr);
    ggml_backend_tensor_set(gate,data.data(),0,data.size());
    auto ctx=ggml_init({ggml_tensor_overhead()*32+ggml_graph_overhead(),nullptr,true});
    auto in=ggml_new_tensor_1d(ctx,GGML_TYPE_F32,width);
    auto stock_up=ggml_mul_mat(ctx,up,in);auto stock_gate=ggml_mul_mat(ctx,gate,in);
    ggml_tensor *nup=nullptr,*ngate=nullptr;
    append_ffn(ctx,in,up,gate,0,nup,ngate);
    auto graph=ggml_new_graph(ctx);
    for(auto t:{stock_up,stock_gate,nup,ngate})ggml_build_forward_expand(graph,t);
    auto buf=ggml_backend_alloc_ctx_tensors(ctx,backend);
    for(int run=0;run<4;++run){
        for(int i=0;i<width;++i)x[i]=std::sin(.09*i+run);
        ggml_backend_tensor_set(in,x.data(),0,width*sizeof(float));begin_token(run);
        if(ggml_backend_graph_compute(backend,graph)!=GGML_STATUS_SUCCESS)throw std::runtime_error("graph compute failed");
        require_coverage(1);
        std::vector<float>a(rows),b(rows);
        for(auto pair:{std::make_pair(stock_up,nup),std::make_pair(stock_gate,ngate)}){
            ggml_backend_tensor_get(pair.first,a.data(),0,rows*sizeof(float));
            ggml_backend_tensor_get(pair.second,b.data(),0,rows*sizeof(float));
            for(int i=0;i<rows;++i)if(a[i]!=b[i])throw std::runtime_error("adaptive graph output differs");
        }
    }
    std::puts("custom prepare + adaptive stock-optimized up/gate graph: exact stock output, 8 covered projections");
    ggml_backend_buffer_free(buf);ggml_free(ctx);ggml_backend_buffer_free(wb);ggml_free(wc);ggml_backend_free(backend);
}
