// Standalone: g++ -std=c++17 -O2 -ffp-contract=off -Illm -I<generated-dir> ...
#include "generated_policy.hpp"
#include <chrono>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <random>
#include <sstream>
#include <stdexcept>

namespace pol = nm_llm::multi::policy;
namespace gen = nm_llm::multi::generated;
using namespace pol;
struct Case { int layer, projection, hardware, previous; double feature, inspection, transition; const Policies *p; Eligibility c; gen::Selector fn; };
static bool equal(const Decision &a, const Decision &b) {
    return a.id==b.id && a.predicted==b.predicted && a.fallback==b.fallback &&
        std::strcmp(a.reason,b.reason)==0 && a.calibrated==b.calibrated && a.eligible==b.eligible &&
        a.unloaded==b.unloaded && a.no_policy==b.no_policy && a.out_of_range==b.out_of_range &&
        a.error_budget==b.error_budget && a.impossible==b.impossible && a.invalid_cost==b.invalid_cost && a.cost==b.cost;
}
static Decision reference(const Case &q) {
    return select(*q.p,q.c,q.hardware,q.feature,gen::budget,gen::k,q.inspection,q.previous,q.transition);
}
static Decision compiled(const Case &q) {
    return q.fn(q.c,q.feature,q.inspection,q.previous,q.transition);
}
int main(int argc,char **argv) {
    if (argc!=2 && !(argc==3 && std::string(argv[2])=="--parity-only")) {
        std::cerr<<"usage: aot_policy_parity multi-policy.txt [--parity-only]\n"; return 2;
    }
    const bool parity_only=argc==3;
    std::ifstream in(argv[1]); std::string line,schema,key,feature; int k; double budget;
    if (!std::getline(in,line)) throw std::runtime_error("missing policy");
    std::istringstream header(line); header>>schema>>key>>k>>feature>>budget;
    if(schema!=gen::schema || key!=gen::key || feature!=gen::feature || k!=gen::k || budget!=gen::budget)
        throw std::runtime_error("policy identity mismatch");
    std::map<int,Policies> regions;
    while(std::getline(in,line)) {
        int l,p,h; std::string name; Policy v;
        std::istringstream row(line);
        if (!(row>>l>>p>>name>>h>>v.samples>>v.low>>v.high>>v.weight_slope>>v.weight_intercept
             >>v.activation_slope>>v.activation_intercept>>v.joint_slope>>v.joint_intercept>>v.margin
             >>v.cost_us>>v.inspection_us>>v.prepare_us>>v.fallback_inspection_us))
            throw std::runtime_error("invalid row");
        auto it=std::find(gen::names.begin(),gen::names.end(),name);
        if(it==gen::names.end()) throw std::runtime_error("unknown precision");
        regions[l*2+p][it-gen::names.begin()][h]=v;
    }
    std::mt19937 rng(20261223);
    std::uniform_real_distribution<double> u(0,1);
    std::vector<Case> cases;
    std::size_t checked=0, fallback_count=0, prune_checked=0;
    Mask globally_live=Mask{1}; // FP32 fallback
    for (const auto &[lp, policies] : regions)
        for(int h=0;h<2;++h) globally_live |= gen::retained(lp*2+h);
    // Native-only registry has one configuration per weight family.
    for(std::size_t i=0;i<gen::names.size();++i)
        if(gen::names[i]=="w4-a8") globally_live |= Mask{1}<<i; // deployment Q4 stays resident
    std::map<int,std::size_t> selections;
    for (const auto &[lp,p]:regions) for(int h=0;h<2;++h) {
        if(!gen::matches(lp/2,lp%2,h,p)) throw std::runtime_error("calibration rows mismatch");
        std::vector<double> xs{0,-1,1,std::numeric_limits<double>::infinity(),std::numeric_limits<double>::quiet_NaN()};
        for(std::size_t i=0;i<gen::names.size();++i) if(p[i][h].samples) {
            const auto &v=p[i][h];
            xs.push_back(v.low); xs.push_back(v.high);
            xs.push_back(std::nextafter(v.low,-INFINITY)); xs.push_back(std::nextafter(v.high,INFINITY));
            xs.push_back((v.low+v.high)/2);
            if(v.joint_slope!=0) {
                auto edge=(gen::budget-v.margin-v.joint_intercept)/v.joint_slope;
                if(std::isfinite(edge)) {
                    xs.push_back(edge); xs.push_back(std::nextafter(edge,-INFINITY));
                    xs.push_back(std::nextafter(edge,INFINITY));
                }
            }
        }
        const auto &v=p[0][h];
        for(int i=0;i<256;++i) xs.push_back(v.low+(v.high-v.low)*u(rng));
        for(double x:xs) for(int scenario=0; scenario<4;++scenario) {
            std::vector<bool> available(gen::names.size(),true);
            if(scenario==1) { for(std::size_t i=1;i<available.size();++i) available[i]=rng()%2; }
            if(scenario==2) { for(std::size_t i=1;i<available.size();++i) available[i]=false; }
            if(scenario==3) { for(std::size_t i=0;i<available.size();++i) available[i]=false; }
            auto c=eligibility(p,available,h,gen::budget);
            if(c.viable & ~gen::retained(lp*2+h)) throw std::runtime_error("generated mask dropped viable candidate");
            const int prev=scenario==0?-1:static_cast<int>(rng()%gen::names.size());
            Case q{lp/2,lp%2,h,prev,x,v.inspection_us,scenario*10.0,&p,c,gen::bind(lp/2,lp%2,h)};
            if(!q.fn) throw std::runtime_error("missing compiled region");
            const auto a=reference(q),b=compiled(q);
            if(!equal(a,b)) {
                std::cerr<<"decision mismatch at "<<lp/2<<","<<lp%2<<","<<h<<" feature "<<x<<"\n";
                return 1;
            }
            if(gen::schema == "nm-multi-v3-ggml-dot") {
                auto pruned=available;
                for(std::size_t i=0;i<pruned.size();++i) if(!(globally_live&(Mask{1}<<i))) pruned[i]=false;
                auto pruned_case=q;
                pruned_case.c=eligibility(p,pruned,h,gen::budget);
                const auto cpruned=compiled(pruned_case);
                // Availability/impossible masks intentionally change, but the
                // selected execution and fallback semantics may not.
                if(a.id!=cpruned.id || a.predicted!=cpruned.predicted || a.cost!=cpruned.cost ||
                   a.fallback!=cpruned.fallback || a.eligible!=cpruned.eligible ||
                   std::strcmp(a.reason,cpruned.reason)!=0)
                    throw std::runtime_error("weight-family pruning changed execution");
                ++prune_checked;
            }
            ++checked;
            fallback_count+=a.fallback;
            if(!a.fallback) ++selections[a.id];
            if(scenario==0 && std::isfinite(x) && x>=v.low && x<=v.high && v.samples && cases.size()<32768)
                cases.push_back(q);
        }
    }
    std::cout<<"policy_key="<<key<<"\nregions="<<regions.size()*2<<"\nparity_cases="<<checked
             <<"\nmismatches=0\nweight_pruning_parity_cases="<<prune_checked<<"\nweight_pruning_mismatches=0\nfallback_cases="<<fallback_count<<"\n";
    for(auto [id,count]:selections)std::cout<<"selected_test_cases_"<<gen::names[id]<<"="<<count<<"\n";
    if(parity_only) { std::cout<<"timing=not_measured\n"; return 0; }
    if(cases.empty()) throw std::runtime_error("no timed cases");
    volatile std::uint64_t checksum=0;
    const auto time=[&](bool aot) {
        auto start=std::chrono::steady_clock::now();
        for(int repeat=0;repeat<20;++repeat) for(const auto &q:cases)
            checksum+=static_cast<unsigned>((aot?compiled(q):reference(q)).id);
        return std::chrono::duration<double,std::nano>(std::chrono::steady_clock::now()-start).count()/(cases.size()*20);
    };
    std::vector<double> ref,aot;
    for(int i=0;i<5;++i) { if(i%2==0) {ref.push_back(time(false));aot.push_back(time(true));} else {aot.push_back(time(true));ref.push_back(time(false));} }
    std::sort(ref.begin(),ref.end());std::sort(aot.begin(),aot.end());
    std::cout<<"timed_cases="<<cases.size()
             <<"\nreference_median_ns="<<ref[2]<<"\ncompiled_median_ns="<<aot[2]
             <<"\nselector_only_ratio="<<ref[2]/aot[2]<<"\nchecksum="<<checksum<<"\n";
}
