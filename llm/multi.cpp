#include "multi.hpp"
#include "policy_selector.hpp"
#ifdef NM_COMPILED_POLICY
#include "generated_policy.hpp"
#endif
#include "anyprec.hpp"

#include "inspector.hpp"
#include "weight_variants.hpp"

#include "ggml-cpu.h"
#include "ggml-backend.h"
#define GGML_COMMON_DECL_CPP
#include "ggml-common.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <limits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <memory>
#include <sstream>
#include <stdexcept>

extern "C" bool nm_q4_repack_supported(const ggml_tensor *);
extern "C" void nm_stock_mul_mat(const ggml_tensor *, const ggml_tensor *, ggml_tensor *, int, int);
extern "C" void nm_q4_repack_raw_row(const ggml_tensor *, int64_t, void *);

namespace nm_llm::multi {
namespace {

using Clock = std::chrono::steady_clock;
constexpr int max_workers = 64;
enum class Activation { fp32, bf16, a8, a4, a6 };
enum class Layout { raw, bf16, q8k, q8_0, a4k, a4_0, a6k, count };
constexpr auto layout_count = static_cast<std::size_t>(Layout::count);

struct Precision {
    std::string name;
    Weight weight;
    Activation activation;
    int bits = 0;
};

const std::array<Precision, 21> ggml_precisions{{
    {"wfp32-afp32", Weight::fp32, Activation::fp32}, {"wfp32-abf16", Weight::fp32, Activation::bf16},
    {"wfp32-a8", Weight::fp32, Activation::a8}, {"wfp32-a4", Weight::fp32, Activation::a4},
    {"w8-afp32", Weight::w8, Activation::fp32}, {"w8-abf16", Weight::w8, Activation::bf16},
    {"w8-a8", Weight::w8, Activation::a8}, {"w8-a4", Weight::w8, Activation::a4},
    {"w4-afp32", Weight::w4, Activation::fp32}, {"w4-abf16", Weight::w4, Activation::bf16},
    {"w4-a8", Weight::w4, Activation::a8}, {"w4-a4", Weight::w4, Activation::a4},
    {"w3-afp32", Weight::w3, Activation::fp32}, {"w3-abf16", Weight::w3, Activation::bf16},
    {"w3-a8", Weight::w3, Activation::a8}, {"w3-a4", Weight::w3, Activation::a4},
    {"w6-afp32", Weight::w6, Activation::fp32}, {"w6-abf16", Weight::w6, Activation::bf16},
    {"w6-a8", Weight::w6, Activation::a8}, {"w2-a8", Weight::w2, Activation::a8},
    {"w4-a6", Weight::w4, Activation::a6},
}};
using Registry = std::vector<Precision>;
using namespace policy;
Registry registry(bool anyprec, bool native_only = false) {
    if (native_only) {
        if (anyprec) throw std::runtime_error("--native-only is incompatible with AnyPrecision");
        Registry result;
        for (const auto & precision : ggml_precisions) {
            // Keep the mandatory FP32 reference and existing GGML integer dot
            // kernels only. Retain the original registry order for tie-breaking.
            if ((precision.weight == Weight::fp32 && precision.activation == Activation::fp32) ||
                (precision.weight != Weight::fp32 && precision.activation == Activation::a8))
                result.push_back(precision);
        }
        return result;
    }
    if (!anyprec) return {ggml_precisions.begin(), ggml_precisions.end()};
    Registry result(ggml_precisions.begin(), ggml_precisions.begin() + 4);
    for (int bits = 3; bits <= 8; ++bits) {
        const auto prefix = "w" + std::to_string(bits) + "-";
        result.push_back({prefix + "afp32", Weight::parent, Activation::fp32, bits});
        result.push_back({prefix + "abf16", Weight::parent, Activation::bf16, bits});
        result.push_back({prefix + "a8", Weight::parent, Activation::a8, bits});
        result.push_back({prefix + "a4", Weight::parent, Activation::a4, bits});
    }
    result.push_back({"w4-a6", Weight::parent, Activation::a6, 4});
    return result;
}
constexpr double norm_floor = 1e-12;

std::size_t index(Layout layout) { return static_cast<std::size_t>(layout); }

int precision_id(const Registry & precisions, const std::string & name) {
    for (std::size_t i = 0; i < precisions.size(); ++i)
        if (name == precisions[i].name) return static_cast<int>(i);
    throw std::runtime_error("Unknown precision configuration " + name);
}

Layout activation_layout(const Precision & precision) {
    if (precision.activation == Activation::fp32) return Layout::raw;
    if (precision.activation == Activation::bf16) return Layout::bf16;
    const auto type = precision.bits ? GGML_TYPE_F32 : weight_format(precision.weight).type;
    // FP32 reference paths use K-sized activation blocks. Integer paths follow actual CPU traits.
    const auto dot_type = type == GGML_TYPE_F32 ? GGML_TYPE_Q8_K : ggml_get_type_traits_cpu(type)->vec_dot_type;
    if (dot_type == GGML_TYPE_Q8_0) {
        if (precision.activation == Activation::a8) return Layout::q8_0;
        if (precision.activation == Activation::a4) return Layout::a4_0;
    }
    if (dot_type == GGML_TYPE_Q8_K) {
        if (precision.activation == Activation::a8) return Layout::q8k;
        if (precision.activation == Activation::a4) return Layout::a4k;
        if (precision.activation == Activation::a6) return Layout::a6k;
    }
    throw std::runtime_error("Incompatible GGML activation type for " + std::string(precision.name));
}

const char * layout_name(Layout layout) {
    constexpr std::array<const char *, layout_count> names{{
        "F32", "BF16 rounded, expanded to F32", "Q8_K", "Q8_0",
        "4-bit values in Q8_K lanes", "4-bit values in Q8_0 lanes", "6-bit values in Q8_K lanes",
    }};
    return names.at(index(layout));
}

double elapsed(Clock::time_point start) {
    return std::chrono::duration<double, std::micro>(Clock::now() - start).count();
}

bool integer_kernel(const Precision & precision) {
    return !precision.bits && precision.weight != Weight::fp32 && precision.activation >= Activation::a8;
}

float scale(const float * input, int length, int low, int high) {
    float min = 0, max = 0;
    for (int i = 0; i < length; ++i) {
        min = std::min(min, input[i]);
        max = std::max(max, input[i]);
    }
    return std::max(min / low, max / high);
}

int lane(float value, float step, int low, int high) {
    if (step == 0) return 0;
    return static_cast<int>(std::round(std::clamp(value / step, float(low), float(high))));
}

void pack_k(const float * input, block_q8_K * output, int width, int bits) {
    const int low = -(1 << (bits - 1));
    const int high = -low - 1;
    for (int offset = 0; offset < width; offset += QK_K, ++output) {
        const auto * x = input + offset;
        output->d = scale(x, QK_K, low, high);
        for (int i = 0; i < QK_K; i += 16) {
            int sum = 0;
            for (int j = i; j < i + 16; ++j) {
                const auto q = lane(x[j], output->d, low, high);
                output->qs[j] = q;
                sum += q;
            }
            output->bsums[i / 16] = sum;
        }
    }
}

void pack_q8_0_lanes(const float * input, block_q8_0 * output, int width) {
    for (int offset = 0; offset < width; offset += QK8_0, ++output) {
        const auto * x = input + offset;
        output->d = ggml_fp32_to_fp16(scale(x, QK8_0, -8, 7));
        const float step = ggml_fp16_to_fp32(output->d);
        if (!std::isfinite(step)) throw std::runtime_error("A4 Q8_0 scale exceeds FP16 range");
        for (int i = 0; i < QK8_0; ++i) output->qs[i] = lane(x[i], step, -8, 7);
    }
}

struct Activations {
    std::array<float, max_width> shadow{};
    std::array<ggml_bf16_t, max_width> bf16{};
    std::array<block_q8_K, max_width / QK_K> q8k{}, a4k{}, a6k{};
    std::array<block_q8_0, max_width / QK8_0> q8_0{}, a4_0{};
    std::array<std::array<float, max_width>, layout_count> expanded{};

    void prepare(Layout layout, const float * x, int width, bool expand) {
        switch (layout) {
            case Layout::raw: return;
            case Layout::bf16:
                ggml_fp32_to_bf16_row(x, bf16.data(), width);
                ggml_bf16_to_fp32_row(bf16.data(), expanded.at(index(layout)).data(), width);
                return;
            case Layout::q8k: ggml_get_type_traits_cpu(GGML_TYPE_Q8_K)->from_float(x, q8k.data(), width); break;
            case Layout::q8_0: ggml_get_type_traits_cpu(GGML_TYPE_Q8_0)->from_float(x, q8_0.data(), width); break;
            case Layout::a4k: pack_k(x, a4k.data(), width, 4); break;
            case Layout::a4_0: pack_q8_0_lanes(x, a4_0.data(), width); break;
            case Layout::a6k: pack_k(x, a6k.data(), width, 6); break;
            case Layout::count: std::abort();
        }
        if (!expand) return;
        unpack(layout, expanded.at(index(layout)).data(), width);
    }

    void unpack(Layout layout, float * destination, int width) const {
        if (layout == Layout::q8_0 || layout == Layout::a4_0) {
            ggml_get_type_traits(GGML_TYPE_Q8_0)->to_float(packed(layout), destination, width);
        } else {
            const auto * blocks = static_cast<const block_q8_K *>(packed(layout));
            for (int i = 0; i < width; ++i)
                destination[i] = blocks[i / QK_K].d * blocks[i / QK_K].qs[i % QK_K];
        }
    }

    const void * packed(Layout layout) const {
        switch (layout) {
            case Layout::q8k: return q8k.data();
            case Layout::q8_0: return q8_0.data();
            case Layout::a4k: return a4k.data();
            case Layout::a4_0: return a4_0.data();
            case Layout::a6k: return a6k.data();
            default: std::abort();
        }
    }

    const float * floating(Layout layout, const float * raw) const {
        return layout == Layout::raw ? raw : expanded.at(index(layout)).data();
    }
};

struct alignas(64) Stats {
    double dispatch_us = 0, kernel_us = 0;
    double reference = 0, weight_error = 0, activation_error = 0, joint_error = 0;
    Clock::time_point dispatch_start{}, kernel_start{}, kernel_end{};
};

struct DispatchHistory {
    double steady = 0, switched = 0;

    void observe(double dispatch, bool transition) {
        auto & value = transition ? switched : steady;
        value = value > 0 ? .875 * value + .125 * dispatch : dispatch;
    }

    double penalty() const {
        return steady > 0 ? std::max(0.0, switched - steady) : 0;
    }
};

struct Layer {
    int id = 0, hardware = -1;
    bool prepared = false, deployment_checked = false;
    int projected[2]{};
    bool transition[2]{};
    int previous[2]{-1, -1};
    int previous_choice[2]{-1, -1};
    int workers[2]{};
    double feature = 0, feature_us = 0, inspect_us = 0, prepare_us[2]{};
    double peak_rms = 0, residual = -1, residual_us = 0, residual_quant_us = 0;
    double transition_cost[2]{}, score_scan_us[2]{};
    DispatchHistory dispatch[2]{};
    Decision choice[2]{};
    Policies policy[2]{};
    Eligibility candidates[2][2]{};
#ifdef NM_COMPILED_POLICY
    generated::Selector compiled[2][2]{};
#endif
    std::array<const Matrix *, weight_count> weight[2]{};
    Activations x;
    const ggml_tensor * deployment[2]{};
    unsigned stock_executor_logged[2]{};

    std::array<Stats, max_workers> stats[2];
};

struct Runtime {
    explicit Runtime(const Options & settings) : options(settings), precisions(registry(options.anyprec, options.native_only)),
            available(precisions.size()) {
        if (precisions.size() > max_precisions) throw std::runtime_error("Precision registry too large");
    }
    Options options;
    const Registry precisions;
    int forced = reference_id, token = 0;
    int k = 0;
    bool use_residual = false;
    unsigned loaded_mask = 0;
    WeightRegistry weights;
    std::array<std::unique_ptr<Layer>, max_layers> layers;
    std::vector<bool> available;
    std::array<Layout, max_precisions> layout{};
    Policies inspection_fixture{};
    Eligibility inspection_candidates;
};

std::unique_ptr<Runtime> runtime;

[[noreturn]] void invalid(const char * message) {
    std::fprintf(stderr, "Multi-precision FFN: %s\n", message);
    std::abort();
}

bool stressed_input(const Options & options) {
    return options.stress != "clean" && (options.mode == Mode::probe || options.paired_audit);
}

void read_policy(Runtime & next) {
    if (next.options.policy.empty()) return;
    std::ifstream input(next.options.policy);
    std::string header, schema, key, feature, trailing;
    double budget;
    if (!std::getline(input, header)) throw std::runtime_error("Cannot read multi-precision calibration");
    std::istringstream fields(header);
    if (!(fields >> schema >> key >> next.k >> feature >> budget) || fields >> trailing ||
        schema != (next.options.native_only ? "nm-multi-v3-ggml-dot" :
                   next.options.anyprec ? "nm-multi-v3-anyprec" : "nm-multi-v3") || key != next.options.policy_key || next.k < 1 || next.k > 1024 ||
        (feature != "peak_rms" && feature != "a8_residual") || budget != next.options.error_budget)
        throw std::runtime_error("Incompatible multi-precision calibration identity, k, feature or budget");
    next.use_residual = feature == "a8_residual";
    for (std::string line; std::getline(input, line);) {
        std::istringstream row(line);
        int layer, projection, hardware;
        std::string precision, trailing;
        Policy p;
        if (!(row >> layer >> projection >> precision >> hardware >> p.samples >> p.low >> p.high >>
              p.weight_slope >> p.weight_intercept >> p.activation_slope >> p.activation_intercept >>
              p.joint_slope >> p.joint_intercept >> p.margin >> p.cost_us >> p.inspection_us >>
              p.prepare_us >> p.fallback_inspection_us) || row >> trailing ||
            layer < 0 || layer >= max_layers || !next.layers[layer] || projection < 0 || projection > 1 ||
            hardware < 0 || hardware > 1 || p.samples < min_samples || p.low < 0 || p.low > p.high ||
            p.margin < 0 || p.cost_us <= 0 || p.inspection_us < 0 || p.prepare_us < 0 ||
            p.fallback_inspection_us < 0 || p.fallback_inspection_us > p.inspection_us) {
            throw std::runtime_error("Malformed multi-precision calibration row");
        }
        const double values[] = {p.low, p.high, p.weight_slope, p.weight_intercept, p.activation_slope,
                                 p.activation_intercept, p.joint_slope, p.joint_intercept, p.margin,
                                 p.cost_us, p.inspection_us, p.prepare_us, p.fallback_inspection_us};
        if (!std::all_of(std::begin(values), std::end(values), [](double v) { return std::isfinite(v); }))
            throw std::runtime_error("Nonfinite multi-precision calibration");
        auto & entry = next.layers[layer]->policy[projection][precision_id(next.precisions, precision)][hardware];
        if (entry.samples) throw std::runtime_error("Duplicate multi-precision calibration row");
        entry = p;
    }
}

double inspection_cost(const Policies & policies, int hardware) {
    return hardware >= 0 && hardware < 2 ? policies[reference_id][hardware].inspection_us : 0;
}

void prepare(ggml_tensor * dst, int worker, int, void * userdata) {
    if (worker != 0) return;
    auto & layer = *static_cast<Layer *>(userdata);
    const auto & state = *runtime;
    const int width = state.options.width;
    const bool probe = state.options.mode == Mode::probe;
    const bool scored = state.options.mode == Mode::scored;
    const auto * raw = static_cast<const float *>(dst->src[0]->data);
    if (!layer.deployment_checked) {
        for (int p = 0; p < 2; ++p) {
            const auto *tensor = state.options.stock_optimized ? layer.deployment[p] : dst->src[p + 1];
            if (state.options.selective_repack) {
                // The pinned model loader uses CPU_Mapped buffers for ordinary
                // mmap-backed weights. Both CPU and CPU_Mapped store raw
                // GGML blocks; CPU_REPACK and other extra types do not.
                const auto buft = tensor->buffer ? ggml_backend_buffer_get_type(tensor->buffer) : nullptr;
                const bool ordinary = buft && (buft == ggml_backend_cpu_buffer_type() ||
                    (ggml_backend_buft_is_host(buft) && std::string(ggml_backend_buft_name(buft)) == "CPU_Mapped"));
                if (!ordinary) invalid("selective repack requires ordinary CPU storage for every adaptive FFN weight");
            }
            const auto weights = deployment_matrix(*tensor, width, state.options.rows);
            if (state.options.stock_optimized) {
                if (!nm_q4_repack_supported(tensor)) invalid("stock-optimized requires upstream AVX2 Q4_K repacked tensor");
                std::fprintf(stderr, "NeuroMinds stock GEMV: %s\n", ggml_get_name(tensor));
                continue;
            }
            if (!weights.data || reinterpret_cast<std::uintptr_t>(weights.data) % GGML_MEM_ALIGN ||
                !ggml_validate_row_data(weights.type, weights.data, weights.stride * weights.rows))
                invalid("misaligned or invalid Q4_K deployment data");
        }
        layer.deployment_checked = true;
    }
    const auto start = Clock::now();
    layer.hardware = nm_llm::sampled_hardware();
    const bool profiled = layer.hardware == 0 || layer.hardware == 1;
    const Eligibility none;
    const auto & up = profiled ? layer.candidates[0][layer.hardware] : none;
    const auto & gate = profiled ? layer.candidates[1][layer.hardware] : none;
    const bool inspect = scored && needs_feature(up, gate);
    const bool measure_peak = probe || state.options.paired_audit || (inspect && !state.use_residual);
    const bool measure_residual = probe || (inspect && state.use_residual);
    const float * x = raw;
    if (stressed_input(state.options)) {
        for (int i = 0; i < width; ++i) {
            float value = raw[i];
            if (state.options.stress == "spike" && (i * 31 + state.token * 17) % 197 == 0)
                value = std::copysign(std::max(std::abs(value), 40.0f), value);
            if (state.options.stress == "mixed") value *= i % 8 < 2 ? 6.0f : .5f;
            layer.x.shadow[i] = value;
        }
        x = layer.x.shadow.data();
    }
    for (int i = 0; i < width; ++i)
        if (!std::isfinite(x[i])) invalid("nonfinite activation");

    const auto feature_start = Clock::now();
    double sum = 0, peak = 0;
    if (measure_peak || measure_residual) {
        for (int i = 0; i < width; ++i) {
            sum += double(x[i]) * x[i];
            if (measure_peak) peak = std::max(peak, std::abs(double(x[i])));
        }
    }
    layer.peak_rms = measure_peak ? peak / std::max(std::sqrt(sum / width), norm_floor) : -1;
    layer.residual = -1;
    layer.residual_us = 0;
    layer.residual_quant_us = 0;
    if (measure_residual) {
        const auto residual_start = Clock::now();
        layer.x.prepare(Layout::q8k, x, width, false);
        layer.residual_quant_us = elapsed(residual_start);
        double squared = 0;
        for (int i = 0; i < width; ++i) {
            const auto & block = layer.x.q8k[i / QK_K];
            const double delta = x[i] - block.d * block.qs[i % QK_K];
            squared += delta * delta;
        }
        layer.residual = std::sqrt(squared) / std::max(std::sqrt(sum), norm_floor);
        layer.residual_us = elapsed(residual_start);
    }
    layer.feature = state.use_residual ? layer.residual : layer.peak_rms;
    layer.feature_us = measure_peak || measure_residual ? elapsed(feature_start) : 0;
    std::array<int, layout_count> uses{};
    std::array<bool, layout_count> expand{};
    for (int p = 0; p < 2; ++p) {
        layer.score_scan_us[p] = 0;
        if (probe) {
            const auto scan_start = Clock::now();
            // Price a full candidate scan with budget-feasible cells in calibration traces.
            const auto measured = select(state.inspection_fixture, state.inspection_candidates, 0,
                                         layer.peak_rms, 1, 1 + (state.token & 15));
            if (measured.fallback) invalid("invalid inspection timing fixture");
            layer.score_scan_us[p] = elapsed(scan_start);
        }
        if (scored && layer.previous[p] >= 0) {
            double observed = 0;
            for (int i = 0; i < layer.workers[p]; ++i)
                observed = std::max(observed, layer.stats[p][i].dispatch_us);
            layer.dispatch[p].observe(observed, layer.transition[p]);
        }
        layer.transition_cost[p] = layer.dispatch[p].penalty();
        const auto & candidates = p == 0 ? up : gate;
        layer.choice[p] = !scored ? Decision{state.forced, 0, false, "none"} :
            !inspect ? fallback(candidates, layer.hardware) :
#ifdef NM_COMPILED_POLICY
            state.options.compiled_policy ? layer.compiled[p][layer.hardware](candidates,
                layer.feature, inspection_cost(layer.policy[p], layer.hardware), layer.previous[p], layer.transition_cost[p]) :
#endif
            select(layer.policy[p], candidates, layer.hardware, layer.feature, state.options.error_budget,
                   state.k, inspection_cost(layer.policy[p], layer.hardware), layer.previous[p], layer.transition_cost[p]);
        const int id = layer.choice[p].id;
        const auto layout = state.layout[id];
        ++uses[index(layout)];
        expand[index(layout)] |= !integer_kernel(state.precisions[id]);
        layer.transition[p] = layer.previous[p] >= 0 && layer.previous[p] != id;
        layer.previous_choice[p] = layer.previous[p];
        layer.previous[p] = id;
    }
    layer.inspect_us = elapsed(start);
    std::array<double, layout_count> prep{};
    // Stock MUL_MAT performs its own native activation packing with the
    // scheduler workspace. Only prepare expanded/packed copies for the
    // numerical audit (or legacy executors); feature residuals above are
    // still computed when requested by the inspector.
    const bool audit = probe || state.options.observe_error;
    for (std::size_t i = 1; i < uses.size(); ++i) {
        if (!uses[i] || (state.options.stock_optimized && !audit)) continue;
        const auto begin = Clock::now();
        if (i == index(Layout::q8k) && measure_residual) {
            if (expand[i]) layer.x.unpack(Layout::q8k, layer.x.expanded[i].data(), width);
        } else {
            layer.x.prepare(static_cast<Layout>(i), x, width, expand[i]);
        }
        prep[i] = elapsed(begin) / uses[i];
    }
    // Audit-only activation copies must not be priced as production
    // preparation: the actual stock packing is included in MUL_MAT time.
    for (int p = 0; p < 2; ++p)
        layer.prepare_us[p] = state.options.stock_optimized ? 0 : prep[index(state.layout[layer.choice[p].id])];
    layer.prepared = true;
    *static_cast<int32_t *>(dst->data) = 1;
}

float floating_dot(const Matrix & weights, ggml_to_float_t unpack, int64_t row, const float * x, float * scratch,
                   int bits = 0) {
    if (bits) return anyprec_dot(weights, bits, row, x);
    const auto * data = weights.row(row);
    if (unpack) {
        unpack(data, scratch, weights.width);
        return nm_llm::dot_fp32(x, scratch, weights.width);
    }
    return nm_llm::dot_fp32(x, static_cast<const float *>(data), weights.width);
}

float repacked_weight_dot(const ggml_tensor * tensor, int64_t row, const float * input, float * scratch) {
    thread_local std::array<block_q4_K, max_width / QK_K> raw{};
    nm_q4_repack_raw_row(tensor, row, raw.data());
    ggml_get_type_traits(GGML_TYPE_Q4_K)->to_float(raw.data(), scratch, tensor->ne[0]);
    return nm_llm::dot_fp32(input, scratch, tensor->ne[0]);
}

// Ordinary sidecars are the identical GGML block representation that the
// stock CPU backend consumes. Construct a non-owning tensor descriptor only;
// data remains in the registry, with no copy or new allocator/threadpool.
// On the pinned Xeon AVX2 profile only Q4_K of our six formats has a stock
// extra repack implementation; the base model retains its original buffer.
ggml_tensor stock_weight(const Matrix & matrix) {
    ggml_tensor t{};
    t.type = matrix.type;
    t.ne[0] = matrix.width;
    t.ne[1] = matrix.rows;
    t.ne[2] = t.ne[3] = 1;
    t.nb[0] = ggml_type_size(matrix.type);
    t.nb[1] = matrix.stride;
    t.nb[2] = t.nb[3] = matrix.stride * matrix.rows;
    t.data = const_cast<void *>(matrix.data);
    return t;
}
void stock_project(const ggml_tensor * deployment, const Matrix & matrix, Weight weight,
                   ggml_tensor * dst, const ggml_tensor * input, const float * values,
                   int worker, int workers) {
    auto sidecar = stock_weight(matrix);
    auto activation = *input;
    activation.data = const_cast<float *>(values);
    nm_stock_mul_mat(weight == Weight::w4 ? deployment : &sidecar,
                     &activation, dst, worker, workers);
}

template<int projection>
void project(ggml_tensor * dst, int worker, int workers, void * userdata) {
    auto & layer = *static_cast<Layer *>(userdata);
    const auto & state = *runtime;
    nm_llm::register_worker(worker);
    if (worker == 0) {
        ++layer.projected[projection];
        layer.workers[projection] = workers;
    }
    const auto dispatch = Clock::now();
    const auto * deployment_tensor = state.options.stock_optimized ? layer.deployment[projection] : dst->src[0];
    const auto deployment = deployment_matrix(*deployment_tensor, state.options.width, state.options.rows);
    const auto id = layer.choice[projection].id;
    const auto & precision = state.precisions[id];
    const auto layout = state.layout[id];
    const auto & weights = precision.weight == Weight::w4 ? deployment :
        *layer.weight[projection][static_cast<std::size_t>(precision.weight)];
    if (!weights.data) invalid("missing selected weight matrix");
    const auto * clean = static_cast<const float *>(dst->src[state.options.stock_optimized ? 0 : 1]->data);
    const auto * raw = stressed_input(state.options) ? layer.x.shadow.data() : clean;
    const auto * floating = layer.x.floating(layout, raw);
    auto * output = static_cast<float *>(dst->data);
    const bool repacked = state.options.stock_optimized && precision.weight == Weight::w4;
    const int64_t group = repacked ? 8 : 1;
    const auto first = (weights.rows / group * worker / workers) * group;
    const auto last = (weights.rows / group * (worker + 1) / workers) * group;
    thread_local std::array<float, max_width> scratch;
    Stats stats;
    const bool integer = integer_kernel(precision);
    const auto dot = integer ? ggml_get_type_traits_cpu(weights.type)->vec_dot : nullptr;
    const auto unpack = precision.bits ? nullptr : ggml_get_type_traits(weights.type)->to_float;
    const auto * packed = integer ? layer.x.packed(layout) : nullptr;
    stats.dispatch_us = elapsed(dispatch);
    const auto start = Clock::now();
    stats.dispatch_start = dispatch;
    stats.kernel_start = start;
    if (state.options.stock_optimized) {
        if (worker == 0 && !(layer.stock_executor_logged[projection] & (1u << id))) {
            std::fprintf(stderr, "NeuroMinds stock MUL_MAT: %s %s\n",
                         ggml_get_name(deployment_tensor), precision.name.c_str());
            layer.stock_executor_logged[projection] |= 1u << id;
        }
        stock_project(deployment_tensor, weights, precision.weight, dst, dst->src[0], raw, worker, workers);
    } else if (integer) {
        for (auto row = first; row < last; ++row)
            dot(weights.width, output + row, 0, weights.row(row), 0, packed, 0, 1);
    } else {
        for (auto row = first; row < last; ++row)
            output[row] = floating_dot(weights, unpack, row, floating, scratch.data(), precision.bits);
    }
    // Stock dynamically assigns rows to workers; this callback does not own
    // a fixed interval. The graph's normal barrier publishes its output.
    // Audit validates it in the following op; quiet mode follows stock.
    if (!state.options.stock_optimized)
        for (auto row = first; row < last; ++row)
            if (!std::isfinite(output[row])) invalid("nonfinite projection output");
    stats.kernel_end = Clock::now();
    stats.kernel_us = std::chrono::duration<double, std::micro>(stats.kernel_end - start).count();
    layer.stats[projection][worker] = stats;
}

template<int projection>
void evaluate(ggml_tensor * dst, int worker, int workers, void * userdata) {
    auto & layer = *static_cast<Layer *>(userdata);
    const auto & state = *runtime;
    const auto * deployment_tensor = state.options.stock_optimized ? layer.deployment[projection] : dst->src[0];
    const auto deployment = deployment_matrix(*deployment_tensor, state.options.width, state.options.rows);
    const auto id = layer.choice[projection].id;
    const auto & precision = state.precisions[id];
    const auto layout = state.layout[id];
    const auto & weights = precision.weight == Weight::w4 ? deployment :
        *layer.weight[projection][static_cast<std::size_t>(precision.weight)];
    const auto & fp32 = *layer.weight[projection][static_cast<std::size_t>(Weight::fp32)];
    const auto * clean = static_cast<const float *>(dst->src[state.options.stock_optimized ? 0 : 1]->data);
    const bool probe = state.options.mode == Mode::probe;
    const auto * raw = stressed_input(state.options) ? layer.x.shadow.data() : clean;
    const auto * floating = layer.x.floating(layout, raw);
    const auto * joint_output = static_cast<const float *>(dst->src[state.options.stock_optimized ? 2 : 3]->data);
    auto * output = static_cast<float *>(dst->data);
    const auto first = weights.rows * worker / workers;
    const auto last = weights.rows * (worker + 1) / workers;
    auto & stats = layer.stats[projection][worker];
    if (integer_kernel(precision)) {
        thread_local std::array<float, max_width> decoded;
        layer.x.unpack(layout, decoded.data(), weights.width);
        floating = decoded.data();
    }
    thread_local std::array<float, max_width> scratch;
    const auto unpack = precision.bits ? nullptr : ggml_get_type_traits(weights.type)->to_float;
    const auto unpack_deployment = ggml_get_type_traits(GGML_TYPE_Q4_K)->to_float;
    const bool reference_trajectory = probe || state.options.paired_audit;
    const bool forward_deployment = reference_trajectory &&
        (precision.weight != Weight::w4 || layout != Layout::raw || raw != clean);
    for (auto row = first; row < last; ++row) {
        if (!std::isfinite(joint_output[row])) invalid("nonfinite projection output");
        const double ref = !state.options.stock_optimized && precision.weight == Weight::fp32 && layout == Layout::raw ? joint_output[row] :
            floating_dot(fp32, nullptr, row, raw, scratch.data());
        const double weight = precision.weight == Weight::fp32 ? ref :
            (layout == Layout::raw ? joint_output[row] :
             state.options.stock_optimized && precision.weight == Weight::w4 ?
                repacked_weight_dot(deployment_tensor, row, raw, scratch.data()) :
                floating_dot(weights, unpack, row, raw, scratch.data(), precision.bits));
        const double activation = layout == Layout::raw ? ref : precision.weight == Weight::fp32 ?
            joint_output[row] : floating_dot(fp32, nullptr, row, floating, scratch.data());
        const double joint = double(joint_output[row]) - ref;
        stats.reference += ref * ref;
        stats.weight_error += (weight - ref) * (weight - ref);
        stats.activation_error += (activation - ref) * (activation - ref);
        stats.joint_error += joint * joint;
        if (state.options.stock_optimized && reference_trajectory) {
            // The stock GEMV below forwards the common clean baseline, so
            // fitting probes compare identical inputs at subsequent layers.
        } else if (!forward_deployment) {
            output[row] = joint_output[row];
        } else if (precision.weight == Weight::w4 && raw == clean) {
            output[row] = static_cast<float>(weight);
        } else {
            output[row] = floating_dot(deployment, unpack_deployment, row, clean, scratch.data());
        }
    }
    if (state.options.stock_optimized && reference_trajectory)
        stock_project(deployment_tensor, deployment, Weight::w4, dst, dst->src[0], clean, worker, workers);
}

}  // namespace

void configure(const Options & options, const std::vector<int> & layers) {
    if (options.compiled_policy && options.mode != Mode::scored)
        throw std::runtime_error("Compiled policy requires scored adaptive mode");
#ifndef NM_COMPILED_POLICY
    if (options.compiled_policy)
        throw std::runtime_error("Build with NM_COMPILED_POLICY_FILE before using --compiled-policy");
#endif

    if (options.stock_optimized && (!options.native_only || options.anyprec || options.selective_repack ||
                                    !ggml_cpu_has_avx2()))
        throw std::runtime_error("Stock MUL_MAT requires the native-only AVX2 profile");
    if (options.stock_catalog_depth && (!options.stock_optimized || options.mode != Mode::forced ||
            options.all_layers || options.stock_catalog_depth < 1 || options.stock_catalog_depth > max_layers ||
            std::any_of(layers.begin(), layers.end(), [&](int layer) {
                return layer < 0 || layer >= options.stock_catalog_depth;
            })))
        throw std::runtime_error("Invalid stock forced-subset catalog");
    if (layers.empty() || options.width <= 0 || options.width > max_width || options.width % QK_K ||
        options.rows <= 0 || !std::isfinite(options.error_budget) || options.error_budget < 0 ||
        options.error_budget > 1 || (options.paired_audit && !options.observe_error) ||
        (options.stress != "clean" &&
         (!stressed_input(options) || (options.stress != "spike" && options.stress != "mixed")))) {
        throw std::runtime_error("Invalid multi-precision dimensions, quality budget, k or stress");
    }
    auto next = std::make_unique<Runtime>(options);
    const auto & precisions = next->precisions;
    if (options.mode == Mode::probe) {
        std::vector<bool> available(precisions.size(), true);
        for (std::size_t i = 0; i < precisions.size(); ++i) {
            auto & point = next->inspection_fixture[i][0];
            point.samples = min_samples;
            point.high = max_width;
            point.cost_us = 1 + i;
            point.joint_slope = 1.0 / (max_width * (1 + i));
        }
        next->inspection_candidates = eligibility(next->inspection_fixture, available, 0, 1);
    }
    const bool scored = options.mode == Mode::scored;
    if (!scored) next->forced = precision_id(precisions, options.precision);
    const auto forced_weight = precisions[next->forced].weight;
    const bool needs_reference = scored || options.mode == Mode::probe || options.observe_error;
    if (options.variant_id.empty() && (needs_reference || forced_weight != Weight::w4))
        throw std::runtime_error("A weight variant identity is required");
    for (const auto layer : layers) {
        if (layer < 0 || layer >= max_layers || next->layers[layer]) throw std::runtime_error("Invalid multi-precision layers");
        next->layers[layer] = std::make_unique<Layer>();
        next->layers[layer]->id = layer;
    }
    if (scored) {
        read_policy(*next);
        if (!options.policy.empty())
            std::fprintf(stderr, "Multi-precision calibrated k=%d, feature=%s\n", next->k,
                         next->use_residual ? "a8_residual" : "peak_rms");
    }
#ifdef NM_COMPILED_POLICY
    if (options.compiled_policy) {
        if (options.policy.empty() || generated::key != options.policy_key ||
            generated::k != next->k || generated::budget != options.error_budget ||
            generated::feature != (next->use_residual ? "a8_residual" : "peak_rms") ||
            generated::names.size() != precisions.size())
            throw std::runtime_error("Generated policy does not match frozen policy identity");
        for (std::size_t i=0; i<precisions.size(); ++i)
            if (generated::names[i] != precisions[i].name)
                throw std::runtime_error("Generated precision registry mismatch");
        for (auto & layer : next->layers) if (layer)
            for (int p=0; p<2; ++p) for (int h=0; h<2; ++h) {
                if (!generated::matches(layer->id, p, h, layer->policy[p]))
                    throw std::runtime_error("Generated policy row mismatch");
                layer->compiled[p][h] = generated::bind(layer->id, p, h);
                if (!layer->compiled[p][h]) throw std::runtime_error("Generated selector missing");
            }
        std::fprintf(stderr, "Verified and enabled AOT policy: %s\n", options.policy_key.c_str());
    }
#endif
    // Memory planning folds only entries that are impossible over the whole
    // fitted interval. Unknown/missing hardware still uses mandatory FP32.
    // Check the compiler's retained masks against the interpreter before use.
    std::array<bool, weight_count> needed{};
    needed[static_cast<std::size_t>(Weight::fp32)] = true;
    needed[static_cast<std::size_t>(Weight::w4)] = true; // deployment tensor, no sidecar
    if (options.prune_unused_weights) {
        if (!scored || !options.native_only || options.policy.empty())
            throw std::runtime_error("Weight pruning requires native-only scored execution with a frozen policy");
        std::vector<bool> all_available(precisions.size(), true);
        for (auto & layer : next->layers) if (layer)
            for (int p=0; p<2; ++p) for (int h=0; h<2; ++h) {
                const auto mask = eligibility(layer->policy[p], all_available, h, options.error_budget).viable;
#ifdef NM_COMPILED_POLICY
                if (options.compiled_policy && (mask != generated::retained(layer->id*4+p*2+h)))
                    throw std::runtime_error("Generated weight plan disagrees with runtime eligibility");
#endif
                for (std::size_t i=0; i<precisions.size(); ++i)
                    if (mask & (Mask{1} << i)) needed[static_cast<std::size_t>(precisions[i].weight)] = true;
            }
    }
    std::array<bool, weight_count> loaded{};
    loaded[static_cast<std::size_t>(Weight::w4)] = true;
    for (std::size_t i = 0; i < weight_count; ++i) {
        const auto weight = static_cast<Weight>(i);
        if (weight == Weight::w4 || (weight != Weight::fp32 && options.anyprec != (weight == Weight::parent)))
            continue;
        if (options.prune_unused_weights && !needed[i]) {
            std::fprintf(stderr, "NeuroMinds policy-pruned sidecar: %s\n", weight_format(weight).name);
            continue;
        }
        const bool required = (scored && options.all_layers) || (options.prune_unused_weights && needed[i]) ||
                              (weight == Weight::fp32 && needs_reference) || (!scored && weight == forced_weight);
        bool calibrated = false;
        if (scored && !required) {
            for (const auto layer : layers) for (const auto & policies : next->layers[layer]->policy) {
                for (std::size_t candidate = 0; candidate < precisions.size(); ++candidate) {
                    if (precisions[candidate].weight != weight) continue;
                    for (const auto & policy : policies[candidate]) {
                        if (policy.samples >= min_samples && options.error_budget >=
                            std::min(policy.joint_upper(policy.low), policy.joint_upper(policy.high)))
                            calibrated = true;
                    }
                }
            }
        }
        if (!required && !calibrated) continue;
        try {
            loaded[i] = next->weights.load(options.variant_dir, options.variant_id, weight, layers,
                                           options.width, options.rows, options.budget, options.stock_catalog_depth);
        } catch (const std::runtime_error & error) {
            if (required) throw;
            std::fprintf(stderr, "Skipping incompatible %s variant: %s\n", weight_format(weight).name, error.what());
            continue;
        }
        if (required && !loaded[i])
            throw std::runtime_error("Required " + std::string(weight_format(weight).name) +
                                     " variant is missing or exceeds the resident variant memory budget");
        if (!loaded[i])
            std::fprintf(stderr, "Skipping %s variant: missing or over memory budget\n", weight_format(weight).name);
    }
    for (std::size_t i = 0; i < precisions.size(); ++i) {
        const auto & precision = precisions[i];
        next->layout[i] = activation_layout(precision);
        next->available[i] = loaded[static_cast<std::size_t>(precision.weight)];
        if (next->available[i]) next->loaded_mask |= 1U << i;
        if (precision.bits) continue;
        const auto type = weight_format(precision.weight).type;
        if ((type != GGML_TYPE_F32 && !ggml_get_type_traits(type)->to_float) ||
            (integer_kernel(precision) && !ggml_get_type_traits_cpu(type)->vec_dot)) {
            throw std::runtime_error("Missing pinned GGML kernel for " + std::string(precision.name));
        }
    }
    for (auto & layer : next->layers) if (layer) {
        for (int p = 0; p < 2; ++p) {
            if (scored)
                for (int hardware = 0; hardware < 2; ++hardware)
                    layer->candidates[p][hardware] = eligibility(layer->policy[p], next->available, hardware,
                                                                 options.error_budget);
            for (std::size_t i = 0; i < weight_count; ++i) {
                if (loaded[i]) layer->weight[p][i] = &next->weights.get(layer->id, p, static_cast<Weight>(i));
            }
        }
    }
#ifdef NM_COMPILED_POLICY
    if (options.compiled_policy)
        for (auto & layer : next->layers) if (layer)
            for (int p=0; p<2; ++p) for (int h=0; h<2; ++h)
                if (layer->candidates[p][h].viable & ~generated::retained(layer->id*4+p*2+h))
                    throw std::runtime_error("Generated policy candidate mask mismatch");
#endif
    runtime = std::move(next);
}

void list_precisions(bool anyprec, bool native_only) {
    for (const auto & p : registry(anyprec, native_only)) {
        const std::string format = p.bits ? "SNU-W" + std::to_string(p.bits) : ggml_type_name(weight_format(p.weight).type);
        std::printf("%s\t%s\t%s\t%s\n", p.name.c_str(), format.c_str(), layout_name(activation_layout(p)),
                    p.bits ? "Packed LUT FP32 dot" : integer_kernel(p) ? "GGML integer dot" : "MLIR FP32 dot");
    }
}

void replay(const Options & options, const std::vector<int> & layers, const std::string & observations,
            const std::vector<int> & candidates, bool decisions) {
    Runtime state(options);
    const auto & precisions = state.precisions;
    for (int layer : layers) {
        if (layer < 0 || layer >= max_layers || state.layers[layer])
            throw std::runtime_error("Invalid replay layers");
        state.layers[layer] = std::make_unique<Layer>();
    }
    read_policy(state);
    std::fill(state.available.begin(), state.available.end(), true);
    for (auto & layer : state.layers) if (layer)
        for (int p = 0; p < 2; ++p)
            for (int hardware = 0; hardware < 2; ++hardware)
                layer->candidates[p][hardware] = eligibility(layer->policy[p], state.available, hardware,
                                                             options.error_budget);
    for (std::size_t i = 0; i < precisions.size(); ++i)
        state.layout[i] = activation_layout(precisions[i]);
    struct Trial {
        int k;
        int previous[max_layers][2]{};
        DispatchHistory dispatch[max_layers][2]{};
        double time = 0, error = 0, maximum = 0;
        std::size_t violations = 0, fallbacks = 0, switches = 0;
        void reset() {
            for (auto & pair : previous) pair[0] = pair[1] = -1;
            for (auto & pair : dispatch) pair[0] = pair[1] = {};
        }
    };
    std::vector<Trial> trials;
    for (int k : candidates) {
        if (k < 1 || k > 1024) throw std::runtime_error("Invalid replay k");
        trials.push_back({k});
    }
    if (trials.empty()) throw std::runtime_error("Missing replay candidates");
    std::ifstream input(observations);
    if (!input) throw std::runtime_error("Cannot open replay observations");
    int before = -1, scenario, layer, hardware;
    double feature;
    std::size_t count = 0;
    while (input >> scenario) {
        if (!(input >> layer >> hardware >> feature) || scenario < before ||
            layer < 0 || layer >= max_layers || !state.layers[layer] ||
            hardware < 0 || hardware > 1 || !std::isfinite(feature) || feature < 0)
            throw std::runtime_error("Invalid replay observation");
        double error[2][max_precisions], dispatch[2][max_precisions];
        for (int p = 0; p < 2; ++p) {
            for (std::size_t i = 0; i < precisions.size(); ++i) {
                if (!(input >> error[p][i] >> dispatch[p][i]) || !std::isfinite(error[p][i]) ||
                    !std::isfinite(dispatch[p][i]) || error[p][i] < 0 || dispatch[p][i] < 0)
                    throw std::runtime_error("Invalid replay measurement");
            }
        }
        const auto & current = *state.layers[layer];
        const bool inspect = needs_feature(current.candidates[0][hardware], current.candidates[1][hardware]);
        for (auto & trial : trials) {
            if (scenario != before) trial.reset();
            int ids[2];
            double prepare[2];
            for (int p = 0; p < 2; ++p) {
                auto & previous = trial.previous[layer][p];
                auto & history = trial.dispatch[layer][p];
                const auto & policies = state.layers[layer]->policy[p];
                const auto & candidates = current.candidates[p][hardware];
                const auto choice = inspect ?
                    select(policies, candidates, hardware, feature, options.error_budget, trial.k,
                           inspection_cost(policies, hardware), previous, history.penalty()) :
                    fallback(candidates, hardware);
                const auto & point = policies[choice.id][hardware];
                if (!point.samples) throw std::runtime_error("Replay requires a calibrated FP32 fallback cost");
                const bool switched = previous >= 0 && previous != choice.id;
                trial.time += point.cost_us +
                              (inspect ? inspection_cost(policies, hardware) : point.fallback_inspection_us) +
                              (switched ? history.penalty() : 0);
                const double actual = error[p][choice.id];
                trial.error += actual;
                trial.maximum = std::max(trial.maximum, actual);
                trial.violations += actual > options.error_budget;
                trial.fallbacks += choice.fallback;
                trial.switches += switched;
                if (decisions)
                    std::printf("choice\t%d\t%d\t%d\t%d\t%s\t%.17g\t%u\t%s\n", trial.k, scenario, layer, p,
                                precisions[choice.id].name.c_str(), choice.predicted, choice.eligible,
                                previous < 0 ? "-" : precisions[previous].name.c_str());
                ids[p] = choice.id;
                prepare[p] = point.prepare_us;
                previous = choice.id;
                history.observe(dispatch[p][choice.id], switched);
            }
            if (state.layout[ids[0]] == state.layout[ids[1]])
                trial.time -= std::min(prepare[0], prepare[1]);
        }
        before = scenario;
        count += 2;
    }
    if (!input.eof() || !count) throw std::runtime_error("Incomplete replay observations");
    for (const auto & trial : trials)
        std::printf("search\t%d\t%zu\t%.17g\t%.17g\t%.17g\t%zu\t%zu\t%zu\n", trial.k, count, trial.time,
                    trial.error / count, trial.maximum, trial.violations, trial.fallbacks, trial.switches);
}

void begin_token(int token) {
    runtime->token = token;
    for (auto & layer : runtime->layers) if (layer) {
        layer->prepared = false;
        layer->projected[0] = layer->projected[1] = false;
        if (token < 0) {
            layer->previous[0] = layer->previous[1] = -1;
            layer->dispatch[0] = layer->dispatch[1] = {};
        }
    }
}

bool ready(int count) {
    int complete = 0;
    for (const auto & layer : runtime->layers) if (layer) {
        if (count == 0) {
            if (layer->prepared || layer->projected[0] || layer->projected[1]) return false;
        } else {
            if (!layer->prepared || layer->projected[0] != 1 || layer->projected[1] != 1) return false;
            ++complete;
        }
    }
    return complete == count;
}

void require_coverage(int count) {
    if (ready(count)) return;
    std::string details;
    int executed = 0;
    for (const auto & layer : runtime->layers) if (layer) {
        executed += layer->projected[0] + layer->projected[1];
        const int expected = count > 0 ? 1 : 0;
        if (layer->projected[0] != expected || layer->projected[1] != expected ||
            layer->prepared != (count > 0))
            details += " layer " + std::to_string(layer->id) + " (up=" +
                std::to_string(layer->projected[0]) + ", gate=" + std::to_string(layer->projected[1]) + ")";
    }
    throw std::runtime_error("FFN token " + std::to_string(runtime->token) + " expected " +
        std::to_string(count * 2) + " projections, executed " + std::to_string(executed) + details);
}

std::size_t activation_buffer_bytes() {
    if (!runtime) return 0;
    return sizeof(Activations) * std::count_if(runtime->layers.begin(), runtime->layers.end(),
                                               [](const auto & layer) { return bool(layer); });
}

std::size_t resident_variant_bytes() {
    return runtime ? runtime->weights.bytes() : 0;
}

void report() {
    const auto & precisions = runtime->precisions;
    const bool observed = runtime->options.mode == Mode::probe || runtime->options.observe_error;
    for (const auto & layer : runtime->layers) if (layer && layer->prepared) {
        for (int p = 0; p < 2; ++p) {
            Stats sum;
            auto first_dispatch = Clock::time_point::max(), first_kernel = Clock::time_point::max();
            auto last_kernel = Clock::time_point::min();
            for (int i = 0; i < layer->workers[p]; ++i) {
                const auto & part = layer->stats[p][i];
                sum.kernel_us = std::max(sum.kernel_us, part.kernel_us);
                sum.dispatch_us = std::max(sum.dispatch_us, part.dispatch_us);
                sum.reference += part.reference;
                sum.weight_error += part.weight_error;
                sum.activation_error += part.activation_error;
                sum.joint_error += part.joint_error;
                first_dispatch = std::min(first_dispatch, part.dispatch_start);
                first_kernel = std::min(first_kernel, part.kernel_start);
                last_kernel = std::max(last_kernel, part.kernel_end);
            }
            const double norm = std::max(std::sqrt(sum.reference), norm_floor);
            const auto error = [&](double value) { return observed ? std::sqrt(value) / norm : -1; };
            const auto & choice = layer->choice[p];
            const auto previous = layer->previous_choice[p];
            std::printf("mp\t%d\t%d\t%d\t%s\t%d\t%.17g\t%.17g\t%.17g\t%.17g\t%.9g\t%.9g\t%.9g\t%.9g\t%d\t%zu\t%d\t%.17g"
                        "\t%s\t%.9g\t%s\t%u\t%u\t%u\t%u\t%u\t%u\t%u\t%.17g\t%.9g\t%.9g\t%.9g\t%.9g\t%.9g"
                        "\t%.9g\t%u\t%u\t%.9g\n",
                        runtime->token, layer->id, p, precisions[choice.id].name.c_str(), layer->hardware, layer->peak_rms,
                        error(sum.weight_error), error(sum.activation_error), error(sum.joint_error),
                        layer->prepare_us[p], layer->inspect_us * .5, sum.dispatch_us, sum.kernel_us,
                        layer->transition[p], runtime->weights.bytes(), choice.fallback, choice.predicted,
                        previous < 0 ? "-" : precisions[previous].name.c_str(), layer->feature_us * .5, choice.reason,
                        runtime->loaded_mask, choice.calibrated, choice.eligible, choice.unloaded,
                        choice.no_policy, choice.out_of_range, choice.error_budget, layer->residual,
                        layer->residual_us * .5, layer->transition_cost[p],
                        std::chrono::duration<double, std::micro>(first_kernel - first_dispatch).count(),
                        std::chrono::duration<double, std::micro>(last_kernel - first_dispatch).count(),
                        layer->residual_quant_us * .5, choice.cost, choice.impossible, choice.invalid_cost,
                        (layer->score_scan_us[0] + layer->score_scan_us[1]) * .5);
        }
    }
}

void append_ffn(ggml_context * ctx, ggml_tensor * input, ggml_tensor * up, ggml_tensor * gate,
                int layer, ggml_tensor * & up_output, ggml_tensor * & gate_output) {
    if (layer < 0 || layer >= max_layers || !runtime->layers[layer] ||
        input->ne[1] != 1 || input->ne[2] != 1 || input->ne[3] != 1) return;
    const auto & options = runtime->options;
    if (!up || !gate || input->type != GGML_TYPE_F32 || input->ne[0] != options.width || !ggml_is_contiguous(input))
        invalid("expected one contiguous F32 input and both Q4_K projections");
    try {
        if ((options.all_layers || options.stock_optimized) && (projection_tensor_name(layer, 0) != ggml_get_name(up) ||
                                   projection_tensor_name(layer, 1) != ggml_get_name(gate)))
            throw std::runtime_error("unexpected gate/up tensor identity in layer " + std::to_string(layer));
        deployment_matrix(*up, options.width, options.rows);
        deployment_matrix(*gate, options.width, options.rows);
    } catch (const std::runtime_error & error) {
        invalid(error.what());
    }
    auto * state = runtime->layers[layer].get();
    if (options.stock_optimized) {
        state->deployment[0] = up;
        state->deployment[1] = gate;
        ggml_tensor * input_args[] = {input};
        auto * prepared = ggml_custom_4d(ctx, GGML_TYPE_I32, 1, 1, 1, 1, input_args, 1, prepare, 1, state);
        ggml_tensor * args[] = {input, prepared};
        up_output = ggml_custom_4d(ctx, GGML_TYPE_F32, up->ne[1], 1, 1, 1, args, 2, project<0>, GGML_N_TASKS_MAX, state);
        gate_output = ggml_custom_4d(ctx, GGML_TYPE_F32, gate->ne[1], 1, 1, 1, args, 2, project<1>, GGML_N_TASKS_MAX, state);
        if (options.mode == Mode::probe || options.observe_error) {
            ggml_tensor * up_eval[] = {input, prepared, up_output};
            ggml_tensor * gate_eval[] = {input, prepared, gate_output};
            up_output = ggml_custom_4d(ctx, GGML_TYPE_F32, up->ne[1], 1, 1, 1, up_eval, 3, evaluate<0>, GGML_N_TASKS_MAX, state);
            gate_output = ggml_custom_4d(ctx, GGML_TYPE_F32, gate->ne[1], 1, 1, 1, gate_eval, 3, evaluate<1>, GGML_N_TASKS_MAX, state);
        }
        return;
    }
    ggml_tensor * input_args[] = {input, up, gate};
    auto * prepared = ggml_custom_4d(ctx, GGML_TYPE_I32, 1, 1, 1, 1, input_args, 3, prepare, 1, state);
    ggml_tensor * up_args[] = {up, input, prepared};
    ggml_tensor * gate_args[] = {gate, input, prepared};
    up_output = ggml_custom_4d(ctx, GGML_TYPE_F32, up->ne[1], 1, 1, 1, up_args, 3, project<0>, GGML_N_TASKS_MAX, state);
    gate_output = ggml_custom_4d(ctx, GGML_TYPE_F32, gate->ne[1], 1, 1, 1, gate_args, 3, project<1>, GGML_N_TASKS_MAX, state);
    if (options.mode == Mode::probe || options.observe_error) {
        ggml_tensor * up_eval[] = {up, input, prepared, up_output};
        ggml_tensor * gate_eval[] = {gate, input, prepared, gate_output};
        up_output = ggml_custom_4d(ctx, GGML_TYPE_F32, up->ne[1], 1, 1, 1, up_eval, 4, evaluate<0>, GGML_N_TASKS_MAX, state);
        gate_output = ggml_custom_4d(ctx, GGML_TYPE_F32, gate->ne[1], 1, 1, 1, gate_eval, 4, evaluate<1>, GGML_N_TASKS_MAX, state);
    }
}

void verify() {
    // Additional exhaustive kernel and graph checks are run by tests/test_llm_native.py.
    std::array<float, QK_K> x{};
    x[0] = -8; x[1] = 7; x[2] = 2.5f; x[3] = -2.5f;
    block_q8_K block{};
    block_q8_0 small{};
    pack_k(x.data(), &block, QK_K, 4);
    pack_q8_0_lanes(x.data(), &small, QK8_0);
    if (block.d != 1 || block.qs[0] != -8 || block.qs[1] != 7 || block.bsums[0] != -1 ||
        ggml_fp16_to_fp32(small.d) != 1 || small.qs[2] != 3 || small.qs[3] != -3)
        throw std::runtime_error("Incorrect A4 scale, lane or block sum");
    x[0] = -32; x[1] = 31;
    pack_k(x.data(), &block, QK_K, 6);
    if (block.d != 1 || block.qs[0] != -32 || block.qs[1] != 31 || block.bsums[0] != -1)
        throw std::runtime_error("Incorrect A6 scale, lane or block sum");
    x[0] = 1 + 1.0f / 256; x[1] = 1 + 3.0f / 256; x[2] = -x[1];
    Activations bank;
    bank.prepare(Layout::bf16, x.data(), QK_K, true);
    const auto * rounded = bank.floating(Layout::bf16, x.data());
    if (rounded[0] != 1 || rounded[1] != 1 + 1.0f / 64 || rounded[2] != -rounded[1])
        throw std::runtime_error("Incorrect BF16 rounding");

    std::array<float, QK_K> original{}, dequantized{}, scratch{};
    alignas(64) std::array<unsigned char, QK_K * sizeof(float)> storage{};
    for (int i = 0; i < QK_K; ++i) {
        original[i] = std::sin(i * .31f) + .001f * i;
        x[i] = std::cos(i * .19f) * (1 + i % 8);
    }
    for (const auto & p : ggml_precisions) {
        const auto type = weight_format(p.weight).type;
        const auto & traits = *ggml_get_type_traits(type);
        const auto layout = activation_layout(p);
        const auto stride = ggml_row_size(type, QK_K);
        Matrix weight{type, QK_K, 1, stride, original.data()};
        const float * w = original.data();
        if (type != GGML_TYPE_F32) {
            traits.from_float_ref(original.data(), storage.data(), QK_K);
            traits.to_float(storage.data(), dequantized.data(), QK_K);
            weight.data = storage.data();
            w = dequantized.data();
        }
        bank.prepare(layout, x.data(), QK_K, true);
        const auto * input = bank.floating(layout, x.data());
        double expected = 0;
        for (int i = 0; i < QK_K; ++i) expected += double(w[i]) * input[i];
        float actual = 0;
        if (integer_kernel(p)) {
            const auto dot = ggml_get_type_traits_cpu(type)->vec_dot;
            dot(QK_K, &actual, 0, weight.data, 0, bank.packed(layout), 0, 1);
        } else {
            actual = floating_dot(weight, traits.to_float, 0, input, scratch.data());
        }
        if (!std::isfinite(actual) || std::abs(actual - expected) > 3e-4 * std::max(1.0, std::abs(expected)))
            throw std::runtime_error("Kernel disagrees with scalar reference for " + std::string(p.name));
    }

    Policies policies{};
    std::vector<bool> available(ggml_precisions.size());
    available[0] = available[1] = available[2] = true;
    for (int p = 0; p < 3; ++p) {
        policies[p][0].samples = min_samples;
        policies[p][0].high = 5;
        policies[p][0].joint_intercept = p * .02;
        policies[p][0].cost_us = 5 - p;
    }
    const auto decision = [&](int hardware, double feature, double budget, int k,
                              int previous = -1, double penalty = 0) {
        if (hardware < 0 || hardware > 1) return fallback({}, hardware);
        const auto mask = eligibility(policies, available, hardware, budget);
        return select(policies, mask, hardware, feature, budget, k, 0, previous, penalty);
    };
    if (decision(0, 2, .05, 1).id != 2 || decision(0, 2, .03, 1).id != 1 ||
        !decision(-1, 2, .05, 1).fallback || !decision(2, 2, .05, 1).fallback ||
        !decision(1, 2, .05, 1).fallback || !decision(0, 6, .05, 1).fallback ||
        decision(0, 2, .05, 1, 0, 10).id != 0)
        throw std::runtime_error("Incorrect multi-precision budget, score, transition or fallback");
    available[2] = false;
    if (decision(0, 2, .05, 1).id != 1 || decision(0, 2, .05, 20).id != 0)
        throw std::runtime_error("Incorrect multi-precision availability or risk score");
    policies[1][0].joint_slope = -.01;
    policies[1][0].joint_intercept = .06;
    available[2] = true;
    policies[2][0].joint_slope = .01;
    const auto mask = eligibility(policies, available, 0, .02);
    if (mask.status.impossible != (Mask{1} << 2))
        throw std::runtime_error("Incorrect policy range rejection");
    if (!needs_feature(mask, {}) || needs_feature(eligibility(policies, available, 0, .001), {}))
        throw std::runtime_error("Incorrect descriptor eligibility");
    auto unpruned = mask;
    unpruned.viable |= mask.status.impossible;
    for (double feature : {0., 1., 4., 5., 6.}) {
        const auto filtered = select(policies, mask, 0, feature, .02, 5);
        const auto full = select(policies, unpruned, 0, feature, .02, 5);
        if (filtered.id != full.id || filtered.eligible != full.eligible || filtered.predicted != full.predicted)
            throw std::runtime_error("Eligibility mask changed the score decision");
    }
}

}  // namespace nm_llm::multi
