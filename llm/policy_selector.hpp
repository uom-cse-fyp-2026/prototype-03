#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

namespace nm_llm::multi::policy {
constexpr int max_precisions = 29;
constexpr int reference_id = 0;

struct Policy {
    int samples = 0;
    double low = 0, high = 0;
    double weight_slope = 0, weight_intercept = 0;
    double activation_slope = 0, activation_intercept = 0;
    double joint_slope = 0, joint_intercept = 0, margin = 0;
    double cost_us = 0, inspection_us = 0, prepare_us = 0, fallback_inspection_us = 0;

    double joint_upper(double feature) const {
        const double predicted = joint_slope * feature + joint_intercept;
        return std::isfinite(predicted) ? std::max(0.0, predicted) + margin : predicted;
    }
};
constexpr int min_samples = 16;
using Policies = std::array<std::array<Policy, 2>, max_precisions>;

using Mask = std::uint32_t;

struct Decision {
    int id = reference_id;
    double predicted = 0;
    bool fallback = true;
    const char * reason = "no_eligible_candidate";
    Mask calibrated = 0, eligible = 0;
    Mask unloaded = 0, no_policy = 0, out_of_range = 0, error_budget = 0;
    Mask impossible = 0, invalid_cost = 0;
    double cost = -1;
};
static_assert(max_precisions <= 32);

struct Eligibility {
    Decision status;
    Mask viable = 0;
};

inline Eligibility eligibility(const Policies & policies, const std::vector<bool> & available,
                        int hardware, double budget) {
    Eligibility result;
    auto & status = result.status;
    for (std::size_t i = 0; i < available.size(); ++i) {
        const Mask bit = Mask{1} << i;
        const auto & policy = policies[i][hardware];
        if (policy.samples >= min_samples) status.calibrated |= bit;
        if (!available[i]) { status.unloaded |= bit; continue; }
        if (policy.samples < min_samples) { status.no_policy |= bit; continue; }
        // max(0, affine(feature)) is monotone on the fitted interval. Use the
        // smaller endpoint evaluation, retaining uncertain/nonfinite cells for runtime checking.
        const auto low = policy.joint_upper(policy.low);
        const auto high = policy.joint_upper(policy.high);
        if (std::isfinite(low) && std::isfinite(high) && std::min(low, high) > budget) {
            status.impossible |= bit;
            continue;
        }
        result.viable |= bit;
    }
    return result;
}

inline bool needs_feature(const Eligibility & up, const Eligibility & gate) {
    return ((up.viable | gate.viable) & ~(Mask{1} << reference_id)) != 0;
}

// Shared by the interpreter and generated AOT selector. Do not enable fast-math:
// endpoint and boundary comparisons must agree with the original runtime.
inline void consider(const Policy & policy, int i, double feature, double budget, int k,
                     double inspection_us, int previous, double transition_us,
                     Decision & best, double & best_score) {
    const Mask bit = Mask{1} << i;
    if (!std::isfinite(feature) || feature < policy.low || feature > policy.high) {
        best.out_of_range |= bit;
        return;
    }
    const auto error = policy.joint_upper(feature);
    if (!std::isfinite(error) || error > budget) { best.error_budget |= bit; return; }
    const double cost = policy.cost_us + inspection_us +
        (previous >= 0 && i != previous ? transition_us : 0);
    if (!(cost > 0) || !std::isfinite(cost)) { best.invalid_cost |= bit; return; }
    const auto score = std::pow(1 - error, k) / cost;
    if (!std::isfinite(score)) { best.invalid_cost |= bit; return; }
    best.eligible |= bit;
    if (score > best_score) {
        best.id = i;
        best.predicted = error;
        best.cost = cost;
        best.fallback = false;
        best.reason = "none";
        best_score = score;
    }
}

inline Decision select(const Policies & policies, const Eligibility & candidates, int hardware, double feature,
                double budget, int k, double inspection_us = 0, int previous = -1,
                double transition_us = 0) {
    Decision best = candidates.status;
    double best_score = -1;
    Mask remaining = candidates.viable;
    while (remaining) {
        // Ascending registry order preserves the existing tie rule.
        const auto i = __builtin_ctz(remaining);
        remaining &= remaining - 1;
        consider(policies[i][hardware], static_cast<int>(i), feature, budget, k, inspection_us,
                 previous, transition_us, best, best_score);
    }
    return best;
}

inline Decision fallback(const Eligibility & candidates, int hardware) {
    Decision result = candidates.status;
    if (hardware < 0 || hardware > 1)
        result.reason = hardware == 2 ? "low_memory" : "hardware_unavailable";
    else if (candidates.viable)
        result.reason = "reference_only";
    return result;
}

} // namespace nm_llm::multi::policy
