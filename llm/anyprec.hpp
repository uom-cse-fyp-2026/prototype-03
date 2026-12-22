#pragma once

#include "weight_variants.hpp"

#include <algorithm>
#include <array>

namespace nm_llm::multi {

// Adapted from anyprec-cpu/native/packed_linear.cpp at 5272c360f719e9b870ba409b2a50e93e840db596.
// GGML partitions rows across workers. Decode only the selected prefix, directly
// into the dot product, so a precision change needs no allocation or repacking.
inline float anyprec_dot(const Matrix & parent, int bits, int64_t row, const float * x) {
    static constexpr auto spread = [] {
        std::array<uint64_t, 256> table{};
        for (unsigned byte = 0; byte < 256; ++byte)
            for (unsigned lane = 0; lane < 8; ++lane)
                table[byte] |= uint64_t((byte >> (7 - lane)) & 1u) << (8 * lane);
        return table;
    }();
    const auto * codes = static_cast<const uint8_t *>(parent.row(row));
    const auto plane_stride = parent.stride * parent.rows;
    const int count = 1 << bits;
    const auto * lut = parent.tables + (count - 8) * parent.rows + count * row;
    float table[256];
    ggml_fp16_to_fp32_row(lut, table, count);
    float sum = 0;
    for (std::size_t base = 0; base < parent.stride; base += 128) {
        const auto lanes = std::min<std::size_t>(32, (parent.stride - base) / 4);
        for (unsigned part = 0; part < 4; ++part) {
            for (std::size_t lane = 0; lane < lanes; ++lane) {
                const auto offset = base + 4 * lane + (3 - part);
                uint64_t ids = 0;
                for (int plane = 0; plane < bits; ++plane)
                    ids = (ids << 1) | spread[codes[offset + plane * plane_stride]];
                const auto col = 8 * (base + part * lanes + lane);
                for (unsigned j = 0; j < 8; ++j, ids >>= 8)
                    sum += x[col + j] * table[ids & 255];
            }
        }
    }
    return sum;
}

}  // namespace nm_llm::multi
