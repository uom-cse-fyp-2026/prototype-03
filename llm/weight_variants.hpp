#pragma once

#include "ggml.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

namespace nm_llm::multi {

constexpr int max_layers = 64;
constexpr int max_width = 4096;

enum class Weight { fp32, w8, w6, w4, w3, w2, parent, count };
constexpr std::size_t weight_count = static_cast<std::size_t>(Weight::count);

struct WeightFormat {
    const char * name;
    ggml_type type;
};

const WeightFormat & weight_format(Weight weight);
std::string projection_tensor_name(int layer, int projection);
void list_weight_layouts();

struct Matrix {
    ggml_type type = GGML_TYPE_COUNT;
    int64_t width = 0;
    int64_t rows = 0;
    std::size_t stride = 0;
    const void * data = nullptr;
    const ggml_fp16_t * tables = nullptr;  // SNU parent only, concatenated in W3..W8 order

    const void * row(int64_t index) const {
        return static_cast<const unsigned char *>(data) + index * stride;
    }
};

Matrix deployment_matrix(const ggml_tensor & tensor, int width, int rows);

class WeightRegistry {
public:
    bool load(const std::filesystem::path & directory, const std::string & identity, Weight weight,
              const std::vector<int> & layers, int width, int rows, std::size_t budget,
              std::size_t catalog_layers = 0);
    const Matrix & get(int layer, int projection, Weight weight) const;
    std::size_t bytes() const { return bytes_; }
    std::size_t bytes(Weight weight) const { return format_bytes_[static_cast<std::size_t>(weight)]; }

private:
    struct Entry {
        Matrix matrix;
        std::vector<unsigned char> storage;
        std::vector<ggml_fp16_t> tables;
    };
    using LayerWeights = std::array<std::array<Entry, 2>, max_layers>;
    std::array<LayerWeights, weight_count> entries_{};
    std::array<std::size_t, weight_count> format_bytes_{};
    std::size_t bytes_ = 0;
};

void pack_variants(const std::filesystem::path & source, const std::filesystem::path & directory,
                   const std::string & identity, const std::vector<int> & layers, int width, int rows,
                   bool include_w4 = false);

}  // namespace nm_llm::multi
