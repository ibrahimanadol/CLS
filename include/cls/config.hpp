#pragma once

#include "cls/ngram.hpp"

#include <filesystem>

namespace cls {

struct TrainingConfig {
    std::filesystem::path dataset = "./TrainingSet";
    std::filesystem::path output = "./n0lanv3.cls";
    NGramTrainOptions training;
};

bool load_training_config(const std::filesystem::path& path, TrainingConfig* config,
                          std::string* error = nullptr);

} // namespace cls
