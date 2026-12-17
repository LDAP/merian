#pragma once

#include <string>
#include <string_view>

namespace merian {

inline constexpr const char* OIDN_INPUT = "input";
inline constexpr const char* OIDN_OUTPUT = "output";

// Builds the ONNX model of the U-Net that the weights of Open Image Denoise (TZA) belong to: one
// half precision input OIDN_INPUT with the noisy image and the features, one output OIDN_OUTPUT.
//
// Throws std::runtime_error.
std::string oidn_weights_to_onnx(const std::string_view tza);

} // namespace merian
