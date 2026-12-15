#pragma once

#include <string>
#include <string_view>

namespace merian {

// Builds the ONNX model of the U-Net that the weights of Open Image Denoise (TZA) belong to: one
// half precision input "input" with the noisy image and the features, one output "output".
//
// Throws std::runtime_error.
std::string oidn_weights_to_onnx(const std::string_view tza);

} // namespace merian
