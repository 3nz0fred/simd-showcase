#pragma once
// The demo shaders embedded at build time (see cmake/demo_shaders.cmake).
#include <cstddef>
#include <string>

namespace Demos::Shaders {

struct Blob { const void* data = nullptr; size_t size = 0; };
std::string Source(const char* program);                                             // HLSL, for D3DCompile
Blob Dxil(const char* program, const char* entry, const char* variant = "");         // SM 6.6; size 0 = not built

} // namespace Demos::Shaders
