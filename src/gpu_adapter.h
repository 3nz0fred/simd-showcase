#pragma once
#include <cstdint>
#include <string>

struct ID3D11Device;

struct GpuAdapterTarget {
    bool valid = false;
    uint8_t luid[8] = {};   // DXGI LUID bytes: LowPart (4B) + HighPart (4B)
    uint32_t vendorId = 0;
    uint32_t deviceId = 0;
    std::string name;       // UTF-8 adapter description
};

namespace GpuAdapter {

// Captures the DXGI adapter LUID, vendor/device IDs, and UTF-8 name from the
// active D3D11 device so compute backends target the same physical GPU.
void SetFromD3D11(ID3D11Device* dev);

// Returns a thread-safe snapshot of the currently selected adapter target.
GpuAdapterTarget Get();

// Returns true when two 8-byte LUIDs match and are non-zero.
bool MatchesLuid(const uint8_t a[8], const uint8_t b[8]);

// Case-insensitive normalized substring match for OpenCL/HIP name fallback.
bool NameMatches(const std::string& candidate, const std::string& target);

}   // namespace GpuAdapter
