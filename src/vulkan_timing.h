#pragma once
#include <cmath>
#include <cstdint>

// Queue timestamps are unsigned counters with only the low "bits" bits valid.
// A zero result requests host timing, never a synthetic GPU benchmark sample.
inline double VulkanTimestampMs(uint32_t bits, float periodNs, uint64_t start, uint64_t end)
{
    if (!bits || bits > 64 || !std::isfinite(periodNs) || periodNs <= 0) return 0;
    const uint64_t mask = UINT64_MAX >> (64 - bits);
    return double((end - start) & mask) * double(periodNs) * 1e-6;
}
