#include "gpu_adapter.h"

#include <d3d11.h>
#include <dxgi.h>
#include <cctype>
#include <cstring>
#include <mutex>
#include <utility>

namespace {

std::mutex g_mutex;
GpuAdapterTarget g_target;

std::string NormalizeName(const std::string& s)
{
    std::string out;
    out.reserve(s.size());
    auto eqFold = [](char a, char b) {
        return std::tolower(static_cast<unsigned char>(a)) == std::tolower(static_cast<unsigned char>(b));
    };
    bool prevSpace = true;
    for (size_t i = 0; i < s.size();) {
        // Strip common trademark markers "(R)" and "(TM)" so driver name variants match.
        if (i + 3 <= s.size() && s[i] == '(' && eqFold(s[i + 1], 'r') && s[i + 2] == ')') {
            i += 3;
            continue;
        }
        if (i + 4 <= s.size() && s[i] == '(' && eqFold(s[i + 1], 't') && eqFold(s[i + 2], 'm') && s[i + 3] == ')') {
            i += 4;
            continue;
        }
        const unsigned char c = static_cast<unsigned char>(s[i]);
        if (std::isspace(c)) {
            if (!prevSpace) {
                out.push_back(' ');
                prevSpace = true;
            }
        } else {
            out.push_back(static_cast<char>(std::tolower(c)));
            prevSpace = false;
        }
        ++i;
    }
    while (!out.empty() && out.back() == ' ') out.pop_back();
    return out;
}

}   // namespace

namespace GpuAdapter {

void SetFromD3D11(ID3D11Device* dev)
{
    if (!dev) {
        std::lock_guard<std::mutex> lock(g_mutex);
        g_target = {};
        return;
    }

    IDXGIDevice* dxgiDev = nullptr;
    if (FAILED(dev->QueryInterface(__uuidof(IDXGIDevice), reinterpret_cast<void**>(&dxgiDev))) || !dxgiDev) {
        return;
    }

    IDXGIAdapter* adapter = nullptr;
    const HRESULT hrAdapter = dxgiDev->GetAdapter(&adapter);
    dxgiDev->Release();
    if (FAILED(hrAdapter) || !adapter) {
        return;
    }

    DXGI_ADAPTER_DESC desc = {};
    const HRESULT hrDesc = adapter->GetDesc(&desc);
    adapter->Release();
    if (FAILED(hrDesc)) {
        return;
    }

    static_assert(sizeof(desc.AdapterLuid) == 8, "Unexpected LUID size");
    GpuAdapterTarget target;
    target.valid = true;
    std::memcpy(target.luid, &desc.AdapterLuid, 8);
    target.vendorId = desc.VendorId;
    target.deviceId = desc.DeviceId;

    const int needed = WideCharToMultiByte(CP_UTF8, 0, desc.Description, -1, nullptr, 0, nullptr, nullptr);
    if (needed > 1) {
        target.name.resize(static_cast<size_t>(needed));
        WideCharToMultiByte(CP_UTF8, 0, desc.Description, -1, target.name.data(), needed, nullptr, nullptr);
        while (!target.name.empty() && target.name.back() == '\0') target.name.pop_back();
    }

    std::lock_guard<std::mutex> lock(g_mutex);
    g_target = std::move(target);
}

GpuAdapterTarget Get()
{
    std::lock_guard<std::mutex> lock(g_mutex);
    return g_target;
}

bool MatchesLuid(const uint8_t a[8], const uint8_t b[8])
{
    if (!a || !b) return false;
    bool anyNonZero = false;
    for (int i = 0; i < 8; ++i) {
        if (a[i] != b[i]) return false;
        if (a[i] != 0) anyNonZero = true;
    }
    return anyNonZero;
}

bool NameMatches(const std::string& candidate, const std::string& target)
{
    const std::string normCand = NormalizeName(candidate);
    const std::string normTarget = NormalizeName(target);
    if (normCand.empty() || normTarget.empty()) return false;
    return normCand.find(normTarget) != std::string::npos ||
           normTarget.find(normCand) != std::string::npos;
}

}   // namespace GpuAdapter
