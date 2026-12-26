#include "shader_cache.h"

#include <d3dcompiler.h>
#include <shlobj.h>
#include <atomic>
#include <filesystem>
#include <fstream>
#include <cstdio>
#include <cstring>

#include "app_paths.h"
#include "version.h"

namespace ShaderCache {
namespace {

std::atomic<bool> g_enabled{ true };
bool g_forceOff = false;  // fixed before startup threads launch
constexpr const char* kKinds[] = { "d3d", "vk", "gl", "cl", "cuda", "hip" };
constexpr size_t kKindCount = sizeof(kKinds) / sizeof(kKinds[0]);
std::atomic<bool> g_kindEnabled[kKindCount] = { true, true, true, true, true, true };

struct AtomicStats {
    std::atomic<uint64_t> hits{0};
    std::atomic<uint64_t> misses{0};
    std::atomic<uint64_t> stores{0};
    std::atomic<uint64_t> bypassed{0};
};
AtomicStats g_globalStats;
AtomicStats g_kindStats[kKindCount];

int KindIndex(const char* kind)
{
    if (!kind) return -1;
    if (!std::strcmp(kind, "pso12") || !std::strcmp(kind, "d3d12lib")) kind = "d3d";
    for (size_t i = 0; i < kKindCount; ++i) {
        if (std::strcmp(kind, kKinds[i]) == 0) return (int)i;
    }
    return -1;
}

Stats ReadStats(const AtomicStats& s)
{
    return {
        s.hits.load(std::memory_order_relaxed),
        s.misses.load(std::memory_order_relaxed),
        s.stores.load(std::memory_order_relaxed),
        s.bypassed.load(std::memory_order_relaxed)
    };
}

void Bump(std::atomic<uint64_t> AtomicStats::* field, const char* kind)
{
    (g_globalStats.*field).fetch_add(1, std::memory_order_relaxed);
    const int idx = KindIndex(kind);
    if (idx >= 0) (g_kindStats[idx].*field).fetch_add(1, std::memory_order_relaxed);
}

constexpr uint32_t kMagic = 0x31435353;   // "SSC1"

struct Header { uint32_t magic; uint32_t version; uint64_t size; uint64_t hash; };

const std::wstring& Dir()
{
    static const std::wstring dir = [] {
        std::wstring d = AppPaths::DataRoot();
        if (d.empty()) return d;
        d += L"\\shadercache";
        CreateDirectoryW(d.c_str(), nullptr);
        return d;
    }();
    return dir;
}

bool IsSafeToken(const char* s)
{
    if (!s || !*s) return false;
    for (const unsigned char* p = reinterpret_cast<const unsigned char*>(s); *p; ++p) {
        const unsigned char c = *p;
        if (!((c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '_' || c == '-'))
            return false;
    }
    return true;
}

std::wstring PathFor(const char* kind, const std::string& key)
{
    if (!IsSafeToken(kind) || !IsSafeToken(key.c_str())) return {};
    const std::wstring& dir = Dir();
    if (dir.empty()) return {};
    std::wstring out = dir;
    out.push_back(L'\\');
    for (const unsigned char* p = reinterpret_cast<const unsigned char*>(kind); *p; ++p) out.push_back((wchar_t)*p);
    out.push_back(L'-');
    for (char c : key) out.push_back((wchar_t)(unsigned char)c);
    out += L".bin";
    return out;
}

} // namespace

void SetEnabled(bool on) { g_enabled = on; }
bool Enabled() { return !g_forceOff && g_enabled.load(); }
bool ForcedOff() { return g_forceOff; }

// Bit 0 is the saved master preference. Bits 1..6 follow kKinds, independent
// of the master and the temporary --nocache override.
unsigned DisabledMask()
{
    unsigned mask = g_enabled.load() ? 0u : 1u;
    for (size_t i = 0; i < kKindCount; ++i)
        if (!g_kindEnabled[i].load()) mask |= 2u << i;
    return mask;
}

void SetDisabledMask(unsigned mask)
{
    SetEnabled(!(mask & 1u));
    for (size_t i = 0; i < kKindCount; ++i)
        g_kindEnabled[i].store(!(mask & (2u << i)));
}

void LoadPreferences(bool forceOff)
{
    g_forceOff = forceOff;
    // ImGui loads the rest of the ini after shader compilation has begun.
    const char* path = AppPaths::IniPathUtf8();
    if (!path) return;
    std::ifstream file{std::filesystem::path{std::u8string(reinterpret_cast<const char8_t*>(path))}};
    bool settings = false;
    for (std::string line; std::getline(file, line); ) {
        if (line.starts_with("[")) settings = line == "[SimdShowcase][Settings]";
        unsigned mask;
        if (settings && sscanf_s(line.c_str(), "ShaderCacheDisabled=%u", &mask) == 1) {
            SetDisabledMask(mask);
            break;
        }
    }
}

void SetKindEnabled(const char* kind, bool on)
{
    const int idx = KindIndex(kind);
    if (idx >= 0) g_kindEnabled[idx].store(on);
}

bool KindEnabled(const char* kind)
{
    if (!Enabled()) return false;
    const int idx = KindIndex(kind);
    return idx >= 0 ? g_kindEnabled[idx].load() : true;
}

std::wstring Directory() { return Dir(); }

uint64_t Hash64(const void* data, size_t bytes, uint64_t h)
{
    const uint8_t* p = (const uint8_t*)data;
    for (size_t i = 0; i < bytes; ++i) { h ^= p[i]; h *= 1099511628211ull; }
    return h;
}

std::string MakeKey(std::initializer_list<std::string_view> parts)
{
    uint64_t h = Hash64(std::string_view(SIMD_SHOWCASE_VERSION));
    for (std::string_view s : parts) {
        const uint64_t n = s.size();
        h = Hash64(&n, sizeof(n), h);   // length-prefix so ("ab","c") != ("a","bc")
        h = Hash64(s, h);
    }
    char buf[20];
    std::snprintf(buf, sizeof(buf), "%016llx", (unsigned long long)h);
    return buf;
}

Counters& ThreadCounters() { thread_local Counters c; return c; }

Stats GlobalStats() { return ReadStats(g_globalStats); }

Stats KindStats(const char* kind)
{
    const int idx = KindIndex(kind);
    return idx >= 0 ? ReadStats(g_kindStats[idx]) : Stats{};
}

void ResetStats()
{
    auto zero = [](AtomicStats& s) {
        s.hits.store(0, std::memory_order_relaxed);
        s.misses.store(0, std::memory_order_relaxed);
        s.stores.store(0, std::memory_order_relaxed);
        s.bypassed.store(0, std::memory_order_relaxed);
    };
    zero(g_globalStats);
    for (auto& ks : g_kindStats) zero(ks);
}

bool Load(const char* kind, const std::string& key, std::vector<uint8_t>& out)
{
    if (!KindEnabled(kind)) {
        Bump(&AtomicStats::bypassed, kind);
        return false;
    }
    const std::wstring path = PathFor(kind, key);
    if (path.empty()) return false;
    bool ok = false;
    HANDLE f = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                           nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (f != INVALID_HANDLE_VALUE) {
        LARGE_INTEGER sz = {};
        Header h = {};
        DWORD got = 0;
        if (GetFileSizeEx(f, &sz) && sz.QuadPart >= (LONGLONG)sizeof(h) && sz.QuadPart < (1LL << 31) &&
            ReadFile(f, &h, sizeof(h), &got, nullptr) && got == sizeof(h) &&
            h.magic == kMagic && h.version == 1 && h.size == (uint64_t)sz.QuadPart - sizeof(h)) {
            std::vector<uint8_t> data((size_t)h.size);
            if ((data.empty() || (ReadFile(f, data.data(), (DWORD)data.size(), &got, nullptr) && got == data.size())) &&
                Hash64(data.data(), data.size()) == h.hash) {
                out = std::move(data);
                ok = true;
            }
        }
        CloseHandle(f);
    }
    Counters& c = ThreadCounters();
    (ok ? c.hits : c.misses)++;
    Bump(ok ? &AtomicStats::hits : &AtomicStats::misses, kind);
    return ok;
}

void Store(const char* kind, const std::string& key, const void* data, size_t bytes)
{
    if (!KindEnabled(kind) || !data || !bytes || bytes >= (1ULL << 31)) return;
    const std::wstring path = PathFor(kind, key);
    if (path.empty()) return;
    const std::wstring tmp = path + L"." + std::to_wstring(GetCurrentThreadId()) + L".tmp";
    HANDLE f = CreateFileW(tmp.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (f == INVALID_HANDLE_VALUE && GetLastError() == ERROR_PATH_NOT_FOUND) {
        const std::wstring& dir = Dir();
        const size_t slash = dir.find_last_of(L'\\');
        if (slash != std::wstring::npos) CreateDirectoryW(dir.substr(0, slash).c_str(), nullptr);
        CreateDirectoryW(dir.c_str(), nullptr);
        f = CreateFileW(tmp.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
    }
    if (f == INVALID_HANDLE_VALUE) return;
    Header h = { kMagic, 1, bytes, Hash64(data, bytes) };
    DWORD w1 = 0, w2 = 0;
    const bool ok = WriteFile(f, &h, sizeof(h), &w1, nullptr) && w1 == sizeof(h) &&
                    WriteFile(f, data, (DWORD)bytes, &w2, nullptr) && w2 == (DWORD)bytes;
    CloseHandle(f);
    // Write-then-rename so a crash or a second instance never leaves a half-written entry.
    const bool stored = ok && MoveFileExW(tmp.c_str(), path.c_str(), MOVEFILE_REPLACE_EXISTING);
    if (!stored) DeleteFileW(tmp.c_str());
    else Bump(&AtomicStats::stores, kind);
}

void Remove(const char* kind, const std::string& key)
{
    const std::wstring path = PathFor(kind, key);
    if (path.empty()) return;
    DeleteFileW(path.c_str());
}

HRESULT CompileHlsl(const char* src, size_t len, const char* name, const char* entry, const char* profile,
                    UINT flags, ID3DBlob** code, ID3DBlob** err)
{
    std::string key;
    if (KindEnabled("d3d")) {
        const std::string fl = std::to_string(flags);
        key = MakeKey({ std::string_view(src ? src : "", src ? len : 0),
                        name ? name : "", entry ? entry : "", profile ? profile : "", fl });
        std::vector<uint8_t> blob;
        if (Load("d3d", key, blob) && !blob.empty() && SUCCEEDED(D3DCreateBlob(blob.size(), code))) {
            std::memcpy((*code)->GetBufferPointer(), blob.data(), blob.size());
            if (err) *err = nullptr;
            return S_OK;
        }
    } else {
        Bump(&AtomicStats::bypassed, "d3d");
    }
    const HRESULT hr = D3DCompile(src, len, name, nullptr, nullptr, entry, profile, flags, 0, code, err);
    if (SUCCEEDED(hr) && code && *code && !key.empty()) Store("d3d", key, (*code)->GetBufferPointer(), (*code)->GetBufferSize());
    return hr;
}

} // namespace ShaderCache
