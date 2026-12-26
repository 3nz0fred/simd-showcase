#pragma once
// On-disk cache for compiled shaders (%LOCALAPPDATA%\SimdShowcase\shadercache\).
// Every entry is keyed by a 64-bit FNV-1a hash of everything that influences
// the output (source, compiler flags, driver / device identity, app version),
// and carries its own size + payload hash, so a corrupt or truncated file is
// ignored and the shader is simply compiled again. Thread-safe.
#include <windows.h>
#include <d3dcommon.h>
#include <cstdint>
#include <initializer_list>
#include <string>
#include <string_view>
#include <vector>

namespace ShaderCache {

void LoadPreferences(bool forceOff);
bool ForcedOff();
unsigned DisabledMask();
void SetDisabledMask(unsigned mask);
void SetEnabled(bool on);
bool Enabled();
// Per-backend toggles ("d3d", "vk", "gl", "cl", "cuda", "hip"). Unknown kinds default to Enabled().
void SetKindEnabled(const char* kind, bool on);
bool KindEnabled(const char* kind);
std::wstring Directory();

uint64_t Hash64(const void* data, size_t bytes, uint64_t seed = 14695981039346656037ull);   // FNV-1a
inline uint64_t Hash64(std::string_view s, uint64_t seed = 14695981039346656037ull) { return Hash64(s.data(), s.size(), seed); }

// 16 hex digits of the hash of all parts plus the app version.
std::string MakeKey(std::initializer_list<std::string_view> parts);

// kind = short prefix ("d3d", "vk", "gl", "cl", "cuda", "hip"). Load fails on any mismatch.
bool Load(const char* kind, const std::string& key, std::vector<uint8_t>& out);
void Store(const char* kind, const std::string& key, const void* data, size_t bytes);

void Remove(const char* kind, const std::string& key);   // drop an entry the consumer found unusable

// Per-thread counters: how many cache lookups hit / missed on the calling thread.
// The startup workers read these after a backend finishes creating itself.
struct Counters { int hits = 0; int misses = 0; };
Counters& ThreadCounters();

// Process-wide atomic cache telemetry (across all threads).
struct Stats {
    uint64_t hits = 0;
    uint64_t misses = 0;
    uint64_t stores = 0;
    uint64_t bypassed = 0;
};
Stats GlobalStats();
Stats KindStats(const char* kind);
void ResetStats();

// Drop-in for D3DCompile with the disk cache in front. `err` only gets a log on a real compile.
HRESULT CompileHlsl(const char* src, size_t len, const char* name, const char* entry, const char* profile,
                    UINT flags, ID3DBlob** code, ID3DBlob** err);

} // namespace ShaderCache
