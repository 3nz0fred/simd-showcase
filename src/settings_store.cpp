#include "settings_store.h"

#include <windows.h>
#include <shlobj.h>
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <vector>

#include "app_paths.h"

namespace fs = std::filesystem;

namespace SettingsStore {
namespace {

std::wstring Utf8ToWide(const char* utf8)
{
    if (!utf8 || !*utf8) return {};
    const int n = MultiByteToWideChar(CP_UTF8, 0, utf8, -1, nullptr, 0);
    if (n <= 1) return {};
    std::wstring out((size_t)n - 1, L'\0');
    MultiByteToWideChar(CP_UTF8, 0, utf8, -1, out.data(), n);
    return out;
}

std::string TrimCr(std::string s)
{
    while (!s.empty() && (s.back() == '\r' || s.back() == '\n')) s.pop_back();
    return s;
}

// Extracts the sub-section name for [SimdShowcase][<Sub>] or bare [<Sub>].
std::string NormalizeSection(const std::string& header)
{
    if (header == "[SimdShowcase][Cards]" || header == "[Cards]") return "Cards";
    if (header == "[SimdShowcase][Settings]" || header == "[Settings]") return "Settings";
    if (header == "[SimdShowcase][UI]" || header == "[UI]") return "UI";
    if (header == "[HdrOutput][Settings]") return "HdrOutput";
    return {};
}

bool IsManagedSectionHeader(const std::string& line)
{
    return line == "[SimdShowcase][Cards]" ||
           line == "[SimdShowcase][Settings]" ||
           line == "[SimdShowcase][UI]";
}

bool WriteAllAtomic(const std::wstring& path, const std::string& bytes)
{
    if (path.empty()) return false;
    const fs::path dst(path);
    if (dst.has_parent_path()) {
        std::error_code ec;
        fs::create_directories(dst.parent_path(), ec);
    }

    const std::wstring tmp = path + L".tmp";
    HANDLE h = CreateFileW(tmp.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS,
                           FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h == INVALID_HANDLE_VALUE) return false;

    size_t writtenTotal = 0;
    bool ok = true;
    while (writtenTotal < bytes.size()) {
        const DWORD chunk = (DWORD)std::min<size_t>(bytes.size() - writtenTotal, 1u << 20);
        DWORD written = 0;
        if (!WriteFile(h, bytes.data() + writtenTotal, chunk, &written, nullptr) || written != chunk) {
            ok = false;
            break;
        }
        writtenTotal += written;
    }
    if (ok) ok = FlushFileBuffers(h) != 0;
    CloseHandle(h);

    if (!ok) {
        DeleteFileW(tmp.c_str());
        return false;
    }
    if (!MoveFileExW(tmp.c_str(), path.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
        DeleteFileW(tmp.c_str());
        return false;
    }
    return true;
}

} // namespace

std::wstring DefaultIniPath()
{
    std::wstring p = Utf8ToWide(AppPaths::IniPathUtf8());
    if (!p.empty()) return p;
    const std::wstring& cfg = AppPaths::ConfigDir();
    if (cfg.empty()) return L"simd_showcase_v2.ini";
    if (cfg.back() == L'\\' || cfg.back() == L'/') return cfg + L"simd_showcase_v2.ini";
    return cfg + L"\\simd_showcase_v2.ini";
}

std::wstring StandaloneIniPath()
{
    const std::wstring& cfg = AppPaths::ConfigDir();
    if (cfg.empty()) return L"settings.ini";
    if (cfg.back() == L'\\' || cfg.back() == L'/') return cfg + L"settings.ini";
    return cfg + L"\\settings.ini";
}

void ResetDefaults(SettingsData& out)
{
    out = SettingsData{};
}

bool ParseLine(const std::string& section, const std::string& line, SettingsData& data)
{
    if (line.empty() || line[0] == ';' || line[0] == '#') return false;
    int v = 0;
    unsigned u = 0;
    float f = 0.0f;
    if (section == "Cards") {
        if (sscanf_s(line.c_str(), "GpuDie=%d", &v) == 1) { data.gpuDie = (v != 0); return true; }
    } else if (section == "Settings" || section == "HdrOutput") {
        if (sscanf_s(line.c_str(), "VSync=%d", &v) == 1) { data.vsync = (v != 0); return true; }
        if (sscanf_s(line.c_str(), "FpsCap=%d", &v) == 1) { data.fpsCap = std::clamp(v, 0, 1000); return true; }
        if (sscanf_s(line.c_str(), "Priority=%d", &v) == 1) { data.priority = std::clamp(v, 0, 2); return true; }
        if (sscanf_s(line.c_str(), "HiResTimer=%d", &v) == 1) { data.hiResTimer = (v != 0); return true; }
        if (sscanf_s(line.c_str(), "ShowCacheHud=%d", &v) == 1) { data.showCacheHud = (v != 0); return true; }
        if (sscanf_s(line.c_str(), "CheckUpdates=%d", &v) == 1) { data.checkUpdates = (v != 0); return true; }
        if (sscanf_s(line.c_str(), "UpdateChannel=%d", &v) == 1) { data.updateChannel = std::clamp(v, 0, 1); return true; }
        if (sscanf_s(line.c_str(), "ShaderCacheDisabled=%u", &u) == 1) { data.shaderCacheDisabledMask = u; return true; }
        if (sscanf_s(line.c_str(), "DisplayMode=%d", &v) == 1 || sscanf_s(line.c_str(), "display_mode=%d", &v) == 1) { data.display_mode = std::clamp(v, 0, 2); return true; }
        if (sscanf_s(line.c_str(), "HdrEnabled=%d", &v) == 1 || sscanf_s(line.c_str(), "hdr_enabled=%d", &v) == 1) { data.hdr_enabled = (v != 0); return true; }
        if (sscanf_s(line.c_str(), "HdrPeakNits=%f", &f) == 1 || sscanf_s(line.c_str(), "hdr_peak_nits=%f", &f) == 1) { data.hdr_peak_nits = std::clamp(f, 200.0f, 2000.0f); return true; }
        if (sscanf_s(line.c_str(), "HdrPaperWhiteNits=%f", &f) == 1 || sscanf_s(line.c_str(), "hdr_paper_white_nits=%f", &f) == 1) { data.hdr_paper_white_nits = std::clamp(f, 80.0f, 400.0f); return true; }
        if (sscanf_s(line.c_str(), "HdrHighlightBoost=%f", &f) == 1 || sscanf_s(line.c_str(), "hdr_highlight_boost=%f", &f) == 1) { data.hdr_highlight_boost = std::clamp(f, 1.0f, 2.5f); return true; }
    } else if (section == "UI") {
        if (sscanf_s(line.c_str(), "Inspector=%d", &v) == 1) { data.inspectorOpen = (v != 0); return true; }
        if (sscanf_s(line.c_str(), "Tab=%d", &v) == 1) { data.pane = std::clamp(v, 1, 3); return true; }
        if (sscanf_s(line.c_str(), "Throughput=%d", &v) == 1) { data.statsOpen = (v != 0); return true; }
        if (sscanf_s(line.c_str(), "PinWall=%d", &v) == 1) { data.pinWall = (v != 0); return true; }
    }
    return false;
}

std::string Serialize(const SettingsData& data, const char* typeName)
{
    const char* name = (typeName && *typeName) ? typeName : "SimdShowcase";
    char buf[1536];
    std::snprintf(
        buf, sizeof(buf),
        "[%s][Cards]\nGpuDie=%d\n\n"
        "[%s][Settings]\nVSync=%d\nFpsCap=%d\nPriority=%d\nHiResTimer=%d\nCheckUpdates=%d\nUpdateChannel=%d\nShowCacheHud=%d\nShaderCacheDisabled=%u\n"
        "DisplayMode=%d\nHdrEnabled=%d\nHdrPeakNits=%.1f\nHdrPaperWhiteNits=%.1f\nHdrHighlightBoost=%.2f\n\n"
        "[%s][UI]\nInspector=%d\nTab=%d\nThroughput=%d\nPinWall=%d\n\n",
        name, data.gpuDie ? 1 : 0,
        name, data.vsync ? 1 : 0, data.fpsCap, data.priority, data.hiResTimer ? 1 : 0,
        data.checkUpdates ? 1 : 0, data.updateChannel, data.showCacheHud ? 1 : 0, data.shaderCacheDisabledMask,
        std::clamp(data.display_mode, 0, 2),
        data.hdr_enabled ? 1 : 0,
        std::clamp(data.hdr_peak_nits, 200.0f, 2000.0f),
        std::clamp(data.hdr_paper_white_nits, 80.0f, 400.0f),
        std::clamp(data.hdr_highlight_boost, 1.0f, 2.5f),
        name, data.inspectorOpen ? 1 : 0, std::clamp(data.pane, 1, 3),
        data.statsOpen ? 1 : 0, data.pinWall ? 1 : 0);
    return std::string(buf);
}

bool LoadFromFile(const std::wstring& path, SettingsData& out)
{
    ResetDefaults(out);
    const std::wstring target = path.empty() ? DefaultIniPath() : path;
    std::ifstream in(fs::path(target), std::ios::binary);
    if (!in.is_open()) return false;

    std::string section;
    std::string line;
    while (std::getline(in, line)) {
        line = TrimCr(std::move(line));
        if (line.empty()) continue;
        if (line.front() == '[' && line.back() == ']') {
            section = NormalizeSection(line);
            continue;
        }
        if (!section.empty()) ParseLine(section, line, out);
    }
    return true;
}

bool SaveToFileAtomic(const std::wstring& path, const SettingsData& data, bool preserveOtherSections)
{
    const std::wstring target = path.empty() ? DefaultIniPath() : path;
    const std::string serialized = Serialize(data, "SimdShowcase");

    if (!preserveOtherSections) {
        return WriteAllAtomic(target, serialized);
    }

    std::string preserved;
    std::ifstream in(fs::path(target), std::ios::binary);
    if (in.is_open()) {
        std::string line;
        bool skipping = false;
        while (std::getline(in, line)) {
            const std::string clean = TrimCr(line);
            if (!clean.empty() && clean.front() == '[' && clean.back() == ']') {
                skipping = IsManagedSectionHeader(clean);
            }
            if (!skipping) {
                preserved += clean;
                preserved += "\n";
            }
        }
        while (!preserved.empty() && preserved.back() == '\n') preserved.pop_back();
        if (!preserved.empty()) preserved += "\n\n";
    }

    return WriteAllAtomic(target, preserved + serialized);
}

} // namespace SettingsStore
