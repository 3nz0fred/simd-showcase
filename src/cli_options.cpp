#include "cli_options.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <cwchar>
#include <cstdlib>

#include "glass_ui.h"

namespace {

int CountSigDigits(const std::string& s)
{
    int digits = 0;
    bool started = false;
    for (unsigned char c : s) {
        if (c == 'e' || c == 'E') break;
        if (c == '+' || c == '-' || c == '.') continue;
        if (c < '0' || c > '9') break;
        if (c != '0' || started) { started = true; ++digits; }
    }
    return digits;
}

std::wstring ExtractValue(const std::wstring& s, const wchar_t* key)
{
    const size_t at = s.find(key);
    if (at == std::wstring::npos) return {};
    const size_t from = at + std::wcslen(key);
    const size_t end = s.find(L' ', from);
    return end == std::wstring::npos ? s.substr(from) : s.substr(from, end - from);
}

bool HasFlag(const std::wstring& s, const wchar_t* flag)
{
    const size_t len = std::wcslen(flag);
    for (size_t p = s.find(flag); p != std::wstring::npos; p = s.find(flag, p + 1)) {
        const bool leftOk = (p == 0 || s[p - 1] == L' ' || s[p - 1] == L'\t' || s[p - 1] == L'"');
        const size_t e = p + len;
        const bool rightOk = (e >= s.size() || s[e] == L' ' || s[e] == L'\t' || s[e] == L'"');
        if (leftOk && rightOk) return true;
    }
    return false;
}

std::string WideToAscii(const std::wstring& w)
{
    std::string out;
    out.reserve(w.size());
    for (wchar_t ch : w) out += static_cast<char>(ch);
    return out;
}

bool ParseBigViewArg(const std::wstring& cmd, BigReal& outCx, BigReal& outCy, BigReal& outSpan, bool& outWantBig)
{
    const size_t p = cmd.find(L"--view=");
    if (p == std::wstring::npos) return false;
    std::string raw;
    for (size_t i = p + 7; i < cmd.size() && cmd[i] != L' ' && cmd[i] != L'"'; ++i) raw += static_cast<char>(cmd[i]);
    const size_t c1 = raw.find(',');
    const size_t c2 = c1 == std::string::npos ? std::string::npos : raw.find(',', c1 + 1);
    if (c1 == std::string::npos || c2 == std::string::npos || raw.find(',', c2 + 1) != std::string::npos) return false;
    const std::string sx = raw.substr(0, c1);
    const std::string sy = raw.substr(c1 + 1, c2 - c1 - 1);
    const std::string ss = raw.substr(c2 + 1);
    if (sx.empty() || sy.empty() || ss.empty()) return false;
    const BigReal bx = BigReal::FromString(sx);
    const BigReal by = BigReal::FromString(sy);
    BigReal bs = BigReal::FromString(ss);
    if (bs <= BigReal::FromDouble(0.0) || !std::isfinite(bx.ToDouble()) || !std::isfinite(by.ToDouble())) return false;
    const BigReal minSpan = BigReal::FromString("1e-65");
    const BigReal maxSpan = BigReal::FromDouble(8.0);
    if (bs < minSpan) bs = minSpan;
    if (bs > maxSpan) bs = maxSpan;
    outCx = bx;
    outCy = by;
    outSpan = bs;
    outWantBig = (bs < BigReal::FromString("1e-12")) || CountSigDigits(sx) > 15 || CountSigDigits(sy) > 15;
    return true;
}

bool ParseTierArg(const std::wstring& v, Tier& outTier)
{
    for (int i = 0; i < kTierCount; ++i) {
        const char* n = GetTier(static_cast<Tier>(i)).name;
        if (std::wstring(n, n + std::strlen(n)) == v) { outTier = static_cast<Tier>(i); return true; }
    }
    static const struct { const wchar_t* alias; Tier t; } kAliases[] = {
        { L"D3D11", Tier::D3D11FP32 }, { L"D3D11-64", Tier::D3D11FP64 }, { L"D3D12", Tier::D3D12FP32 },
        { L"D3D12-64", Tier::D3D12FP64 }, { L"CUDA", Tier::CudaFP32 }, { L"CUDA-64", Tier::CudaFP64 },
        { L"CUDA-FP16", Tier::CudaFP16 }, { L"CUDA-BF16", Tier::CudaBF16 }, { L"CUDA-FP8", Tier::CudaFP8 },
        { L"CUDA-FP6", Tier::CudaFP6 }, { L"CUDA-FP4", Tier::CudaFP4 },
        { L"AVX512VL", Tier::AVX512VL }, { L"AVX512FP16", Tier::AVX512FP16 }, { L"AVX512-FP16", Tier::AVX512FP16 },
        { L"D3D9", Tier::D3D9FP32 }, { L"D3D10", Tier::D3D10FP32 },
        { L"OPENGL", Tier::OpenGLFP32 }, { L"OPENGL-64", Tier::OpenGLFP64 }, { L"OPENCL", Tier::OpenCLFP32 }, { L"OPENCL-64", Tier::OpenCLFP64 },
        { L"VULKAN", Tier::VulkanFP32 }, { L"VULKAN-64", Tier::VulkanFP64 }, { L"VULKAN-FP16", Tier::VulkanFP16 }, { L"HIP", Tier::HipFP32 }, { L"HIP-64", Tier::HipFP64 },
        { L"PERTURB", Tier::Perturb }, { L"PERTURB256", Tier::Perturb }, { L"PERTURB-256", Tier::Perturb }
    };
    bool matched = false;
    for (const auto& a : kAliases) {
        if (v == a.alias) { outTier = a.t; matched = true; }
    }
    return matched;
}

} // namespace

CliOptions ParseCliOptions(const wchar_t* cmdLine)
{
    CliOptions opts;
    if (!cmdLine) return opts;
    const std::wstring s(cmdLine);
    opts.rawCmdLine = s;

    if (const std::wstring tierVal = ExtractValue(s, L"--tier="); !tierVal.empty()) {
        opts.hasTier = ParseTierArg(tierVal, opts.tier);
    }

    opts.hasView = ParseBigViewArg(s, opts.viewCx, opts.viewCy, opts.viewSpan, opts.viewWantBig);

    if (s.find(L"--gpudie") != std::wstring::npos) opts.gpuDie = true;
    if (const size_t tp = s.find(L"--threads="); tp != std::wstring::npos) {
        opts.hasThreads = true;
        opts.threads = _wtoi(s.c_str() + tp + 10);
    }
    if (s.find(L"--nosmt") != std::wstring::npos) opts.noSmt = true;
    if (s.find(L"--tiles") != std::wstring::npos) opts.showTiles = true;
    if (s.find(L"--paused") != std::wstring::npos) opts.paused = true;
    if (s.find(L"--gallery") != std::wstring::npos) { opts.sheet = CliSheet::Info; opts.sheetTab = 1; }
    if (s.find(L"--nowall") != std::wstring::npos) opts.noWall = true;
    if (s.find(L"--sweep") != std::wstring::npos) { opts.sheet = CliSheet::Bench; opts.sheetTab = -1; opts.sweep = true; }
    if (s.find(L"--bench") != std::wstring::npos) { opts.sheet = CliSheet::Bench; opts.sheetTab = -1; opts.benchPending = true; }
    if (const std::wstring bo = ExtractValue(s, L"--benchout="); !bo.empty() || s.find(L"--benchout=") != std::wstring::npos) {
        opts.benchOut = bo;
        opts.sheet = CliSheet::Bench;
        opts.sheetTab = -1;
        opts.benchPending = true;
        opts.setOffline = true;
        opts.offline = true;
    }
    if (s.find(L"--lab") != std::wstring::npos) { opts.sheet = CliSheet::Labs; opts.sheetTab = 0; opts.labPending = true; }
    if (s.find(L"--lowp") != std::wstring::npos) { opts.sheet = CliSheet::Labs; opts.sheetTab = 1; opts.precPending = true; }
    if (s.find(L"--capture") != std::wstring::npos || s.find(L"--modeflip") != std::wstring::npos) {
        opts.setOffline = true;
        opts.offline = true;
    }
    if (s.find(L"--checkupdates") != std::wstring::npos) {
        opts.setOffline = true;
        opts.offline = false;
        opts.checkUpdates = true;
    }
    if (s.find(L"--settings") != std::wstring::npos) { opts.sheet = CliSheet::Settings; opts.sheetTab = -1; }
    if (const size_t st = s.find(L"--settingstab="); st != std::wstring::npos) {
        const int tab = std::clamp(_wtoi(s.c_str() + st + 14), 0, 3);
        if (tab == 3) { opts.sheet = CliSheet::Info; opts.sheetTab = 3; }
        else { opts.sheet = CliSheet::Settings; opts.sheetTab = tab; }
    }

    if (const std::wstring v = ExtractValue(s, L"--uitab="); !v.empty()) {
        opts.uiTabArg = v == L"quick" ? Glass::kQuick
                      : v == L"look"  ? Glass::kLook
                      : v == L"engine"? Glass::kEngine
                                      : Glass::kMain;
    }
    if (const std::wstring v = ExtractValue(s, L"--sheet="); !v.empty()) {
        static const struct { const wchar_t* name; CliSheet sheet; int tab; } kSheets[] = {
            { L"bench", CliSheet::Bench, 0 },       { L"ext", CliSheet::Labs, 0 },
            { L"lowp", CliSheet::Labs, 1 },         { L"features", CliSheet::Info, 0 },
            { L"badges", CliSheet::Info, 1 },       { L"machine", CliSheet::Info, 2 },
            { L"silicon", CliSheet::Silicon, 0 },
            { L"about", CliSheet::Info, 3 },        { L"general", CliSheet::Settings, 0 },
            { L"performance", CliSheet::Settings, 1 }, { L"updates", CliSheet::Settings, 2 }
        };
        for (const auto& e : kSheets) {
            if (v == e.name) { opts.sheet = e.sheet; opts.sheetTab = e.tab; }
        }
    }

    if (s.find(L"--hideui") != std::wstring::npos) opts.hideUi = true;
    if (s.find(L"--picker") != std::wstring::npos) opts.picker = true;
    if (s.find(L"--statscard") != std::wstring::npos) opts.statsCard = true;
    if (s.find(L"--pinwall") != std::wstring::npos) opts.pinWall = true;
    if (s.find(L"--uiexpand") != std::wstring::npos) opts.uiExpand = true;
    if (s.find(L"--modeflip") != std::wstring::npos) opts.modeFlip = true;

    if (const size_t dp = s.find(L"--demo="); dp != std::wstring::npos) {
        opts.hasDemo = true;
        const size_t end = s.find(L' ', dp);
        const std::wstring id = end == std::wstring::npos ? s.substr(dp + 7) : s.substr(dp + 7, end - (dp + 7));
        opts.demoId = WideToAscii(id);
    }
    for (size_t da = s.find(L"--demoarg="); da != std::wstring::npos; da = s.find(L"--demoarg=", da + 10)) {
        const size_t end = s.find(L' ', da);
        const std::wstring kv = end == std::wstring::npos ? s.substr(da + 10) : s.substr(da + 10, end - (da + 10));
        opts.demoArgs.push_back(WideToAscii(kv));
    }
    if (const size_t vp = s.find(L"--vis="); vp != std::wstring::npos) {
        opts.hasVis = true;
        opts.visScene = _wtoi(s.c_str() + vp + 6);
    }
    if (HasFlag(s, L"--d3d12debug")) opts.d3d12Debug = true;

    return opts;
}
