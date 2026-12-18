#include "app_paths.h"

#include <windows.h>
#include <shlobj.h>
#include <knownfolders.h>

namespace AppPaths {
namespace {

const wchar_t* kIniName = L"simd_showcase_v2.ini";

std::wstring Join(const std::wstring& a, const std::wstring& b)
{
    if (a.empty()) return b;
    if (a.back() == L'\\' || a.back() == L'/') return a + b;
    return a + L"\\" + b;
}

std::wstring Known(REFKNOWNFOLDERID id, const wchar_t* envFallback)
{
    std::wstring r;
    PWSTR p = nullptr;
    if (SUCCEEDED(SHGetKnownFolderPath(id, KF_FLAG_CREATE, nullptr, &p)) && p) r = p;
    CoTaskMemFree(p);
    if (r.empty() && envFallback) {
        wchar_t buf[MAX_PATH];
        const DWORD n = GetEnvironmentVariableW(envFallback, buf, MAX_PATH);
        if (n > 0 && n < MAX_PATH) r.assign(buf, n);
    }
    return r;
}

void MakeDirs(const std::wstring& d) { if (!d.empty()) SHCreateDirectoryExW(nullptr, d.c_str(), nullptr); }

bool Exists(const std::wstring& p) { return GetFileAttributesW(p.c_str()) != INVALID_FILE_ATTRIBUTES; }

std::string ToUtf8(const std::wstring& w)
{
    if (w.empty()) return {};
    const int n = WideCharToMultiByte(CP_UTF8, 0, w.c_str(), (int)w.size(), nullptr, 0, nullptr, nullptr);
    std::string s(n, '\0');
    WideCharToMultiByte(CP_UTF8, 0, w.c_str(), (int)w.size(), s.data(), n, nullptr, nullptr);
    return s;
}

struct Paths {
    bool portable = false;
    std::wstring exe, dir, data, config, results;
    std::string ini;
};

const Paths& Get()
{
    static const Paths p = [] {
        Paths r;
        wchar_t buf[MAX_PATH * 2];
        const DWORD n = GetModuleFileNameW(nullptr, buf, (DWORD)(sizeof(buf) / sizeof(buf[0])));
        r.exe.assign(buf, n);
        const size_t k = r.exe.find_last_of(L"\\/");
        r.dir = k == std::wstring::npos ? L"." : r.exe.substr(0, k);
        std::wstring name = k == std::wstring::npos ? r.exe : r.exe.substr(k + 1);
        for (wchar_t& c : name) c = (wchar_t)towlower(c);
        r.portable = name.find(L"portable") != std::wstring::npos
                  || Exists(Join(r.dir, L"portable")) || Exists(Join(r.dir, L"portable.txt"));

        if (r.portable) {
            r.data = r.config = Join(r.dir, L"SimdShowcaseData");
            r.results = Join(r.data, L"results");
        } else {
            std::wstring local = Known(FOLDERID_LocalAppData, L"LOCALAPPDATA");
            std::wstring roam = Known(FOLDERID_RoamingAppData, L"APPDATA");
            std::wstring docs = Known(FOLDERID_Documents, nullptr);
            r.data = Join(local.empty() ? r.dir : local, L"SimdShowcase");
            r.config = roam.empty() ? r.data : Join(roam, L"SimdShowcase");
            r.results = docs.empty() ? Join(r.dir, L"results") : Join(Join(docs, L"SimdShowcase"), L"results");
        }
        MakeDirs(r.data);
        MakeDirs(r.config);

        // One-time migration of a legacy ini from the working directory or next to the exe.
        const std::wstring ini = Join(r.config, kIniName);
        if (!Exists(ini)) {
            wchar_t cwd[MAX_PATH];
            const DWORD cn = GetCurrentDirectoryW(MAX_PATH, cwd);
            const std::wstring cands[] = { cn > 0 && cn < MAX_PATH ? Join(std::wstring(cwd, cn), kIniName) : L"", Join(r.dir, kIniName) };
            for (const std::wstring& c : cands)
                if (!c.empty() && Exists(c) && CopyFileW(c.c_str(), ini.c_str(), TRUE)) break;
        }
        r.ini = ToUtf8(ini);
        return r;
    }();
    return p;
}

}  // namespace

bool Portable() { return Get().portable; }
const std::wstring& ExePath() { return Get().exe; }
const std::wstring& ExeDir() { return Get().dir; }
const std::wstring& DataRoot() { return Get().data; }
const std::wstring& ConfigDir() { return Get().config; }
const std::wstring& ResultsDir() { return Get().results; }
const char* IniPathUtf8() { return Get().ini.c_str(); }
const char* ModeName() { return Get().portable ? "Portable" : "Installed"; }

}  // namespace AppPaths
