// Self-updater: GitHub Releases check (WinHTTP), verified download, in-place install.
// Everything network-related runs on one worker thread; the UI polls GetStatus().
#include "updater.h"

#include <windows.h>
#include <bcrypt.h>
#include <shellapi.h>
#include <shlobj.h>
#include <winhttp.h>
#include <wincrypt.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "app_paths.h"
#include "release_key.h"
#include "version.h"

#pragma comment(lib, "winhttp.lib")
#pragma comment(lib, "bcrypt.lib")
#pragma comment(lib, "crypt32.lib")
#pragma comment(lib, "shell32.lib")

namespace Updater {

// ---------------------------------------------------------------- globals
static const wchar_t* kApiHost = L"api.github.com";
static const char* kRepoApi = "https://api.github.com/repos/3nz0fred/simd-showcase/releases";

static std::mutex g_mu;                 // guards everything below except atomics and g_httpReq
static Status g_status;
static std::string g_curVersion = "0.0.0";
static std::string g_curHash;
static std::string g_assetUrl;          // API url of the asset found by the last check
static std::string g_sigUrl;            // API url of "<zip>.sig" for that release ("" = none)
static uint64_t g_sigSize = 0;
static const char* kSigAssetPrefix = "https://api.github.com/repos/3nz0fred/simd-showcase/releases/assets/";
static const size_t kMaxSigBytes = 4096;               // a real .sig is ~150 bytes
static std::string g_activeToken;       // token that worked for the last check ("" = anonymous)
static std::string g_authSource = "anonymous";
static std::string g_savedToken;        // decrypted saved token (loaded lazily)
static bool g_savedLoaded = false;
static Channel g_channel = Channel::Stable;
static std::wstring g_relaunchOverride; // test hook: command line for the relaunch

static std::thread g_worker;
static std::thread g_cleaner;
static std::atomic<bool> g_busy{false};
static std::atomic<bool> g_cancel{false};
static std::atomic<bool> g_stopCleaner{false};
static std::mutex g_httpMu;
static HINTERNET g_httpReq = nullptr;   // active leaf WinHTTP request; Shutdown closes it to unblock I/O
static std::atomic<bool> g_anonStableOk{false};     // anonymous access to the stable endpoint worked this session

// ---------------------------------------------------------------- helpers
static std::wstring Widen(const std::string& s)
{
    if (s.empty()) return L"";
    int n = MultiByteToWideChar(CP_UTF8, 0, s.data(), (int)s.size(), nullptr, 0);
    std::wstring w(n, L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.data(), (int)s.size(), &w[0], n);
    return w;
}
static std::string Narrow(const std::wstring& w)
{
    if (w.empty()) return "";
    int n = WideCharToMultiByte(CP_UTF8, 0, w.data(), (int)w.size(), nullptr, 0, nullptr, nullptr);
    std::string s(n, '\0');
    WideCharToMultiByte(CP_UTF8, 0, w.data(), (int)w.size(), &s[0], n, nullptr, nullptr);
    return s;
}

static void SetStatus(State st, const std::string& msg)
{
    std::lock_guard<std::mutex> l(g_mu);
    g_status.state = st;
    g_status.message = msg;
}
static void SetError(const std::string& msg) { SetStatus(State::Error, msg); }

static void WipeString(std::string& s)
{
    if (!s.empty()) SecureZeroMemory(&s[0], s.size());
    s.clear();
}

static std::wstring ExePath()
{
    wchar_t buf[MAX_PATH * 2];
    DWORD n = GetModuleFileNameW(nullptr, buf, (DWORD)(sizeof(buf) / sizeof(buf[0])));
    return std::wstring(buf, n);
}
static std::wstring DirOf(const std::wstring& p)
{
    size_t k = p.find_last_of(L"\\/");
    if (k == std::wstring::npos) return L"";
    if (k == 2 && p[1] == L':') return p.substr(0, 3);   // preserve trailing backslash on drive roots (e.g. "C:\")
    if (k == 0) return p.substr(0, 1);
    return p.substr(0, k);
}
static std::wstring JoinPath(const std::wstring& a, const std::wstring& b)
{
    if (a.empty()) return b;
    if (b.empty()) return a;
    if (a.back() == L'\\' || a.back() == L'/') return a + b;
    return a + L"\\" + b;
}
static std::wstring DataDir() { return AppPaths::DataRoot(); }
static std::wstring UpdatesDir() { return DataDir() + L"\\updates"; }
static std::wstring StagingDir() { return UpdatesDir() + L"\\staging"; }

static void MakeDirs(const std::wstring& d) { SHCreateDirectoryExW(nullptr, d.c_str(), nullptr); }

static void RemoveTree(const std::wstring& dir)
{
    const DWORD attr = GetFileAttributesW(dir.c_str());
    if (attr == INVALID_FILE_ATTRIBUTES) return;
    if (attr & FILE_ATTRIBUTE_REPARSE_POINT) {
        if (attr & FILE_ATTRIBUTE_DIRECTORY) RemoveDirectoryW(dir.c_str());
        else DeleteFileW(dir.c_str());
        return;
    }
    if (!(attr & FILE_ATTRIBUTE_DIRECTORY)) {
        SetFileAttributesW(dir.c_str(), FILE_ATTRIBUTE_NORMAL);
        DeleteFileW(dir.c_str());
        return;
    }
    WIN32_FIND_DATAW fd;
    HANDLE h = FindFirstFileW((dir + L"\\*").c_str(), &fd);
    if (h != INVALID_HANDLE_VALUE) {
        do {
            const std::wstring n = fd.cFileName;
            if (n == L"." || n == L"..") continue;
            const std::wstring full = dir + L"\\" + n;
            if ((fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) && !(fd.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT)) RemoveTree(full);
            else if (fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) RemoveDirectoryW(full.c_str());
            else { SetFileAttributesW(full.c_str(), FILE_ATTRIBUTE_NORMAL); DeleteFileW(full.c_str()); }
        } while (FindNextFileW(h, &fd));
        FindClose(h);
    }
    RemoveDirectoryW(dir.c_str());
}

static void ListFiles(const std::wstring& root, const std::wstring& rel, std::vector<std::wstring>& out)
{
    WIN32_FIND_DATAW fd;
    HANDLE h = FindFirstFileW((root + (rel.empty() ? L"" : L"\\" + rel) + L"\\*").c_str(), &fd);
    if (h == INVALID_HANDLE_VALUE) return;
    do {
        const std::wstring n = fd.cFileName;
        if (n == L"." || n == L"..") continue;
        if (fd.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT) continue;
        const std::wstring r = rel.empty() ? n : rel + L"\\" + n;
        if (fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) ListFiles(root, r, out);
        else out.push_back(r);
    } while (FindNextFileW(h, &fd));
    FindClose(h);
}

static std::string NowLocal()
{
    SYSTEMTIME t; GetLocalTime(&t);
    char b[32];
    snprintf(b, sizeof b, "%04d-%02d-%02d %02d:%02d", t.wYear, t.wMonth, t.wDay, t.wHour, t.wMinute);
    return b;
}

static std::string Trim(const std::string& s)
{
    size_t a = 0, b = s.size();
    while (a < b && isspace((unsigned char)s[a])) a++;
    while (b > a && isspace((unsigned char)s[b - 1])) b--;
    return s.substr(a, b - a);
}

// ---------------------------------------------------------------- versions
// "[v]X.Y.Z" optionally followed by a pre-release suffix "-xxx" ([A-Za-z0-9.-]+). Anything else is invalid.
static bool ParseVersion(const std::string& in, int v[3], std::string& pre)
{
    const char* p = in.c_str();
    pre.clear();
    if (*p == 'v' || *p == 'V') p++;
    for (int i = 0; i < 3; i++) {
        const char* s = p;
        while (isdigit((unsigned char)*p)) p++;
        if (p == s || p - s > 9) return false;
        v[i] = atoi(std::string(s, p).c_str());
        if (i < 2) { if (*p != '.') return false; p++; }
    }
    if (*p == '\0') return true;
    if (*p != '-' || !p[1]) return false;
    for (const char* q = p + 1; *q; q++)
        if (!(isalnum((unsigned char)*q) || *q == '.' || *q == '-')) return false;
    pre = p + 1;
    return true;
}
// -1: a older than b, 0 same, 1 a newer; 2 if unparsable. "1.2.3-rc1" < "1.2.3".
static int CompareVersions(const std::string& a, const std::string& b)
{
    int x[3], y[3]; std::string pa, pb;
    if (!ParseVersion(a, x, pa) || !ParseVersion(b, y, pb)) return 2;
    for (int i = 0; i < 3; i++) if (x[i] != y[i]) return x[i] < y[i] ? -1 : 1;
    if (pa.empty() != pb.empty()) return pa.empty() ? 1 : -1;
    if (pa == pb) return 0;
    return pa < pb ? -1 : 1;
}
static bool IsHexStr(const std::string& s, size_t minLen, size_t maxLen)
{
    if (s.size() < minLen || s.size() > maxLen) return false;
    for (char c : s) if (!isxdigit((unsigned char)c)) return false;
    return true;
}

// ---------------------------------------------------------------- JSON
struct J {
    enum T { Null, Bool, Num, Str, Arr, Obj } t = Null;
    bool b = false; double n = 0; std::string s;
    std::vector<J> a;
    std::vector<std::string> keys;
    std::vector<J> vals;
    const J* get(const char* k) const {
        if (t != Obj) return nullptr;
        for (size_t i = 0; i < keys.size(); i++) if (keys[i] == k) return &vals[i];
        return nullptr;
    }
    std::string str(const char* k) const { const J* j = get(k); return (j && j->t == Str) ? j->s : std::string(); }
    double num(const char* k) const { const J* j = get(k); return (j && j->t == Num) ? j->n : 0; }
    uint64_t u64(const char* k) const {
        const J* j = get(k);
        if (!j || j->t != Num || !std::isfinite(j->n) || j->n < 0.0 || j->n >= 18446744073709551616.0) return 0;
        return (uint64_t)j->n;
    }
};

struct JParser {
    const char* p; const char* e; bool ok = true;
    JParser(const std::string& s) : p(s.data()), e(s.data() + s.size()) {}
    void ws() { while (p < e && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) p++; }
    static void Utf8(std::string& o, unsigned c) {
        if (c < 0x80) o += (char)c;
        else if (c < 0x800) { o += (char)(0xC0 | (c >> 6)); o += (char)(0x80 | (c & 63)); }
        else if (c < 0x10000) { o += (char)(0xE0 | (c >> 12)); o += (char)(0x80 | ((c >> 6) & 63)); o += (char)(0x80 | (c & 63)); }
        else { o += (char)(0xF0 | (c >> 18)); o += (char)(0x80 | ((c >> 12) & 63)); o += (char)(0x80 | ((c >> 6) & 63)); o += (char)(0x80 | (c & 63)); }
    }
    bool hex4(unsigned& v) {
        if (e - p < 4) return false;
        v = 0;
        for (int i = 0; i < 4; i++) {
            char c = *p++; v <<= 4;
            if (c >= '0' && c <= '9') v |= c - '0';
            else if (c >= 'a' && c <= 'f') v |= c - 'a' + 10;
            else if (c >= 'A' && c <= 'F') v |= c - 'A' + 10;
            else return false;
        }
        return true;
    }
    bool string(std::string& o) {
        if (p >= e || *p != '"') return false;
        p++;
        while (p < e && *p != '"') {
            if ((unsigned char)*p < 0x20) return false;
            if (*p != '\\') { o += *p++; continue; }
            p++; if (p >= e) return false;
            char c = *p++;
            switch (c) {
            case 'n': o += '\n'; break; case 't': o += '\t'; break; case 'r': o += '\r'; break;
            case 'b': o += '\b'; break; case 'f': o += '\f'; break;
            case '"': case '\\': case '/': o += c; break;
            case 'u': {
                unsigned u; if (!hex4(u)) return false;
                if (u == 0) return false;
                if (u >= 0xDC00 && u <= 0xDFFF) return false;
                if (u >= 0xD800 && u < 0xDC00) {
                    if (e - p < 6 || p[0] != '\\' || p[1] != 'u') return false;
                    p += 2; unsigned lo; if (!hex4(lo)) return false;
                    if (lo < 0xDC00 || lo > 0xDFFF) return false;
                    u = 0x10000 + ((u - 0xD800) << 10) + (lo - 0xDC00);
                }
                Utf8(o, u); break;
            }
            default: return false;
            }
        }
        if (p >= e) return false;
        p++; return true;
    }
    bool value(J& j, int depth) {
        if (depth > 64) return false;
        ws(); if (p >= e) return false;
        if (*p == '{') {
            p++; j.t = J::Obj; ws();
            if (p < e && *p == '}') { p++; return true; }
            for (;;) {
                ws(); std::string k; if (!string(k)) return false;
                ws(); if (p >= e || *p != ':') return false; p++;
                J v; if (!value(v, depth + 1)) return false;
                j.keys.push_back(std::move(k)); j.vals.push_back(std::move(v));
                ws(); if (p >= e) return false;
                if (*p == ',') { p++; continue; }
                if (*p == '}') { p++; return true; }
                return false;
            }
        }
        if (*p == '[') {
            p++; j.t = J::Arr; ws();
            if (p < e && *p == ']') { p++; return true; }
            for (;;) {
                J v; if (!value(v, depth + 1)) return false;
                j.a.push_back(std::move(v));
                ws(); if (p >= e) return false;
                if (*p == ',') { p++; continue; }
                if (*p == ']') { p++; return true; }
                return false;
            }
        }
        if (*p == '"') { j.t = J::Str; return string(j.s); }
        if (e - p >= 4 && !strncmp(p, "true", 4)) { p += 4; j.t = J::Bool; j.b = true; return true; }
        if (e - p >= 5 && !strncmp(p, "false", 5)) { p += 5; j.t = J::Bool; return true; }
        if (e - p >= 4 && !strncmp(p, "null", 4)) { p += 4; return true; }
        const char* s = p;
        while (p < e && (isdigit((unsigned char)*p) || *p == '-' || *p == '+' || *p == '.' || *p == 'e' || *p == 'E')) p++;
        if (p == s) return false;
        j.t = J::Num; j.n = strtod(std::string(s, p).c_str(), nullptr); return true;
    }
};
static bool ParseJson(const std::string& text, J& out)
{
    JParser jp(text);
    if (!jp.value(out, 0)) return false;
    jp.ws();
    return jp.p == jp.e;
}

// ---------------------------------------------------------------- processes
// Runs a command hidden. If out != null, captures stdout. Returns exit code, -1 on failure/timeout.
// env: optional extra "NAME=value" pairs added to a copy of the current environment.
static int RunHidden(const std::wstring& cmd, std::string* out, DWORD timeoutMs, const std::vector<std::wstring>* env = nullptr)
{
    std::wstring envBlock;
    if (env) {
        auto varName = [](const std::wstring& kv) -> std::wstring {
            const size_t eq = kv.find(L'=', !kv.empty() && kv[0] == L'=' ? 1 : 0);
            return eq == std::wstring::npos ? kv : kv.substr(0, eq);
        };
        std::vector<std::wstring> entries;
        if (LPWCH cur = GetEnvironmentStringsW()) {
            for (const wchar_t* e = cur; *e; e += wcslen(e) + 1) entries.emplace_back(e);
            FreeEnvironmentStringsW(cur);
        }
        for (const auto& kv : *env) {
            const std::wstring name = varName(kv);
            bool replaced = false;
            for (auto& existing : entries) {
                if (_wcsicmp(varName(existing).c_str(), name.c_str()) == 0) {
                    existing = kv;
                    replaced = true;
                    break;
                }
            }
            if (!replaced) entries.push_back(kv);
        }
        std::sort(entries.begin(), entries.end(), [&](const std::wstring& a, const std::wstring& b) {
            return _wcsicmp(varName(a).c_str(), varName(b).c_str()) < 0;
        });
        for (const auto& kv : entries) { envBlock.append(kv); envBlock.push_back(L'\0'); }
        envBlock.push_back(L'\0');
    }
    SECURITY_ATTRIBUTES sa{ sizeof sa, nullptr, TRUE };
    HANDLE rd = nullptr, wr = nullptr;
    HANDLE nulIn = CreateFileW(L"NUL", GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, &sa, OPEN_EXISTING, 0, nullptr);
    HANDLE nulErr = CreateFileW(L"NUL", GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE, &sa, OPEN_EXISTING, 0, nullptr);
    HANDLE nulOut = out ? nullptr : CreateFileW(L"NUL", GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE, &sa, OPEN_EXISTING, 0, nullptr);
    auto closeNuls = [&]() {
        if (nulIn != INVALID_HANDLE_VALUE) CloseHandle(nulIn);
        if (nulErr != INVALID_HANDLE_VALUE) CloseHandle(nulErr);
        if (nulOut && nulOut != INVALID_HANDLE_VALUE) CloseHandle(nulOut);
    };
    if (nulIn == INVALID_HANDLE_VALUE || nulErr == INVALID_HANDLE_VALUE || (!out && nulOut == INVALID_HANDLE_VALUE)) {
        closeNuls();
        return -1;
    }
    if (out) {
        if (!CreatePipe(&rd, &wr, &sa, 0)) { closeNuls(); return -1; }
        SetHandleInformation(rd, HANDLE_FLAG_INHERIT, 0);
    }
    STARTUPINFOW si{}; si.cb = sizeof si;
    si.dwFlags = STARTF_USESTDHANDLES | STARTF_USESHOWWINDOW; si.wShowWindow = SW_HIDE;
    si.hStdInput = nulIn; si.hStdError = nulErr; si.hStdOutput = out ? wr : nulOut;
    PROCESS_INFORMATION pi{};
    std::wstring mut = cmd; mut.push_back(L'\0');
    BOOL ok = CreateProcessW(nullptr, &mut[0], nullptr, nullptr, TRUE, CREATE_NO_WINDOW | (env ? CREATE_UNICODE_ENVIRONMENT : 0),
                             env ? (LPVOID)envBlock.data() : nullptr, nullptr, &si, &pi);
    closeNuls();
    if (wr) CloseHandle(wr);
    int code = -1;
    if (ok) {
        const ULONGLONG t0 = GetTickCount64();
        bool done = false;
        for (;;) {
            if (out) {
                DWORD avail = 0;
                while (PeekNamedPipe(rd, nullptr, 0, nullptr, &avail, nullptr) && avail) {
                    char buf[512]; DWORD got = 0;
                    if (!ReadFile(rd, buf, sizeof buf, &got, nullptr) || !got) break;
                    if (out->size() < 65536) out->append(buf, got);
                }
            }
            if (WaitForSingleObject(pi.hProcess, 50) == WAIT_OBJECT_0) { done = true; break; }
            if (g_cancel.load() || GetTickCount64() - t0 > timeoutMs) break;
        }
        if (done) {
            if (out) { // final drain
                DWORD avail = 0;
                while (PeekNamedPipe(rd, nullptr, 0, nullptr, &avail, nullptr) && avail) {
                    char buf[512]; DWORD got = 0;
                    if (!ReadFile(rd, buf, sizeof buf, &got, nullptr) || !got) break;
                    if (out->size() < 65536) out->append(buf, got);
                }
            }
            DWORD ec = 1; GetExitCodeProcess(pi.hProcess, &ec); code = (int)ec;
        } else {
            TerminateProcess(pi.hProcess, 1);
            WaitForSingleObject(pi.hProcess, 5000);
        }
        CloseHandle(pi.hThread); CloseHandle(pi.hProcess);
    }
    if (rd) CloseHandle(rd);
    return code;
}

static std::string GhToken()
{
    std::string out;
    // Resolve gh.exe over PATH only (never the exe directory or the current directory).
    wchar_t pathEnv[32768];
    DWORD pn = GetEnvironmentVariableW(L"PATH", pathEnv, (DWORD)(sizeof(pathEnv) / sizeof(pathEnv[0])));
    if (pn == 0 || pn >= sizeof(pathEnv) / sizeof(pathEnv[0])) return "";
    wchar_t ghFull[MAX_PATH * 2];
    DWORD gn = SearchPathW(pathEnv, L"gh.exe", nullptr, (DWORD)(sizeof(ghFull) / sizeof(ghFull[0])), ghFull, nullptr);
    if (gn == 0 || gn >= sizeof(ghFull) / sizeof(ghFull[0])) return "";
    if (RunHidden(L"\"" + std::wstring(ghFull, gn) + L"\" auth token", &out, 5000) != 0) return "";
    out = Trim(out);
    if (out.empty() || out.size() > 255) return "";
    for (char c : out) if (!(isalnum((unsigned char)c) || c == '_' || c == '-')) return "";
    return out;
}

// ---------------------------------------------------------------- saved token (DPAPI)
static std::wstring TokenFile() { return DataDir() + L"\\update_token.bin"; }

static void LoadSavedLocked()
{
    if (g_savedLoaded) return;
    g_savedLoaded = true;
    WipeString(g_savedToken);
    HANDLE h = CreateFileW(TokenFile().c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, 0, nullptr);
    if (h == INVALID_HANDLE_VALUE) return;
    std::vector<BYTE> buf(8192); DWORD got = 0;
    ReadFile(h, buf.data(), (DWORD)buf.size(), &got, nullptr);
    CloseHandle(h);
    DATA_BLOB in{ got, buf.data() }, outb{};
    if (got && CryptUnprotectData(&in, nullptr, nullptr, nullptr, nullptr, CRYPTPROTECT_UI_FORBIDDEN, &outb)) {
        g_savedToken.assign((const char*)outb.pbData, outb.cbData);
        SecureZeroMemory(outb.pbData, outb.cbData);
        LocalFree(outb.pbData);
    }
}

void SetToken(const std::string& tokenIn)
{
    std::string token = Trim(tokenIn);
    std::lock_guard<std::mutex> l(g_mu);
    g_savedLoaded = true;
    if (token.empty()) {
        WipeString(g_savedToken);
        WipeString(g_activeToken);
        g_authSource = "anonymous";
        DeleteFileW(TokenFile().c_str());
        return;
    }
    bool valid = token.size() <= 255;
    for (char c : token) {
        const unsigned char uc = (unsigned char)c;
        if (uc < 0x21 || uc > 0x7E) { valid = false; break; }
    }
    if (!valid) {
        WipeString(token);
        g_status.message = "Invalid access token (must be 1-255 printable non-whitespace ASCII characters)";
        return;
    }
    DATA_BLOB in{ (DWORD)token.size(), (BYTE*)token.data() }, outb{};
    if (!CryptProtectData(&in, L"SimdShowcase update token", nullptr, nullptr, nullptr, CRYPTPROTECT_UI_FORBIDDEN, &outb)) {
        WipeString(token); g_status.message = "Could not encrypt the access token; it was not saved"; return;
    }
    WipeString(token);
    MakeDirs(DataDir());
    const std::wstring dst = TokenFile(), tmp = dst + L".tmp";
    bool saved = false;
    DWORD ec = 0;
    HANDLE h = CreateFileW(tmp.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h != INVALID_HANDLE_VALUE) {
        DWORD w = 0;
        const bool wrote = WriteFile(h, outb.pbData, outb.cbData, &w, nullptr) && w == outb.cbData && FlushFileBuffers(h);
        if (!wrote) ec = GetLastError();
        CloseHandle(h);
        if (wrote) {
            saved = MoveFileExW(tmp.c_str(), dst.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH) != 0;
            if (!saved) ec = GetLastError();
        }
        if (!saved) DeleteFileW(tmp.c_str());
    } else {
        ec = GetLastError();
    }
    LocalFree(outb.pbData);
    if (saved) {
        // Re-read through the normal path so g_savedToken mirrors what is on disk.
        g_savedLoaded = false; LoadSavedLocked();
    } else {
        g_status.message = "Could not save the access token (error " + std::to_string(ec) + ")";
    }
}

bool HasToken()
{
    std::lock_guard<std::mutex> l(g_mu);
    LoadSavedLocked();
    return !g_savedToken.empty();
}

std::string AuthSource()
{
    std::lock_guard<std::mutex> l(g_mu);
    return g_authSource;
}

// ---------------------------------------------------------------- HTTP
struct HttpResult { int status = 0; std::string error; bool authTried = false; };
// Called per chunk for 2xx responses; contentLength is 0 when unknown. Return false to abort.
using Sink = std::function<bool(const char*, size_t, uint64_t)>;

static bool CrackHttps(const std::wstring& url, std::wstring& host, std::wstring& path, INTERNET_PORT& port)
{
    URL_COMPONENTSW uc{}; uc.dwStructSize = sizeof uc;
    uc.dwHostNameLength = (DWORD)-1;
    uc.dwUrlPathLength = (DWORD)-1;
    uc.dwExtraInfoLength = (DWORD)-1;
    if (!WinHttpCrackUrl(url.c_str(), (DWORD)url.size(), 0, &uc)) return false;
    if (uc.nScheme != INTERNET_SCHEME_HTTPS || uc.dwHostNameLength == 0 || uc.nPort == 0) return false;   // HTTPS only
    host.assign(uc.lpszHostName, uc.dwHostNameLength);
    path.assign(uc.lpszUrlPath, uc.dwUrlPathLength);
    path.append(uc.lpszExtraInfo, uc.dwExtraInfoLength);
    if (path.empty()) path = L"/";
    port = uc.nPort;
    return true;
}

static HttpResult Http(const std::string& url, const char* accept, const std::string& token, const Sink& sink)
{
    HttpResult res;
    std::string curVer;
    { std::lock_guard<std::mutex> l(g_mu); curVer = g_curVersion; }
    HINTERNET ses = WinHttpOpen(Widen(std::string("SimdShowcase-Updater/") + curVer).c_str(),
                                WINHTTP_ACCESS_TYPE_AUTOMATIC_PROXY, WINHTTP_NO_PROXY_NAME, WINHTTP_NO_PROXY_BYPASS, 0);
    if (!ses) { res.error = "WinHTTP unavailable"; return res; }
    if (g_cancel.load()) { WinHttpCloseHandle(ses); res.error = "Cancelled"; return res; }
    WinHttpSetTimeouts(ses, 10000, 10000, 20000, 30000);
    DWORD protos = WINHTTP_FLAG_SECURE_PROTOCOL_TLS1_2 | 0x2000 /*TLS1.3*/;
    if (!WinHttpSetOption(ses, WINHTTP_OPTION_SECURE_PROTOCOLS, &protos, sizeof protos)) {
        protos = WINHTTP_FLAG_SECURE_PROTOCOL_TLS1_2;
        if (!WinHttpSetOption(ses, WINHTTP_OPTION_SECURE_PROTOCOLS, &protos, sizeof protos)) {
            WinHttpCloseHandle(ses);
            res.error = "Could not enforce TLS 1.2+";
            return res;
        }
    }

    std::wstring cur = Widen(url);
    std::wstring origHost;
    for (int hop = 0; hop < 6 && res.error.empty(); hop++) {
        if (g_cancel.load()) { res.error = "Cancelled"; break; }
        std::wstring host, path; INTERNET_PORT port = 0;
        if (!CrackHttps(cur, host, path, port)) { res.error = "Refusing non-HTTPS or invalid URL"; break; }
        if (hop == 0) origHost = host;
        HINTERNET con = WinHttpConnect(ses, host.c_str(), port, 0);
        HINTERNET req = con ? WinHttpOpenRequest(con, L"GET", path.c_str(), nullptr, WINHTTP_NO_REFERER, WINHTTP_DEFAULT_ACCEPT_TYPES, WINHTTP_FLAG_SECURE) : nullptr;
        if (!req) { res.error = "Could not connect"; if (con) WinHttpCloseHandle(con); break; }
        DWORD pol = WINHTTP_OPTION_REDIRECT_POLICY_NEVER;   // follow manually so credentials never cross hosts
        WinHttpSetOption(req, WINHTTP_OPTION_REDIRECT_POLICY, &pol, sizeof pol);
        DWORD rev = WINHTTP_ENABLE_SSL_REVOCATION;
        if (!WinHttpSetOption(req, WINHTTP_OPTION_ENABLE_FEATURE, &rev, sizeof rev)) {
            WinHttpCloseHandle(req);
            WinHttpCloseHandle(con);
            res.error = "Could not enable TLS certificate revocation check";
            break;
        }
        {
            std::lock_guard<std::mutex> l(g_httpMu);
            if (g_cancel.load()) {
                WinHttpCloseHandle(req);
                WinHttpCloseHandle(con);
                res.error = "Cancelled";
                break;
            }
            g_httpReq = req;
        }
        std::wstring hdr = L"Accept: " + Widen(accept) + L"\r\n";
        if (host == kApiHost && port == INTERNET_DEFAULT_HTTPS_PORT) hdr += L"X-GitHub-Api-Version: 2022-11-28\r\n";
        if (!token.empty() && host == kApiHost && host == origHost && port == INTERNET_DEFAULT_HTTPS_PORT)
            hdr += L"Authorization: Bearer " + Widen(token) + L"\r\n";
        bool redirected = false;
        if (WinHttpSendRequest(req, hdr.c_str(), (DWORD)-1, WINHTTP_NO_REQUEST_DATA, 0, 0, 0) && WinHttpReceiveResponse(req, nullptr)) {
            DWORD st = 0, sz = sizeof st;
            WinHttpQueryHeaders(req, WINHTTP_QUERY_STATUS_CODE | WINHTTP_QUERY_FLAG_NUMBER, WINHTTP_HEADER_NAME_BY_INDEX, &st, &sz, WINHTTP_NO_HEADER_INDEX);
            res.status = (int)st;
            if (st >= 300 && st < 400 && st != 304) {
                DWORD ls = 0;
                WinHttpQueryHeaders(req, WINHTTP_QUERY_LOCATION, WINHTTP_HEADER_NAME_BY_INDEX, WINHTTP_NO_OUTPUT_BUFFER, &ls, WINHTTP_NO_HEADER_INDEX);
                if (GetLastError() == ERROR_INSUFFICIENT_BUFFER && ls > 0 && ls <= 16384) {
                    std::wstring l(ls / sizeof(wchar_t), L'\0');
                    if (WinHttpQueryHeaders(req, WINHTTP_QUERY_LOCATION, WINHTTP_HEADER_NAME_BY_INDEX, &l[0], &ls, WINHTTP_NO_HEADER_INDEX)) {
                        l.resize(ls / sizeof(wchar_t));
                        while (!l.empty() && l.back() == L'\0') l.pop_back();
                        if (!l.empty()) {
                            if (l.size() >= 2 && l[0] == L'/' && l[1] == L'/') {
                                cur = L"https:" + l;
                            } else if (l[0] == L'/') {
                                std::wstring hostPart = host;
                                if (hostPart.find(L':') != std::wstring::npos && hostPart.front() != L'[') hostPart = L"[" + hostPart + L"]";
                                cur = L"https://" + hostPart + (port != INTERNET_DEFAULT_HTTPS_PORT ? L":" + std::to_wstring(port) : L"") + l;
                            } else {
                                cur = l;
                            }
                            redirected = true;
                        } else res.error = "Redirect without Location";
                    } else res.error = "Redirect Location query failed";
                } else res.error = "Redirect without Location";
            } else if (st >= 200 && st < 300) {
                uint64_t clen = 0; wchar_t cb[32]; DWORD cs = sizeof cb;
                if (WinHttpQueryHeaders(req, WINHTTP_QUERY_CONTENT_LENGTH, WINHTTP_HEADER_NAME_BY_INDEX, cb, &cs, WINHTTP_NO_HEADER_INDEX)) clen = (uint64_t)_wtoi64(cb);
                std::vector<char> buf(64 * 1024);
                for (;;) {
                    if (g_cancel.load()) { res.error = "Cancelled"; break; }
                    DWORD got = 0;
                    if (!WinHttpReadData(req, buf.data(), (DWORD)buf.size(), &got)) { res.error = "Network read failed"; break; }
                    if (!got) break;
                    if (!sink(buf.data(), got, clen)) { res.error = "Aborted"; break; }
                }
            }
        } else {
            DWORD ec = GetLastError();
            res.error = ec == ERROR_WINHTTP_TIMEOUT ? "Network timeout" : "Network error " + std::to_string(ec);
        }
        bool closeReq = false;
        {
            std::lock_guard<std::mutex> l(g_httpMu);
            if (g_httpReq == req) { g_httpReq = nullptr; closeReq = true; }
        }
        if (closeReq) WinHttpCloseHandle(req);
        WinHttpCloseHandle(con);
        if (!redirected) break;
        if (hop == 5) res.error = "Too many redirects";
    }
    WinHttpCloseHandle(ses);
    if (g_cancel.load() && !res.error.empty()) res.error = "Cancelled";
    return res;
}

static bool Ok(const HttpResult& r) { return r.error.empty() && r.status >= 200 && r.status < 300; }

// Anonymous first; on 401/403/404 retry with the saved token, then the GitHub CLI token.
// useKnown: reuse whichever credential the last check settled on (for downloads).
static HttpResult AuthedGet(const std::string& url, const char* accept, const Sink& sink, bool useKnown, bool isNightly = false)
{
    if (useKnown) {
        std::string tok; { std::lock_guard<std::mutex> l(g_mu); tok = g_activeToken; }
        HttpResult r = Http(url, accept, tok, sink);
        WipeString(tok);
        return r;
    }
    HttpResult r = Http(url, accept, "", sink);
    if (Ok(r)) {
        if (!isNightly) g_anonStableOk = true;
        std::lock_guard<std::mutex> l(g_mu); WipeString(g_activeToken); g_authSource = "anonymous"; return r;
    }
    if (!r.error.empty() || (r.status != 401 && r.status != 403 && r.status != 404)) return r;
    // The nightly release is deleted and recreated by CI, so a 404 there is normal; if anonymous access
    // already works for this repo, don't go hunting for tokens.
    if (isNightly && r.status == 404 && g_anonStableOk.load()) { r.authTried = true; return r; }

    std::string saved; { std::lock_guard<std::mutex> l(g_mu); LoadSavedLocked(); saved = g_savedToken; }
    if (!saved.empty()) {
        HttpResult r2 = Http(url, accept, saved, sink);
        r2.authTried = true;
        if (Ok(r2)) { std::lock_guard<std::mutex> l(g_mu); g_activeToken = saved; g_authSource = "saved token"; WipeString(saved); return r2; }
        WipeString(saved);
        if (!r2.error.empty()) return r2;
        r = r2;
    }
    if (g_cancel.load()) return r;
    std::string gh = GhToken();
    if (!gh.empty()) {
        HttpResult r3 = Http(url, accept, gh, sink);
        r3.authTried = true;
        if (Ok(r3)) { std::lock_guard<std::mutex> l(g_mu); g_activeToken = gh; g_authSource = "GitHub CLI"; WipeString(gh); return r3; }
        WipeString(gh);
        return r3;
    }
    return r;
}

static std::string HttpMessage(const HttpResult& r, bool isNightly = false)
{
    if (!r.error.empty()) return r.error;
    if (isNightly && r.status == 404 && r.authTried) return "No nightly build is published right now - try again in a minute";
    if (r.status == 404 || r.status == 401) return "GitHub returned HTTP " + std::to_string(r.status) + " (repository is private: sign in with the GitHub CLI or save an access token)";
    if (r.status == 403) return "GitHub returned HTTP 403 (rate limited or access denied: sign in with the GitHub CLI or save an access token)";
    return "GitHub returned HTTP " + std::to_string(r.status);
}

// ---------------------------------------------------------------- SHA-256
struct Sha256 {
    BCRYPT_ALG_HANDLE alg = nullptr; BCRYPT_HASH_HANDLE h = nullptr; bool ok = false;
    Sha256() {
        ok = BCryptOpenAlgorithmProvider(&alg, BCRYPT_SHA256_ALGORITHM, nullptr, 0) == 0 && BCryptCreateHash(alg, &h, nullptr, 0, nullptr, 0, 0) == 0;
    }
    ~Sha256() { if (h) BCryptDestroyHash(h); if (alg) BCryptCloseAlgorithmProvider(alg, 0); }
    void update(const void* d, size_t n) {
        const unsigned char* p = (const unsigned char*)d;
        while (ok && n > 0) {
            const ULONG chunk = (ULONG)(n > 0x40000000u ? 0x40000000u : n);
            if (BCryptHashData(h, (PUCHAR)p, chunk, 0) != 0) { ok = false; break; }
            p += chunk;
            n -= chunk;
        }
    }
    std::string finish() {
        if (!ok) return "";
        UCHAR dg[32]; if (BCryptFinishHash(h, dg, 32, 0) != 0) return "";
        static const char* hx = "0123456789abcdef"; std::string s;
        for (UCHAR b : dg) { s += hx[b >> 4]; s += hx[b & 15]; }
        return s;
    }
};

// ---------------------------------------------------------------- signatures
// Signature file:
//   v2 (required for all Stable releases > 0.9.0):
//     line 1 "simd-showcase-signature v2 key=<16 hex>"
//     line 2 strict base64(r||s) (64 bytes, 88 chars)
//     signs SHA-256 of canonical UTF-8 payload:
//       "simd-showcase-release-v2\ntag=<tag>\nasset=<assetName>\nsha256=<lowerHexZipSha256>\n"
//   v1 (accepted only offline without --tag or for exact version "0.9.0"):
//     line 1 "simd-showcase-signature v1 key=<16 hex>"
//     line 2 strict base64(r||s) (64 bytes, 88 chars)
//     signs SHA-256(zip) directly.
static bool HexToBytes(const std::string& hex, unsigned char* out, size_t n)
{
    if (hex.size() != n * 2 || !IsHexStr(hex, n * 2, n * 2)) return false;
    for (size_t i = 0; i < n; i++) out[i] = (unsigned char)strtoul(hex.substr(i * 2, 2).c_str(), nullptr, 16);
    return true;
}

// All Stable releases unconditionally require a valid maintainer signature.
static bool SignatureRequired() { return true; }

static bool VerifyWithKey(const unsigned char* blob, ULONG blobLen, const unsigned char* hash, const unsigned char* sig)
{
    BCRYPT_ALG_HANDLE alg = nullptr; BCRYPT_KEY_HANDLE key = nullptr; bool ok = false;
    if (BCryptOpenAlgorithmProvider(&alg, BCRYPT_ECDSA_P256_ALGORITHM, nullptr, 0) == 0) {
        if (BCryptImportKeyPair(alg, nullptr, BCRYPT_ECCPUBLIC_BLOB, &key, (PUCHAR)blob, blobLen, 0) == 0) {
            ok = BCryptVerifySignature(key, nullptr, (PUCHAR)hash, 32, (PUCHAR)sig, 64, 0) == 0;
            BCryptDestroyKey(key);
        }
        BCryptCloseAlgorithmProvider(alg, 0);
    }
    return ok;
}

static bool DecodeStrictBase64Sig(const std::string& b64, unsigned char out[64])
{
    if (b64.size() != 88) return false;
    for (size_t i = 0; i < 86; i++) {
        const unsigned char c = (unsigned char)b64[i];
        const bool ok = (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '+' || c == '/';
        if (!ok) return false;
    }
    if (b64[86] != '=' || b64[87] != '=') return false;
    DWORD flags = CRYPT_STRING_BASE64;
#ifdef CRYPT_STRING_STRICT
    flags |= CRYPT_STRING_STRICT;
#endif
    DWORD sl = 64;
    return CryptStringToBinaryA(b64.c_str(), 88, flags, out, &sl, nullptr, nullptr) != 0 && sl == 64;
}

static std::string BuildV2Manifest(const std::string& tag, const std::string& assetName, const std::string& lowerZipSha256)
{
    return "simd-showcase-release-v2\ntag=" + tag + "\nasset=" + assetName + "\nsha256=" + lowerZipSha256 + "\n";
}

// Returns Verified or Invalid; detail explains an Invalid result.
static SignatureStatus VerifySignatureText(const std::string& sigText, const std::string& zipSha256Hex,
                                           const std::string& tag, const std::string& assetName,
                                           bool allowV1, std::string& detail)
{
    if (!IsHexStr(zipSha256Hex, 64, 64)) { detail = "internal error: bad zip hash"; return SignatureStatus::Invalid; }
    std::string lowerZipHex = zipSha256Hex;
    for (char& c : lowerZipHex) c = (char)tolower((unsigned char)c);

    std::string t = sigText;
    if (t.size() >= 3 && (unsigned char)t[0] == 0xEF && (unsigned char)t[1] == 0xBB && (unsigned char)t[2] == 0xBF) t.erase(0, 3);   // BOM
    std::vector<std::string> lines;
    for (size_t i = 0; i < t.size();) {
        size_t e = t.find('\n', i); if (e == std::string::npos) e = t.size();
        std::string l = Trim(t.substr(i, e - i));
        if (!l.empty()) lines.push_back(l);
        i = e + 1;
    }
    if (lines.size() != 2) { detail = "malformed signature file"; return SignatureStatus::Invalid; }

    static const char kHdrV2[] = "simd-showcase-signature v2 key=";
    static const char kHdrV1[] = "simd-showcase-signature v1 key=";
    int sigVer = 0;
    std::string keyId;
    if (lines[0].compare(0, sizeof(kHdrV2) - 1, kHdrV2) == 0) {
        sigVer = 2;
        keyId = lines[0].substr(sizeof(kHdrV2) - 1);
    } else if (lines[0].compare(0, sizeof(kHdrV1) - 1, kHdrV1) == 0) {
        sigVer = 1;
        keyId = lines[0].substr(sizeof(kHdrV1) - 1);
    } else {
        detail = "malformed signature file";
        return SignatureStatus::Invalid;
    }
    if (!IsHexStr(keyId, 16, 16)) { detail = "malformed key id"; return SignatureStatus::Invalid; }
    if (sigVer == 1 && !allowV1) {
        detail = "legacy v1 signature is not accepted for this version (v2 required)";
        return SignatureStatus::Invalid;
    }
    if (sigVer == 2 && (tag.empty() || assetName.empty())) {
        detail = "v2 signature requires release tag and asset name";
        return SignatureStatus::Invalid;
    }

    unsigned char sig[64];
    if (!DecodeStrictBase64Sig(lines[1], sig)) {
        detail = "malformed signature data";
        return SignatureStatus::Invalid;
    }

    unsigned char hash[32];
    if (sigVer == 2) {
        const std::string manifest = BuildV2Manifest(tag, assetName, lowerZipHex);
        Sha256 msha;
        msha.update(manifest.data(), manifest.size());
        const std::string mh = msha.finish();
        if (!HexToBytes(mh, hash, 32)) { detail = "internal error: could not hash v2 manifest"; return SignatureStatus::Invalid; }
    } else {
        if (!HexToBytes(lowerZipHex, hash, 32)) { detail = "internal error: bad zip hash"; return SignatureStatus::Invalid; }
    }

    bool known = false;
    for (const ReleaseKey& k : kReleaseKeys) {
        if (_stricmp(k.id, keyId.c_str()) != 0) continue;
        known = true;
        if (VerifyWithKey(k.blob, (ULONG)sizeof k.blob, hash, sig)) return SignatureStatus::Verified;
    }
    detail = known ? "the signature does not match the download" : "signed with an unknown key (" + keyId + ")";
    return SignatureStatus::Invalid;
}

// ---------------------------------------------------------------- check
static bool ParseRelease(const J& root, Channel ch, Release& rel, std::string& assetUrl, std::string& sigUrl, uint64_t& sigSize, std::string& err)
{
    sigUrl.clear(); sigSize = 0;
    if (root.t != J::Obj) { err = "Unexpected response from GitHub"; return false; }
    rel.tag = root.str("tag_name");
    rel.notes = root.str("body");
    rel.publishedAt = root.str("published_at");
    if (rel.tag.empty()) { err = "Release has no tag"; return false; }

    const J* assets = root.get("assets");
    const J* pick = nullptr;
    if (assets && assets->t == J::Arr) {
        for (const J& a : assets->a) {
            const std::string n = a.str("name");
            if (n.size() > 10 && n.compare(n.size() - 10, 10, "-win64.zip") == 0) { pick = &a; break; }
            if (!pick && n.size() > 4 && n.compare(n.size() - 4, 4, ".zip") == 0) pick = &a;
        }
    }
    if (!pick) { err = "Release has no downloadable win64 zip"; return false; }
    rel.assetName = pick->str("name");
    rel.assetSize = pick->u64("size");
    assetUrl = pick->str("url");
    std::string dg = pick->str("digest");
    if (dg.compare(0, 7, "sha256:") == 0 && IsHexStr(dg.substr(7), 64, 64)) {
        rel.sha256 = dg.substr(7);
        for (char& c : rel.sha256) c = (char)tolower((unsigned char)c);
    }

    for (const J& a : assets->a) {   // "<zip>.sig" next to the zip (assets is an array here: pick was found in it)
        if (a.str("name") == rel.assetName + ".sig") {
            sigUrl = a.str("url"); sigSize = a.u64("size");
            rel.hasSignature = !sigUrl.empty();
            break;
        }
    }

    if (ch == Channel::Stable) {
        rel.version = rel.tag[0] == 'v' ? rel.tag.substr(1) : rel.tag;
    } else {
        // "Automatic build of main at <sha> (version X.Y.Z, unreleased)."
        const std::string& n = rel.notes;
        size_t at = n.find(" at ");
        if (at != std::string::npos) {
            size_t s = at + 4, e = s;
            while (e < n.size() && isxdigit((unsigned char)n[e])) e++;
            if (e - s >= 7) {
                rel.commit = n.substr(s, 7);
                for (char& c : rel.commit) c = (char)tolower((unsigned char)c);
            }
        }
        size_t v = n.find("(version ");
        if (v != std::string::npos) {
            size_t s = v + 9, e = s;
            while (e < n.size() && (isdigit((unsigned char)n[e]) || n[e] == '.')) e++;
            rel.version = n.substr(s, e - s);
        }
        if (rel.version.empty()) rel.version = "unknown";
    }
    if (assetUrl.empty() || assetUrl.compare(0, strlen(kSigAssetPrefix), kSigAssetPrefix) != 0) {
        err = "Asset URL is missing or not from this repository";
        return false;
    }
    return true;
}

static void CheckWork(Channel ch)
{
    auto checkFail = [&](const std::string& msg) {
        std::lock_guard<std::mutex> l(g_mu);
        g_assetUrl.clear();
        g_sigUrl.clear();
        g_sigSize = 0;
        g_status.state = State::Error;
        g_status.message = msg;
    };
    const std::string url = std::string(kRepoApi) + (ch == Channel::Stable ? "/latest" : "/tags/latest");
    std::string body;
    HttpResult r = AuthedGet(url, "application/vnd.github+json", [&](const char* d, size_t n, uint64_t) {
        if (body.size() + n > (8u << 20)) return false;
        body.append(d, n); return true; }, false, ch == Channel::Nightly);
    if (!Ok(r)) { checkFail(HttpMessage(r, ch == Channel::Nightly)); return; }
    J root; Release rel; std::string assetUrl, sigUrl, err; uint64_t sigSize = 0;
    if (!ParseJson(body, root)) { checkFail("Could not parse GitHub's response"); return; }
    if (!ParseRelease(root, ch, rel, assetUrl, sigUrl, sigSize, err)) { checkFail(err); return; }

    std::string curV, curH;
    { std::lock_guard<std::mutex> l(g_mu); curV = g_curVersion; curH = g_curHash; }
    bool available = false;
    std::string forcedMsg;   // overrides the default message when set
    if (ch == Channel::Stable) {
        int c = CompareVersions(curV, rel.version);
        if (c == 2) { checkFail("Could not compare versions (" + curV + " vs " + rel.tag + ")"); return; }
        available = c < 0;
    } else {
        // Only offer a nightly when we can positively tell it is a different, not-older build.
        std::string h7 = curH.substr(0, 7);
        for (char& c : h7) c = (char)tolower((unsigned char)c);
        if (!IsHexStr(curH, 7, 64)) forcedMsg = "Local build: can't compare with nightly";
        else if (!IsHexStr(rel.commit, 7, 7)) forcedMsg = "The nightly build doesn't say which commit it is, so it can't be compared";
        else {
            const int c = CompareVersions(rel.version, curV);
            if (c == 2) forcedMsg = "Can't compare the nightly version (" + rel.version + ") with " + curV;
            else available = h7 != rel.commit && c >= 0;
        }
    }
    std::lock_guard<std::mutex> l(g_mu);
    g_status.latest = rel;
    g_assetUrl = assetUrl;
    g_sigUrl = sigUrl; g_sigSize = sigSize;
    g_channel = ch;
    g_status.lastChecked = NowLocal();
    g_status.progress = 0;
    g_status.state = available ? State::Available : State::UpToDate;
    g_status.message = !forcedMsg.empty() ? forcedMsg : available
        ? (ch == Channel::Stable ? "Version " + rel.version + " is available" : "A newer main build (" + rel.commit + ") is available")
        : (ch == Channel::Stable ? "You are up to date (v" + curV + ")" : "You are on the latest main build");
}

// ---------------------------------------------------------------- download
static std::wstring FinalPath(const std::wstring& p)
{
    HANDLE h = CreateFileW(p.c_str(), 0, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING,
                           FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OPEN_REPARSE_POINT, nullptr);
    if (h == INVALID_HANDLE_VALUE) return L"";
    wchar_t buf[2048];
    DWORD n = GetFinalPathNameByHandleW(h, buf, 2048, FILE_NAME_NORMALIZED);
    CloseHandle(h);
    return (n && n < 2048) ? std::wstring(buf, n) : L"";
}

// Every entry under dir must be a plain file/dir (no reparse points) whose real path stays inside root.
static bool VerifyTree(const std::wstring& dir, const std::wstring& rootPrefix)
{
    WIN32_FIND_DATAW fd;
    HANDLE h = FindFirstFileW((dir + L"\\*").c_str(), &fd);
    if (h == INVALID_HANDLE_VALUE) return true;
    bool ok = true;
    do {
        const std::wstring n = fd.cFileName;
        if (n == L"." || n == L"..") continue;
        const std::wstring full = dir + L"\\" + n;
        if (fd.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT) { ok = false; break; }
        const std::wstring fp = FinalPath(full);
        if (fp.size() <= rootPrefix.size() || _wcsnicmp(fp.c_str(), rootPrefix.c_str(), rootPrefix.size()) != 0) { ok = false; break; }
        if ((fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) && !VerifyTree(full, rootPrefix)) { ok = false; break; }
    } while (FindNextFileW(h, &fd));
    FindClose(h);
    return ok;
}
static bool VerifyStaging(const std::wstring& staging)
{
    std::wstring root = FinalPath(staging);
    if (root.empty()) return false;
    if (root.back() != L'\\') root.push_back(L'\\');
    return VerifyTree(staging, root);
}

static bool IsReservedWinName(const std::string& comp)
{
    size_t dot = comp.find('.');
    std::string stem = (dot == std::string::npos) ? comp : comp.substr(0, dot);
    while (!stem.empty() && stem.back() == ' ') stem.pop_back();
    if (stem.empty() || stem.size() > 4) return false;
    static const char* kRes[] = {
        "CON", "PRN", "AUX", "NUL",
        "COM1", "COM2", "COM3", "COM4", "COM5", "COM6", "COM7", "COM8", "COM9",
        "LPT1", "LPT2", "LPT3", "LPT4", "LPT5", "LPT6", "LPT7", "LPT8", "LPT9"
    };
    for (const char* r : kRes) if (_stricmp(stem.c_str(), r) == 0) return true;
    return false;
}

static bool HasDisallowedExecutableExt(const std::string& comp)
{
    const size_t dot = comp.find_last_of('.');
    if (dot == std::string::npos) return false;
    const std::string ext = comp.substr(dot);
    static const char* kBadExts[] = { ".exe", ".dll", ".bat", ".cmd", ".ps1", ".vbs", ".scr", ".com", ".msi" };
    for (const char* b : kBadExts) if (_stricmp(ext.c_str(), b) == 0) return true;
    return false;
}

// Validates a relative archive/staged entry path against Zip Slip, Windows reserved names,
// control characters, and disallowed executable/script extensions.
static bool ValidateEntryPath(const std::string& rawName, bool isDirEntry, bool& isMainExe, std::string& why)
{
    isMainExe = false;
    if (rawName.empty() || rawName.size() > 240) { why = "entry path empty or too long"; return false; }
    if (rawName[0] == '/' || rawName[0] == '\\') { why = "entry path starts with separator"; return false; }
    for (char c : rawName) {
        if ((unsigned char)c < 0x20) { why = "entry path contains control character or NUL"; return false; }
        if (c == ':') { why = "entry path contains ':'"; return false; }
    }
    std::string name = rawName;
    if (isDirEntry && (name.back() == '/' || name.back() == '\\')) name.pop_back();
    if (name.empty()) { why = "empty directory entry path"; return false; }

    std::string lastComp;
    size_t compCount = 0;
    for (size_t i = 0; i <= name.size();) {
        size_t e = name.find_first_of("/\\", i);
        if (e == std::string::npos) e = name.size();
        const std::string comp = name.substr(i, e - i);
        if (comp.empty()) { why = "empty path component"; return false; }
        if (comp == "..") { why = "path traversal '..' component"; return false; }
        if (comp.back() == '.' || comp.back() == ' ') { why = "component ends with '.' or space"; return false; }
        if (IsReservedWinName(comp)) { why = "reserved Windows device name: " + comp; return false; }
        lastComp = comp;
        compCount++;
        if (e == name.size()) break;
        i = e + 1;
    }

    if (!isDirEntry && compCount == 1 && _stricmp(lastComp.c_str(), "simd_showcase.exe") == 0) {
        isMainExe = true;
        return true;
    }
    if (HasDisallowedExecutableExt(lastComp)) {
        why = "disallowed executable or script: " + rawName;
        return false;
    }
    return true;
}

// Pre-extraction ZIP validation: parses EOCD + every Central Directory entry (and matching Local File Header)
// BEFORE invoking any extractor, preventing Zip Slip, ZIP64 smuggling, zip bombs, Unix symlinks, and unexpected binaries.
static bool ValidateZipFile(const std::wstring& zipPath, std::string& why)
{
    auto rd16 = [](const uint8_t* p) -> uint16_t { return (uint16_t)(p[0] | ((uint16_t)p[1] << 8)); };
    auto rd32 = [](const uint8_t* p) -> uint32_t {
        return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
    };
    auto readAt = [](HANDLE h, uint64_t off, void* dst, DWORD len) -> bool {
        LARGE_INTEGER li{}; li.QuadPart = (LONGLONG)off;
        if (!SetFilePointerEx(h, li, nullptr, FILE_BEGIN)) return false;
        DWORD total = 0;
        while (total < len) {
            DWORD got = 0;
            if (!ReadFile(h, (uint8_t*)dst + total, len - total, &got, nullptr) || got == 0) return false;
            total += got;
        }
        return true;
    };

    HANDLE h = CreateFileW(zipPath.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_FLAG_RANDOM_ACCESS, nullptr);
    if (h == INVALID_HANDLE_VALUE) { why = "cannot open zip file"; return false; }
    struct Closer { HANDLE h; ~Closer() { if (h != INVALID_HANDLE_VALUE) CloseHandle(h); } } closer{ h };

    LARGE_INTEGER fsz{};
    if (!GetFileSizeEx(h, &fsz) || fsz.QuadPart < 22 || fsz.QuadPart > (512ll << 20)) {
        why = "corrupt or oversized zip file";
        return false;
    }
    const uint64_t fileLen = (uint64_t)fsz.QuadPart;
    const DWORD tailLen = (DWORD)(fileLen < 65557ull ? fileLen : 65557ull);
    std::vector<uint8_t> tail(tailLen);
    if (!readAt(h, fileLen - tailLen, tail.data(), tailLen)) { why = "could not read zip end-of-central-directory"; return false; }

    size_t eocdPos = std::string::npos;
    for (size_t pos = tailLen - 22; ; pos--) {
        if (rd32(tail.data() + pos) == 0x06054b50u) {
            const uint16_t cmtLen = rd16(tail.data() + pos + 20);
            if (pos + 22 + (size_t)cmtLen == tailLen) { eocdPos = pos; break; }
        }
        if (pos == 0) break;
    }
    if (eocdPos == std::string::npos) { why = "missing or truncated zip EOCD"; return false; }

    const uint64_t eocdOff = (fileLen - tailLen) + eocdPos;
    if (eocdOff >= 20) {
        uint8_t z64Loc[4];
        if (readAt(h, eocdOff - 20, z64Loc, 4) && rd32(z64Loc) == 0x07064b50u) {
            why = "ZIP64 archives are not supported";
            return false;
        }
    }

    const uint8_t* eocd = tail.data() + eocdPos;
    const uint16_t diskNum = rd16(eocd + 4);
    const uint16_t cdDisk = rd16(eocd + 6);
    const uint16_t entriesOnDisk = rd16(eocd + 8);
    const uint16_t totalEntries = rd16(eocd + 10);
    const uint32_t cdSize = rd32(eocd + 12);
    const uint32_t cdOff = rd32(eocd + 16);

    if (diskNum == 0xFFFFu || cdDisk == 0xFFFFu || entriesOnDisk == 0xFFFFu || totalEntries == 0xFFFFu ||
        cdSize == 0xFFFFFFFFu || cdOff == 0xFFFFFFFFu) {
        why = "ZIP64 archives are not supported";
        return false;
    }
    if (diskNum != 0 || cdDisk != 0 || entriesOnDisk != totalEntries) {
        why = "multi-disk zip archives are not supported";
        return false;
    }
    if (totalEntries == 0 || totalEntries > 256) {
        why = "unexpected zip entry count (" + std::to_string(totalEntries) + ")";
        return false;
    }
    if (cdSize == 0 || cdSize > (16u << 20) || (uint64_t)cdOff + (uint64_t)cdSize > eocdOff) {
        why = "corrupt zip central directory bounds";
        return false;
    }

    std::vector<uint8_t> cd(cdSize);
    if (!readAt(h, cdOff, cd.data(), cdSize)) { why = "could not read zip central directory"; return false; }

    constexpr uint64_t kMaxUncomp = 256ull << 20;
    uint64_t totalUncomp = 0;
    bool hasMainExe = false;
    size_t off = 0;
    for (uint16_t idx = 0; idx < totalEntries; idx++) {
        if (off + 46 > cd.size()) { why = "truncated central directory entry"; return false; }
        const uint8_t* p = cd.data() + off;
        if (rd32(p) != 0x02014b50u) { why = "invalid central directory signature"; return false; }
        const uint16_t verMadeBy = rd16(p + 4);
        const uint32_t compSize = rd32(p + 20);
        const uint32_t uncompSize = rd32(p + 24);
        const uint16_t nameLen = rd16(p + 28);
        const uint16_t extraLen = rd16(p + 30);
        const uint16_t cmtLen = rd16(p + 32);
        const uint16_t diskStart = rd16(p + 34);
        const uint32_t extAttr = rd32(p + 38);
        const uint32_t locOff = rd32(p + 42);

        if (compSize == 0xFFFFFFFFu || uncompSize == 0xFFFFFFFFu || locOff == 0xFFFFFFFFu || diskStart == 0xFFFFu) {
            why = "ZIP64 entry is not supported";
            return false;
        }
        if (diskStart != 0) { why = "multi-disk zip entry is not supported"; return false; }
        if (off + 46 + (size_t)nameLen + (size_t)extraLen + (size_t)cmtLen > cd.size()) {
            why = "truncated central directory variable fields";
            return false;
        }
        // Reject ZIP64 extended information extra field (header id 0x0001).
        for (size_t eo = 0; eo + 4 <= extraLen;) {
            const uint16_t eid = rd16(p + 46 + nameLen + eo);
            const uint16_t esz = rd16(p + 46 + nameLen + eo + 2);
            if (eid == 0x0001u) { why = "ZIP64 extra field is not supported"; return false; }
            if (eo + 4 + (size_t)esz > extraLen) break;
            eo += 4 + (size_t)esz;
        }
        if ((uint64_t)locOff + 30 + (uint64_t)nameLen > (uint64_t)cdOff) {
            why = "corrupt local file header offset";
            return false;
        }
        if ((uint64_t)uncompSize > kMaxUncomp || totalUncomp + (uint64_t)uncompSize > kMaxUncomp) {
            why = "uncompressed archive size exceeds 256 MiB limit";
            return false;
        }
        totalUncomp += uncompSize;

        bool isUnixDir = false;
        if ((verMadeBy >> 8) == 3) {
            const uint32_t mode = (extAttr >> 16) & 0170000u;
            if (mode != 0 && mode != 0100000u && mode != 0040000u) {
                why = "archive contains Unix symlink, FIFO, or device node";
                return false;
            }
            if (mode == 0040000u) isUnixDir = true;
        }

        const std::string name((const char*)(p + 46), nameLen);
        const bool endsWithSep = !name.empty() && (name.back() == '/' || name.back() == '\\');
        const bool isDosDir = ((verMadeBy >> 8) == 0 || (verMadeBy >> 8) == 10) && ((extAttr & 0x10u) != 0);
        const bool isDir = endsWithSep || isUnixDir || isDosDir;

        bool isMainExe = false;
        if (!ValidateEntryPath(name, isDir, isMainExe, why)) return false;
        if (isMainExe) hasMainExe = true;

        // Verify matching Local File Header to prevent CD/LFH filename differentials.
        uint8_t lfh[30];
        if (!readAt(h, locOff, lfh, 30) || rd32(lfh) != 0x04034b50u) {
            why = "corrupt local file header";
            return false;
        }
        const uint16_t lfhNameLen = rd16(lfh + 26);
        if (lfhNameLen != nameLen) { why = "local/central header filename length mismatch"; return false; }
        std::string lfhName(lfhNameLen, '\0');
        if (lfhNameLen > 0 && !readAt(h, (uint64_t)locOff + 30, &lfhName[0], lfhNameLen)) {
            why = "could not read local file header filename";
            return false;
        }
        if (lfhName != name) { why = "local/central header filename mismatch"; return false; }

        off += 46 + (size_t)nameLen + (size_t)extraLen + (size_t)cmtLen;
    }
    if (off != cd.size()) { why = "corrupt central directory size mismatch"; return false; }
    if (!hasMainExe) { why = "simd_showcase.exe not found at archive root"; return false; }
    return true;
}

static bool Extract(const std::wstring& zip, const std::wstring& staging, std::string& err)
{
    err.clear();
    if (!ValidateZipFile(zip, err)) return false;
    RemoveTree(staging);
    MakeDirs(staging);
    wchar_t sysDir[MAX_PATH];
    const UINT n = GetSystemDirectoryW(sysDir, MAX_PATH);
    if (n == 0 || n >= MAX_PATH) { err = "Could not locate Windows system directory"; return false; }
    const std::wstring sys(sysDir, n);
    const std::wstring tar = sys + L"\\tar.exe";
    const DWORD tarAttr = GetFileAttributesW(tar.c_str());
    const bool tarExists = (tarAttr != INVALID_FILE_ATTRIBUTES && !(tarAttr & FILE_ATTRIBUTE_DIRECTORY));
    int rc = -1;
    if (tarExists) {
        rc = RunHidden(L"\"" + tar + L"\" -xf \"" + zip + L"\" -C \"" + staging + L"\"", nullptr, 180000);
    } else if (!g_cancel.load()) {   // fallback only when tar.exe does not exist on disk
        // Paths travel in the child's environment, never inside the command string.
        const std::vector<std::wstring> env = { L"SU_ZIP=" + zip, L"SU_DEST=" + staging };
        rc = RunHidden(L"\"" + sys + L"\\WindowsPowerShell\\v1.0\\powershell.exe\" -NoProfile -NonInteractive -Command "
                       L"\"Expand-Archive -LiteralPath $env:SU_ZIP -DestinationPath $env:SU_DEST -Force\"", nullptr, 180000, &env);
    }
    if (rc != 0) { err = "Archive extraction failed"; return false; }
    if (!VerifyStaging(staging)) { err = "Extracted archive failed staging verification"; return false; }
    const DWORD exeAttr = GetFileAttributesW((staging + L"\\simd_showcase.exe").c_str());
    if (exeAttr == INVALID_FILE_ATTRIBUTES || (exeAttr & (FILE_ATTRIBUTE_DIRECTORY | FILE_ATTRIBUTE_REPARSE_POINT))) {
        err = "simd_showcase.exe not found in the zip";
        return false;
    }
    return true;
}

static void DownloadWork()
{
    Release rel; std::string url, sigUrl; Channel channel; uint64_t sigSize;
    { std::lock_guard<std::mutex> l(g_mu); rel = g_status.latest; url = g_assetUrl; sigUrl = g_sigUrl; sigSize = g_sigSize; channel = g_channel; g_status.progress = 0; }
    auto setSig = [](SignatureStatus s) { std::lock_guard<std::mutex> l(g_mu); g_status.latest.signatureStatus = s; };
    // The name comes from the network: whitelist [A-Za-z0-9._-] only.
    bool nameOk = !rel.assetName.empty() && rel.assetName.size() <= 128 && rel.assetName[0] != '.';
    for (char c : rel.assetName) if (!(isalnum((unsigned char)c) && (unsigned char)c < 128) && c != '.' && c != '_' && c != '-') nameOk = false;
    if (!nameOk) { SetError("Invalid asset name"); return; }
    if (url.empty() || url.compare(0, strlen(kSigAssetPrefix), kSigAssetPrefix) != 0) {
        SetError("Invalid asset download URL"); return;
    }
    if (!IsHexStr(rel.sha256, 64, 64)) {
        SetError("This release has no SHA-256 digest, so it can't be verified; download it manually from the Releases page."); return;
    }
    if (rel.assetSize == 0 || rel.assetSize > (500ull << 20)) {
        SetError("The release asset has an unexpected size (" + std::to_string(rel.assetSize) + " bytes); refusing to download"); return;
    }
    // Signature policy. Nightly is CI-built and unsigned by design (SHA-256 only).
    // All Stable releases unconditionally require a valid maintainer signature (v2 required for > 0.9.0; v1 allowed only for exact 0.9.0).
    std::string sigText;
    if (channel == Channel::Stable) {
        if (!rel.hasSignature || sigUrl.empty()) {
            if (SignatureRequired()) {
                setSig(SignatureStatus::Unsigned);
                SetError("Unsigned release: " + rel.tag + " has no signature file, so it can't be trusted. Refusing to install."); return;
            }
        } else {
            // Same download path as the zip (HTTPS only, credentials never leave api.github.com), plus: it must be one of this
            // repository's release assets, and it is capped at kMaxSigBytes.
            bool sigBad = sigUrl.compare(0, strlen(kSigAssetPrefix), kSigAssetPrefix) != 0 || sigSize == 0 || sigSize > kMaxSigBytes;
            if (!sigBad) {
                bool tooBigSig = false;
                HttpResult sr = AuthedGet(sigUrl, "application/octet-stream", [&](const char* d, size_t n, uint64_t) {
                    if (sigText.size() + n > kMaxSigBytes) { tooBigSig = true; return false; }
                    sigText.append(d, n); return true; }, true);
                if (!Ok(sr) || tooBigSig || sigText.empty()) {
                    if (g_cancel.load()) { SetError("Cancelled"); return; }
                    sigBad = true;
                }
            }
            if (sigBad) { setSig(SignatureStatus::Invalid); SetError("Could not fetch a valid signature file for this release. Refusing to install."); return; }
        }
    } else {
        setSig(SignatureStatus::Unsigned);
    }

    const std::wstring dir = UpdatesDir();
    MakeDirs(dir);
    const std::wstring zip = dir + L"\\" + Widen(rel.assetName);
    DeleteFileW(zip.c_str());
    RemoveTree(StagingDir());

    HANDLE f = INVALID_HANDLE_VALUE; uint64_t written = 0; Sha256 sha; bool writeFail = false, tooBig = false;
    HttpResult r = AuthedGet(url, "application/octet-stream", [&](const char* d, size_t n, uint64_t clen) {
        if (written + n > rel.assetSize) { tooBig = true; return false; }
        if (f == INVALID_HANDLE_VALUE) {
            f = CreateFileW(zip.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
            if (f == INVALID_HANDLE_VALUE) { writeFail = true; return false; }
        }
        DWORD w = 0;
        if (!WriteFile(f, d, (DWORD)n, &w, nullptr) || w != n) { writeFail = true; return false; }
        sha.update(d, n); written += n;
        const uint64_t total = clen ? clen : rel.assetSize;
        if (total) { std::lock_guard<std::mutex> l(g_mu); g_status.progress = (float)((double)written / (double)total); if (g_status.progress > 1) g_status.progress = 1; }
        return true; }, true);
    if (f != INVALID_HANDLE_VALUE) CloseHandle(f);
    auto fail = [&](const std::string& m) { DeleteFileW(zip.c_str()); SetError(m); };
    if (writeFail) { fail("Could not write the update file"); return; }
    if (tooBig) { fail("Download is larger than the size GitHub reported; aborted"); return; }
    if (!Ok(r)) { fail(HttpMessage(r)); return; }
    if (written != rel.assetSize) { fail("Download size mismatch (" + std::to_string(written) + " of " + std::to_string(rel.assetSize) + " bytes)"); return; }
    const std::string got = sha.finish();
    if (got != rel.sha256) { fail("Checksum mismatch: the download is corrupt or was tampered with"); return; }
    SignatureStatus sigResult = channel == Channel::Stable ? SignatureStatus::Invalid : SignatureStatus::Unsigned;
    if (channel == Channel::Stable) {
        std::string why;
        const bool allowV1 = (rel.version == "0.9.0");
        sigResult = VerifySignatureText(sigText, got, rel.tag, rel.assetName, allowV1, why);
        setSig(sigResult);
        if (sigResult != SignatureStatus::Verified) { fail("Signature check FAILED (" + why + "). The download was deleted; refusing to install."); return; }
    }

    SetStatus(State::Downloading, "Unpacking...");
    std::string extractErr;
    if (!Extract(zip, StagingDir(), extractErr)) {
        RemoveTree(StagingDir());
        fail(g_cancel.load() ? "Cancelled" : ("Could not unpack the update (" + (extractErr.empty() ? std::string("invalid archive") : extractErr) + ")"));
        return;
    }
    std::lock_guard<std::mutex> l(g_mu);
    g_status.progress = 1;
    g_status.latest.verified = true;
    g_status.state = State::Ready;
    g_status.latest.signatureStatus = sigResult;
    g_status.message = sigResult == SignatureStatus::Verified ? "Downloaded and verified (SHA-256 + maintainer signature)"
                     : "Downloaded and verified (SHA-256). Nightly builds are not signed.";
}

// ---------------------------------------------------------------- worker control
void CheckAsync(Channel ch)
{
    std::thread prev;
    {
        std::lock_guard<std::mutex> l(g_mu);
        if (g_busy.load() || g_cancel.load()) return;
        if (g_status.state == State::Downloading || g_status.state == State::Installing) return;
        prev = std::move(g_worker);
        g_assetUrl.clear();
        g_sigUrl.clear();
        g_sigSize = 0;
        g_status.state = State::Checking;
        g_status.message = "Checking for updates...";
        g_busy = true;
        g_worker = std::thread([ch]() { CheckWork(ch); g_busy = false; });
    }
    if (prev.joinable()) prev.join();
}

static void DownloadAsyncImpl(bool allowSameVersion)
{
    std::thread prev;
    {
        std::lock_guard<std::mutex> l(g_mu);
        if (g_busy.load() || g_cancel.load()) return;
        const bool okState = g_status.state == State::Available || g_status.state == State::Error
                          || (allowSameVersion && g_status.state == State::UpToDate);
        if (!okState || g_assetUrl.empty()) return;
        prev = std::move(g_worker);
        g_status.state = State::Downloading;
        g_status.progress = 0;
        g_status.message = "Downloading...";
        g_busy = true;
        g_worker = std::thread([]() { DownloadWork(); g_busy = false; });
    }
    if (prev.joinable()) prev.join();
}

void DownloadAsync() { DownloadAsyncImpl(false); }

// ---------------------------------------------------------------- install
// %LOCALAPPDATA%\SimdShowcase\updates\old_files.txt: full paths (UTF-8, one per line) of the ".old" files an
// install left behind. Only these are ever deleted.
static std::wstring ManifestFile() { return UpdatesDir() + L"\\old_files.txt"; }

static std::vector<std::wstring> ReadManifest()
{
    std::vector<std::wstring> v;
    HANDLE h = CreateFileW(ManifestFile().c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, 0, nullptr);
    if (h == INVALID_HANDLE_VALUE) return v;
    std::string txt(1 << 20, '\0'); DWORD got = 0;
    ReadFile(h, &txt[0], (DWORD)txt.size(), &got, nullptr);
    CloseHandle(h);
    txt.resize(got);
    size_t i = 0;
    while (i < txt.size()) {
        size_t e = txt.find('\n', i); if (e == std::string::npos) e = txt.size();
        std::string line = Trim(txt.substr(i, e - i));
        if (!line.empty()) v.push_back(Widen(line));
        i = e + 1;
    }
    return v;
}
static bool WriteManifest(const std::vector<std::wstring>& v)
{
    if (v.empty()) { DeleteFileW(ManifestFile().c_str()); return true; }
    std::string txt;
    for (auto& p : v) txt += Narrow(p) + "\n";
    MakeDirs(UpdatesDir());
    const std::wstring tmp = ManifestFile() + L".tmp";
    HANDLE h = CreateFileW(tmp.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h == INVALID_HANDLE_VALUE) return false;
    DWORD w = 0;
    bool ok = WriteFile(h, txt.data(), (DWORD)txt.size(), &w, nullptr) && w == txt.size();
    CloseHandle(h);
    ok = ok && MoveFileExW(tmp.c_str(), ManifestFile().c_str(), MOVEFILE_REPLACE_EXISTING);
    if (!ok) DeleteFileW(tmp.c_str());
    return ok;
}
// True when p is "<dir>\...\name.old" with no ".." component, no '/' or extra ':', and FinalPath stays inside dir.
static bool IsOldFileUnder(const std::wstring& p, const std::wstring& dir)
{
    if (dir.empty()) return false;
    std::wstring dirNorm = dir;
    while (dirNorm.size() > 3 && dirNorm.back() == L'\\') dirNorm.pop_back();
    const bool dirHasSlash = !dirNorm.empty() && dirNorm.back() == L'\\';
    const size_t relStart = dirHasSlash ? dirNorm.size() : dirNorm.size() + 1;
    if (p.size() < relStart + 5) return false;
    if (_wcsnicmp(p.c_str(), dirNorm.c_str(), dirNorm.size()) != 0) return false;
    if (!dirHasSlash && p[dirNorm.size()] != L'\\') return false;
    if (_wcsicmp(p.c_str() + p.size() - 4, L".old") != 0) return false;
    if (p.find(L'/') != std::wstring::npos) return false;
    if (p.find(L':', relStart) != std::wstring::npos) return false;
    size_t i = relStart;
    while (i <= p.size()) {
        size_t e = p.find(L'\\', i); if (e == std::wstring::npos) e = p.size();
        if (p.compare(i, e - i, L"..") == 0 || p.compare(i, e - i, L".") == 0 || e == i) return false;
        i = e + 1;
    }
    const DWORD a = GetFileAttributesW(p.c_str());
    if (a != INVALID_FILE_ATTRIBUTES) {
        std::wstring fpDir = FinalPath(dir);
        std::wstring fpP = FinalPath(p);
        if (fpDir.empty() || fpP.empty()) return false;
        if (fpDir.back() != L'\\') fpDir.push_back(L'\\');
        if (fpP.size() <= fpDir.size() || _wcsnicmp(fpP.c_str(), fpDir.c_str(), fpDir.size()) != 0) return false;
    }
    return true;
}

static void CleanupOldFiles()
{
    const std::wstring dir = DirOf(ExePath());
    for (int attempt = 0; attempt < 8 && !g_cancel.load() && !g_stopCleaner.load(); attempt++) {
        std::vector<std::wstring> listed = ReadManifest(), left;
        if (listed.empty()) return;
        for (auto& p : listed) {
            if (!IsOldFileUnder(p, dir)) continue;   // not ours: drop from the list without touching it
            const DWORD a = GetFileAttributesW(p.c_str());
            if (a == INVALID_FILE_ATTRIBUTES) continue;                       // already gone
            if (a & (FILE_ATTRIBUTE_DIRECTORY | FILE_ATTRIBUTE_REPARSE_POINT)) continue;
            SetFileAttributesW(p.c_str(), FILE_ATTRIBUTE_NORMAL);
            if (!DeleteFileW(p.c_str())) left.push_back(p);
        }
        WriteManifest(left);   // removes the manifest when nothing is left
        if (left.empty()) return;
        for (int i = 0; i < 20 && !g_cancel.load() && !g_stopCleaner.load(); i++) Sleep(100);
    }
}

static std::wstring QuoteArg(const std::wstring& arg)
{
    if (!arg.empty() && arg.find_first_of(L" \t\n\v\"") == std::wstring::npos) return arg;
    std::wstring out = L"\"";
    size_t bs = 0;
    for (wchar_t c : arg) {
        if (c == L'\\') { bs++; }
        else if (c == L'"') { out.append(bs * 2 + 1, L'\\'); out.push_back(L'"'); bs = 0; }
        else { out.append(bs, L'\\'); bs = 0; out.push_back(c); }
    }
    out.append(bs * 2, L'\\');
    out.push_back(L'"');
    return out;
}

bool InstallAndRestart()
{
    std::thread cleaner;
    std::string assetName;
    {
        std::lock_guard<std::mutex> l(g_mu);
        if (g_busy.load() || g_status.state != State::Ready) return false;
        g_status.state = State::Installing; g_status.message = "Installing...";
        cleaner = std::move(g_cleaner);
        assetName = g_status.latest.assetName;
    }
    g_stopCleaner = true;
    if (cleaner.joinable()) cleaner.join();

    const std::wstring exe = ExePath();
    const std::wstring dir = DirOf(exe);
    const std::wstring staging = StagingDir();
    if (!VerifyStaging(staging)) {
        SetError("Staged update failed integrity verification");
        return false;
    }
    std::vector<std::wstring> files;
    ListFiles(staging, L"", files);
    bool hasExe = false;
    for (auto& f : files) {
        bool isMainExe = false;
        std::string why;
        if (!ValidateEntryPath(Narrow(f), false, isMainExe, why)) {
            SetError("Unsafe file in staged update (" + why + ")");
            return false;
        }
        if (isMainExe) hasExe = true;
    }
    if (!hasExe) { SetError("Staged update is missing simd_showcase.exe"); return false; }

    struct Done { std::wstring dest; bool hadOld; };
    std::vector<Done> done;
    auto rollback = [&]() -> bool {
        bool fullRollback = true;
        for (auto it = done.rbegin(); it != done.rend(); ++it) {
            SetFileAttributesW(it->dest.c_str(), FILE_ATTRIBUTE_NORMAL);
            if (!DeleteFileW(it->dest.c_str()) && GetLastError() != ERROR_FILE_NOT_FOUND) fullRollback = false;
            if (it->hadOld) {
                if (!MoveFileExW((it->dest + L".old").c_str(), it->dest.c_str(), MOVEFILE_REPLACE_EXISTING)) fullRollback = false;
            }
        }
        return fullRollback;
    };

    std::string failMsg;
    // A renamed exe (e.g. simd-showcase-0.9.2-portable.exe) is a single-file install: replace only
    // that file with the new simd_showcase.exe and do not scatter the zip's other files next to it.
    const std::wstring exeName = exe.substr(exe.find_last_of(L"\\/") + 1);
    const bool singleFile = _wcsicmp(exeName.c_str(), L"simd_showcase.exe") != 0;
    for (auto& rel : files) {
        const bool isMain = _wcsicmp(rel.c_str(), L"simd_showcase.exe") == 0;
        if (singleFile && !isMain) continue;
        const std::wstring src = staging + L"\\" + rel, dest = (singleFile && isMain) ? exe : JoinPath(dir, rel), old = dest + L".old";
        const size_t sl = dest.find_last_of(L'\\');
        if (sl != std::wstring::npos) MakeDirs(dest.substr(0, sl));
        bool hadOld = false;
        if (GetFileAttributesW(dest.c_str()) != INVALID_FILE_ATTRIBUTES) {
            SetFileAttributesW(old.c_str(), FILE_ATTRIBUTE_NORMAL);
            if (!MoveFileExW(dest.c_str(), old.c_str(), MOVEFILE_REPLACE_EXISTING)) { failMsg = "Could not move aside " + Narrow(rel) + " (error " + std::to_string(GetLastError()) + ")"; break; }
            hadOld = true;
        }
        done.push_back({ dest, hadOld });
        if (!CopyFileW(src.c_str(), dest.c_str(), FALSE)) { failMsg = "Could not copy " + Narrow(rel) + " (error " + std::to_string(GetLastError()) + ")"; break; }
    }
    if (!failMsg.empty()) {   // roll back
        const bool rbOk = rollback();
        SetError(rbOk ? ("Update failed and was rolled back: " + failMsg)
                      : ("Update failed and rollback was incomplete (some files may need manual repair): " + failMsg));
        { std::lock_guard<std::mutex> l(g_mu); g_status.progress = 0; }
        return false;
    }

    // Record the renamed files so the next start deletes exactly these (and nothing else).
    const std::vector<std::wstring> priorManifest = ReadManifest();
    {
        std::vector<std::wstring> all = priorManifest;
        for (auto& d : done) if (d.hadOld) all.push_back(d.dest + L".old");
        WriteManifest(all);
    }

    const std::wstring rawCmd = g_relaunchOverride.empty() ? std::wstring(GetCommandLineW()) : g_relaunchOverride;
    std::wstring cmd;
    int argc = 0;
    if (LPWSTR* argv = CommandLineToArgvW(rawCmd.c_str(), &argc)) {
        for (int i = 0; i < argc; i++) {
            const std::wstring arg = argv[i];
            if (i > 0 && arg.rfind(L"--waitpid=", 0) == 0) continue;
            if (!cmd.empty()) cmd.push_back(L' ');
            cmd += QuoteArg(arg);
        }
        LocalFree(argv);
    }
    if (cmd.empty()) cmd = QuoteArg(exe);
    cmd += L" --waitpid=" + std::to_wstring(GetCurrentProcessId());
    STARTUPINFOW si{}; si.cb = sizeof si; PROCESS_INFORMATION pi{};
    cmd.push_back(L'\0');
    if (!CreateProcessW(exe.c_str(), &cmd[0], nullptr, nullptr, FALSE, 0, nullptr, dir.c_str(), &si, &pi)) {
        const DWORD ec = GetLastError();
        WriteManifest(priorManifest);
        const bool rbOk = rollback();
        SetError(rbOk ? ("Installed files but could not restart (error " + std::to_string(ec) + "); rolled back")
                      : ("Installed files but could not restart (error " + std::to_string(ec) + "); rollback was incomplete"));
        return false;
    }
    CloseHandle(pi.hThread); CloseHandle(pi.hProcess);
    RemoveTree(staging);
    if (!assetName.empty() && assetName.find_first_of("\\/:") == std::string::npos) {
        DeleteFileW((UpdatesDir() + L"\\" + Widen(assetName)).c_str());
    }
    SetStatus(State::Installing, "Restarting...");
    return true;
}

// ---------------------------------------------------------------- lifecycle
Status GetStatus()
{
    std::lock_guard<std::mutex> l(g_mu);
    return g_status;
}

void Init(const char* currentVersion, const char* gitHash)
{
    Shutdown();
    g_cancel = false;
    g_stopCleaner = false;
    {
        std::lock_guard<std::mutex> l(g_mu);
        g_curVersion = currentVersion ? currentVersion : "0.0.0";
        g_curHash = gitHash ? gitHash : "";
        g_status = Status();
        g_cleaner = std::thread(CleanupOldFiles);
    }
}

void Shutdown()
{
    g_cancel = true;
    g_stopCleaner = true;
    {
        std::lock_guard<std::mutex> l(g_httpMu);
        if (g_httpReq) {
            WinHttpCloseHandle(g_httpReq);
            g_httpReq = nullptr;
        }
    }
    std::thread w, c;
    { std::lock_guard<std::mutex> l(g_mu); w = std::move(g_worker); c = std::move(g_cleaner); }
    if (w.joinable()) w.join();
    if (c.joinable()) c.join();
    {
        std::lock_guard<std::mutex> l(g_mu);
        WipeString(g_savedToken);
        WipeString(g_activeToken);
        g_savedLoaded = false;
        g_authSource = "anonymous";
    }
}

// ---------------------------------------------------------------- self-test
static FILE* g_log = nullptr;
static void Out(const char* fmt, ...)
{
    va_list a; va_start(a, fmt); std::vprintf(fmt, a); va_end(a);
    if (g_log) { va_start(a, fmt); std::vfprintf(g_log, fmt, a); va_end(a); }
}
static const char* StateName(State s)
{
    static const char* n[] = { "Idle", "Checking", "UpToDate", "Available", "Downloading", "Ready", "Installing", "Error" };
    return n[(int)s];
}
static void WaitWhile(State a, State b = State::Idle)
{
    const auto t0 = std::chrono::steady_clock::now();
    for (;;) {
        const State s = GetStatus().state;
        if (s != a && s != b) return;
        if (std::chrono::steady_clock::now() - t0 > std::chrono::seconds(300)) return;
        Sleep(100);
    }
}
static void PrintStatus(const char* label)
{
    const Status s = GetStatus();
    Out("[%s] state=%s msg=%s\n", label, StateName(s.state), s.message.c_str());
    Out("  tag=%s version=%s commit=%s\n", s.latest.tag.c_str(), s.latest.version.c_str(), s.latest.commit.c_str());
    Out("  asset=%s size=%llu sha256=%s verified=%d published=%s\n", s.latest.assetName.c_str(), (unsigned long long)s.latest.assetSize, s.latest.sha256.c_str(), (int)s.latest.verified, s.latest.publishedAt.c_str());
    static const char* sn[] = { "Unsigned", "Verified", "Invalid", "NotRequired" };
    // Before a download the signature hasn't been checked yet: don't call a signed release "Unsigned".
    const bool pending = s.latest.signatureStatus == SignatureStatus::Unsigned && s.latest.hasSignature && s.state != State::Ready;
    Out("  signature=%s sigAsset=%d\n", pending ? "Pending (checked on download)" : sn[(int)s.latest.signatureStatus], (int)s.latest.hasSignature);
    Out("  auth=%s lastChecked=%s\n", AuthSource().c_str(), s.lastChecked.c_str());
}

// Helper to build a minimal stored ZIP in memory for ValidateZipFile offline unit tests.
struct TestZipEntry {
    std::string name;
    std::string data;
    uint16_t verMadeBy = 20;
    uint32_t extAttr = 0;
};
static bool WriteTestZip(const std::wstring& path, const std::vector<TestZipEntry>& entries)
{
    auto wr16 = [](std::vector<uint8_t>& b, uint16_t v) { b.push_back((uint8_t)(v & 0xFF)); b.push_back((uint8_t)(v >> 8)); };
    auto wr32 = [](std::vector<uint8_t>& b, uint32_t v) {
        b.push_back((uint8_t)(v & 0xFF)); b.push_back((uint8_t)((v >> 8) & 0xFF));
        b.push_back((uint8_t)((v >> 16) & 0xFF)); b.push_back((uint8_t)((v >> 24) & 0xFF));
    };
    std::vector<uint8_t> buf, cd;
    for (const auto& e : entries) {
        const uint32_t lfhOff = (uint32_t)buf.size();
        // Local File Header
        wr32(buf, 0x04034b50u); wr16(buf, 20); wr16(buf, 0); wr16(buf, 0);
        wr16(buf, 0); wr16(buf, 0); wr32(buf, 0);
        wr32(buf, (uint32_t)e.data.size()); wr32(buf, (uint32_t)e.data.size());
        wr16(buf, (uint16_t)e.name.size()); wr16(buf, 0);
        buf.insert(buf.end(), e.name.begin(), e.name.end());
        buf.insert(buf.end(), e.data.begin(), e.data.end());
        // Central Directory Header
        wr32(cd, 0x02014b50u); wr16(cd, e.verMadeBy); wr16(cd, 20); wr16(cd, 0); wr16(cd, 0);
        wr16(cd, 0); wr16(cd, 0); wr32(cd, 0);
        wr32(cd, (uint32_t)e.data.size()); wr32(cd, (uint32_t)e.data.size());
        wr16(cd, (uint16_t)e.name.size()); wr16(cd, 0); wr16(cd, 0);
        wr16(cd, 0); wr16(cd, 0); wr32(cd, e.extAttr); wr32(cd, lfhOff);
        cd.insert(cd.end(), e.name.begin(), e.name.end());
    }
    const uint32_t cdOff = (uint32_t)buf.size();
    const uint32_t cdSize = (uint32_t)cd.size();
    buf.insert(buf.end(), cd.begin(), cd.end());
    // End of Central Directory
    wr32(buf, 0x06054b50u); wr16(buf, 0); wr16(buf, 0);
    wr16(buf, (uint16_t)entries.size()); wr16(buf, (uint16_t)entries.size());
    wr32(buf, cdSize); wr32(buf, cdOff); wr16(buf, 0);

    HANDLE h = CreateFileW(path.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h == INVALID_HANDLE_VALUE) return false;
    DWORD w = 0;
    const BOOL ok = WriteFile(h, buf.data(), (DWORD)buf.size(), &w, nullptr) && w == buf.size();
    CloseHandle(h);
    return ok != 0;
}

static int RunOfflineUnitTests()
{
    int failures = 0;
    auto check = [&](const char* name, bool cond) {
        Out("unit %-44s %s\n", name, cond ? "ok" : "WRONG");
        if (!cond) failures++;
    };

    // Signature policy & parser tests
    check("SignatureRequired always true", SignatureRequired());
    const std::string fakeHash(64, 'a');
    const std::string validB64(86, 'A');
    const std::string sig64B64 = validB64 + "==";
    {
        std::string why;
        const std::string v1 = "simd-showcase-signature v1 key=7a2a44041b25ded2\n" + sig64B64 + "\n";
        check("v1 rejected when allowV1=false", VerifySignatureText(v1, fakeHash, "v0.9.1", "a.zip", false, why) == SignatureStatus::Invalid && why.find("v2 required") != std::string::npos);
        why.clear();
        const std::string v2 = "simd-showcase-signature v2 key=7a2a44041b25ded2\n" + sig64B64 + "\n";
        check("v2 rejected without tag/asset", VerifySignatureText(v2, fakeHash, "", "", true, why) == SignatureStatus::Invalid && why.find("tag and asset") != std::string::npos);
        why.clear();
        const std::string badB64 = "simd-showcase-signature v2 key=7a2a44041b25ded2\n" + std::string(80, 'A') + "==\n";
        check("v2 rejects non-88-char base64", VerifySignatureText(badB64, fakeHash, "v1.0.0", "a.zip", false, why) == SignatureStatus::Invalid && why.find("malformed signature data") != std::string::npos);
        why.clear();
        const std::string badKey = "simd-showcase-signature v2 key=0000000000000000\n" + sig64B64 + "\n";
        check("v2 rejects unknown key id", VerifySignatureText(badKey, fakeHash, "v1.0.0", "a.zip", false, why) == SignatureStatus::Invalid && why.find("unknown key") != std::string::npos);
    }
    // Live ephemeral P-256 v2 canonical manifest round-trip (proves tag/asset binding)
    {
        BCRYPT_ALG_HANDLE alg = nullptr; BCRYPT_KEY_HANDLE key = nullptr;
        bool signOk = false, verifyGood = false, verifyWrongTag = false, verifyWrongAsset = false;
        if (BCryptOpenAlgorithmProvider(&alg, BCRYPT_ECDSA_P256_ALGORITHM, nullptr, 0) == 0) {
            if (BCryptGenerateKeyPair(alg, &key, 256, 0) == 0 && BCryptFinalizeKeyPair(key, 0) == 0) {
                unsigned char pub[72]; ULONG pubLen = 0;
                if (BCryptExportKey(key, nullptr, BCRYPT_ECCPUBLIC_BLOB, pub, sizeof pub, &pubLen, 0) == 0 && pubLen == 72) {
                    const std::string mGood = BuildV2Manifest("v1.0.0", "simd-showcase-1.0.0-win64.zip", fakeHash);
                    const std::string mTag  = BuildV2Manifest("v1.0.1", "simd-showcase-1.0.0-win64.zip", fakeHash);
                    const std::string mAst  = BuildV2Manifest("v1.0.0", "other.zip", fakeHash);
                    auto sha32 = [](const std::string& s, unsigned char out[32]) {
                        Sha256 sh; sh.update(s.data(), s.size()); return HexToBytes(sh.finish(), out, 32);
                    };
                    unsigned char hGood[32], hTag[32], hAst[32], sig[64]; ULONG sigLen = 0;
                    if (sha32(mGood, hGood) && sha32(mTag, hTag) && sha32(mAst, hAst) &&
                        BCryptSignHash(key, nullptr, hGood, 32, sig, sizeof sig, &sigLen, 0) == 0 && sigLen == 64) {
                        signOk = true;
                        verifyGood = VerifyWithKey(pub, 72, hGood, sig);
                        verifyWrongTag = VerifyWithKey(pub, 72, hTag, sig);
                        verifyWrongAsset = VerifyWithKey(pub, 72, hAst, sig);
                    }
                }
                BCryptDestroyKey(key);
            }
            BCryptCloseAlgorithmProvider(alg, 0);
        }
        check("v2 P-256 manifest verify + tag/asset bind", signOk && verifyGood && !verifyWrongTag && !verifyWrongAsset);
    }

    // JSON parser hardening tests
    {
        J j;
        check("JSON rejects \\u0000", !ParseJson("{\"a\":\"\\u0000\"}", j));
        check("JSON rejects lone high surrogate", !ParseJson("{\"a\":\"\\uD800\"}", j));
        check("JSON rejects bad low surrogate", !ParseJson("{\"a\":\"\\uD800\\u0041\"}", j));
        check("JSON rejects unescaped control char", !ParseJson(std::string("{\"a\":\"\x01\"}"), j));
        check("JSON rejects trailing garbage", !ParseJson("{} trailing", j));
        check("JSON accepts valid surrogate pair", ParseJson("{\"a\":\"\\uD83D\\uDE00\"}  ", j) && j.str("a").size() == 4);
    }

    // Pre-extraction ZIP validation tests
    {
        wchar_t tmpDir[MAX_PATH];
        const DWORD tn = GetTempPathW(MAX_PATH, tmpDir);
        const std::wstring base = (tn > 0 && tn < MAX_PATH) ? JoinPath(std::wstring(tmpDir, tn), L"simd_zip_test_") : JoinPath(UpdatesDir(), L"simd_zip_test_");
        auto testZip = [&](const char* label, const std::vector<TestZipEntry>& entries, bool expectValid) {
            const std::wstring p = base + std::to_wstring(GetCurrentProcessId()) + L".zip";
            std::string why;
            const bool wrote = WriteTestZip(p, entries);
            const bool ok = wrote && ValidateZipFile(p, why);
            DeleteFileW(p.c_str());
            check(label, wrote && (ok == expectValid));
        };
        testZip("ZIP valid root simd_showcase.exe + readme", { {"simd_showcase.exe", "MZ"}, {"README.txt", "hi"} }, true);
        testZip("ZIP rejects Zip Slip ../evil.txt", { {"simd_showcase.exe", "MZ"}, {"../evil.txt", "x"} }, false);
        testZip("ZIP rejects nested ..\\..\\evil.txt", { {"simd_showcase.exe", "MZ"}, {"a\\..\\..\\evil.txt", "x"} }, false);
        testZip("ZIP rejects leading slash /evil.txt", { {"simd_showcase.exe", "MZ"}, {"/evil.txt", "x"} }, false);
        testZip("ZIP rejects colon C:evil.txt", { {"simd_showcase.exe", "MZ"}, {"C:evil.txt", "x"} }, false);
        testZip("ZIP rejects trailing dot", { {"simd_showcase.exe", "MZ"}, {"foo.", "x"} }, false);
        testZip("ZIP rejects reserved CON.txt", { {"simd_showcase.exe", "MZ"}, {"sub/CON.txt", "x"} }, false);
        testZip("ZIP rejects extra .dll", { {"simd_showcase.exe", "MZ"}, {"evil.dll", "x"} }, false);
        testZip("ZIP rejects extra .ps1", { {"simd_showcase.exe", "MZ"}, {"run.ps1", "x"} }, false);
        testZip("ZIP rejects Unix symlink", { {"simd_showcase.exe", "MZ"}, {"link", "target", (uint16_t)(3u << 8), (uint32_t)(0120777u << 16)} }, false);
        testZip("ZIP rejects missing simd_showcase.exe", { {"README.txt", "hi"} }, false);
    }

    // DirOf drive root test
    check("DirOf preserves drive root C:\\", DirOf(L"C:\\simd_showcase.exe") == L"C:\\");
    return failures;
}

int RunUpdaterSelfTest()
{
    std::wstring logPath = JoinPath(DirOf(ExePath()), L"updatetest.txt");
    _wfopen_s(&g_log, logPath.c_str(), L"w");
    auto closeLog = [&]() { if (g_log) { fclose(g_log); g_log = nullptr; } };
    if (AttachConsole(ATTACH_PARENT_PROCESS) || AllocConsole()) {
        FILE* f; freopen_s(&f, "CONOUT$", "w", stdout);
    }
    const std::wstring cl = GetCommandLineW();
    auto argValue = [&](const wchar_t* name) -> std::wstring {   // --name=value or --name="value with spaces"
        const size_t k = cl.find(name);
        if (k == std::wstring::npos) return L"";
        size_t s = k + wcslen(name);
        if (s < cl.size() && cl[s] == L'"') { size_t e = cl.find(L'"', s + 1); return cl.substr(s + 1, e == std::wstring::npos ? std::wstring::npos : e - s - 1); }
        size_t e = cl.find_first_of(L" \t", s);
        return cl.substr(s, e == std::wstring::npos ? std::wstring::npos : e - s);
    };
    const std::wstring sigFile = argValue(L"--sigfile="), zipFile = argValue(L"--zipfile=");
    if (!sigFile.empty() || !zipFile.empty()) {   // offline: verify a local zip + .sig against the embedded keys
        auto slurp = [](const std::wstring& p, std::string& out, size_t cap) {
            HANDLE h = CreateFileW(p.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
            if (h == INVALID_HANDLE_VALUE) return false;
            char buf[65536]; DWORD got; bool ok = true;
            while (ReadFile(h, buf, sizeof buf, &got, nullptr) && got) { if (out.size() + got > cap) { ok = false; break; } out.append(buf, got); }
            CloseHandle(h); return ok;
        };
        std::string zipBytes, sigText, why;
        if (!slurp(zipFile, zipBytes, 600u << 20) || !slurp(sigFile, sigText, kMaxSigBytes)) {
            Out("SIGTEST ERROR: cannot read the files (or .sig over %u bytes)\n", (unsigned)kMaxSigBytes);
            closeLog();
            return 2;
        }
        const std::string tag = Narrow(argValue(L"--tag="));
        std::string asset = Narrow(argValue(L"--asset="));
        if (asset.empty() && !zipFile.empty()) {
            const size_t sl = zipFile.find_last_of(L"\\/");
            asset = Narrow(sl == std::wstring::npos ? zipFile : zipFile.substr(sl + 1));
        }
        const bool allowV1 = tag.empty() || tag == "v0.9.0" || tag == "0.9.0";
        Sha256 sha; sha.update(zipBytes.data(), zipBytes.size());
        const SignatureStatus st = VerifySignatureText(sigText, sha.finish(), tag, asset, allowV1, why);
        Out("SIGTEST %s%s%s\n", st == SignatureStatus::Verified ? "Verified" : "Invalid", why.empty() ? "" : " - ", why.c_str());
        closeLog();
        return st == SignatureStatus::Verified ? 0 : 1;
    }
    const bool offlineOnly = cl.find(L"--offline") != std::wstring::npos;
    const bool doDownload = cl.find(L"--download") != std::wstring::npos;
    const bool doInstall = cl.find(L"--install") != std::wstring::npos;
    std::string ver = SIMD_SHOWCASE_VERSION, hash = SIMD_SHOWCASE_GIT_HASH;
    const size_t pv = cl.find(L"--pretend-version=");
    if (pv != std::wstring::npos) {
        size_t s = pv + 18, e = cl.find_first_of(L" \"", s);
        ver = Narrow(cl.substr(s, e == std::wstring::npos ? std::wstring::npos : e - s));
        hash = "0000000";
    }
    Init(ver.c_str(), hash.c_str());
    Out("SIMD Showcase updater self-test, running version %s (%s)\n", ver.c_str(), hash.c_str());
    Out("saved token present: %s\n\n", HasToken() ? "yes" : "no");

    int failures = 0;
    struct Case { const char* a; const char* b; int expect; };
    const Case cases[] = { {"0.6.0", "v0.7.0", -1}, {"0.7.0", "v0.7.0", 0}, {"0.10.0", "v0.9.9", 1}, {"0.9.9", "v0.10.0", -1}, {"1.0.0", "v0.99.99", 1}, {"0.7.1", "v0.7.0", 1}, {"abc", "v0.7.0", 2},
                          {"1.2.3-rc1", "v1.2.3", -1}, {"1.2.3", "v1.2.3-rc1", 1}, {"1.2.3-rc1", "v1.2.3-rc1", 0}, {"1.2.3-rc1", "v1.2.4", -1},
                          {"1.2.3-rc1", "v1.2.3-rc2", -1}, {"1.2.3.4", "v1.2.3", 2}, {"1.2.3x", "v1.2.3", 2}, {"1.2.3-", "v1.2.3", 2}, {"1.2", "v1.2.3", 2} };
    for (const Case& c : cases) {
        const int r = CompareVersions(c.a, c.b);
        Out("compare %-7s vs %-8s = %2d (%s)  %s\n", c.a, c.b, r, r == -1 ? "older" : r == 0 ? "same" : r == 1 ? "newer" : "invalid", r == c.expect ? "ok" : "WRONG");
        if (r != c.expect) failures++;
    }
    Out("\n");
    failures += RunOfflineUnitTests();
    Out("\n");

    if (!offlineOnly) {
        const Channel chans[] = { Channel::Stable, Channel::Nightly };
        for (Channel ch : chans) {
            CheckAsync(ch);
            WaitWhile(State::Checking);
            PrintStatus(ch == Channel::Stable ? "Stable" : "Nightly");
            if (GetStatus().state == State::Error) failures++;
            Out("\n");
        }

        if (doDownload || doInstall) {
            CheckAsync(Channel::Stable);
            WaitWhile(State::Checking);
            if (GetStatus().state == State::Error) { PrintStatus("Stable (for download)"); failures++; }
            else {
                DownloadAsyncImpl(true);
                WaitWhile(State::Downloading);
                PrintStatus("Download");
                if (GetStatus().state != State::Ready) failures++;
                else {
                    std::vector<std::wstring> files; ListFiles(StagingDir(), L"", files);
                    Out("staging contains:\n");
                    for (auto& f : files) Out("  %s\n", Narrow(f).c_str());
                    if (doInstall) {
                        g_relaunchOverride = L"\"" + ExePath() + L"\"";   // do not repeat the test args after relaunch
                        const bool ok = InstallAndRestart();
                        Out("InstallAndRestart -> %s (%s)\n", ok ? "true" : "false", GetStatus().message.c_str());
                        if (!ok) failures++;
                    }
                }
            }
        }
    }
    Out("\n%s\n", failures ? "UPDATETEST FAILED" : "UPDATETEST PASSED");
    Shutdown();
    closeLog();
    return failures ? 1 : 0;
}

} // namespace Updater
