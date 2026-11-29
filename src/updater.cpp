// Self-updater: GitHub Releases check (WinHTTP), verified download, in-place install.
// Everything network-related runs on one worker thread; the UI polls GetStatus().
#include "updater.h"

#include <windows.h>
#include <bcrypt.h>
#include <shlobj.h>
#include <winhttp.h>
#include <wincrypt.h>

#include <atomic>
#include <chrono>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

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

static std::mutex g_mu;                 // guards everything below except atomics
static Status g_status;
static std::string g_curVersion = "0.0.0";
static std::string g_curHash;
static std::string g_assetUrl;          // API url of the asset found by the last check
static std::string g_sigUrl;            // API url of "<zip>.sig" for that release ("" = none)
static uint64_t g_sigSize = 0;
static const char* kSigAssetPrefix = "https://api.github.com/repos/3nz0fred/simd-showcase/releases/assets/";
static const size_t kMaxSigBytes = 4096;               // a real .sig is ~150 bytes
static const char* kSignatureRequiredFrom = "0.9.0";   // Stable releases from this version on must be signed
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
static std::atomic<HINTERNET> g_httpSes{nullptr};   // active WinHTTP session; Shutdown closes it to unblock the worker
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

static std::wstring ExePath()
{
    wchar_t buf[MAX_PATH * 2];
    DWORD n = GetModuleFileNameW(nullptr, buf, (DWORD)(sizeof(buf) / sizeof(buf[0])));
    return std::wstring(buf, n);
}
static std::wstring DirOf(const std::wstring& p)
{
    size_t k = p.find_last_of(L"\\/");
    return k == std::wstring::npos ? L"" : p.substr(0, k);
}
static std::wstring DataDir()
{
    wchar_t buf[MAX_PATH];
    DWORD n = GetEnvironmentVariableW(L"LOCALAPPDATA", buf, MAX_PATH);
    std::wstring base = (n > 0 && n < MAX_PATH) ? std::wstring(buf, n) : DirOf(ExePath());
    return base + L"\\SimdShowcase";
}
static std::wstring UpdatesDir() { return DataDir() + L"\\updates"; }
static std::wstring StagingDir() { return UpdatesDir() + L"\\staging"; }

static void MakeDirs(const std::wstring& d) { SHCreateDirectoryExW(nullptr, d.c_str(), nullptr); }

static void RemoveTree(const std::wstring& dir)
{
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
            if (*p != '\\') { o += *p++; continue; }
            p++; if (p >= e) return false;
            char c = *p++;
            switch (c) {
            case 'n': o += '\n'; break; case 't': o += '\t'; break; case 'r': o += '\r'; break;
            case 'b': o += '\b'; break; case 'f': o += '\f'; break;
            case '"': case '\\': case '/': o += c; break;
            case 'u': {
                unsigned u; if (!hex4(u)) return false;
                if (u >= 0xD800 && u < 0xDC00 && e - p >= 6 && p[0] == '\\' && p[1] == 'u') {
                    p += 2; unsigned lo; if (!hex4(lo)) return false;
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
    return jp.value(out, 0);
}

// ---------------------------------------------------------------- processes
// Runs a command hidden. If out != null, captures stdout. Returns exit code, -1 on failure/timeout.
// env: optional extra "NAME=value" pairs added to a copy of the current environment.
static int RunHidden(const std::wstring& cmd, std::string* out, DWORD timeoutMs, const std::vector<std::wstring>* env = nullptr)
{
    std::wstring envBlock;
    if (env) {
        if (LPWCH cur = GetEnvironmentStringsW()) {
            for (const wchar_t* e = cur; *e; e += wcslen(e) + 1) envBlock.append(e, wcslen(e) + 1);
            FreeEnvironmentStringsW(cur);
        }
        for (const auto& kv : *env) envBlock.append(kv).push_back(L'\0');
        envBlock.push_back(L'\0');
    }
    SECURITY_ATTRIBUTES sa{ sizeof sa, nullptr, TRUE };
    HANDLE rd = nullptr, wr = nullptr;
    HANDLE nulIn = CreateFileW(L"NUL", GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, &sa, OPEN_EXISTING, 0, nullptr);
    HANDLE nulErr = CreateFileW(L"NUL", GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE, &sa, OPEN_EXISTING, 0, nullptr);
    if (out) {
        if (!CreatePipe(&rd, &wr, &sa, 0)) { CloseHandle(nulIn); CloseHandle(nulErr); return -1; }
        SetHandleInformation(rd, HANDLE_FLAG_INHERIT, 0);
    }
    HANDLE nulOut = out ? nullptr : CreateFileW(L"NUL", GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE, &sa, OPEN_EXISTING, 0, nullptr);
    STARTUPINFOW si{}; si.cb = sizeof si;
    si.dwFlags = STARTF_USESTDHANDLES | STARTF_USESHOWWINDOW; si.wShowWindow = SW_HIDE;
    si.hStdInput = nulIn; si.hStdError = nulErr; si.hStdOutput = out ? wr : nulOut;
    PROCESS_INFORMATION pi{};
    std::wstring mut = cmd; mut.push_back(L'\0');
    BOOL ok = CreateProcessW(nullptr, &mut[0], nullptr, nullptr, TRUE, CREATE_NO_WINDOW | (env ? CREATE_UNICODE_ENVIRONMENT : 0),
                             env ? (LPVOID)envBlock.data() : nullptr, nullptr, &si, &pi);
    CloseHandle(nulIn); CloseHandle(nulErr);
    if (nulOut) CloseHandle(nulOut);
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
        } else TerminateProcess(pi.hProcess, 1);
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
    g_savedLoaded = true; g_savedToken.clear();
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
    auto wipe = [&]() { if (!token.empty()) SecureZeroMemory(&token[0], token.size()); };
    if (token.empty()) {
        g_savedToken.clear();
        DeleteFileW(TokenFile().c_str());
        return;
    }
    DATA_BLOB in{ (DWORD)token.size(), (BYTE*)token.data() }, outb{};
    if (!CryptProtectData(&in, L"SimdShowcase update token", nullptr, nullptr, nullptr, CRYPTPROTECT_UI_FORBIDDEN, &outb)) {
        wipe(); g_status.message = "Could not encrypt the access token; it was not saved"; return;
    }
    wipe();
    MakeDirs(DataDir());
    const std::wstring dst = TokenFile(), tmp = dst + L".tmp";
    bool saved = false;
    HANDLE h = CreateFileW(tmp.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h != INVALID_HANDLE_VALUE) {
        DWORD w = 0;
        const bool wrote = WriteFile(h, outb.pbData, outb.cbData, &w, nullptr) && w == outb.cbData && FlushFileBuffers(h);
        CloseHandle(h);
        saved = wrote && MoveFileExW(tmp.c_str(), dst.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH);
        if (!saved) DeleteFileW(tmp.c_str());
    }
    LocalFree(outb.pbData);
    if (saved) {
        // Re-read through the normal path so g_savedToken mirrors what is on disk.
        g_savedLoaded = false; LoadSavedLocked();
    } else {
        g_status.message = "Could not save the access token (error " + std::to_string(GetLastError()) + ")";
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
    wchar_t h[256], pth[2048], extra[2048];
    uc.lpszHostName = h; uc.dwHostNameLength = 256;
    uc.lpszUrlPath = pth; uc.dwUrlPathLength = 2048;
    uc.lpszExtraInfo = extra; uc.dwExtraInfoLength = 2048;
    if (!WinHttpCrackUrl(url.c_str(), 0, 0, &uc)) return false;
    if (uc.nScheme != INTERNET_SCHEME_HTTPS) return false;   // HTTPS only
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
    HINTERNET ses = WinHttpOpen(Widen(std::string("SimdShowcase-Updater/") + g_curVersion).c_str(),
                                WINHTTP_ACCESS_TYPE_AUTOMATIC_PROXY, WINHTTP_NO_PROXY_NAME, WINHTTP_NO_PROXY_BYPASS, 0);
    if (!ses) { res.error = "WinHTTP unavailable"; return res; }
    g_httpSes = ses;   // Shutdown() closes this to abort a blocked Send/Receive immediately
    if (g_cancel.load()) { if (g_httpSes.exchange(nullptr) == ses) WinHttpCloseHandle(ses); res.error = "Cancelled"; return res; }
    WinHttpSetTimeouts(ses, 10000, 10000, 20000, 30000);
    DWORD protos = WINHTTP_FLAG_SECURE_PROTOCOL_TLS1_2 | 0x2000 /*TLS1.3*/;
    WinHttpSetOption(ses, WINHTTP_OPTION_SECURE_PROTOCOLS, &protos, sizeof protos);

    std::wstring cur = Widen(url);
    std::wstring origHost;
    for (int hop = 0; hop < 6 && res.error.empty(); hop++) {
        std::wstring host, path; INTERNET_PORT port = 0;
        if (!CrackHttps(cur, host, path, port)) { res.error = "Refusing non-HTTPS or invalid URL"; break; }
        if (hop == 0) origHost = host;
        HINTERNET con = WinHttpConnect(ses, host.c_str(), port, 0);
        HINTERNET req = con ? WinHttpOpenRequest(con, L"GET", path.c_str(), nullptr, WINHTTP_NO_REFERER, WINHTTP_DEFAULT_ACCEPT_TYPES, WINHTTP_FLAG_SECURE) : nullptr;
        if (!req) { res.error = "Could not connect"; if (con) WinHttpCloseHandle(con); break; }
        DWORD pol = WINHTTP_OPTION_REDIRECT_POLICY_NEVER;   // follow manually so credentials never cross hosts
        WinHttpSetOption(req, WINHTTP_OPTION_REDIRECT_POLICY, &pol, sizeof pol);
        std::wstring hdr = L"Accept: " + Widen(accept) + L"\r\n";
        if (host == kApiHost) hdr += L"X-GitHub-Api-Version: 2022-11-28\r\n";
        if (!token.empty() && host == kApiHost && host == origHost) hdr += L"Authorization: Bearer " + Widen(token) + L"\r\n";
        bool redirected = false;
        if (WinHttpSendRequest(req, hdr.c_str(), (DWORD)-1, WINHTTP_NO_REQUEST_DATA, 0, 0, 0) && WinHttpReceiveResponse(req, nullptr)) {
            DWORD st = 0, sz = sizeof st;
            WinHttpQueryHeaders(req, WINHTTP_QUERY_STATUS_CODE | WINHTTP_QUERY_FLAG_NUMBER, WINHTTP_HEADER_NAME_BY_INDEX, &st, &sz, WINHTTP_NO_HEADER_INDEX);
            res.status = (int)st;
            if (st >= 300 && st < 400 && st != 304) {
                wchar_t loc[2048]; DWORD ls = sizeof loc;
                if (WinHttpQueryHeaders(req, WINHTTP_QUERY_LOCATION, WINHTTP_HEADER_NAME_BY_INDEX, loc, &ls, WINHTTP_NO_HEADER_INDEX)) {
                    std::wstring l(loc);
                    cur = (!l.empty() && l[0] == L'/') ? L"https://" + host + l : l;
                    redirected = true;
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
        WinHttpCloseHandle(req); WinHttpCloseHandle(con);
        if (!redirected) break;
        if (hop == 5) res.error = "Too many redirects";
    }
    if (g_httpSes.exchange(nullptr) == ses) WinHttpCloseHandle(ses);   // else Shutdown already closed it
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
        return Http(url, accept, tok, sink);
    }
    HttpResult r = Http(url, accept, "", sink);
    if (Ok(r)) {
        if (!isNightly) g_anonStableOk = true;
        std::lock_guard<std::mutex> l(g_mu); g_activeToken.clear(); g_authSource = "anonymous"; return r;
    }
    if (!r.error.empty() || (r.status != 401 && r.status != 403 && r.status != 404)) return r;
    // The nightly release is deleted and recreated by CI, so a 404 there is normal; if anonymous access
    // already works for this repo, don't go hunting for tokens.
    if (isNightly && r.status == 404 && g_anonStableOk.load()) { r.authTried = true; return r; }

    std::string saved; { std::lock_guard<std::mutex> l(g_mu); LoadSavedLocked(); saved = g_savedToken; }
    if (!saved.empty()) {
        HttpResult r2 = Http(url, accept, saved, sink);
        r2.authTried = true;
        if (Ok(r2)) { std::lock_guard<std::mutex> l(g_mu); g_activeToken = saved; g_authSource = "saved token"; return r2; }
        if (!r2.error.empty()) return r2;
        r = r2;
    }
    if (g_cancel.load()) return r;
    std::string gh = GhToken();
    if (!gh.empty()) {
        HttpResult r3 = Http(url, accept, gh, sink);
        r3.authTried = true;
        if (Ok(r3)) { std::lock_guard<std::mutex> l(g_mu); g_activeToken = gh; g_authSource = "GitHub CLI"; return r3; }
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
    void update(const void* d, size_t n) { if (ok) BCryptHashData(h, (PUCHAR)d, (ULONG)n, 0); }
    std::string finish() {
        if (!ok) return "";
        UCHAR dg[32]; if (BCryptFinishHash(h, dg, 32, 0) != 0) return "";
        static const char* hx = "0123456789abcdef"; std::string s;
        for (UCHAR b : dg) { s += hx[b >> 4]; s += hx[b & 15]; }
        return s;
    }
};

// ---------------------------------------------------------------- signatures
// Signature file: line 1 "simd-showcase-signature v1 key=<16 hex>", line 2 base64(r||s) (64 bytes, IEEE P1363).
// It signs the SHA-256 digest of the zip with ECDSA P-256; the public keys are compiled in (release_key.h).
static bool HexToBytes(const std::string& hex, unsigned char* out, size_t n)
{
    if (hex.size() != n * 2 || !IsHexStr(hex, n * 2, n * 2)) return false;
    for (size_t i = 0; i < n; i++) out[i] = (unsigned char)strtoul(hex.substr(i * 2, 2).c_str(), nullptr, 16);
    return true;
}

// True when a Stable release with this version must carry a valid signature.
static bool SignatureRequired(const std::string& version)
{
    int v[3], m[3]; std::string pa, pb;
    if (!ParseVersion(version, v, pa) || !ParseVersion(kSignatureRequiredFrom, m, pb)) return true;   // unparsable: be strict
    for (int i = 0; i < 3; i++) if (v[i] != m[i]) return v[i] > m[i];
    return true;
}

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

// Returns Verified or Invalid; detail explains an Invalid result.
static SignatureStatus VerifySignatureText(const std::string& sigText, const std::string& zipSha256Hex, std::string& detail)
{
    unsigned char hash[32];
    if (!HexToBytes(zipSha256Hex, hash, 32)) { detail = "internal error: bad zip hash"; return SignatureStatus::Invalid; }
    std::string t = sigText;
    if (t.size() >= 3 && (unsigned char)t[0] == 0xEF && (unsigned char)t[1] == 0xBB && (unsigned char)t[2] == 0xBF) t.erase(0, 3);   // BOM
    std::vector<std::string> lines;
    for (size_t i = 0; i < t.size();) {
        size_t e = t.find('\n', i); if (e == std::string::npos) e = t.size();
        std::string l = Trim(t.substr(i, e - i));
        if (!l.empty()) lines.push_back(l);
        i = e + 1;
    }
    static const char kHdr[] = "simd-showcase-signature v1 key=";
    if (lines.size() != 2 || lines[0].compare(0, sizeof(kHdr) - 1, kHdr) != 0) { detail = "malformed signature file"; return SignatureStatus::Invalid; }
    const std::string keyId = lines[0].substr(sizeof(kHdr) - 1);
    if (!IsHexStr(keyId, 16, 16)) { detail = "malformed key id"; return SignatureStatus::Invalid; }
    unsigned char sig[64]; DWORD sl = sizeof sig;
    if (lines[1].size() > 200 || !CryptStringToBinaryA(lines[1].c_str(), (DWORD)lines[1].size(), CRYPT_STRING_BASE64, sig, &sl, nullptr, nullptr) || sl != 64) {
        detail = "malformed signature data"; return SignatureStatus::Invalid;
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
    rel.assetSize = (uint64_t)pick->num("size");
    assetUrl = pick->str("url");
    std::string dg = pick->str("digest");
    if (dg.compare(0, 7, "sha256:") == 0 && IsHexStr(dg.substr(7), 64, 64)) {
        rel.sha256 = dg.substr(7);
        for (char& c : rel.sha256) c = (char)tolower((unsigned char)c);
    }

    for (const J& a : assets->a) {   // "<zip>.sig" next to the zip (assets is an array here: pick was found in it)
        if (a.str("name") == rel.assetName + ".sig") {
            sigUrl = a.str("url"); sigSize = (uint64_t)a.num("size");
            rel.hasSignature = !sigUrl.empty();
            break;
        }
    }

    if (ch == Channel::Stable) {
        rel.version = rel.tag[0] == 'v' ? rel.tag.substr(1) : rel.tag;
        // Legacy releases (before signing existed) are accepted on their SHA-256 digest alone.
        if (!rel.hasSignature && !SignatureRequired(rel.version)) rel.signatureStatus = SignatureStatus::NotRequired;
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
    if (assetUrl.empty()) { err = "Asset has no download URL"; return false; }
    return true;
}

static void CheckWork(Channel ch)
{
    const std::string url = std::string(kRepoApi) + (ch == Channel::Stable ? "/latest" : "/tags/latest");
    std::string body;
    HttpResult r = AuthedGet(url, "application/vnd.github+json", [&](const char* d, size_t n, uint64_t) {
        if (body.size() + n > (8u << 20)) return false;
        body.append(d, n); return true; }, false, ch == Channel::Nightly);
    if (!Ok(r)) { SetError(HttpMessage(r, ch == Channel::Nightly)); return; }
    J root; Release rel; std::string assetUrl, sigUrl, err; uint64_t sigSize = 0;
    if (!ParseJson(body, root)) { SetError("Could not parse GitHub's response"); return; }
    if (!ParseRelease(root, ch, rel, assetUrl, sigUrl, sigSize, err)) { SetError(err); return; }

    std::string curV, curH;
    { std::lock_guard<std::mutex> l(g_mu); curV = g_curVersion; curH = g_curHash; }
    bool available = false;
    std::string forcedMsg;   // overrides the default message when set
    if (ch == Channel::Stable) {
        int c = CompareVersions(curV, rel.version);
        if (c == 2) { SetError("Could not compare versions (" + curV + " vs " + rel.tag + ")"); return; }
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
        ?(ch == Channel::Stable ? "Version " + rel.version + " is available" : "A newer main build (" + rel.commit + ") is available")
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

static bool Extract(const std::wstring& zip, const std::wstring& staging)
{
    RemoveTree(staging);
    MakeDirs(staging);
    wchar_t sysRoot[MAX_PATH]; DWORD n = GetEnvironmentVariableW(L"SystemRoot", sysRoot, MAX_PATH);
    std::wstring root = n ? std::wstring(sysRoot, n) : L"C:\\Windows";
    const std::wstring tar = root + L"\\System32\\tar.exe";
    int rc = -1;
    if (GetFileAttributesW(tar.c_str()) != INVALID_FILE_ATTRIBUTES)
        rc = RunHidden(L"\"" + tar + L"\" -xf \"" + zip + L"\" -C \"" + staging + L"\"", nullptr, 180000);
    if (rc != 0 && !g_cancel.load()) {   // fallback: PowerShell's Expand-Archive
        RemoveTree(staging); MakeDirs(staging);
        // Paths travel in the child's environment, never inside the command string.
        const std::vector<std::wstring> env = { L"SU_ZIP=" + zip, L"SU_DEST=" + staging };
        rc = RunHidden(L"\"" + root + L"\\System32\\WindowsPowerShell\\v1.0\\powershell.exe\" -NoProfile -NonInteractive -Command "
                       L"\"Expand-Archive -LiteralPath $env:SU_ZIP -DestinationPath $env:SU_DEST -Force\"", nullptr, 180000, &env);
    }
    if (rc != 0) return false;
    if (!VerifyStaging(staging)) return false;
    return GetFileAttributesW((staging + L"\\simd_showcase.exe").c_str()) != INVALID_FILE_ATTRIBUTES;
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
    if (!IsHexStr(rel.sha256, 64, 64)) {
        SetError("This release has no SHA-256 digest, so it can't be verified; download it manually from the Releases page."); return;
    }
    if (rel.assetSize == 0 || rel.assetSize > (500ull << 20)) {
        SetError("The release asset has an unexpected size (" + std::to_string(rel.assetSize) + " bytes); refusing to download"); return;
    }
    // Signature policy. Nightly is CI-built and unsigned by design (SHA-256 only). Stable: a present .sig must verify;
    // from kSignatureRequiredFrom on a missing one is refused; older releases fall back to the digest.
    std::string sigText;
    if (channel == Channel::Stable) {
        if (!rel.hasSignature || sigUrl.empty()) {
            if (SignatureRequired(rel.version)) {
                setSig(SignatureStatus::Unsigned);
                SetError("Unsigned release: " + rel.tag + " has no signature file, so it can't be trusted. Refusing to install."); return;
            }
            setSig(SignatureStatus::NotRequired);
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
    SignatureStatus sigResult = channel == Channel::Stable && !sigText.empty() ? SignatureStatus::Invalid
                              : channel == Channel::Stable ? SignatureStatus::NotRequired : SignatureStatus::Unsigned;
    if (!sigText.empty()) {
        std::string why;
        sigResult = VerifySignatureText(sigText, got, why);
        setSig(sigResult);
        if (sigResult != SignatureStatus::Verified) { fail("Signature check FAILED (" + why + "). The download was deleted; refusing to install."); return; }
    }

    SetStatus(State::Downloading, "Unpacking...");
    if (!Extract(zip, StagingDir())) {
        RemoveTree(StagingDir());
        fail(g_cancel.load() ? "Cancelled" : "Could not unpack the update (simd_showcase.exe not found in the zip)");
        return;
    }
    std::lock_guard<std::mutex> l(g_mu);
    g_status.progress = 1;
    g_status.latest.verified = true;
    g_status.state = State::Ready;
    g_status.latest.signatureStatus = sigResult;
    g_status.message = sigResult == SignatureStatus::Verified ? "Downloaded and verified (SHA-256 + maintainer signature)"
                     : channel == Channel::Nightly ? "Downloaded and verified (SHA-256). Nightly builds are not signed."
                     : "Downloaded and verified (SHA-256 only: this older release predates signing)";
}

// ---------------------------------------------------------------- worker control
static bool StartWorker(std::function<void()> fn)
{
    std::lock_guard<std::mutex> l(g_mu);
    if (g_busy.load()) return false;
    if (g_worker.joinable()) g_worker.join();
    g_busy = true;
    g_worker = std::thread([fn]() { fn(); g_busy = false; });
    return true;
}

void CheckAsync(Channel ch)
{
    if (g_busy.load()) return;
    {   // state flips before the thread starts so the UI sees Checking immediately
        std::lock_guard<std::mutex> l(g_mu);
        if (g_status.state == State::Downloading || g_status.state == State::Installing) return;
        g_status.state = State::Checking; g_status.message = "Checking for updates...";
    }
    if (!StartWorker([ch]() { CheckWork(ch); })) SetError("Could not start the update check (another operation is running)");
}

void DownloadAsync()
{
    {
        std::lock_guard<std::mutex> l(g_mu);
        if (g_busy.load()) return;
        if (g_status.state != State::Available && g_status.state != State::UpToDate && g_status.state != State::Error) return;
        if (g_assetUrl.empty()) return;
        g_status.state = State::Downloading; g_status.progress = 0; g_status.message = "Downloading...";
    }
    if (!StartWorker([]() { DownloadWork(); })) SetError("Could not start the download (another operation is running)");
}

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
// True when p is "<dir>\...\name.old" with no ".." component.
static bool IsOldFileUnder(const std::wstring& p, const std::wstring& dir)
{
    if (p.size() <= dir.size() + 5 || _wcsnicmp(p.c_str(), dir.c_str(), dir.size()) != 0 || p[dir.size()] != L'\\') return false;
    if (_wcsicmp(p.c_str() + p.size() - 4, L".old") != 0) return false;
    size_t i = dir.size() + 1;
    while (i <= p.size()) {
        size_t e = p.find(L'\\', i); if (e == std::wstring::npos) e = p.size();
        if (p.compare(i, e - i, L"..") == 0 || e == i) return false;
        i = e + 1;
    }
    return true;
}

static void CleanupOldFiles()
{
    const std::wstring dir = DirOf(ExePath());
    for (int attempt = 0; attempt < 8 && !g_cancel.load(); attempt++) {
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
        for (int i = 0; i < 20 && !g_cancel.load(); i++) Sleep(100);
    }
}

bool InstallAndRestart()
{
    {
        std::lock_guard<std::mutex> l(g_mu);
        if (g_busy.load() || g_status.state != State::Ready) return false;
        g_status.state = State::Installing; g_status.message = "Installing...";
    }
    const std::wstring exe = ExePath();
    const std::wstring dir = DirOf(exe);
    const std::wstring staging = StagingDir();
    std::vector<std::wstring> files;
    ListFiles(staging, L"", files);
    bool hasExe = false;
    for (auto& f : files) if (_wcsicmp(f.c_str(), L"simd_showcase.exe") == 0) hasExe = true;
    if (!hasExe) { SetError("Staged update is missing simd_showcase.exe"); return false; }

    struct Done { std::wstring dest; bool hadOld; };
    std::vector<Done> done;
    std::string failMsg;
    for (auto& rel : files) {
        {   // reject ".." (or an absolute/drive path) as a whole path component
            bool bad = rel.find(L':') != std::wstring::npos || rel[0] == L'\\';
            size_t i = 0;
            while (!bad && i <= rel.size()) {
                size_t e = rel.find(L'\\', i); if (e == std::wstring::npos) e = rel.size();
                if (rel.compare(i, e - i, L"..") == 0 || e == i) bad = true;
                i = e + 1;
            }
            if (bad) { failMsg = "Unsafe path in update"; break; }
        }
        const std::wstring src = staging + L"\\" + rel, dest = dir + L"\\" + rel, old = dest + L".old";
        const size_t sl = dest.find_last_of(L'\\');
        MakeDirs(dest.substr(0, sl));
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
        for (auto it = done.rbegin(); it != done.rend(); ++it) {
            DeleteFileW(it->dest.c_str());
            if (it->hadOld) MoveFileExW((it->dest + L".old").c_str(), it->dest.c_str(), MOVEFILE_REPLACE_EXISTING);
        }
        SetError("Update failed and was rolled back: " + failMsg);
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

    std::wstring cmd = g_relaunchOverride.empty() ? std::wstring(GetCommandLineW()) : g_relaunchOverride;
    for (;;) {   // drop any earlier --waitpid=N so the argument never accumulates across updates
        size_t k = cmd.find(L" --waitpid=");
        if (k == std::wstring::npos) break;
        size_t e = cmd.find_first_of(L" \t", k + 1);
        cmd.erase(k, e == std::wstring::npos ? std::wstring::npos : e - k);
    }
    cmd += L" --waitpid=" + std::to_wstring(GetCurrentProcessId());
    STARTUPINFOW si{}; si.cb = sizeof si; PROCESS_INFORMATION pi{};
    cmd.push_back(L'\0');
    if (!CreateProcessW(exe.c_str(), &cmd[0], nullptr, nullptr, FALSE, 0, nullptr, dir.c_str(), &si, &pi)) {
        const DWORD ec = GetLastError();
        WriteManifest(priorManifest);
        for (auto it = done.rbegin(); it != done.rend(); ++it) {
            DeleteFileW(it->dest.c_str());
            if (it->hadOld) MoveFileExW((it->dest + L".old").c_str(), it->dest.c_str(), MOVEFILE_REPLACE_EXISTING);
        }
        SetError("Installed files but could not restart (error " + std::to_string(ec) + "); rolled back");
        return false;
    }
    CloseHandle(pi.hThread); CloseHandle(pi.hProcess);
    RemoveTree(staging);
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
    {
        std::lock_guard<std::mutex> l(g_mu);
        g_curVersion = currentVersion ? currentVersion : "0.0.0";
        g_curHash = gitHash ? gitHash : "";
        g_status = Status();
    }
    g_cleaner = std::thread(CleanupOldFiles);
}

void Shutdown()
{
    g_cancel = true;
    if (HINTERNET s = g_httpSes.exchange(nullptr)) WinHttpCloseHandle(s);   // unblocks a hung Send/Receive at once
    std::thread w, c;
    { std::lock_guard<std::mutex> l(g_mu); w = std::move(g_worker); c = std::move(g_cleaner); }
    if (w.joinable()) w.join();
    if (c.joinable()) c.join();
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

int RunUpdaterSelfTest()
{
    std::wstring logPath = DirOf(ExePath()) + L"\\updatetest.txt";
    _wfopen_s(&g_log, logPath.c_str(), L"w");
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
        if (AttachConsole(ATTACH_PARENT_PROCESS) || AllocConsole()) { FILE* f; freopen_s(&f, "CONOUT$", "w", stdout); }
        std::string zipBytes, sigText, why;
        if (!slurp(zipFile, zipBytes, 600u << 20) || !slurp(sigFile, sigText, kMaxSigBytes)) { Out("SIGTEST ERROR: cannot read the files (or .sig over %u bytes)\n", (unsigned)kMaxSigBytes); return 2; }
        Sha256 sha; sha.update(zipBytes.data(), zipBytes.size());
        const SignatureStatus st = VerifySignatureText(sigText, sha.finish(), why);
        Out("SIGTEST %s%s%s\n", st == SignatureStatus::Verified ? "Verified" : "Invalid", why.empty() ? "" : " - ", why.c_str());
        return st == SignatureStatus::Verified ? 0 : 1;
    }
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
            DownloadAsync();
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
    Out("\n%s\n", failures ? "UPDATETEST FAILED" : "UPDATETEST PASSED");
    Shutdown();
    if (g_log) fclose(g_log);
    return failures ? 1 : 0;
}

} // namespace Updater
