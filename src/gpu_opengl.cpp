// OpenGL 4.3 compute backend. A hidden window owns a core-profile context
// (created through wglCreateContextAttribsARB); a GLSL compute shader writes
// iteration counts into an SSBO which is read back once a fence signals.
// The app's main thread also uses D3D11 etc., so our context is made current
// at the start of every entry point. All GL entry points are loaded manually.
#include "gpu_backend.h"
#include "shader_cache.h"
#include "fractal_shader.h"
#include "startup.h"

#include <windows.h>
#include <cstring>
#include <map>
#include <string>
#include <vector>

#pragma comment(lib, "opengl32.lib")
#pragma comment(lib, "gdi32.lib")
#pragma comment(lib, "user32.lib")

ComputeBackend* CreateOpenGLBackend();

namespace {

using GLenum = unsigned int;
using GLuint = unsigned int;
using GLint = int;
using GLsizei = int;
using GLbitfield = unsigned int;
using GLboolean = unsigned char;
using GLchar = char;
using GLfloat = float;
using GLdouble = double;
using GLsizeiptr = ptrdiff_t;
using GLintptr = ptrdiff_t;
using GLuint64 = unsigned long long;
using GLsync = struct __GLsync*;

constexpr GLenum GL_COMPUTE_SHADER = 0x91B9;
constexpr GLenum GL_COMPILE_STATUS = 0x8B81;
constexpr GLenum GL_LINK_STATUS = 0x8B82;
constexpr GLenum GL_INFO_LOG_LENGTH = 0x8B84;
constexpr GLenum GL_SHADER_STORAGE_BUFFER = 0x90D2;
constexpr GLenum GL_STREAM_READ = 0x88E1;
constexpr GLenum GL_TIME_ELAPSED = 0x88BF;
constexpr GLenum GL_QUERY_RESULT = 0x8866;
constexpr GLenum GL_QUERY_RESULT_AVAILABLE = 0x8867;
constexpr GLenum GL_SHADER_STORAGE_BARRIER_BIT = 0x2000;
constexpr GLenum GL_BUFFER_UPDATE_BARRIER_BIT = 0x0200;
constexpr GLenum GL_SYNC_GPU_COMMANDS_COMPLETE = 0x9117;
constexpr GLenum GL_SYNC_FLUSH_COMMANDS_BIT = 0x00000001;
constexpr GLenum GL_ALREADY_SIGNALED = 0x911A;
constexpr GLenum GL_CONDITION_SATISFIED = 0x911C;
constexpr GLenum GL_WAIT_FAILED = 0x911D;
constexpr GLenum GL_RENDERER = 0x1F01;
constexpr GLenum GL_NO_ERROR = 0;
constexpr GLenum GL_VENDOR = 0x1F00, GL_VERSION = 0x1F02;
constexpr GLenum GL_PROGRAM_BINARY_LENGTH = 0x8741, GL_PROGRAM_BINARY_RETRIEVABLE_HINT = 0x8257;

constexpr int WGL_CONTEXT_MAJOR_VERSION_ARB = 0x2091;
constexpr int WGL_CONTEXT_MINOR_VERSION_ARB = 0x2092;
constexpr int WGL_CONTEXT_PROFILE_MASK_ARB = 0x9126;
constexpr int WGL_CONTEXT_CORE_PROFILE_BIT_ARB = 0x1;

#define GLAPI_CALL __stdcall

// Functions that must be fetched through wglGetProcAddress.
#define GL_EXT_FUNCS(X) \
    X(GLuint, glCreateShader, (GLenum)) \
    X(void, glShaderSource, (GLuint, GLsizei, const GLchar* const*, const GLint*)) \
    X(void, glCompileShader, (GLuint)) \
    X(void, glGetShaderiv, (GLuint, GLenum, GLint*)) \
    X(void, glGetShaderInfoLog, (GLuint, GLsizei, GLsizei*, GLchar*)) \
    X(void, glDeleteShader, (GLuint)) \
    X(GLuint, glCreateProgram, ()) \
    X(void, glAttachShader, (GLuint, GLuint)) \
    X(void, glLinkProgram, (GLuint)) \
    X(void, glGetProgramiv, (GLuint, GLenum, GLint*)) \
    X(void, glGetProgramInfoLog, (GLuint, GLsizei, GLsizei*, GLchar*)) \
    X(void, glDeleteProgram, (GLuint)) \
    X(void, glUseProgram, (GLuint)) \
    X(GLint, glGetUniformLocation, (GLuint, const GLchar*)) \
    X(void, glUniform1f, (GLint, GLfloat)) \
    X(void, glUniform1d, (GLint, GLdouble)) \
    X(void, glUniform1i, (GLint, GLint)) \
    X(void, glUniform1ui, (GLint, GLuint)) \
    X(void, glGenBuffers, (GLsizei, GLuint*)) \
    X(void, glDeleteBuffers, (GLsizei, const GLuint*)) \
    X(void, glBindBuffer, (GLenum, GLuint)) \
    X(void, glBindBufferBase, (GLenum, GLuint, GLuint)) \
    X(void, glBufferData, (GLenum, GLsizeiptr, const void*, GLenum)) \
    X(void, glGetBufferSubData, (GLenum, GLintptr, GLsizeiptr, void*)) \
    X(void, glDispatchCompute, (GLuint, GLuint, GLuint)) \
    X(void, glMemoryBarrier, (GLbitfield)) \
    X(void, glGenQueries, (GLsizei, GLuint*)) \
    X(void, glDeleteQueries, (GLsizei, const GLuint*)) \
    X(void, glBeginQuery, (GLenum, GLuint)) \
    X(void, glEndQuery, (GLenum)) \
    X(void, glGetQueryObjectui64v, (GLuint, GLenum, GLuint64*)) \
    X(void, glGetQueryObjectiv, (GLuint, GLenum, GLint*)) \
    X(GLsync, glFenceSync, (GLenum, GLbitfield)) \
    X(GLenum, glClientWaitSync, (GLsync, GLbitfield, GLuint64)) \
    X(void, glDeleteSync, (GLsync)) \
    X(void, glGenVertexArrays, (GLsizei, GLuint*)) \
    X(void, glBindVertexArray, (GLuint)) \
    X(void, glDeleteVertexArrays, (GLsizei, const GLuint*)) \
    X(void, glGetProgramBinary, (GLuint, GLsizei, GLsizei*, GLenum*, void*)) \
    X(void, glProgramBinary, (GLuint, GLenum, const void*, GLsizei)) \
    X(void, glProgramParameteri, (GLuint, GLenum, GLint))

struct GlApi {
#define X(ret, name, args) ret (GLAPI_CALL* name) args = nullptr;
    GL_EXT_FUNCS(X)
#undef X
    // GL 1.1 entry points exported directly by opengl32.dll.
    void (GLAPI_CALL* glFlush)() = nullptr;
    void (GLAPI_CALL* glFinish)() = nullptr;
    GLenum (GLAPI_CALL* glGetError)() = nullptr;
    const unsigned char* (GLAPI_CALL* glGetString)(GLenum) = nullptr;
};

// ---- Shaders ---------------------------------------------------------------

// Matches the PTX in gpu_cuda.cpp: cr = fma(x - w/2, scale, cx),
// ci = fma(h/2 - y, scale, cy); escape test uses zr^2 + zi^2 > 4 before each step.
const char* kShaderF32 = R"(#version 430
layout(local_size_x = 16, local_size_y = 16) in;
layout(std430, binding = 0) writeonly buffer Out { uint counts[]; };
uniform float uCx;
uniform float uCy;
uniform float uScale;
uniform uint uWidth;
uniform uint uHeight;
uniform uint uMaxIter;
void main()
{
    uint x = gl_GlobalInvocationID.x;
    uint y = gl_GlobalInvocationID.y;
    if (x >= uWidth || y >= uHeight) return;
    precise float cr = fma(float(x) - float(uWidth) * 0.5, uScale, uCx);
    precise float ci = fma(float(uHeight) * 0.5 - float(y), uScale, uCy);
    precise float zr = 0.0;
    precise float zi = 0.0;
    uint i = 0u;
    while (i < uMaxIter) {
        precise float zr2 = zr * zr;
        precise float zi2 = zi * zi;
        if (zr2 + zi2 > 4.0) break;
        zi = fma(zr + zr, zi, ci);
        zr = (zr2 - zi2) + cr;
        ++i;
    }
    counts[y * uWidth + x] = i;
}
)";

const char* kShaderF64 = R"(#version 430
layout(local_size_x = 16, local_size_y = 16) in;
layout(std430, binding = 0) writeonly buffer Out { uint counts[]; };
uniform double uCx;
uniform double uCy;
uniform double uScale;
uniform uint uWidth;
uniform uint uHeight;
uniform uint uMaxIter;
void main()
{
    uint x = gl_GlobalInvocationID.x;
    uint y = gl_GlobalInvocationID.y;
    if (x >= uWidth || y >= uHeight) return;
    precise double cr = fma(double(x) - double(uWidth) * 0.5LF, uScale, uCx);
    precise double ci = fma(double(uHeight) * 0.5LF - double(y), uScale, uCy);
    precise double zr = 0.0LF;
    precise double zi = 0.0LF;
    uint i = 0u;
    while (i < uMaxIter) {
        precise double zr2 = zr * zr;
        precise double zi2 = zi * zi;
        if (zr2 + zi2 > 4.0LF) break;
        zi = fma(zr + zr, zi, ci);
        zr = (zr2 - zi2) + cr;
        ++i;
    }
    counts[y * uWidth + x] = i;
}
)";

// The other formulas (results: count | fraction << 16).
std::string VariantSource(const FractalVariant& v, bool fp64)
{
    const std::string real = fp64 ? "double" : "float";
    return "#version 430\nlayout(local_size_x = 16, local_size_y = 16) in;\n"
           "layout(std430, binding = 0) writeonly buffer Out { uint counts[]; };\n"
           "#define TOF(x) float(x)\n#define TOU(x) uint(x)\n"
           "uniform " + real + " uCx;\nuniform " + real + " uCy;\nuniform " + real + " uScale;\n"
           "uniform " + real + " uJx;\nuniform " + real + " uJy;\n"
           "uniform uint uWidth;\nuniform uint uHeight;\nuniform uint uMaxIter;\n"
           "void main()\n{\nuint x = gl_GlobalInvocationID.x, y = gl_GlobalInvocationID.y;\n"
           "if (x >= uWidth || y >= uHeight) return;\n" +
           real + " px = fma(" + real + "(x) - " + real + "(uWidth) / 2, uScale, uCx);\n" +
           real + " py = fma(" + real + "(uHeight) / 2 - " + real + "(y), uScale, uCy);\n" +
           real + " jx = uJx, jy = uJy;\nuint maxIter = uMaxIter;\n" +
           FractalLoopSrc(v.formula, v.smooth != 0, real) + "counts[y * uWidth + x] = v;\n}\n";
}

// ---- Backend ---------------------------------------------------------------

class OpenGLBackend final : public ComputeBackend {
public:
    OpenGLBackend()
    {
        ok_ = Init();
        // Leave no context bound to the constructing thread.
        wglMakeCurrent(nullptr, nullptr);
    }

    ~OpenGLBackend() override
    {
        if (rc_ && dc_ && wglMakeCurrent(dc_, rc_)) {
            if (busy_ && api_.glFinish) api_.glFinish();
            if (api_.glDeleteSync && fence_) api_.glDeleteSync(fence_);
            if (api_.glDeleteQueries && query_) api_.glDeleteQueries(1, &query_);
            if (api_.glDeleteBuffers && ssbo_) api_.glDeleteBuffers(1, &ssbo_);
            if (api_.glDeleteProgram) {
                for (auto& [key, vp] : variants_) if (vp.prog) api_.glDeleteProgram(vp.prog);
                if (progF32_) api_.glDeleteProgram(progF32_);
                if (progF64_) api_.glDeleteProgram(progF64_);
            }
            if (api_.glDeleteVertexArrays && vao_) api_.glDeleteVertexArrays(1, &vao_);
            wglMakeCurrent(nullptr, nullptr);
        }
        if (rc_) wglDeleteContext(rc_);
        if (dc_ && hwnd_) ReleaseDC(hwnd_, dc_);
        if (hwnd_) DestroyWindow(hwnd_);
        if (cls_) UnregisterClassW(kClassName, GetModuleHandleW(nullptr));
    }

    bool Ok() const override { return ok_; }
    bool SupportsFp64() const override { return ok_ && fp64_; }
    const std::string& DeviceName() const override { return name_; }
    const std::string& Error() const override { return error_; }
    bool Busy() const override { return busy_; }

    bool Begin(double cx, double cy, double scale, int w, int h, int maxIter, bool fp64) override
    {
        return Submit({}, cx, cy, scale, w, h, maxIter, fp64);
    }

    bool SupportsVariant(const FractalVariant& v, GpuPrecision p) const override
    {
        if (!SupportsPrecision(p) || !ok_) return false;
        if (IsPlain(v)) return true;
        const auto it = variants_.find(FractalVariantKey(v, p == GpuPrecision::FP64));
        return it == variants_.end() || !it->second.failed;
    }

    bool BeginVariant(const FractalVariant& v, double cx, double cy, double scale, int w, int h, int maxIter, GpuPrecision p) override
    {
        if (p != GpuPrecision::FP32 && p != GpuPrecision::FP64) return false;
        return Submit(v, cx, cy, scale, w, h, maxIter, p == GpuPrecision::FP64);
    }

    bool Submit(const FractalVariant& v, double cx, double cy, double scale, int w, int h, int maxIter, bool fp64)
    {
        if (!ok_ || busy_) return false;
        if (w <= 0 || h <= 0) { error_ = "Invalid size"; return false; }
        if (fp64 && !fp64_) { error_ = "OpenGL FP64 unavailable"; return false; }
        if (!MakeCurrent()) return false;

        // Drain any stale GL error before checked calls.
        while (api_.glGetError() != GL_NO_ERROR) {}

        const size_t bytes = (size_t)w * h * 4;
        if (bytes > capacity_) {
            api_.glBindBuffer(GL_SHADER_STORAGE_BUFFER, ssbo_);
            api_.glBufferData(GL_SHADER_STORAGE_BUFFER, (GLsizeiptr)bytes, nullptr, GL_STREAM_READ);
            if (api_.glGetError() != GL_NO_ERROR) {
                error_ = "OpenGL buffer allocation failed";
                capacity_ = 0;
                return false;
            }
            capacity_ = bytes;
        }
        api_.glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, ssbo_);

        GLuint prog = fp64 ? progF64_ : progF32_;
        Uniforms u = fp64 ? uniD_ : uniF_;
        if (!IsPlain(v)) {
            Variant& vp = variants_[FractalVariantKey(v, fp64)];
            if (vp.failed) return false;
            if (!vp.prog) {
                const std::string src = VariantSource(v, fp64);
                std::string log;
                vp.prog = BuildProgram(src.c_str(), log);
                if (!vp.prog) { vp.failed = true; error_ = "OpenGL variant shader failed: " + log; OutputDebugStringA(error_.c_str()); return false; }
                GetUniforms(vp.prog, vp.uni);
            }
            prog = vp.prog;
            u = vp.uni;
        }
        api_.glUseProgram(prog);
        if (fp64) {
            api_.glUniform1d(u.cx, cx);
            api_.glUniform1d(u.cy, cy);
            api_.glUniform1d(u.scale, scale);
        } else {
            api_.glUniform1f(u.cx, (float)cx);
            api_.glUniform1f(u.cy, (float)cy);
            api_.glUniform1f(u.scale, (float)scale);
        }
        if (!IsPlain(v)) {
            if (fp64) { api_.glUniform1d(u.jx, v.jx); api_.glUniform1d(u.jy, v.jy); }
            else { api_.glUniform1f(u.jx, (float)v.jx); api_.glUniform1f(u.jy, (float)v.jy); }
        }
        api_.glUniform1ui(u.width, (GLuint)w);
        api_.glUniform1ui(u.height, (GLuint)h);
        api_.glUniform1ui(u.maxIter, (GLuint)maxIter);

        if (fence_) { api_.glDeleteSync(fence_); fence_ = nullptr; }
        while (api_.glGetError() != GL_NO_ERROR) {}
        api_.glBeginQuery(GL_TIME_ELAPSED, query_);
        api_.glDispatchCompute((GLuint)((w + 15) / 16), (GLuint)((h + 15) / 16), 1);
        api_.glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT | GL_BUFFER_UPDATE_BARRIER_BIT);
        api_.glEndQuery(GL_TIME_ELAPSED);
        fence_ = api_.glFenceSync(GL_SYNC_GPU_COMMANDS_COMPLETE, 0);
        api_.glFlush();
        if (!fence_ || api_.glGetError() != GL_NO_ERROR) {
            if (fence_) { api_.glDeleteSync(fence_); fence_ = nullptr; }
            error_ = "OpenGL dispatch failed";
            return false;
        }

        bytes_ = bytes;
        busy_ = true;
        return true;
    }

    bool Poll(double& kernelMs, const uint32_t*& counts) override
    {
        if (!busy_) return false;
        if (!MakeCurrent()) {
            busy_ = false;
            counts = nullptr;
            return true;
        }
        const GLenum r = api_.glClientWaitSync(fence_, GL_SYNC_FLUSH_COMMANDS_BIT, 0);
        if (r == GL_WAIT_FAILED) {
            api_.glDeleteSync(fence_);
            fence_ = nullptr;
            busy_ = false;
            error_ = "OpenGL sync failed";
            counts = nullptr;
            return true;
        }
        if (r != GL_ALREADY_SIGNALED && r != GL_CONDITION_SATISFIED) return false;

        host_.resize(bytes_ / 4);
        api_.glBindBuffer(GL_SHADER_STORAGE_BUFFER, ssbo_);
        api_.glGetBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, (GLsizeiptr)bytes_, host_.data());
        GLuint64 ns = 0;
        api_.glGetQueryObjectui64v(query_, GL_QUERY_RESULT, &ns);
        api_.glDeleteSync(fence_);
        fence_ = nullptr;
        busy_ = false;
        kernelMs = (double)ns * 1e-6;
        counts = host_.data();
        return true;
    }

private:
    struct Uniforms { GLint cx = -1, cy = -1, scale = -1, width = -1, height = -1, maxIter = -1, jx = -1, jy = -1; };
    struct Variant { GLuint prog = 0; Uniforms uni; bool failed = false; };
    static constexpr const wchar_t* kClassName = L"SimdShowcaseGLHidden";

    bool MakeCurrent()
    {
        if (wglGetCurrentContext() == rc_ && wglGetCurrentDC() == dc_) return true;
        if (wglMakeCurrent(dc_, rc_)) return true;
        const DWORD first = GetLastError();
        // The DC was fetched on the startup worker thread, which has exited by now: fetch it again here.
        const bool window = IsWindow(hwnd_) != 0;
        if (HDC dc = window ? GetDC(hwnd_) : nullptr) {
            dc_ = dc;
            if (wglMakeCurrent(dc_, rc_)) return true;
        }
        error_ = "wglMakeCurrent failed: error " + std::to_string(first) + ", retry " + std::to_string(GetLastError()) + (window ? "" : ", window gone");
        return false;
    }

    template <class F> bool Load(F& fn, const char* name)
    {
        void* p = (void*)wglGetProcAddress(name);
        if (!p || p == (void*)1 || p == (void*)2 || p == (void*)3 || p == (void*)-1) p = (void*)GetProcAddress(gl_, name);
        fn = reinterpret_cast<F>(p);
        if (!fn) error_ = std::string("OpenGL lacks ") + name;
        return fn != nullptr;
    }

    // Driver program binaries are cached on disk, keyed by source + vendor/renderer/version. A binary
    // the driver rejects (new driver, corrupt file) just falls through to a normal compile.
    GLuint BuildProgram(const char* src, std::string& log)
    {
        const std::string key = ShaderCache::MakeKey({ src, driverId_ });
        std::vector<uint8_t> blob;
        if (ShaderCache::Load("gl", key, blob) && blob.size() > 4) {
            const GLuint prog = api_.glCreateProgram();
            GLenum fmt = 0;
            std::memcpy(&fmt, blob.data(), 4);
            api_.glProgramBinary(prog, fmt, blob.data() + 4, (GLsizei)(blob.size() - 4));
            GLint ok = 0;
            api_.glGetProgramiv(prog, GL_LINK_STATUS, &ok);
            if (ok && api_.glGetError() == GL_NO_ERROR) return prog;
            api_.glDeleteProgram(prog);
            while (api_.glGetError() != GL_NO_ERROR) {}
        }
        const GLuint prog = BuildProgramFromSource(src, log);
        if (prog) {
            GLint len = 0;
            api_.glGetProgramiv(prog, GL_PROGRAM_BINARY_LENGTH, &len);
            if (len > 0) {
                std::vector<uint8_t> bin((size_t)len + 4);
                GLsizei got = 0; GLenum fmt = 0;
                api_.glGetProgramBinary(prog, len, &got, &fmt, bin.data() + 4);
                if (got > 0 && api_.glGetError() == GL_NO_ERROR) {
                    std::memcpy(bin.data(), &fmt, 4);
                    ShaderCache::Store("gl", key, bin.data(), (size_t)got + 4);
                }
            }
        }
        return prog;
    }

    GLuint BuildProgramFromSource(const char* src, std::string& log)
    {
        const GLuint sh = api_.glCreateShader(GL_COMPUTE_SHADER);
        api_.glShaderSource(sh, 1, &src, nullptr);
        api_.glCompileShader(sh);
        GLint ok = 0;
        api_.glGetShaderiv(sh, GL_COMPILE_STATUS, &ok);
        if (!ok) { log = InfoLog(sh, true); api_.glDeleteShader(sh); return 0; }
        const GLuint prog = api_.glCreateProgram();
        api_.glAttachShader(prog, sh);
        api_.glProgramParameteri(prog, GL_PROGRAM_BINARY_RETRIEVABLE_HINT, 1);
        api_.glLinkProgram(prog);
        api_.glDeleteShader(sh);
        api_.glGetProgramiv(prog, GL_LINK_STATUS, &ok);
        if (!ok) { log = InfoLog(prog, false); api_.glDeleteProgram(prog); return 0; }
        return prog;
    }

    std::string InfoLog(GLuint obj, bool shader)
    {
        GLint len = 0;
        if (shader) api_.glGetShaderiv(obj, GL_INFO_LOG_LENGTH, &len); else api_.glGetProgramiv(obj, GL_INFO_LOG_LENGTH, &len);
        std::string s((size_t)(len > 1 ? len : 1), '\0');
        if (shader) api_.glGetShaderInfoLog(obj, (GLsizei)s.size(), nullptr, s.data());
        else api_.glGetProgramInfoLog(obj, (GLsizei)s.size(), nullptr, s.data());
        s.resize(strlen(s.c_str()));
        return s;
    }

    void GetUniforms(GLuint prog, Uniforms& u)
    {
        u.cx = api_.glGetUniformLocation(prog, "uCx");
        u.jx = api_.glGetUniformLocation(prog, "uJx");
        u.jy = api_.glGetUniformLocation(prog, "uJy");
        u.cy = api_.glGetUniformLocation(prog, "uCy");
        u.scale = api_.glGetUniformLocation(prog, "uScale");
        u.width = api_.glGetUniformLocation(prog, "uWidth");
        u.height = api_.glGetUniformLocation(prog, "uHeight");
        u.maxIter = api_.glGetUniformLocation(prog, "uMaxIter");
    }

    bool Init()
    {
        gl_ = GetModuleHandleW(L"opengl32.dll");
        if (!gl_) gl_ = LoadLibraryW(L"opengl32.dll");
        if (!gl_) { error_ = "opengl32.dll not found"; return false; }

        HINSTANCE inst = GetModuleHandleW(nullptr);
        WNDCLASSW wc = {};
        wc.lpfnWndProc = DefWindowProcW;
        wc.hInstance = inst;
        wc.lpszClassName = kClassName;
        wc.style = CS_OWNDC;
        cls_ = RegisterClassW(&wc) != 0;
        if (!cls_ && GetLastError() != ERROR_CLASS_ALREADY_EXISTS) { error_ = "Window class registration failed"; return false; }
        // Windows die with the thread that made them, so on the startup worker thread this is a window the main thread pre-created.
        hwnd_ = Startup::AcquireHiddenWindow(kClassName, L"gl", WS_OVERLAPPED, 16, 16);
        if (!hwnd_) { error_ = "Hidden window creation failed"; return false; }
        dc_ = GetDC(hwnd_);
        if (!dc_) { error_ = "GetDC failed"; return false; }

        PIXELFORMATDESCRIPTOR pfd = {};
        pfd.nSize = sizeof(pfd);
        pfd.nVersion = 1;
        pfd.dwFlags = PFD_DRAW_TO_WINDOW | PFD_SUPPORT_OPENGL | PFD_DOUBLEBUFFER;
        pfd.iPixelType = PFD_TYPE_RGBA;
        pfd.cColorBits = 32;
        pfd.cDepthBits = 24;
        pfd.iLayerType = PFD_MAIN_PLANE;
        const int fmt = ChoosePixelFormat(dc_, &pfd);
        if (!fmt || !SetPixelFormat(dc_, fmt, &pfd)) { error_ = "Pixel format setup failed"; return false; }

        HGLRC legacy = wglCreateContext(dc_);
        if (!legacy || !wglMakeCurrent(dc_, legacy)) {
            if (legacy) wglDeleteContext(legacy);
            error_ = "Legacy OpenGL context creation failed";
            return false;
        }
        using PFNCreateAttribs = HGLRC(WINAPI*)(HDC, HGLRC, const int*);
        auto createAttribs = (PFNCreateAttribs)wglGetProcAddress("wglCreateContextAttribsARB");
        if (createAttribs) {
            const int attribs[] = { WGL_CONTEXT_MAJOR_VERSION_ARB, 4, WGL_CONTEXT_MINOR_VERSION_ARB, 3,
                                    WGL_CONTEXT_PROFILE_MASK_ARB, WGL_CONTEXT_CORE_PROFILE_BIT_ARB, 0 };
            rc_ = createAttribs(dc_, nullptr, attribs);
        }
        wglMakeCurrent(nullptr, nullptr);
        wglDeleteContext(legacy);
        if (!rc_) { error_ = "OpenGL 4.3 core context unavailable"; return false; }
        if (!wglMakeCurrent(dc_, rc_)) { error_ = "wglMakeCurrent failed"; return false; }

        bool all = true;
#define X(ret, name, args) all = Load(api_.name, #name) && all;
        GL_EXT_FUNCS(X)
#undef X
        if (!all) return false;
        if (!Load(api_.glFlush, "glFlush") || !Load(api_.glFinish, "glFinish") ||
            !Load(api_.glGetError, "glGetError") || !Load(api_.glGetString, "glGetString"))
            return false;

        if (const unsigned char* r = api_.glGetString(GL_RENDERER)) name_ = (const char*)r;
        driverId_ = name_;
        if (const unsigned char* v = api_.glGetString(GL_VENDOR)) driverId_ += std::string("|") + (const char*)v;
        if (const unsigned char* v = api_.glGetString(GL_VERSION)) driverId_ += std::string("|") + (const char*)v;

        // Core profile needs a VAO bound for some drivers even though we draw nothing.
        api_.glGenVertexArrays(1, &vao_);
        api_.glBindVertexArray(vao_);

        std::string log;
        progF32_ = BuildProgram(kShaderF32, log);
        if (!progF32_) { error_ = "FP32 compute shader failed: " + log; OutputDebugStringA(error_.c_str()); return false; }
        GetUniforms(progF32_, uniF_);
        progF64_ = BuildProgram(kShaderF64, log);
        fp64_ = progF64_ != 0;
        if (fp64_) GetUniforms(progF64_, uniD_);
        else OutputDebugStringA(("OpenGL FP64 shader failed: " + log).c_str());

        api_.glGenBuffers(1, &ssbo_);
        api_.glGenQueries(1, &query_);
        if (!ssbo_ || !query_ || api_.glGetError() != GL_NO_ERROR) { error_ = "OpenGL resource creation failed"; return false; }
        return true;
    }

    HMODULE gl_ = nullptr;
    GlApi api_ = {};
    bool cls_ = false;
    HWND hwnd_ = nullptr;
    HDC dc_ = nullptr;
    HGLRC rc_ = nullptr;
    bool ok_ = false, fp64_ = false, busy_ = false;
    std::string name_, error_, driverId_;
    GLuint progF32_ = 0, progF64_ = 0, ssbo_ = 0, query_ = 0, vao_ = 0;
    Uniforms uniF_, uniD_;
    std::map<int, Variant> variants_;   // compiled on first use
    GLsync fence_ = nullptr;
    size_t capacity_ = 0, bytes_ = 0;
    std::vector<uint32_t> host_;
};

} // namespace

ComputeBackend* CreateOpenGLBackend() { return new OpenGLBackend(); }
