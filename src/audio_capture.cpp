// WASAPI capture (loopback of an output device, or a capture device) + FFT band analysis.
#include "audio_capture.h"

#include <windows.h>
#include <mmdeviceapi.h>
#include <audioclient.h>
#include <mmreg.h>
#include <ks.h>
#include <ksmedia.h>
#include <propidl.h>
#include <initguid.h>
#include <functiondiscoverykeys_devpkey.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

#pragma comment(lib, "ole32.lib")

namespace {

constexpr int kFft = 2048;
constexpr int kBands = 64;
constexpr double kPi = 3.14159265358979323846;
constexpr float kSilenceRms = 0.001f;   // -60 dBFS
constexpr float kPeakFloor = 0.002f;    // auto-gain never amplifies below this level

long long NowMs()
{
    using namespace std::chrono;
    return duration_cast<milliseconds>(steady_clock::now().time_since_epoch()).count();
}

double NowSec()
{
    using namespace std::chrono;
    return duration_cast<duration<double>>(steady_clock::now().time_since_epoch()).count();
}


// Iterative radix-2 complex FFT, in place.
void Fft(std::complex<float>* a, int n)
{
    for (int i = 1, j = 0; i < n; ++i) {
        int bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) std::swap(a[i], a[j]);
    }
    for (int len = 2; len <= n; len <<= 1) {
        const float ang = -2.0f * (float)kPi / (float)len;
        const std::complex<float> wl(std::cos(ang), std::sin(ang));
        for (int i = 0; i < n; i += len) {
            std::complex<float> w(1.0f, 0.0f);
            for (int k = 0; k < len / 2; ++k) {
                const std::complex<float> u = a[i + k], v = a[i + k + len / 2] * w;
                a[i + k] = u + v;
                a[i + k + len / 2] = u - v;
                w *= wl;
            }
        }
    }
}

// Analysis state, owned by the capture thread.
struct Analysis {
    std::vector<float> ring = std::vector<float>(kFft * 2, 0.0f);
    size_t pos = 0;
    float window[kFft];
    std::complex<float> buf[kFft];
    int binLo[kBands], binHi[kBands];
    float sampleRate = 48000.0f;
    float peakBands = kPeakFloor, peakBass = kPeakFloor, peakMid = kPeakFloor, peakTreb = kPeakFloor, peakLevel = kPeakFloor;
    float bassAvg = 0.0f, lastBeatT = -10.0f;
    AudioBands cur;
    double lastT = 0;

    void Init(float sr)
    {
        sampleRate = sr;
        for (int i = 0; i < kFft; ++i) window[i] = 0.5f - 0.5f * std::cos(2.0f * (float)kPi * i / (kFft - 1));
        const float binHz = sr / kFft;
        for (int b = 0; b < kBands; ++b) {
            const float f0 = 30.0f * std::pow(16000.0f / 30.0f, (float)b / kBands);
            const float f1 = 30.0f * std::pow(16000.0f / 30.0f, (float)(b + 1) / kBands);
            int lo = (int)std::floor(f0 / binHz), hi = (int)std::ceil(f1 / binHz);
            lo = std::max(lo, 1);
            hi = std::min(std::max(hi, lo + 1), kFft / 2);
            binLo[b] = lo; binHi[b] = hi;
        }
    }

    void Push(const float* s, size_t n)
    {
        for (size_t i = 0; i < n; ++i) { ring[pos] = s[i]; pos = (pos + 1) % ring.size(); }
    }

    void Frame(double t, bool silent)
    {
        const float dt = lastT > 0 ? (float)std::min(t - lastT, 0.2) : 1.0f / 60.0f;
        lastT = t;
        float rms = 0;
        for (int i = 0; i < kFft; ++i) {
            const size_t idx = (pos + ring.size() - kFft + i) % ring.size();
            const float s = ring[idx];
            rms += s * s;
            buf[i] = std::complex<float>(s * window[i], 0.0f);
        }
        rms = std::sqrt(rms / kFft);
        Fft(buf, kFft);
        const float binHz = sampleRate / kFft;
        static thread_local float mag[kFft / 2];
        for (int i = 0; i < kFft / 2; ++i) mag[i] = std::abs(buf[i]) * (4.0f / kFft);

        float bands[kBands];
        float bandMax = 0;
        for (int b = 0; b < kBands; ++b) {
            float m = 0;
            for (int k = binLo[b]; k < binHi[b]; ++k) m = std::max(m, mag[k]);
            bands[b] = m;
            bandMax = std::max(bandMax, m);
        }
        float bassE = 0, midE = 0, trebE = 0;
        int nb = 0, nm = 0, nt = 0;
        for (int k = 1; k < kFft / 2; ++k) {
            const float f = k * binHz;
            const float e = mag[k] * mag[k];
            if (f >= 30 && f < 250) { bassE += e; ++nb; }
            else if (f >= 250 && f < 2000) { midE += e; ++nm; }
            else if (f >= 2000 && f <= 16000) { trebE += e; ++nt; }
        }
        const float bassRaw = std::sqrt(bassE / std::max(nb, 1));
        const float midRaw = std::sqrt(midE / std::max(nm, 1));
        const float trebRaw = std::sqrt(trebE / std::max(nt, 1));

        // Auto-gain: divide by a slowly decaying running peak (half-life ~8 s).
        const float decay = std::pow(0.5f, dt / 8.0f);
        auto gain = [&](float& pk, float v) {
            pk = std::max(pk * decay, std::max(v, kPeakFloor));
            return std::min(v / pk, 1.0f);
        };
        peakBands = std::max(peakBands * decay, std::max(bandMax, kPeakFloor));
        float tb = gain(peakBass, bassRaw), tm = gain(peakMid, midRaw);
        float tt = gain(peakTreb, trebRaw), tl = gain(peakLevel, rms);
        if (silent) tb = tm = tt = tl = 0.0f;

        // Fast attack, slower release (quicker release on silence so values reach ~0 within ~0.5 s).
        auto smooth = [&](float& c, float target) {
            const float tau = silent ? 0.1f : (target > c ? 0.03f : 0.25f);
            c += (target - c) * (1.0f - std::exp(-dt / tau));
        };
        smooth(cur.bass, tb); smooth(cur.mid, tm); smooth(cur.treble, tt); smooth(cur.level, tl);
        for (int b = 0; b < kBands; ++b)
            smooth(cur.spectrum[b], silent ? 0.0f : std::sqrt(std::min(bands[b] / peakBands, 1.0f)));

        // Beat: instantaneous bass energy vs ~1 s running average, 150 ms refractory.
        const float inst = bassRaw * bassRaw;
        const float tsec = (float)t;
        if (!silent && inst > bassAvg * 1.4f && bassRaw > 0.15f * peakBass && bassRaw > 1e-3f && tsec - lastBeatT > 0.15f) {
            cur.beat = 1.0f;
            lastBeatT = tsec;
        } else {
            cur.beat = std::max(0.0f, cur.beat - dt / 0.3f);
        }
        bassAvg += (inst - bassAvg) * (1.0f - std::exp(-dt / 1.0f));
        if (silent) {
            auto z = [](float& v) { if (v < 0.002f) v = 0.0f; };
            z(cur.bass); z(cur.mid); z(cur.treble); z(cur.level);
            for (float& v : cur.spectrum) z(v);
        }
    }
};


template <class T> void SafeRelease(T*& p) { if (p) { p->Release(); p = nullptr; } }

std::string Utf8(const wchar_t* w)
{
    if (!w || !*w) return {};
    const int n = WideCharToMultiByte(CP_UTF8, 0, w, -1, nullptr, 0, nullptr, nullptr);
    if (n <= 1) return {};
    std::string r((size_t)n - 1, '\0');
    WideCharToMultiByte(CP_UTF8, 0, w, -1, r.data(), n, nullptr, nullptr);
    return r;
}

std::string Hr(HRESULT hr)
{
    char b[32];
    std::snprintf(b, sizeof b, "0x%08lX", (unsigned long)hr);
    return b;
}

std::string FriendlyName(IMMDevice* d)
{
    std::string r;
    IPropertyStore* ps = nullptr;
    if (SUCCEEDED(d->OpenPropertyStore(STGM_READ, &ps))) {
        PROPVARIANT v;
        PropVariantInit(&v);
        if (SUCCEEDED(ps->GetValue(PKEY_Device_FriendlyName, &v)) && v.vt == VT_LPWSTR) r = Utf8(v.pwszVal);
        PropVariantClear(&v);
        ps->Release();
    }
    return r.empty() ? "Unknown device" : r;
}

void AddEndpoints(IMMDeviceEnumerator* en, EDataFlow flow, std::vector<AudioDevice>& out)
{
    IMMDeviceCollection* col = nullptr;
    if (FAILED(en->EnumAudioEndpoints(flow, DEVICE_STATE_ACTIVE, &col))) return;
    UINT n = 0;
    col->GetCount(&n);
    for (UINT i = 0; i < n; ++i) {
        IMMDevice* d = nullptr;
        if (FAILED(col->Item(i, &d))) continue;
        LPWSTR id = nullptr;
        if (SUCCEEDED(d->GetId(&id)) && id) {
            AudioDevice ad;
            ad.id = id;
            ad.loopback = (flow == eRender);
            ad.name = FriendlyName(d) + (flow == eRender ? " (output)" : "");
            out.push_back(std::move(ad));
            CoTaskMemFree(id);
        }
        d->Release();
    }
    col->Release();
}

}  // namespace

std::vector<AudioDevice> AudioAnalyzer::ListDevices()
{
    std::vector<AudioDevice> out;
    AudioDevice def;
    def.name = "System output (default)";
    def.loopback = true;
    def.isDefault = true;
    out.push_back(def);

    const HRESULT hrCo = CoInitializeEx(nullptr, COINIT_MULTITHREADED);
    IMMDeviceEnumerator* en = nullptr;
    if (SUCCEEDED(CoCreateInstance(__uuidof(MMDeviceEnumerator), nullptr, CLSCTX_ALL, __uuidof(IMMDeviceEnumerator), (void**)&en))) {
        AddEndpoints(en, eRender, out);
        AddEndpoints(en, eCapture, out);
        en->Release();
    }
    if (SUCCEEDED(hrCo)) CoUninitialize();
    return out;
}

AudioAnalyzer::~AudioAnalyzer() { Stop(); }

bool AudioAnalyzer::Start()
{
    AudioDevice d;
    d.name = "System output (default)";
    d.isDefault = true;
    return Start(d);
}

bool AudioAnalyzer::Start(const AudioDevice& dev)
{
    Stop();
    {
        std::lock_guard<std::mutex> lk(mtx_);
        real_ = AudioBands{};
        frameMs_ = 0;
        error_.clear();
        name_ = dev.name.empty() ? "System output (default)" : dev.name;
    }
    lastAudioMs_ = -1000000;
    stop_ = false; initOk_ = false; initDone_ = false;
    running_ = true;
    th_ = std::thread([this, dev] { Run(dev); });
    for (int i = 0; i < 600 && !initDone_; ++i) Sleep(5);
    return initOk_;
}

void AudioAnalyzer::Stop()
{
    stop_ = true;
    if (th_.joinable()) th_.join();
    running_ = false;
}

bool AudioAnalyzer::Active() const
{
    return NowMs() - lastAudioMs_.load() < 2000;
}

std::string AudioAnalyzer::DeviceName() const
{
    std::lock_guard<std::mutex> lk(mtx_);
    return name_;
}

std::string AudioAnalyzer::Status() const
{
    {
        std::lock_guard<std::mutex> lk(mtx_);
        if (!error_.empty()) return "Device error: " + error_;
    }
    return Active() ? "Listening" : "No signal";
}

AudioBands AudioAnalyzer::Get() const
{
    AudioBands b;
    long long frameMs;
    {
        std::lock_guard<std::mutex> lk(mtx_);
        b = real_;
        frameMs = frameMs_;
    }
    // If the capture thread stalled or died, fade out here (tau 120 ms after a 100 ms grace).
    const long long age = NowMs() - frameMs;
    if (age > 100) {
        const float f = std::exp(-(float)(age - 100) / 120.0f);
        b.bass *= f; b.mid *= f; b.treble *= f; b.level *= f; b.beat *= f;
        for (float& v : b.spectrum) v *= f;
        if (f < 0.002f) b = AudioBands{};
    }
    b.live = Active();
    return b;
}

void AudioAnalyzer::Run(AudioDevice devSel)
{
    const HRESULT hrCo = CoInitializeEx(nullptr, COINIT_MULTITHREADED);
    IMMDeviceEnumerator* en = nullptr;
    IMMDevice* dev = nullptr;
    IAudioClient* ac = nullptr;
    IAudioCaptureClient* cap = nullptr;
    WAVEFORMATEX* fmt = nullptr;
    bool ok = false;
    bool isFloat = false;
    int channels = 2, bits = 32, blockAlign = 8;
    std::string err;
    HRESULT hr = S_OK;

    do {
        if (FAILED(hr = CoCreateInstance(__uuidof(MMDeviceEnumerator), nullptr, CLSCTX_ALL, __uuidof(IMMDeviceEnumerator), (void**)&en))) { err = "enumerator " + Hr(hr); break; }
        if (devSel.id.empty()) hr = en->GetDefaultAudioEndpoint(eRender, eConsole, &dev);
        else hr = en->GetDevice(devSel.id.c_str(), &dev);
        if (FAILED(hr)) { err = devSel.id.empty() ? "no default output device" : "device unavailable"; break; }
        if (FAILED(hr = dev->Activate(__uuidof(IAudioClient), CLSCTX_ALL, nullptr, (void**)&ac))) { err = "activate " + Hr(hr); break; }
        if (FAILED(hr = ac->GetMixFormat(&fmt))) { err = "mix format " + Hr(hr); break; }
        channels = std::max<int>(fmt->nChannels, 1); bits = fmt->wBitsPerSample; blockAlign = fmt->nBlockAlign;
        if (fmt->wFormatTag == WAVE_FORMAT_IEEE_FLOAT) isFloat = true;
        else if (fmt->wFormatTag == WAVE_FORMAT_EXTENSIBLE) {
            const auto* ext = (const WAVEFORMATEXTENSIBLE*)fmt;
            if (ext->SubFormat == KSDATAFORMAT_SUBTYPE_IEEE_FLOAT) isFloat = true;
            else if (ext->SubFormat != KSDATAFORMAT_SUBTYPE_PCM) { err = "unsupported format"; break; }
        } else if (fmt->wFormatTag != WAVE_FORMAT_PCM) { err = "unsupported format"; break; }
        if (isFloat ? bits != 32 : !(bits == 16 || bits == 24 || bits == 32)) { err = "unsupported bit depth"; break; }
        const DWORD sflags = devSel.loopback ? AUDCLNT_STREAMFLAGS_LOOPBACK : 0;
        if (FAILED(hr = ac->Initialize(AUDCLNT_SHAREMODE_SHARED, sflags, 200000 /*20 ms*/, 0, fmt, nullptr))) { err = "initialize " + Hr(hr); break; }
        if (FAILED(hr = ac->GetService(__uuidof(IAudioCaptureClient), (void**)&cap))) { err = "capture client " + Hr(hr); break; }
        if (FAILED(hr = ac->Start())) { err = "start " + Hr(hr); break; }
        ok = true;
    } while (false);

    if (!ok) {
        std::lock_guard<std::mutex> lk(mtx_);
        error_ = err.empty() ? "init failed" : err;
    }
    initOk_ = ok;
    initDone_ = true;

    if (ok) {
        Analysis* an = new Analysis();
        an->Init((float)fmt->nSamplesPerSec);
        const double sr = fmt->nSamplesPerSec;
        std::vector<float> mono;
        double nextFrame = NowSec(), lastPush = NowSec();
        double chunkSq = 0; size_t chunkN = 0;   // energy since the last frame, for the silence gate
        double recentRms = 0;
        std::string runErr;
        while (!stop_) {
            Sleep(10);
            UINT32 packet = 0;
            bool gotData = false;
            for (;;) {
                hr = cap->GetNextPacketSize(&packet);
                if (FAILED(hr)) { runErr = "lost device " + Hr(hr); break; }
                if (packet == 0) break;
                BYTE* data = nullptr; UINT32 frames = 0; DWORD flags = 0;
                if (FAILED(hr = cap->GetBuffer(&data, &frames, &flags, nullptr, nullptr))) { runErr = "lost device " + Hr(hr); break; }
                mono.assign(frames, 0.0f);
                if (!(flags & AUDCLNT_BUFFERFLAGS_SILENT) && data) {
                    for (UINT32 i = 0; i < frames; ++i) {
                        const BYTE* fr = data + (size_t)i * blockAlign;
                        float s = 0;
                        for (int c = 0; c < channels; ++c) {
                            if (isFloat) s += ((const float*)fr)[c];
                            else if (bits == 16) s += ((const int16_t*)fr)[c] / 32768.0f;
                            else if (bits == 24) {
                                const BYTE* p = fr + c * 3;
                                const int32_t v = (int32_t)(((uint32_t)p[0] << 8) | ((uint32_t)p[1] << 16) | ((uint32_t)p[2] << 24));
                                s += (float)((double)v / 2147483648.0);
                            } else s += (float)((double)((const int32_t*)fr)[c] / 2147483648.0);
                        }
                        mono[i] = s / channels;
                        chunkSq += (double)mono[i] * mono[i];
                    }
                }
                chunkN += frames;
                cap->ReleaseBuffer(frames);
                an->Push(mono.data(), mono.size());
                gotData = true;
            }
            if (!runErr.empty()) break;
            const double now = NowSec();
            if (gotData) lastPush = now;
            else {
                // Loopback delivers nothing while idle: feed the elapsed time as silence.
                const size_t n = (size_t)std::min(std::max(now - lastPush, 0.0) * sr, (double)kFft);
                lastPush = now;
                if (n) { mono.assign(n, 0.0f); an->Push(mono.data(), n); }
                chunkN += n;
            }
            if (now >= nextFrame) {
                nextFrame = now + 1.0 / 60.0;
                if (chunkN) { recentRms = std::sqrt(chunkSq / (double)chunkN); chunkSq = 0; chunkN = 0; }
                const bool loud = recentRms > kSilenceRms;
                if (loud) lastAudioMs_ = NowMs();
                an->Frame(now, !loud);
                std::lock_guard<std::mutex> lk(mtx_);
                real_ = an->cur;
                frameMs_ = NowMs();
            }
        }
        ac->Stop();
        delete an;
        if (!runErr.empty()) {
            std::lock_guard<std::mutex> lk(mtx_);
            error_ = runErr;
        }
    }
    // Stay alive until Stop() so a failed device keeps reporting its status while Get() fades out.
    while (!stop_) Sleep(20);

    if (fmt) CoTaskMemFree(fmt);
    SafeRelease(cap); SafeRelease(ac); SafeRelease(dev); SafeRelease(en);
    if (SUCCEEDED(hrCo)) CoUninitialize();
}

int RunAudioSelfTest()
{
    wchar_t exe[MAX_PATH];
    GetModuleFileNameW(nullptr, exe, MAX_PATH);
    std::wstring path(exe);
    path = path.substr(0, path.find_last_of(L'\\') + 1) + L"audio_test.txt";
    FILE* log = nullptr;
    _wfopen_s(&log, path.c_str(), L"w");
    if (AttachConsole(ATTACH_PARENT_PROCESS) || AllocConsole()) {
        FILE* f;
        freopen_s(&f, "CONOUT$", "w", stdout);
    }
    auto out = [&](const char* fmt, auto... args) {
        std::printf(fmt, args...);
        if (log) std::fprintf(log, fmt, args...);
    };
    const auto devs = AudioAnalyzer::ListDevices();
    out("Devices (%d):\n", (int)devs.size());
    for (size_t i = 0; i < devs.size(); ++i)
        out("  [%d] %s  loopback=%d default=%d\n", (int)i, devs[i].name.c_str(), devs[i].loopback ? 1 : 0, devs[i].isDefault ? 1 : 0);
    AudioAnalyzer an;
    const bool ok = an.Start();
    out("WASAPI init: %s  device=\"%s\"  status=%s\n", ok ? "ok" : "failed", an.DeviceName().c_str(), an.Status().c_str());
    for (int i = 0; i < 30; ++i) {
        const AudioBands b = an.Get();
        out("t=%.1f bass=%.2f mid=%.2f treble=%.2f level=%.2f beat=%.2f live=%d\n",
            i * 0.1, b.bass, b.mid, b.treble, b.level, b.beat, b.live ? 1 : 0);
        Sleep(100);
    }
    out("Status: %s\n", an.Status().c_str());
    const long long t0 = NowMs();
    an.Stop();
    out("Stop() took %lld ms\n", NowMs() - t0);
    if (log) fclose(log);
    return 0;
}
