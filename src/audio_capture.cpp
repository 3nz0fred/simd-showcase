// WASAPI loopback capture + FFT band analysis, with a synthetic fallback.
#include "audio_capture.h"

#include <windows.h>
#include <mmdeviceapi.h>
#include <audioclient.h>
#include <mmreg.h>
#include <ks.h>
#include <ksmedia.h>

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
    float peakBands = 1e-4f, peakBass = 1e-4f, peakMid = 1e-4f, peakTreb = 1e-4f, peakLevel = 1e-4f;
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

    void Frame(double t)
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
            pk = std::max(pk * decay, std::max(v, 1e-4f));
            return std::min(v / pk, 1.0f);
        };
        peakBands = std::max(peakBands * decay, std::max(bandMax, 1e-4f));
        const float tb = gain(peakBass, bassRaw), tm = gain(peakMid, midRaw);
        const float tt = gain(peakTreb, trebRaw), tl = gain(peakLevel, rms);

        // Fast attack, slower release.
        auto smooth = [&](float& c, float target) {
            const float tau = target > c ? 0.03f : 0.25f;
            c += (target - c) * (1.0f - std::exp(-dt / tau));
        };
        smooth(cur.bass, tb); smooth(cur.mid, tm); smooth(cur.treble, tt); smooth(cur.level, tl);
        for (int b = 0; b < kBands; ++b)
            smooth(cur.spectrum[b], std::sqrt(std::min(bands[b] / peakBands, 1.0f)));

        // Beat: instantaneous bass energy vs ~1 s running average, 150 ms refractory.
        const float inst = bassRaw * bassRaw;
        const float tsec = (float)t;
        if (inst > bassAvg * 1.4f && bassRaw > 0.15f * peakBass && bassRaw > 1e-3f && tsec - lastBeatT > 0.15f) {
            cur.beat = 1.0f;
            lastBeatT = tsec;
        } else {
            cur.beat = std::max(0.0f, cur.beat - dt / 0.3f);
        }
        bassAvg += (inst - bassAvg) * (1.0f - std::exp(-dt / 1.0f));
        cur.synthetic = false;
    }
};

float SynthBand(double t, float f, float ph) { return 0.5f + 0.5f * std::sin((float)(t * f) + ph); }

AudioBands MakeSynthetic(double t)
{
    AudioBands o;
    o.synthetic = true;
    const double beatPhase = std::fmod(t * 2.0, 1.0);  // 120 BPM
    o.beat = (float)std::max(0.0, 1.0 - beatPhase / 0.3);
    const float kick = (float)std::exp(-beatPhase * 6.0);
    o.bass = std::min(1.0f, 0.25f + 0.55f * kick + 0.15f * SynthBand(t, 0.4f, 0.0f));
    o.mid = 0.2f + 0.5f * SynthBand(t, 0.7f, 1.3f) * (0.6f + 0.4f * kick);
    o.treble = 0.15f + 0.45f * SynthBand(t, 1.3f, 2.1f) * (0.5f + 0.5f * (float)std::exp(-std::fmod(t * 4.0, 1.0) * 5.0));
    o.level = std::min(1.0f, 0.3f + 0.5f * kick + 0.1f * o.mid);
    for (int b = 0; b < kBands; ++b) {
        const float x = (float)b / (kBands - 1);
        const float env = 0.75f * (1.0f - 0.6f * x);
        const float wave = SynthBand(t, 0.8f + 0.05f * b, b * 0.37f);
        const float low = (x < 0.3f) ? kick * 0.5f : 0.0f;
        o.spectrum[b] = std::min(1.0f, env * (0.25f + 0.55f * wave) + low);
    }
    return o;
}

template <class T> void SafeRelease(T*& p) { if (p) { p->Release(); p = nullptr; } }

}  // namespace

AudioAnalyzer::~AudioAnalyzer() { Stop(); }

bool AudioAnalyzer::Start()
{
    if (running_) return initOk_;
    stop_ = false; initOk_ = false; initDone_ = false;
    running_ = true;
    th_ = std::thread([this] { Run(); });
    for (int i = 0; i < 400 && !initDone_; ++i) Sleep(5);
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

AudioBands AudioAnalyzer::Get() const
{
    if (Active()) {
        std::lock_guard<std::mutex> lk(mtx_);
        return real_;
    }
    return MakeSynthetic(NowSec());
}

void AudioAnalyzer::Run()
{
    const HRESULT hrCo = CoInitializeEx(nullptr, COINIT_MULTITHREADED);
    IMMDeviceEnumerator* en = nullptr;
    IMMDevice* dev = nullptr;
    IAudioClient* ac = nullptr;
    IAudioCaptureClient* cap = nullptr;
    WAVEFORMATEX* fmt = nullptr;
    bool ok = false;
    bool isFloat = false;
    int channels = 2, bits = 32;

    do {
        if (FAILED(CoCreateInstance(__uuidof(MMDeviceEnumerator), nullptr, CLSCTX_ALL, __uuidof(IMMDeviceEnumerator), (void**)&en))) break;
        if (FAILED(en->GetDefaultAudioEndpoint(eRender, eConsole, &dev))) break;
        if (FAILED(dev->Activate(__uuidof(IAudioClient), CLSCTX_ALL, nullptr, (void**)&ac))) break;
        if (FAILED(ac->GetMixFormat(&fmt))) break;
        channels = fmt->nChannels; bits = fmt->wBitsPerSample;
        if (fmt->wFormatTag == WAVE_FORMAT_IEEE_FLOAT) isFloat = true;
        else if (fmt->wFormatTag == WAVE_FORMAT_EXTENSIBLE) {
            const auto* ext = (const WAVEFORMATEXTENSIBLE*)fmt;
            if (ext->SubFormat == KSDATAFORMAT_SUBTYPE_IEEE_FLOAT) isFloat = true;
            else if (ext->SubFormat != KSDATAFORMAT_SUBTYPE_PCM) break;
        } else if (fmt->wFormatTag != WAVE_FORMAT_PCM) break;
        if (isFloat ? bits != 32 : bits != 16) break;
        if (FAILED(ac->Initialize(AUDCLNT_SHAREMODE_SHARED, AUDCLNT_STREAMFLAGS_LOOPBACK, 200000 /*20 ms*/, 0, fmt, nullptr))) break;
        if (FAILED(ac->GetService(__uuidof(IAudioCaptureClient), (void**)&cap))) break;
        if (FAILED(ac->Start())) break;
        ok = true;
    } while (false);

    initOk_ = ok;
    initDone_ = true;

    if (ok) {
        Analysis* an = new Analysis();
        an->Init((float)fmt->nSamplesPerSec);
        std::vector<float> mono;
        double nextFrame = NowSec();
        while (!stop_) {
            Sleep(10);
            UINT32 packet = 0;
            while (SUCCEEDED(cap->GetNextPacketSize(&packet)) && packet > 0) {
                BYTE* data = nullptr; UINT32 frames = 0; DWORD flags = 0;
                if (FAILED(cap->GetBuffer(&data, &frames, &flags, nullptr, nullptr))) break;
                mono.assign(frames, 0.0f);
                float peak = 0;
                if (!(flags & AUDCLNT_BUFFERFLAGS_SILENT) && data) {
                    for (UINT32 i = 0; i < frames; ++i) {
                        float s = 0;
                        for (int c = 0; c < channels; ++c) {
                            if (isFloat) s += ((const float*)data)[i * channels + c];
                            else s += ((const int16_t*)data)[i * channels + c] / 32768.0f;
                        }
                        mono[i] = s / channels;
                        peak = std::max(peak, std::fabs(mono[i]));
                    }
                }
                cap->ReleaseBuffer(frames);
                an->Push(mono.data(), mono.size());
                if (peak > 1e-5f) lastAudioMs_ = NowMs();
            }
            const double now = NowSec();
            if (now >= nextFrame) {
                nextFrame = now + 1.0 / 60.0;
                if (NowMs() - lastAudioMs_.load() < 2000) {
                    an->Frame(now);
                    std::lock_guard<std::mutex> lk(mtx_);
                    real_ = an->cur;
                } else {
                    an->cur = AudioBands{};
                    an->lastT = 0;
                }
            }
        }
        ac->Stop();
        delete an;
    } else {
        while (!stop_) Sleep(20);
    }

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
    AudioAnalyzer an;
    const bool ok = an.Start();
    out("WASAPI init: %s\n", ok ? "ok" : "failed (synthetic only)");
    for (int i = 0; i < 30; ++i) {
        const AudioBands b = an.Get();
        out("t=%.1f bass=%.2f mid=%.2f treble=%.2f level=%.2f beat=%.2f synthetic=%d active=%d\n",
            i * 0.1, b.bass, b.mid, b.treble, b.level, b.beat, b.synthetic ? 1 : 0, an.Active() ? 1 : 0);
        Sleep(100);
    }
    const long long t0 = NowMs();
    an.Stop();
    out("Stop() took %lld ms\n", NowMs() - t0);
    if (log) fclose(log);
    return 0;
}
