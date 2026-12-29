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
#include <wrl/client.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#pragma comment(lib, "ole32.lib")

using Microsoft::WRL::ComPtr;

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
    float waveRingL[256] = {};
    float waveRingR[256] = {};
    size_t wavePos = 0;
    float window[kFft];
    std::complex<float> buf[kFft];
    float mag[kFft / 2] = {};
    float prevSpecRaw[kBands] = {};
    float peakVel[kBands] = {};
    int binLo[kBands], binHi[kBands];
    float sampleRate = 48000.0f;
    float peakBands = kPeakFloor, peakBass = kPeakFloor, peakMid = kPeakFloor, peakTreb = kPeakFloor, peakLevel = kPeakFloor;
    float peakFlux = 1.5f;
    float bassAvg = 0.0f;
    double lastBeatT = -10.0;
    AudioBands cur;
    double lastT = 0;

    void Init(float sr)
    {
        sampleRate = sr;
        std::fill(ring.begin(), ring.end(), 0.0f);
        pos = 0;
        std::fill(std::begin(waveRingL), std::end(waveRingL), 0.0f);
        std::fill(std::begin(waveRingR), std::end(waveRingR), 0.0f);
        wavePos = 0;
        std::fill(std::begin(prevSpecRaw), std::end(prevSpecRaw), 0.0f);
        std::fill(std::begin(peakVel), std::end(peakVel), 0.0f);
        peakFlux = 1.5f;
        cur = AudioBands{};
        for (int i = 0; i < kFft; ++i) window[i] = 0.5f - 0.5f * std::cos(2.0f * (float)kPi * i / (kFft - 1));
        const float binHz = sr / kFft;
        const float topHz = std::min(16000.0f, sr * 0.45f);
        const float botHz = std::min(30.0f, topHz * 0.5f);
        for (int b = 0; b < kBands; ++b) {
            const float f0 = botHz * std::pow(topHz / botHz, (float)b / kBands);
            const float f1 = botHz * std::pow(topHz / botHz, (float)(b + 1) / kBands);
            int lo = (int)std::floor(f0 / binHz), hi = (int)std::ceil(f1 / binHz);
            lo = std::clamp(lo, 1, kFft / 2 - 1);
            hi = std::clamp(std::max(hi, lo + 1), lo + 1, kFft / 2);
            binLo[b] = lo; binHi[b] = hi;
        }
    }

    void Push(const float* s, const float* l, const float* r, size_t n)
    {
        for (size_t i = 0; i < n; ++i) {
            ring[pos] = s[i];
            pos = (pos + 1) % ring.size();
            waveRingL[wavePos] = l ? l[i] : 0.0f;
            waveRingR[wavePos] = r ? r[i] : 0.0f;
            wavePos = (wavePos + 1) & 255;
        }
    }

    void Frame(double t, bool silent)
    {
        float dt = lastT > 0 ? (float)std::clamp(t - lastT, 0.0, 0.2) : 1.0f / 60.0f;
        if (!std::isfinite(dt) || dt < 0.0f) dt = 1.0f / 60.0f;
        lastT = t;
        float rms = 0;
        for (int i = 0; i < kFft; ++i) {
            const size_t idx = (pos + ring.size() - kFft + i) % ring.size();
            const float s = std::isfinite(ring[idx]) ? ring[idx] : 0.0f;
            rms += s * s;
            buf[i] = std::complex<float>(s * window[i], 0.0f);
        }
        rms = std::sqrt(rms / kFft);
        if (!std::isfinite(rms)) rms = 0.0f;
        Fft(buf, kFft);
        const float binHz = sampleRate / kFft;
        for (int i = 0; i < kFft / 2; ++i) {
            const float m = std::abs(buf[i]) * (4.0f / kFft);
            mag[i] = std::isfinite(m) ? m : 0.0f;
        }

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
            if (!std::isfinite(v) || v < 0.0f) v = 0.0f;
            if (!std::isfinite(pk)) pk = kPeakFloor;
            pk = std::max(pk * decay, std::max(v, kPeakFloor));
            return std::min(v / pk, 1.0f);
        };
        if (!std::isfinite(peakBands)) peakBands = kPeakFloor;
        peakBands = std::max(peakBands * decay, std::max(bandMax, kPeakFloor));
        float tb = gain(peakBass, bassRaw), tm = gain(peakMid, midRaw);
        float tt = gain(peakTreb, trebRaw), tl = gain(peakLevel, rms);
        if (silent) tb = tm = tt = tl = 0.0f;

        // Fast attack, slower release (quicker release on silence so values reach ~0 within ~0.5 s).
        auto smooth = [&](float& c, float target) {
            if (!std::isfinite(c)) c = 0.0f;
            if (!std::isfinite(target)) target = 0.0f;
            const float tau = silent ? 0.1f : (target > c ? 0.03f : 0.25f);
            c += (target - c) * (1.0f - std::exp(-dt / tau));
            if (!std::isfinite(c)) c = 0.0f;
        };
        smooth(cur.bass, tb); smooth(cur.mid, tm); smooth(cur.treble, tt); smooth(cur.level, tl);
        float rawFlux = 0.0f;
        for (int b = 0; b < kBands; ++b) {
            float targetSpec = silent ? 0.0f : std::sqrt(std::min(bands[b] / peakBands, 1.0f));
            if (!std::isfinite(targetSpec) || targetSpec < 0.0f) targetSpec = 0.0f;
            smooth(cur.spectrum[b], targetSpec);
            const float diff = targetSpec - prevSpecRaw[b];
            if (!silent && std::isfinite(diff) && diff > 0.0f) rawFlux += diff;
            prevSpecRaw[b] = targetSpec;
        }

        // Positive half-wave spectral flux (snare / hi-hat transients), auto-gained 0..1.
        constexpr float kFluxFloor = 1.5f;
        if (!std::isfinite(rawFlux) || rawFlux < 0.0f) rawFlux = 0.0f;
        if (!std::isfinite(peakFlux)) peakFlux = kFluxFloor;
        peakFlux = std::max(peakFlux * decay, std::max(rawFlux, kFluxFloor));
        const float tFlux = silent ? 0.0f : std::clamp(rawFlux / peakFlux, 0.0f, 1.0f);
        if (!std::isfinite(cur.flux)) cur.flux = 0.0f;
        const float fluxTau = silent ? 0.08f : (tFlux > cur.flux ? 0.008f : 0.09f);
        cur.flux += (tFlux - cur.flux) * (1.0f - std::exp(-dt / fluxTau));
        if (!std::isfinite(cur.flux)) cur.flux = 0.0f;
        cur.flux = std::clamp(cur.flux, 0.0f, 1.0f);

        // Log-frequency spectral centroid 0..1 (dark bass -> bright shimmer).
        float cenNum = 0.0f, cenDen = 0.0f;
        if (!silent) {
            for (int b = 0; b < kBands; ++b) {
                const float w = (std::isfinite(bands[b]) && bands[b] > 0.0f) ? bands[b] : 0.0f;
                cenNum += w * ((float)b / (float)(kBands - 1));
                cenDen += w;
            }
        }
        const float tCentroid = (!silent && cenDen > 1e-7f && std::isfinite(cenNum / cenDen))
                                    ? std::clamp(cenNum / cenDen, 0.0f, 1.0f)
                                    : 0.5f;
        if (!std::isfinite(cur.centroid)) cur.centroid = 0.5f;
        const float cenTau = silent ? 0.25f : 0.08f;
        cur.centroid += (tCentroid - cur.centroid) * (1.0f - std::exp(-dt / cenTau));
        if (!std::isfinite(cur.centroid)) cur.centroid = 0.5f;
        cur.centroid = std::clamp(cur.centroid, 0.0f, 1.0f);

        // Gravity-decaying peak markers per FFT band.
        constexpr float kPeakGravity = 2.0f;
        for (int b = 0; b < kBands; ++b) {
            if (!std::isfinite(cur.peakHold[b])) cur.peakHold[b] = 0.0f;
            if (!std::isfinite(peakVel[b])) peakVel[b] = 0.0f;
            const float s = std::isfinite(cur.spectrum[b]) ? std::clamp(cur.spectrum[b], 0.0f, 1.0f) : 0.0f;
            if (s >= cur.peakHold[b]) {
                cur.peakHold[b] = s;
                peakVel[b] = 0.0f;
            } else {
                peakVel[b] += kPeakGravity * dt;
                cur.peakHold[b] = std::max(s, cur.peakHold[b] - peakVel[b] * dt);
            }
            cur.peakHold[b] = std::clamp(cur.peakHold[b], 0.0f, 1.0f);
        }

        // Recent stereo time-domain waveform samples -1..+1.
        const float waveDecay = std::exp(-dt / 0.04f);
        for (int i = 0; i < 256; ++i) {
            if (silent) {
                cur.waveL[i] = std::isfinite(cur.waveL[i]) ? cur.waveL[i] * waveDecay : 0.0f;
                cur.waveR[i] = std::isfinite(cur.waveR[i]) ? cur.waveR[i] * waveDecay : 0.0f;
                if (std::fabs(cur.waveL[i]) < 0.001f) cur.waveL[i] = 0.0f;
                if (std::fabs(cur.waveR[i]) < 0.001f) cur.waveR[i] = 0.0f;
            } else {
                const size_t idx = (wavePos + (size_t)i) & 255;
                const float wl = waveRingL[idx];
                const float wr = waveRingR[idx];
                cur.waveL[i] = std::isfinite(wl) ? std::clamp(wl, -1.0f, 1.0f) : 0.0f;
                cur.waveR[i] = std::isfinite(wr) ? std::clamp(wr, -1.0f, 1.0f) : 0.0f;
            }
        }

        // Beat: instantaneous bass energy vs ~1 s running average, 150 ms refractory.
        const float inst = std::isfinite(bassRaw) ? bassRaw * bassRaw : 0.0f;
        if (!std::isfinite(bassAvg)) bassAvg = 0.0f;
        if (!std::isfinite(cur.beat)) cur.beat = 0.0f;
        if (!silent && inst > bassAvg * 1.4f && bassRaw > 0.15f * peakBass && bassRaw > 1e-3f && t - lastBeatT > 0.15) {
            cur.beat = 1.0f;
            lastBeatT = t;
        } else {
            cur.beat = std::max(0.0f, cur.beat - dt / 0.3f);
        }
        bassAvg += (inst - bassAvg) * (1.0f - std::exp(-dt / 1.0f));
        if (!std::isfinite(bassAvg)) bassAvg = 0.0f;
        if (silent) {
            auto z = [](float& v) { if (v < 0.002f) v = 0.0f; };
            z(cur.bass); z(cur.mid); z(cur.treble); z(cur.level); z(cur.flux);
            for (float& v : cur.spectrum) z(v);
            for (float& v : cur.peakHold) z(v);
        }
    }
};

class DefaultDeviceNotifier final : public IMMNotificationClient {
public:
    explicit DefaultDeviceNotifier(EDataFlow targetFlow) : targetFlow_(targetFlow) {}

    HRESULT STDMETHODCALLTYPE QueryInterface(REFIID riid, void** ppv) override
    {
        if (!ppv) return E_POINTER;
        if (riid == __uuidof(IUnknown) || riid == __uuidof(IMMNotificationClient)) {
            *ppv = static_cast<IMMNotificationClient*>(this);
            AddRef();
            return S_OK;
        }
        *ppv = nullptr;
        return E_NOINTERFACE;
    }
    ULONG STDMETHODCALLTYPE AddRef() override { return (ULONG)++ref_; }
    ULONG STDMETHODCALLTYPE Release() override
    {
        const LONG r = --ref_;
        if (r == 0) delete this;
        return (ULONG)r;
    }

    HRESULT STDMETHODCALLTYPE OnDeviceStateChanged(LPCWSTR, DWORD) override { return S_OK; }
    HRESULT STDMETHODCALLTYPE OnDeviceAdded(LPCWSTR) override { return S_OK; }
    HRESULT STDMETHODCALLTYPE OnDeviceRemoved(LPCWSTR) override { return S_OK; }
    HRESULT STDMETHODCALLTYPE OnPropertyValueChanged(LPCWSTR, const PROPERTYKEY) override { return S_OK; }
    HRESULT STDMETHODCALLTYPE OnDefaultDeviceChanged(EDataFlow flow, ERole role, LPCWSTR) override
    {
        if (flow == targetFlow_ && role == eConsole)
            changed_.store(true, std::memory_order_release);
        return S_OK;
    }

    bool TakeChanged() { return changed_.exchange(false, std::memory_order_acq_rel); }

private:
    std::atomic<LONG> ref_{ 1 };
    EDataFlow targetFlow_;
    std::atomic<bool> changed_{ false };
};

struct ComScope {
    HRESULT hr = CoInitializeEx(nullptr, COINIT_MULTITHREADED);
    ComScope() = default;
    ComScope(const ComScope&) = delete;
    ComScope& operator=(const ComScope&) = delete;
    ~ComScope() { if (SUCCEEDED(hr)) CoUninitialize(); }
    bool Ok() const { return SUCCEEDED(hr) || hr == RPC_E_CHANGED_MODE; }
};

struct NotifierGuard {
    IMMDeviceEnumerator* en = nullptr;
    IMMNotificationClient* cb = nullptr;
    ~NotifierGuard()
    {
        if (en && cb) en->UnregisterEndpointNotificationCallback(cb);
    }
};

struct CoTaskMemDeleter {
    void operator()(void* p) const { if (p) CoTaskMemFree(p); }
};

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
    ComPtr<IPropertyStore> ps;
    if (SUCCEEDED(d->OpenPropertyStore(STGM_READ, &ps))) {
        PROPVARIANT v;
        PropVariantInit(&v);
        if (SUCCEEDED(ps->GetValue(PKEY_Device_FriendlyName, &v)) && v.vt == VT_LPWSTR) r = Utf8(v.pwszVal);
        PropVariantClear(&v);
    }
    return r.empty() ? "Unknown device" : r;
}

void AddEndpoints(IMMDeviceEnumerator* en, EDataFlow flow, std::vector<AudioDevice>& out)
{
    ComPtr<IMMDeviceCollection> col;
    if (FAILED(en->EnumAudioEndpoints(flow, DEVICE_STATE_ACTIVE, &col))) return;
    UINT n = 0;
    col->GetCount(&n);
    for (UINT i = 0; i < n; ++i) {
        ComPtr<IMMDevice> d;
        if (FAILED(col->Item(i, &d))) continue;
        LPWSTR id = nullptr;
        if (SUCCEEDED(d->GetId(&id)) && id) {
            AudioDevice ad;
            ad.id = id;
            ad.loopback = (flow == eRender);
            ad.name = FriendlyName(d.Get()) + (flow == eRender ? " (output)" : "");
            out.push_back(std::move(ad));
            CoTaskMemFree(id);
        }
    }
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

    ComScope com;
    ComPtr<IMMDeviceEnumerator> en;
    if (com.Ok() &&
        SUCCEEDED(CoCreateInstance(__uuidof(MMDeviceEnumerator), nullptr, CLSCTX_ALL, IID_PPV_ARGS(&en)))) {
        AddEndpoints(en.Get(), eRender, out);
        AddEndpoints(en.Get(), eCapture, out);
    }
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
        initOk_ = false;
        initDone_ = false;
    }
    lastAudioMs_ = -1000000;
    stop_ = false;
    th_ = std::thread([this, dev] { Run(dev); });
    {
        std::unique_lock<std::mutex> lk(mtx_);
        initCv_.wait_for(lk, std::chrono::milliseconds(500), [&] {
            return initDone_.load(std::memory_order_acquire) || stop_.load(std::memory_order_acquire);
        });
        return initOk_.load(std::memory_order_acquire);
    }
}

void AudioAnalyzer::Stop()
{
    stop_ = true;
    initCv_.notify_all();
    if (th_.joinable()) th_.join();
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
    if (frameMs == 0) return AudioBands{};
    // If the capture thread stalled or died, fade out here (tau 120 ms after a 100 ms grace).
    const long long age = NowMs() - frameMs;
    if (age > 100) {
        const float f = std::exp(-(float)(age - 100) / 120.0f);
        b.bass *= f; b.mid *= f; b.treble *= f; b.level *= f; b.beat *= f;
        b.flux *= f;
        b.centroid = 0.5f + (b.centroid - 0.5f) * f;
        for (float& v : b.spectrum) v *= f;
        for (float& v : b.peakHold) v *= f;
        for (float& v : b.waveL) v *= f;
        for (float& v : b.waveR) v *= f;
        if (f < 0.002f) b = AudioBands{};
    }
    b.live = Active();
    return b;
}

void AudioAnalyzer::Run(AudioDevice devSel)
{
    // ComScope must outlive all COM pointers so every interface releases before CoUninitialize().
    ComScope com;
    ComPtr<IMMDeviceEnumerator> en;
    ComPtr<DefaultDeviceNotifier> notifier;
    NotifierGuard notifierReg;
    const EDataFlow flow = devSel.loopback ? eRender : eCapture;
    HRESULT hr = S_OK;
    std::string enumErr;

    if (!com.Ok()) {
        enumErr = "com init " + Hr(com.hr);
    } else if (FAILED(hr = CoCreateInstance(__uuidof(MMDeviceEnumerator), nullptr, CLSCTX_ALL, IID_PPV_ARGS(&en)))) {
        enumErr = "enumerator " + Hr(hr);
    } else if (devSel.id.empty()) {
        notifier.Attach(new DefaultDeviceNotifier(flow));
        if (SUCCEEDED(en->RegisterEndpointNotificationCallback(notifier.Get()))) {
            notifierReg.en = en.Get();
            notifierReg.cb = notifier.Get();
        } else {
            notifier.Reset();
        }
    }

    if (!enumErr.empty()) {
        {
            std::lock_guard<std::mutex> lk(mtx_);
            error_ = enumErr;
            initOk_.store(false, std::memory_order_release);
            initDone_.store(true, std::memory_order_release);
        }
        initCv_.notify_all();
        return;
    }

    std::unique_ptr<Analysis> an;
    bool firstAttempt = true;
    int backoffMs = 250;

    while (!stop_) {
        ComPtr<IMMDevice> dev;
        ComPtr<IAudioClient> ac;
        ComPtr<IAudioCaptureClient> cap;
        std::unique_ptr<WAVEFORMATEX, CoTaskMemDeleter> fmt;
        bool ok = false;
        bool isFloat = false;
        int channels = 2, bits = 32, blockAlign = 8;
        std::string err;

        do {
            if (devSel.id.empty()) hr = en->GetDefaultAudioEndpoint(flow, eConsole, &dev);
            else hr = en->GetDevice(devSel.id.c_str(), &dev);
            if (FAILED(hr)) { err = devSel.id.empty() ? (devSel.loopback ? "no default output device" : "no default input device") : "device unavailable"; break; }
            if (FAILED(hr = dev->Activate(__uuidof(IAudioClient), CLSCTX_ALL, nullptr, reinterpret_cast<void**>(ac.GetAddressOf())))) { err = "activate " + Hr(hr); break; }
            WAVEFORMATEX* rawFmt = nullptr;
            if (FAILED(hr = ac->GetMixFormat(&rawFmt))) { err = "mix format " + Hr(hr); break; }
            fmt.reset(rawFmt);
            if (fmt->nSamplesPerSec == 0) { err = "invalid sample rate"; break; }
            channels = std::max<int>(fmt->nChannels, 1); bits = fmt->wBitsPerSample; blockAlign = fmt->nBlockAlign;
            if (fmt->wFormatTag == WAVE_FORMAT_IEEE_FLOAT) isFloat = true;
            else if (fmt->wFormatTag == WAVE_FORMAT_EXTENSIBLE) {
                const auto* ext = (const WAVEFORMATEXTENSIBLE*)fmt.get();
                if (ext->SubFormat == KSDATAFORMAT_SUBTYPE_IEEE_FLOAT) isFloat = true;
                else if (ext->SubFormat != KSDATAFORMAT_SUBTYPE_PCM) { err = "unsupported format"; break; }
            } else if (fmt->wFormatTag != WAVE_FORMAT_PCM) { err = "unsupported format"; break; }
            if (isFloat ? bits != 32 : !(bits == 16 || bits == 24 || bits == 32)) { err = "unsupported bit depth"; break; }
            if (blockAlign < channels * (bits / 8)) { err = "invalid block align"; break; }
            const DWORD sflags = devSel.loopback ? AUDCLNT_STREAMFLAGS_LOOPBACK : 0;
            if (FAILED(hr = ac->Initialize(AUDCLNT_SHAREMODE_SHARED, sflags, 1000000 /*100 ms*/, 0, fmt.get(), nullptr))) { err = "initialize " + Hr(hr); break; }
            if (FAILED(hr = ac->GetService(IID_PPV_ARGS(&cap)))) { err = "capture client " + Hr(hr); break; }
            if (FAILED(hr = ac->Start())) { err = "start " + Hr(hr); break; }
            ok = true;
        } while (false);

        if (firstAttempt) {
            firstAttempt = false;
            {
                std::lock_guard<std::mutex> lk(mtx_);
                if (!ok) error_ = err.empty() ? "init failed" : err;
                else error_.clear();
                initOk_.store(ok, std::memory_order_release);
                initDone_.store(true, std::memory_order_release);
            }
            initCv_.notify_all();
            if (!ok) break;
        } else if (!ok) {
            fmt.reset();
            cap.Reset(); ac.Reset(); dev.Reset();
            {
                std::lock_guard<std::mutex> lk(mtx_);
                error_ = err.empty() ? "reconnect failed" : err;
            }
            if (stop_) break;
            for (int waited = 0; waited < backoffMs && !stop_; waited += 100) {
                if (notifier && notifier->TakeChanged()) break;
                std::unique_lock<std::mutex> lk(mtx_);
                initCv_.wait_for(lk, std::chrono::milliseconds(std::min(100, backoffMs - waited)), [&] { return stop_.load(std::memory_order_acquire); });
            }
            backoffMs = std::min(backoffMs * 2, 2000);
            continue;
        } else {
            std::lock_guard<std::mutex> lk(mtx_);
            error_.clear();
        }

        backoffMs = 250;
        if (!an) an = std::make_unique<Analysis>();
        an->Init((float)fmt->nSamplesPerSec);
        const double sr = fmt->nSamplesPerSec;
        std::vector<float> mono, left, right;
        std::vector<uint8_t> chanActive((size_t)channels, 0);
        double nextFrame = NowSec(), lastPush = NowSec();
        double chunkSq = 0; size_t chunkN = 0;   // energy since the last frame, for the silence gate
        double recentRms = 0;
        bool needReconnect = false;
        bool defaultChanged = false;
        std::string runErr;

        while (!stop_) {
            if (notifier && notifier->TakeChanged()) { needReconnect = true; defaultChanged = true; break; }
            Sleep(10);
            if (notifier && notifier->TakeChanged()) { needReconnect = true; defaultChanged = true; break; }
            UINT32 packet = 0;
            bool gotData = false;
            for (;;) {
                hr = cap->GetNextPacketSize(&packet);
                if (hr == AUDCLNT_E_DEVICE_INVALIDATED) { needReconnect = true; break; }
                if (FAILED(hr)) { runErr = "lost device " + Hr(hr); break; }
                if (packet == 0) break;
                BYTE* data = nullptr; UINT32 frames = 0; DWORD flags = 0;
                hr = cap->GetBuffer(&data, &frames, &flags, nullptr, nullptr);
                if (hr == AUDCLNT_E_DEVICE_INVALIDATED) { needReconnect = true; break; }
                if (FAILED(hr)) { runErr = "lost device " + Hr(hr); break; }
                mono.assign(frames, 0.0f);
                left.assign(frames, 0.0f);
                right.assign(frames, 0.0f);
                if (!(flags & AUDCLNT_BUFFERFLAGS_SILENT) && data && frames > 0) {
                    std::fill(chanActive.begin(), chanActive.end(), 0);
                    for (UINT32 i = 0; i < frames; ++i) {
                        const BYTE* fr = data + (size_t)i * blockAlign;
                        float s = 0;
                        float l = 0.0f, r = 0.0f;
                        for (int c = 0; c < channels; ++c) {
                            float v = 0.0f;
                            if (isFloat) {
                                std::memcpy(&v, fr + (size_t)c * 4, sizeof(v));
                            } else if (bits == 16) {
                                int16_t iv = 0;
                                std::memcpy(&iv, fr + (size_t)c * 2, sizeof(iv));
                                v = iv / 32768.0f;
                            } else if (bits == 24) {
                                const BYTE* p = fr + (size_t)c * 3;
                                const int32_t iv = (int32_t)(((uint32_t)p[0] << 8) | ((uint32_t)p[1] << 16) | ((uint32_t)p[2] << 24));
                                v = (float)((double)iv / 2147483648.0);
                            } else {
                                int32_t iv = 0;
                                std::memcpy(&iv, fr + (size_t)c * 4, sizeof(iv));
                                v = (float)((double)iv / 2147483648.0);
                            }
                            if (!std::isfinite(v)) v = 0.0f;
                            v = std::clamp(v, -16.0f, 16.0f);
                            if (std::fabs(v) > 1e-6f) chanActive[(size_t)c] = 1;
                            if (c == 0) l = v;
                            else if (c == 1) r = v;
                            s += v;
                        }
                        mono[i] = s;
                        if (channels == 1) r = l;
                        left[i] = std::clamp(l, -1.0f, 1.0f);
                        right[i] = std::clamp(r, -1.0f, 1.0f);
                    }
                    int activeCh = 0;
                    for (int c = 0; c < channels; ++c) if (chanActive[(size_t)c]) ++activeCh;
                    activeCh = std::clamp(activeCh, 1, channels);
                    const float invCh = 1.0f / (float)activeCh;
                    for (UINT32 i = 0; i < frames; ++i) {
                        mono[i] *= invCh;
                        chunkSq += (double)mono[i] * mono[i];
                    }
                }
                chunkN += frames;
                cap->ReleaseBuffer(frames);
                an->Push(mono.data(), left.data(), right.data(), mono.size());
                gotData = true;
            }
            if (needReconnect || !runErr.empty()) break;
            const double now = NowSec();
            if (gotData) lastPush = now;
            else {
                // Loopback delivers nothing while idle: feed the elapsed time as silence.
                const size_t n = (size_t)std::min(std::max(now - lastPush, 0.0) * sr, (double)kFft);
                lastPush = now;
                if (n) { mono.assign(n, 0.0f); an->Push(mono.data(), nullptr, nullptr, n); }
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
        fmt.reset();
        cap.Reset(); ac.Reset(); dev.Reset();

        if (needReconnect && !stop_) {
            if (!defaultChanged) {
                for (int waited = 0; waited < backoffMs && !stop_; waited += 100) {
                    if (notifier && notifier->TakeChanged()) break;
                    std::unique_lock<std::mutex> lk(mtx_);
                    initCv_.wait_for(lk, std::chrono::milliseconds(std::min(100, backoffMs - waited)), [&] { return stop_.load(std::memory_order_acquire); });
                }
                backoffMs = std::min(backoffMs * 2, 2000);
            }
            continue;
        }
        if (!runErr.empty()) {
            std::lock_guard<std::mutex> lk(mtx_);
            error_ = runErr;
        }
        break;
    }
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
