#pragma once
#include <atomic>
#include <condition_variable>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

struct AudioBands {
    float bass = 0, mid = 0, treble = 0;   // smoothed 0..1 (auto-gained)
    float level = 0;                        // overall loudness 0..1
    float beat = 0;                         // 1 on a bass onset, decaying to 0 over ~0.3 s
    float flux = 0;                         // positive half-wave spectral flux normalized 0..1
    float centroid = 0.5f;                  // log-frequency spectral centroid 0..1 (dark bass -> bright shimmer)
    float spectrum[64] = {};                // log-spaced bands 30 Hz..16 kHz, each 0..1
    float peakHold[64] = {};                // gravity-decaying peak markers per FFT band, each 0..1
    float waveL[256] = {};                  // recent left-channel time-domain waveform samples -1..+1
    float waveR[256] = {};                  // recent right-channel time-domain waveform samples -1..+1
    bool live = false;                      // true while real, non-silent audio arrived within the last 2 s
};

struct AudioDevice {
    std::wstring id;        // endpoint ID; empty = the default render device
    std::string name;       // UTF-8 friendly name for the UI
    bool loopback = true;   // true: capture what this OUTPUT device plays; false: a capture device (mic / line-in)
    bool isDefault = false;
};

class AudioAnalyzer {
public:
    // Entry 0 is the default render device (loopback), then active render endpoints (loopback), then active capture endpoints.
    static std::vector<AudioDevice> ListDevices();
    bool Start();                         // = Start(default loopback device)
    bool Start(const AudioDevice& dev);   // stops any running capture, then captures from dev; false on init failure
    void Stop();                          // joins the thread; safe to call twice; also called by the destructor
    AudioBands Get() const;               // thread-safe snapshot, cheap; decays to zero when no audio arrives
    bool Active() const;                  // true while real, non-silent audio has arrived within the last 2 s
    std::string DeviceName() const;       // name of the device in use
    std::string Status() const;           // "Listening", "No signal", "Device error: <reason>"
    ~AudioAnalyzer();
private:
    void Run(AudioDevice dev);
    mutable std::mutex mtx_;
    AudioBands real_;
    long long frameMs_ = 0;               // time of the last published frame (guarded by mtx_)
    std::string name_ = "System output (default)";
    std::string error_;
    std::thread th_;
    std::condition_variable initCv_;
    std::atomic<bool> stop_{false};
    std::atomic<bool> initOk_{false};
    std::atomic<bool> initDone_{false};
    std::atomic<long long> lastAudioMs_{-1000000};
};

int RunAudioSelfTest();      // prints device list + ~3 s of bands at 10 Hz to stdout and build-dir audio_test.txt
