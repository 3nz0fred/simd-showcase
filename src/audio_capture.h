#pragma once
#include <atomic>
#include <mutex>
#include <thread>

struct AudioBands {
    float bass = 0, mid = 0, treble = 0;   // smoothed 0..1 (auto-gained)
    float level = 0;                        // overall loudness 0..1
    float beat = 0;                         // 1 on a bass onset, decaying to 0 over ~0.3 s
    float spectrum[64] = {};                // log-spaced bands 30 Hz..16 kHz, each 0..1
    bool synthetic = true;                  // true when generated (no audio / capture failed)
};

class AudioAnalyzer {
public:
    bool Start();            // starts the capture thread; false if WASAPI init failed (synthetic still works)
    void Stop();             // joins the thread; safe to call twice; also called by the destructor
    AudioBands Get() const;  // thread-safe snapshot, cheap
    bool Active() const;     // true while real audio has arrived within the last 2 s
    ~AudioAnalyzer();
private:
    void Run();
    mutable std::mutex mtx_;
    AudioBands real_;
    std::thread th_;
    std::atomic<bool> stop_{false};
    std::atomic<bool> running_{false};
    std::atomic<bool> initOk_{false};
    std::atomic<bool> initDone_{false};
    std::atomic<long long> lastAudioMs_{-1000000};
};

int RunAudioSelfTest();      // prints ~3 s of bands at 10 Hz to stdout and build-dir audio_test.txt
