#pragma once
#include <atomic>
#include <condition_variable>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

// A pool that runs one "job" at a time. A job is N tiles handed out dynamically
// through an atomic counter, so fast cores naturally take more tiles than slow
// ones (P vs E cores, or a core busy with the UI thread).
// start() returns immediately; poll done() each frame so the UI never blocks.
class ThreadPool {
public:
    using TileFn = std::function<void(int tile, int worker)>;

    ~ThreadPool();
    // cpuOrder: logical processors to pin worker i to (cpuOrder[i % size]);
    // empty = let the OS schedule.
    // CPU numbers are global (processor group 0 first, then group 1, ...); pinning uses group affinity,
    // and a CPU that does not exist on this machine (fake topology) is skipped.
    // confine: when cpuOrder is empty, keep workers inside these CPUs (empty = no restriction);
    // workers are spread over the processor groups the set touches.
    void Resize(int threads, const std::vector<int>& cpuOrder, const std::vector<int>& confine = {});
    void Start(int tileCount, TileFn fn);
    void Wait();
    void Stop();
    bool Done() const { return remainingWorkers_.load(std::memory_order_acquire) == 0; }
    double LastJobMs() const;
    int Threads() const { return (int)workers_.size(); }

    struct alignas(64) WorkerStats { int tiles = 0; double busyMs = 0; int cpu = -1; };
    const std::vector<WorkerStats>& Stats() const { return stats_; }

private:
    void WorkerMain(int id, uint64_t seenGeneration);

    std::vector<std::thread> workers_;
    std::vector<WorkerStats> stats_;
    std::mutex mutex_;
    std::condition_variable cv_;
    std::condition_variable doneCv_;
    uint64_t generation_ = 0;
    bool quit_ = false;

    TileFn fn_;
    int tileCount_ = 0;
    int64_t startTicks_ = 0;
    alignas(64) std::atomic<int> nextTile_{0};
    alignas(64) std::atomic<int> remainingWorkers_{0};
    alignas(64) std::atomic<int64_t> endTicks_{0};
};
