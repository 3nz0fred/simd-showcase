#include "thread_pool.h"
#include <windows.h>

static int64_t Ticks() { LARGE_INTEGER t; QueryPerformanceCounter(&t); return t.QuadPart; }
static double TicksToMs(int64_t d) { static LARGE_INTEGER f = [] { LARGE_INTEGER x; QueryPerformanceFrequency(&x); return x; }(); return d * 1000.0 / f.QuadPart; }

ThreadPool::~ThreadPool() { Stop(); }

void ThreadPool::Stop()
{
    {
        std::lock_guard<std::mutex> lock(mutex_);
        quit_ = true;
    }
    cv_.notify_all();
    for (auto& t : workers_) t.join();
    workers_.clear();
    quit_ = false;
}

void ThreadPool::Resize(int threads, const std::vector<int>& cpuOrder, uint64_t groupMask)
{
    Stop();
    stats_.assign(threads, {});
    remainingWorkers_ = 0;
    for (int i = 0; i < threads; ++i) {
        workers_.emplace_back([this, i, gen = generation_] { WorkerMain(i, gen); });
        HANDLE h = (HANDLE)workers_.back().native_handle();
        if (!cpuOrder.empty()) {
            const int cpu = cpuOrder[i % cpuOrder.size()];
            SetThreadAffinityMask(h, DWORD_PTR(1) << cpu);
            stats_[i].cpu = cpu;
        } else if (groupMask) {
            SetThreadAffinityMask(h, (DWORD_PTR)groupMask);   // OS places it, within the allowed CPUs
        }
    }
}

void ThreadPool::Start(int tileCount, TileFn fn)
{
    {
        std::lock_guard<std::mutex> lock(mutex_);
        fn_ = std::move(fn);
        tileCount_ = tileCount;
        nextTile_.store(0);
        for (auto& s : stats_) { s.tiles = 0; s.busyMs = 0; }
        remainingWorkers_.store((int)workers_.size());
        startTicks_ = Ticks();
        endTicks_.store(startTicks_);
        ++generation_;
    }
    cv_.notify_all();
}

double ThreadPool::LastJobMs() const { return TicksToMs(endTicks_.load() - startTicks_); }

void ThreadPool::WorkerMain(int id, uint64_t seen)
{
    for (;;) {
        {
            std::unique_lock<std::mutex> lock(mutex_);
            cv_.wait(lock, [&] { return quit_ || generation_ != seen; });
            if (quit_) return;
            seen = generation_;
        }
        const int64_t t0 = Ticks();
        int tiles = 0;
        for (;;) {
            const int t = nextTile_.fetch_add(1, std::memory_order_relaxed);
            if (t >= tileCount_) break;
            fn_(t, id);
            ++tiles;
        }
        const int64_t t1 = Ticks();
        stats_[id].tiles = tiles;
        stats_[id].busyMs = TicksToMs(t1 - t0);
        // Keep the latest finish time; the job's wall time is max(end) - start.
        int64_t prevEnd = endTicks_.load();
        while (prevEnd < t1 && !endTicks_.compare_exchange_weak(prevEnd, t1)) {}
        remainingWorkers_.fetch_sub(1, std::memory_order_acq_rel);
    }
}
