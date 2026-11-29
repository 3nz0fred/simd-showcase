#include "thread_pool.h"
#include <windows.h>
#include <algorithm>
#include <cstdio>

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

void ThreadPool::Resize(int threads, const std::vector<int>& cpuOrder, const std::vector<int>& confine)
{
    Stop();
    stats_.assign(threads, {});
    remainingWorkers_ = 0;
    // Real processor groups: global CPU number -> (group, number in group).
    const int groups = std::max<int>(1, GetActiveProcessorGroupCount());
    std::vector<int> base(groups + 1, 0);
    for (int g = 0; g < groups; ++g) base[g + 1] = base[g] + (int)GetActiveProcessorCount((WORD)g);
    auto locate = [&](int cpu, WORD& g, int& n) {
        if (cpu < 0 || cpu >= base[groups]) return false;
        g = 0; while (cpu >= base[g + 1]) ++g;
        n = cpu - base[g];
        return true;
    };
    // OS scheduling inside a restriction: one affinity mask per processor group.
    std::vector<KAFFINITY> confineMask(groups, 0);
    std::vector<WORD> confineGroups;
    for (int c : confine) { WORD g; int n; if (locate(c, g, n)) confineMask[g] |= KAFFINITY(1) << n; }
    for (int g = 0; g < groups; ++g) if (confineMask[g]) confineGroups.push_back((WORD)g);
    int skipped = 0;
    for (int i = 0; i < threads; ++i) {
        workers_.emplace_back([this, i, gen = generation_] { WorkerMain(i, gen); });
        HANDLE h = (HANDLE)workers_.back().native_handle();
        GROUP_AFFINITY ga = {};
        if (!cpuOrder.empty()) {
            const int cpu = cpuOrder[i % cpuOrder.size()];
            WORD g; int n;
            if (locate(cpu, g, n)) {
                ga.Group = g; ga.Mask = KAFFINITY(1) << n;
                if (SetThreadGroupAffinity(h, &ga, nullptr)) stats_[i].cpu = cpu; else ++skipped;
            } else ++skipped;   // processor does not exist here (fake topology): leave it to the OS
        } else if (!confineGroups.empty()) {
            ga.Group = confineGroups[i % confineGroups.size()]; ga.Mask = confineMask[ga.Group];
            SetThreadGroupAffinity(h, &ga, nullptr);   // the OS places it within the allowed CPUs of that group
        }
    }
    if (skipped) {
        char msg[96];
        std::snprintf(msg, sizeof(msg), "ThreadPool: %d of %d workers left unpinned (CPU not present)\n", skipped, threads);
        OutputDebugStringA(msg); std::fputs(msg, stderr);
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
