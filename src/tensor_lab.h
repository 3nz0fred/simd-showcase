#pragma once
// Low-Precision Lab: tensor-core matrix multiplies on NVIDIA GPUs (hand-written
// PTX `mma` from TF32 down to FP4) and Vulkan Cooperative Matrix benchmarks
// (`VK_KHR_cooperative_matrix` via hand-assembled SPIR-V, no Vulkan SDK). Each
// result is checked against a CPU reference that applies the same format rounding.
#include <atomic>
#include <string>
#include <vector>

struct TensorFormat {
    const char* name;        // "FP8 E4M3"
    int bits;                // total bits per element (19 for TF32 as stored in 32)
    int expBits, manBits;    // sign is always 1 bit (0 for none)
    const char* blurb;       // one line: what it's used for
};

struct TensorResult {
    TensorFormat format;
    std::string instruction;  // the PTX mma form used
    bool supported = false;   // driver/GPU accepted the instruction
    bool verified = false;    // results matched the CPU reference within tolerance
    double tflops = 0;        // dense throughput measured
    double maxRelErr = 0;     // vs the format-aware CPU reference
    std::string note;         // why unsupported, or anything notable
};

// Probes and runs every format; blocking (seconds). Safe to call from a worker thread.
std::vector<TensorResult> RunTensorLab();
// Same, but polls `cancel` (may be null) between formats and between the JIT / verify / throughput phases of
// each format, and returns what has finished so far (formats not reached keep supported=false, empty note).
std::vector<TensorResult> RunTensorLab(const std::atomic<bool>* cancel);
// The fixed list of formats (for UI before the lab has run).
const std::vector<TensorFormat>& TensorFormats();
// --tensorlab: prints the table to stdout and tensorlab.txt next to the exe.
int RunTensorLabSelfTest();
