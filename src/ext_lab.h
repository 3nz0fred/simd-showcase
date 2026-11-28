#pragma once
#include <string>
#include <vector>
#include "cpu_features.h"

// The Extensions Lab: one micro-benchmark per "little" or oddball ISA
// extension, each doing the job the extension was designed for. Every test
// runs a portable C++ reference and the extension version, times both
// (single-threaded) and checks the results match.
struct LabResult {
    bool ran = false;
    bool verified = false;
    double scalarMs = 0;     // reference time per pass
    double extMs = 0;        // extension time per pass
    std::string note;        // what was checked / anything surprising
};

struct LabTest {
    const char* name;        // e.g. "CRC32C"
    const char* ext;         // e.g. "SSE4.2"
    const char* year;
    const char* blurb;       // what the instruction is for
    const char* reference;   // what the scalar baseline does
    bool (*supported)(const CpuFeatures&);
    LabResult (*run)();
};

const std::vector<LabTest>& LabTests();
