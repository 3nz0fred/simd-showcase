#pragma once
#include <string>
#include <vector>

#include "perturb.h"
#include "tiers.h"

// Target sheet requested via command-line switches.
enum class CliSheet {
    None,
    Bench,
    Labs,
    Silicon,
    Info,
    Settings
};

// Pure, self-contained representation of command-line options consumed by App.
struct CliOptions {
    std::wstring rawCmdLine;   // forwarded to UpdateFractalOptions for post-ini fractal switches

    bool hasTier = false;
    Tier tier = Tier::Scalar;

    bool hasView = false;
    BigReal viewCx;
    BigReal viewCy;
    BigReal viewSpan;
    bool viewWantBig = false;

    bool gpuDie = false;

    bool hasThreads = false;
    int threads = 1;

    bool noSmt = false;
    bool showTiles = false;
    bool paused = false;
    bool noWall = false;

    CliSheet sheet = CliSheet::None;
    int sheetTab = -1;

    bool sweep = false;
    bool benchPending = false;
    std::wstring benchOut;
    bool labPending = false;
    bool precPending = false;

    bool setOffline = false;
    bool offline = false;
    bool checkUpdates = false;

    int uiTabArg = -1;         // Glass::kQuick..kEngine (0..3), or -1 if unset
    bool hideUi = false;
    bool picker = false;
    bool statsCard = false;
    bool pinWall = false;
    bool uiExpand = false;
    bool modeFlip = false;

    bool hasDemo = false;
    std::string demoId;
    std::vector<std::string> demoArgs;

    bool hasVis = false;
    int visScene = 0;

    bool d3d12Debug = false;
};

// Parses a WinMain-style command line into CliOptions.
CliOptions ParseCliOptions(const wchar_t* cmdLine);
