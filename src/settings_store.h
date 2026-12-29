#pragma once
#include <string>

// Self-contained persistence for application-level settings stored in the INI
// ([SimdShowcase][Cards], [SimdShowcase][Settings], [SimdShowcase][UI]).
struct SettingsData {
    // [Cards]
    bool gpuDie = false;

    // [Settings]
    bool vsync = true;
    int fpsCap = 0;               // 0 = no cap, clamped [0, 1000]
    int priority = 0;             // 0 Normal, 1 Above normal, 2 High
    bool hiResTimer = false;
    bool checkUpdates = true;
    int updateChannel = 0;        // 0 Stable, 1 Nightly
    bool showCacheHud = false;
    unsigned shaderCacheDisabledMask = 0;
    int display_mode = 0;         // 0 Windowed, 1 Borderless, 2 Exclusive
    bool hdr_enabled = false;
    float hdr_peak_nits = 600.0f;
    float hdr_paper_white_nits = 200.0f;
    float hdr_highlight_boost = 1.35f;

    // [UI]
    bool inspectorOpen = true;
    int pane = 1;                 // Glass::kMain (1) .. Glass::kEngine (3)
    bool statsOpen = false;
    bool pinWall = false;
};

namespace SettingsStore {

// Default INI path resolved from AppPaths (portable or %APPDATA%\SimdShowcase\simd_showcase_v2.ini).
std::wstring DefaultIniPath();

// Standalone settings.ini path in the resolved config directory.
std::wstring StandaloneIniPath();

// Resets all fields to their built-in defaults.
void ResetDefaults(SettingsData& out);

// Parses one INI line belonging to a known section ("Cards", "Settings", "UI",
// or "[SimdShowcase][Cards]" etc.). Returns true if a key matched.
bool ParseLine(const std::string& section, const std::string& line, SettingsData& data);

// Serializes the [Cards], [Settings], and [UI] sections in ImGui INI format.
std::string Serialize(const SettingsData& data, const char* typeName = "SimdShowcase");

// Loads settings from `path` (defaulting to DefaultIniPath() when empty).
// Returns false if the file could not be opened; `out` is always reset to defaults first.
bool LoadFromFile(const std::wstring& path, SettingsData& out);

// Atomically writes settings to `path` via a sibling temporary file and MoveFileExW.
// When `preserveOtherSections` is true and `path` already exists, unrelated sections
// (e.g. Dear ImGui window layout, Glass prefs, fractal/demo settings) are preserved intact.
bool SaveToFileAtomic(const std::wstring& path, const SettingsData& data, bool preserveOtherSections = true);

} // namespace SettingsStore
