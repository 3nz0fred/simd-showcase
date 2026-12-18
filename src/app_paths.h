// Single source of truth for where the app keeps its files.
//
// Portable mode: the exe's file name contains "portable" (any case), or a file named "portable" /
// "portable.txt" sits next to the exe. Then EVERYTHING lives in "SimdShowcaseData" next to the exe and
// nothing is written to %APPDATA%, %LOCALAPPDATA% or the registry.
//
// Normal mode:
//   settings (ImGui ini)  %APPDATA%\SimdShowcase\
//   shader cache/updater  %LOCALAPPDATA%\SimdShowcase\   (machine-local, regenerable)
//   benchmark results     Documents\SimdShowcase\results (user data: survives reinstall/uninstall of the exe folder)
#pragma once
#include <string>

namespace AppPaths {

bool Portable();
const std::wstring& ExePath();
const std::wstring& ExeDir();

// Root of the local/cache data (updater files, shadercache\). Created on first call.
const std::wstring& DataRoot();
// Settings folder (ini). Created on first call.
const std::wstring& ConfigDir();
// Benchmark CSV folder (created by the caller when saving).
const std::wstring& ResultsDir();
// Absolute UTF-8 ini path for ImGui::GetIO().IniFilename (storage lives for the whole process).
// Also performs the one-time migration of a legacy simd_showcase_v2.ini.
const char* IniPathUtf8();

// Short description for the UI ("Portable" / "Installed").
const char* ModeName();

}  // namespace AppPaths
