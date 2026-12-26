#pragma once
// Glass-styled Command Palette overlay (Ctrl+K): fuzzy subsequence + substring
// search across modes, demos, visualizer scenes, sheets, actions, and settings.
#include <functional>
#include <string>
#include <vector>

struct PaletteItem {
    std::string category;   // "Mode", "Demo", "Visualizer", "Sheet", "Action", "Setting"
    std::string label;      // e.g. "Black Hole", "AVX2 + FMA3", "Extensions Lab"
    std::string keywords;   // searchable synonyms
    std::string shortcut;   // e.g. "D", "L", "Ctrl+K"
    std::function<void()> run;
};

class CommandPalette {
public:
    void Open();
    void Close();
    void Toggle();
    bool IsOpen() const { return open_; }

    void SetItems(std::vector<PaletteItem> items);
    void Clear();
    void Add(PaletteItem item);

    // Convenience Ctrl+K handler; returns true when the palette is open.
    bool HandleHotkey();

    // Renders the Glass modal overlay when open. Handles Esc, Up/Down/PageUp/PageDown,
    // Enter, and mouse click selection. Returns true if a command executed this frame.
    bool Draw();

    // Case-insensitive fuzzy subsequence + substring scorer (>= 0 on match, -1 on miss).
    static int ScoreMatch(const std::string& query, const PaletteItem& item);

private:
    struct Match {
        size_t index = 0;
        int score = 0;
    };

    void RebuildFilter();

    bool open_ = false;
    bool focusInput_ = false;
    bool dirtyFilter_ = true;
    bool scrollToSelected_ = false;
    float openAnim_ = 0.0f;
    char query_[128] = {};
    int selected_ = 0;
    std::vector<PaletteItem> items_;
    std::vector<Match> filtered_;
};
