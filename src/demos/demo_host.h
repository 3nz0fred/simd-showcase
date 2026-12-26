#pragma once
// The app side of Demos mode: owns the demo instances (created lazily on first selection), the
// current choice, and the settings store persisted in the ImGui ini as
//   [SimdShowcaseDemos][_host]      current=<id>
//   [SimdShowcaseDemos][<demo id>]  key=value ...
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "demo.h"
#include "demo_gpu12.h"

namespace Demos {

class Host {
public:
    void Init(const Context& c);         // call once after the D3D11 device exists
    void Shutdown();
    void RegisterIni();                  // call before the first ImGui::NewFrame

    int Count() const;
    const Info& InfoAt(int i) const;     // works without creating the demo
    int Current() const { return cur_; }
    void Select(int i);
    bool SelectById(const std::string& id);
    Demo* Cur();                         // creates + Init()s + loads settings on first use
    Gpu12* D3D12() {                     // initializes the shared device on demand for Info > This machine
        if (!gpu12Tried_ && ctx_.dev && ctx_.ctx) {
            gpu12Tried_ = true;
            gpu12_ = Gpu12::Create(ctx_.dev, ctx_.ctx);
        }
        return gpu12_.get();
    }

    void QueueArg(const std::string& kv) { args_.push_back(kv); }   // --demoarg=..., applied after Init
    void ForceId(const std::string& id) { forcedId_ = id; }          // --demo=<id>: wins over the ini's saved choice
    bool Visible(int i) const;                                       // false for dev-only demos (id starts with '_')

    // Saves the current demo's settings into the store (also done automatically on ini save).
    void Snapshot();

private:
    struct Slot { std::unique_ptr<Demo> demo; bool inited = false; };
    Context ctx_;
    std::unique_ptr<Gpu12> gpu12_;       // created for the first demo that wants it
    bool gpu12Tried_ = false;
    std::vector<Slot> slots_;
    int cur_ = 0;
    std::string wantId_;                 // from the ini, applied once the registry is known
    std::string forcedId_;               // from the command line
    std::vector<std::string> args_;
    std::map<std::string, std::map<std::string, std::string>> store_;
    bool initDone_ = false;

    friend struct HostIni;
    void Load(Slot& s, const std::string& id);
    void Save(Slot& s, const std::string& id);
};

} // namespace Demos
