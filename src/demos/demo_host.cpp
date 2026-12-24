#include "demo_host.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "demo_gpu.h"
#include "imgui_internal.h"

namespace Demos {

// ---------------------------------------------------------------- registry
static std::vector<Registration>& Reg()
{
    static std::vector<Registration> r;   // function-local: safe from static-init order
    return r;
}
int Register(int order, const char* id, Factory make)
{
    auto& r = Reg();
    r.push_back({ order, id, make });
    std::stable_sort(r.begin(), r.end(), [](const Registration& a, const Registration& b) { return a.order < b.order; });
    return (int)r.size();
}
const std::vector<Registration>& Registry() { return Reg(); }

// ---------------------------------------------------------------- settings visitors
namespace {
class Loader : public SettingsIO {
public:
    explicit Loader(const std::map<std::string, std::string>& m) : m_(m) {}
    bool Loading() const override { return true; }
    void Float(const char* k, float& v) override { if (auto s = Get(k)) v = (float)std::atof(s); }
    void Int(const char* k, int& v) override { if (auto s = Get(k)) v = std::atoi(s); }
    void Bool(const char* k, bool& v) override { if (auto s = Get(k)) v = std::atoi(s) != 0; }
    void Color(const char* k, float c[3]) override {
        if (auto s = Get(k)) { float r, g, b; if (sscanf_s(s, "%f,%f,%f", &r, &g, &b) == 3) { c[0] = r; c[1] = g; c[2] = b; } }
    }
private:
    const char* Get(const char* k) { auto it = m_.find(k); return it == m_.end() ? nullptr : it->second.c_str(); }
    const std::map<std::string, std::string>& m_;
};
class Saver : public SettingsIO {
public:
    explicit Saver(std::map<std::string, std::string>& m) : m_(m) {}
    bool Loading() const override { return false; }
    void Float(const char* k, float& v) override { char b[32]; std::snprintf(b, sizeof b, "%.6g", v); m_[k] = b; }
    void Int(const char* k, int& v) override { m_[k] = std::to_string(v); }
    void Bool(const char* k, bool& v) override { m_[k] = v ? "1" : "0"; }
    void Color(const char* k, float c[3]) override { char b[64]; std::snprintf(b, sizeof b, "%.4f,%.4f,%.4f", c[0], c[1], c[2]); m_[k] = b; }
private:
    std::map<std::string, std::string>& m_;
};
} // namespace

// ---------------------------------------------------------------- ini handler
struct HostIni {
    static void* Open(ImGuiContext*, ImGuiSettingsHandler* h, const char* name)
    {
        auto* host = static_cast<Host*>(h->UserData);
        if (std::strcmp(name, "_host") == 0) return (void*)1;
        host->store_[name];   // create the section
        return (void*)&host->store_.find(name)->first;
    }
    static void Line(ImGuiContext*, ImGuiSettingsHandler* h, void* entry, const char* line)
    {
        auto* host = static_cast<Host*>(h->UserData);
        const char* eq = std::strchr(line, '=');
        if (!eq) return;
        const std::string key(line, eq - line), val(eq + 1);
        if (entry == (void*)1) { if (key == "current") host->wantId_ = val; return; }
        const std::string& id = *static_cast<const std::string*>(entry);
        host->store_[id][key] = val;
    }
    static void Write(ImGuiContext*, ImGuiSettingsHandler* h, ImGuiTextBuffer* out)
    {
        auto* host = static_cast<Host*>(h->UserData);
        for (size_t i = 0; i < host->slots_.size(); ++i)
            if (host->slots_[i].inited) host->Save(host->slots_[i], Registry()[i].id);
        const auto& reg = Registry();
        if (!reg.empty()) out->appendf("[%s][_host]\ncurrent=%s\n\n", h->TypeName, reg[std::clamp(host->cur_, 0, (int)reg.size() - 1)].id);
        for (const auto& [id, kv] : host->store_) {
            if (kv.empty()) continue;
            out->appendf("[%s][%s]\n", h->TypeName, id.c_str());
            for (const auto& [k, v] : kv) out->appendf("%s=%s\n", k.c_str(), v.c_str());
            out->append("\n");
        }
    }
};

void Host::RegisterIni()
{
    ImGuiSettingsHandler h;
    h.TypeName = "SimdShowcaseDemos";
    h.TypeHash = ImHashStr(h.TypeName);
    h.UserData = this;
    h.ReadOpenFn = HostIni::Open;
    h.ReadLineFn = HostIni::Line;
    h.WriteAllFn = HostIni::Write;
    ImGui::AddSettingsHandler(&h);
}

// ---------------------------------------------------------------- host
void Host::Init(const Context& c)
{
    ctx_ = c;
    slots_.resize(Registry().size());
    initDone_ = true;
}

void Host::Shutdown()
{
    if (gpu12_) gpu12_->WaitIdle();   // demos drop their pipelines in Shutdown: nothing may still be running
    for (Slot& s : slots_) if (s.demo && s.inited) s.demo->Shutdown();
    slots_.clear();
    gpu12_.reset();   // after the demos: they release their D3D12 resources through it
    ctx_.gpu12 = nullptr;
    ReleaseSamplers();
}

int Host::Count() const { return (int)Registry().size(); }
const Info& Host::InfoAt(int i) const
{
    // Info is static per class; a throwaway instance is cheap (constructors must not touch the GPU).
    static std::vector<std::unique_ptr<Demo>> probes;
    const auto& reg = Registry();
    if (probes.size() != reg.size()) { probes.clear(); for (const auto& r : reg) probes.push_back(r.make()); }
    return probes[std::clamp(i, 0, (int)probes.size() - 1)]->GetInfo();
}

bool Host::Visible(int i) const
{
    const auto& reg = Registry();
    return i >= 0 && i < (int)reg.size() && reg[i].id[0] != '_';
}

void Host::Select(int i)
{
    if (slots_.empty()) return;
    i = std::clamp(i, 0, (int)slots_.size() - 1);
    if (i == cur_) return;
    if (slots_[cur_].inited) Save(slots_[cur_], Registry()[cur_].id);
    cur_ = i;
}

bool Host::SelectById(const std::string& id)
{
    const auto& reg = Registry();
    for (int i = 0; i < (int)reg.size(); ++i) if (id == reg[i].id) { Select(i); return true; }
    return false;
}

Demo* Host::Cur()
{
    if (!initDone_ || slots_.empty()) return nullptr;
    if (!forcedId_.empty()) { const std::string f = forcedId_; forcedId_.clear(); wantId_.clear(); SelectById(f); }
    else if (!wantId_.empty()) { const std::string w = wantId_; wantId_.clear(); SelectById(w); }
    Slot& s = slots_[cur_];
    const char* id = Registry()[cur_].id;
    if (!s.demo) s.demo = Registry()[cur_].make();
    if (!s.inited) {
        Context c = ctx_;
        if (s.demo->WantsGpu12()) {
            if (!gpu12Tried_) { gpu12Tried_ = true; gpu12_ = Gpu12::Create(ctx_.dev, ctx_.ctx); }
            c.gpu12 = gpu12_.get();
        }
        s.demo->Init(c);
        s.inited = true;
        Load(s, id);
        for (const std::string& a : args_) s.demo->Arg(a);
    }
    return s.demo.get();
}

void Host::Snapshot() { if (!slots_.empty() && slots_[cur_].inited) Save(slots_[cur_], Registry()[cur_].id); }

void Host::Load(Slot& s, const std::string& id)
{
    auto it = store_.find(id);
    if (it == store_.end()) return;
    Loader l(it->second);
    s.demo->Settings(l);
}

void Host::Save(Slot& s, const std::string& id)
{
    Saver w(store_[id]);
    s.demo->Settings(w);
}

} // namespace Demos
