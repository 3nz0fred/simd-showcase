#include "bench_profile.h"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <ctime>
#include <fstream>
#include <limits>
#include <map>
#include <sstream>
#include <variant>

#include "thread_pool.h"

namespace fs = std::filesystem;

namespace {

constexpr int kJsonMaxDepth = 64;

// Scaling benchmark scene: crisp 640x360 Mandelbrot matching the app's canonical view.
constexpr int kScaleTile = 32;
constexpr int kScaleReps = 3;
constexpr double kScaleCx = -0.65;
constexpr double kScaleCy = 0.0;
constexpr double kScaleSpan = 3.2;

// ---------------------------------------------------------------------------
// RFC-8259 JSON Serializer Helpers
// ---------------------------------------------------------------------------

void AppendJsonString(std::string& out, const std::string& s)
{
    out.push_back('"');
    for (unsigned char c : s) {
        switch (c) {
        case '"':  out += "\\\""; break;
        case '\\': out += "\\\\"; break;
        case '\b': out += "\\b";  break;
        case '\f': out += "\\f";  break;
        case '\n': out += "\\n";  break;
        case '\r': out += "\\r";  break;
        case '\t': out += "\\t";  break;
        default:
            if (c < 0x20) {
                char hex[7];
                std::snprintf(hex, sizeof(hex), "\\u%04x", (unsigned int)c);
                out += hex;
            } else {
                out.push_back((char)c);
            }
            break;
        }
    }
    out.push_back('"');
}

void AppendJsonDouble(std::string& out, double v)
{
    if (!std::isfinite(v) || v == 0.0) {
        out += "0";
        return;
    }
    char buf[64];
    auto [ptr, ec] = std::to_chars(buf, buf + sizeof(buf), v);
    if (ec == std::errc()) out.append(buf, ptr);
    else out += "0";
}

void AppendJsonInt(std::string& out, int v)
{
    char buf[32];
    auto [ptr, ec] = std::to_chars(buf, buf + sizeof(buf), v);
    if (ec == std::errc()) out.append(buf, ptr);
    else out += "0";
}

// ---------------------------------------------------------------------------
// RFC-8259 JSON Parser
// ---------------------------------------------------------------------------

struct JsonValue;
using JsonArray = std::vector<JsonValue>;
using JsonObject = std::map<std::string, JsonValue>;

struct JsonValue {
    std::variant<std::nullptr_t, bool, double, std::string, JsonArray, JsonObject> data{nullptr};

    bool IsNull() const { return std::holds_alternative<std::nullptr_t>(data); }
    bool IsBool() const { return std::holds_alternative<bool>(data); }
    bool IsNumber() const { return std::holds_alternative<double>(data); }
    bool IsString() const { return std::holds_alternative<std::string>(data); }
    bool IsArray() const { return std::holds_alternative<JsonArray>(data); }
    bool IsObject() const { return std::holds_alternative<JsonObject>(data); }

    double AsNumber() const { return std::get<double>(data); }
    const std::string& AsString() const { return std::get<std::string>(data); }
    const JsonArray& AsArray() const { return std::get<JsonArray>(data); }
    const JsonObject& AsObject() const { return std::get<JsonObject>(data); }
};

class JsonParser {
public:
    explicit JsonParser(const std::string& input) : in_(input) {}

    bool ParseRoot(JsonValue& out, std::string& err)
    {
        SkipWs();
        if (!ParseValue(out, 0, err)) return false;
        SkipWs();
        if (pos_ != in_.size()) {
            err = "unexpected trailing characters after JSON value";
            return false;
        }
        return true;
    }

private:
    const std::string& in_;
    size_t pos_ = 0;

    static bool IsWs(char c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r'; }

    void SkipWs()
    {
        while (pos_ < in_.size() && IsWs(in_[pos_])) ++pos_;
    }

    bool Fail(std::string& err, const char* msg)
    {
        err = std::string(msg) + " at byte " + std::to_string(pos_);
        return false;
    }

    static bool HexDigit(char c, unsigned int& v)
    {
        if (c >= '0' && c <= '9') { v = (unsigned int)(c - '0'); return true; }
        if (c >= 'a' && c <= 'f') { v = 10u + (unsigned int)(c - 'a'); return true; }
        if (c >= 'A' && c <= 'F') { v = 10u + (unsigned int)(c - 'A'); return true; }
        return false;
    }

    bool ParseHex4(unsigned int& out, std::string& err)
    {
        if (pos_ + 4 > in_.size()) return Fail(err, "truncated \\u escape");
        unsigned int acc = 0;
        for (int i = 0; i < 4; ++i) {
            unsigned int d = 0;
            if (!HexDigit(in_[pos_++], d)) return Fail(err, "invalid hex digit in \\u escape");
            acc = (acc << 4) | d;
        }
        out = acc;
        return true;
    }

    static void AppendUtf8(std::string& dst, uint32_t cp)
    {
        if (cp <= 0x7Fu) {
            dst.push_back((char)cp);
        } else if (cp <= 0x7FFu) {
            dst.push_back((char)(0xC0u | (cp >> 6)));
            dst.push_back((char)(0x80u | (cp & 0x3Fu)));
        } else if (cp <= 0xFFFFu) {
            dst.push_back((char)(0xE0u | (cp >> 12)));
            dst.push_back((char)(0x80u | ((cp >> 6) & 0x3Fu)));
            dst.push_back((char)(0x80u | (cp & 0x3Fu)));
        } else {
            dst.push_back((char)(0xF0u | (cp >> 18)));
            dst.push_back((char)(0x80u | ((cp >> 12) & 0x3Fu)));
            dst.push_back((char)(0x80u | ((cp >> 6) & 0x3Fu)));
            dst.push_back((char)(0x80u | (cp & 0x3Fu)));
        }
    }

    bool ParseString(std::string& out, std::string& err)
    {
        if (pos_ >= in_.size() || in_[pos_] != '"') return Fail(err, "expected '\"'");
        ++pos_;
        out.clear();
        while (pos_ < in_.size()) {
            const unsigned char ch = (unsigned char)in_[pos_++];
            if (ch == '"') return true;
            if (ch < 0x20) return Fail(err, "unescaped control character in string");
            if (ch != '\\') {
                out.push_back((char)ch);
                continue;
            }
            if (pos_ >= in_.size()) return Fail(err, "unterminated escape sequence");
            const char esc = in_[pos_++];
            switch (esc) {
            case '"':  out.push_back('"');  break;
            case '\\': out.push_back('\\'); break;
            case '/':  out.push_back('/');  break;
            case 'b':  out.push_back('\b'); break;
            case 'f':  out.push_back('\f'); break;
            case 'n':  out.push_back('\n'); break;
            case 'r':  out.push_back('\r'); break;
            case 't':  out.push_back('\t'); break;
            case 'u': {
                unsigned int u1 = 0;
                if (!ParseHex4(u1, err)) return false;
                if (u1 >= 0xD800u && u1 <= 0xDBFFu) {
                    if (pos_ + 2 > in_.size() || in_[pos_] != '\\' || in_[pos_ + 1] != 'u')
                        return Fail(err, "missing low surrogate after high surrogate");
                    pos_ += 2;
                    unsigned int u2 = 0;
                    if (!ParseHex4(u2, err)) return false;
                    if (u2 < 0xDC00u || u2 > 0xDFFFu) return Fail(err, "invalid low surrogate");
                    const uint32_t cp = 0x10000u + (((uint32_t)(u1 - 0xD800u) << 10) | (uint32_t)(u2 - 0xDC00u));
                    AppendUtf8(out, cp);
                } else if (u1 >= 0xDC00u && u1 <= 0xDFFFu) {
                    return Fail(err, "unexpected lone low surrogate");
                } else {
                    AppendUtf8(out, u1);
                }
                break;
            }
            default:
                return Fail(err, "invalid escape sequence");
            }
        }
        return Fail(err, "unterminated string");
    }

    bool ParseNumber(double& out, std::string& err)
    {
        const size_t start = pos_;
        if (pos_ < in_.size() && in_[pos_] == '-') ++pos_;
        if (pos_ >= in_.size()) return Fail(err, "invalid number");

        if (in_[pos_] == '0') {
            ++pos_;
            if (pos_ < in_.size() && in_[pos_] >= '0' && in_[pos_] <= '9')
                return Fail(err, "leading zero in number");
        } else if (in_[pos_] >= '1' && in_[pos_] <= '9') {
            while (pos_ < in_.size() && in_[pos_] >= '0' && in_[pos_] <= '9') ++pos_;
        } else {
            return Fail(err, "invalid number");
        }

        if (pos_ < in_.size() && in_[pos_] == '.') {
            ++pos_;
            if (pos_ >= in_.size() || in_[pos_] < '0' || in_[pos_] > '9')
                return Fail(err, "expected digit after decimal point");
            while (pos_ < in_.size() && in_[pos_] >= '0' && in_[pos_] <= '9') ++pos_;
        }

        if (pos_ < in_.size() && (in_[pos_] == 'e' || in_[pos_] == 'E')) {
            ++pos_;
            if (pos_ < in_.size() && (in_[pos_] == '+' || in_[pos_] == '-')) ++pos_;
            if (pos_ >= in_.size() || in_[pos_] < '0' || in_[pos_] > '9')
                return Fail(err, "expected digit in exponent");
            while (pos_ < in_.size() && in_[pos_] >= '0' && in_[pos_] <= '9') ++pos_;
        }

        double v = 0.0;
        auto [ptr, ec] = std::from_chars(in_.data() + start, in_.data() + pos_, v);
        if (ec != std::errc() || ptr != in_.data() + pos_ || !std::isfinite(v))
            return Fail(err, "number out of range");
        out = v;
        return true;
    }

    bool ParseValue(JsonValue& out, int depth, std::string& err)
    {
        if (depth > kJsonMaxDepth) return Fail(err, "maximum JSON nesting depth exceeded");
        SkipWs();
        if (pos_ >= in_.size()) return Fail(err, "unexpected end of input");

        const char c = in_[pos_];
        if (c == '"') {
            std::string s;
            if (!ParseString(s, err)) return false;
            out.data = std::move(s);
            return true;
        }
        if (c == '{') return ParseObject(out, depth, err);
        if (c == '[') return ParseArray(out, depth, err);
        if (c == '-' || (c >= '0' && c <= '9')) {
            double v = 0.0;
            if (!ParseNumber(v, err)) return false;
            out.data = v;
            return true;
        }
        if (in_.compare(pos_, 4, "true") == 0) {
            pos_ += 4;
            out.data = true;
            return true;
        }
        if (in_.compare(pos_, 5, "false") == 0) {
            pos_ += 5;
            out.data = false;
            return true;
        }
        if (in_.compare(pos_, 4, "null") == 0) {
            pos_ += 4;
            out.data = nullptr;
            return true;
        }
        return Fail(err, "unexpected token");
    }

    bool ParseArray(JsonValue& out, int depth, std::string& err)
    {
        ++pos_; // '['
        JsonArray arr;
        SkipWs();
        if (pos_ < in_.size() && in_[pos_] == ']') {
            ++pos_;
            out.data = std::move(arr);
            return true;
        }
        for (;;) {
            JsonValue elem;
            if (!ParseValue(elem, depth + 1, err)) return false;
            arr.push_back(std::move(elem));
            SkipWs();
            if (pos_ >= in_.size()) return Fail(err, "unterminated array");
            if (in_[pos_] == ']') {
                ++pos_;
                out.data = std::move(arr);
                return true;
            }
            if (in_[pos_] != ',') return Fail(err, "expected ',' or ']' in array");
            ++pos_;
        }
    }

    bool ParseObject(JsonValue& out, int depth, std::string& err)
    {
        ++pos_; // '{'
        JsonObject obj;
        SkipWs();
        if (pos_ < in_.size() && in_[pos_] == '}') {
            ++pos_;
            out.data = std::move(obj);
            return true;
        }
        for (;;) {
            SkipWs();
            std::string key;
            if (!ParseString(key, err)) return false;
            SkipWs();
            if (pos_ >= in_.size() || in_[pos_] != ':') return Fail(err, "expected ':' after object key");
            ++pos_;
            JsonValue val;
            if (!ParseValue(val, depth + 1, err)) return false;
            obj[std::move(key)] = std::move(val);
            SkipWs();
            if (pos_ >= in_.size()) return Fail(err, "unterminated object");
            if (in_[pos_] == '}') {
                ++pos_;
                out.data = std::move(obj);
                return true;
            }
            if (in_[pos_] != ',') return Fail(err, "expected ',' or '}' in object");
            ++pos_;
        }
    }
};

// ---------------------------------------------------------------------------
// Schema Extraction Helpers
// ---------------------------------------------------------------------------

bool ReadRequiredInt(const JsonObject& obj, const char* key, int& out, int minVal, std::string& err)
{
    auto it = obj.find(key);
    if (it == obj.end() || !it->second.IsNumber()) {
        err = std::string("missing or non-numeric field '") + key + "'";
        return false;
    }
    const double d = it->second.AsNumber();
    if (!std::isfinite(d) || std::floor(d) != d || d < (double)minVal || d > (double)(std::numeric_limits<int>::max)()) {
        err = std::string("invalid integer value for '") + key + "'";
        return false;
    }
    out = (int)d;
    return true;
}

bool ReadOptionalInt(const JsonObject& obj, const char* key, int& out, int minVal, std::string& err)
{
    auto it = obj.find(key);
    if (it == obj.end()) return true;
    if (!it->second.IsNumber()) {
        err = std::string("non-numeric field '") + key + "'";
        return false;
    }
    const double d = it->second.AsNumber();
    if (!std::isfinite(d) || std::floor(d) != d || d < (double)minVal || d > (double)(std::numeric_limits<int>::max)()) {
        err = std::string("invalid integer value for '") + key + "'";
        return false;
    }
    out = (int)d;
    return true;
}

bool ReadOptionalDouble(const JsonObject& obj, const char* key, double& out, double minVal, std::string& err)
{
    auto it = obj.find(key);
    if (it == obj.end()) return true;
    if (!it->second.IsNumber()) {
        err = std::string("non-numeric field '") + key + "'";
        return false;
    }
    const double d = it->second.AsNumber();
    if (!std::isfinite(d) || d < minVal) {
        err = std::string("invalid numeric value for '") + key + "'";
        return false;
    }
    out = d;
    return true;
}

bool ReadRequiredDouble(const JsonObject& obj, const char* key, double& out, double minVal, std::string& err)
{
    auto it = obj.find(key);
    if (it == obj.end() || !it->second.IsNumber()) {
        err = std::string("missing or non-numeric field '") + key + "'";
        return false;
    }
    const double d = it->second.AsNumber();
    if (!std::isfinite(d) || d < minVal) {
        err = std::string("invalid numeric value for '") + key + "'";
        return false;
    }
    out = d;
    return true;
}

bool ReadOptionalString(const JsonObject& obj, const char* key, std::string& out, std::string& err)
{
    auto it = obj.find(key);
    if (it == obj.end()) return true;
    if (!it->second.IsString()) {
        err = std::string("non-string field '") + key + "'";
        return false;
    }
    out = it->second.AsString();
    return true;
}

bool ReadRequiredString(const JsonObject& obj, const char* key, std::string& out, std::string& err)
{
    auto it = obj.find(key);
    if (it == obj.end() || !it->second.IsString()) {
        err = std::string("missing or non-string field '") + key + "'";
        return false;
    }
    out = it->second.AsString();
    return true;
}

bool HasJsonExtension(const fs::path& p)
{
    std::string ext = p.extension().string();
    for (char& c : ext) c = (char)std::tolower((unsigned char)c);
    return ext == ".json";
}

} // namespace

// ---------------------------------------------------------------------------
// Public JSON API
// ---------------------------------------------------------------------------

std::string SerializeBenchProfileJson(const BenchProfile& profile)
{
    std::string out;
    out.reserve(2048);

    auto writeStrField = [&](const char* key, const std::string& val, bool comma) {
        out += "  ";
        AppendJsonString(out, key);
        out += ": ";
        AppendJsonString(out, val);
        if (comma) out.push_back(',');
        out.push_back('\n');
    };
    auto writeIntField = [&](const char* key, int val, bool comma) {
        out += "  ";
        AppendJsonString(out, key);
        out += ": ";
        AppendJsonInt(out, val);
        if (comma) out.push_back(',');
        out.push_back('\n');
    };

    out += "{\n";
    writeIntField("schemaVersion", profile.schemaVersion, true);
    writeStrField("appVersion", profile.appVersion, true);
    writeStrField("gitHash", profile.gitHash, true);
    writeStrField("timestampUtc", profile.timestampUtc, true);
    writeStrField("cpuBrand", profile.cpuBrand, true);
    writeIntField("physicalCores", profile.physicalCores, true);
    writeIntField("logicalThreads", profile.logicalThreads, true);
    writeStrField("gpuName", profile.gpuName, true);
    writeStrField("scalingTier", profile.scalingTier, true);
    writeIntField("modeWidth", profile.modeWidth, true);
    writeIntField("modeHeight", profile.modeHeight, true);
    writeIntField("modeIterations", profile.modeIterations, true);
    writeIntField("scalingWidth", profile.scalingWidth, true);
    writeIntField("scalingHeight", profile.scalingHeight, true);
    writeIntField("scalingIterations", profile.scalingIterations, true);

    out += "  \"modes\": [";
    if (!profile.modes.empty()) out.push_back('\n');
    for (size_t i = 0; i < profile.modes.size(); ++i) {
        const auto& m = profile.modes[i];
        out += "    { \"tier\": ";
        AppendJsonString(out, m.tier);
        out += ", \"threads\": "; AppendJsonInt(out, m.threads);
        out += ", \"unroll\": ";  AppendJsonInt(out, m.unroll);
        out += ", \"ms\": ";      AppendJsonDouble(out, m.ms);
        out += ", \"giter\": ";   AppendJsonDouble(out, m.giter);
        out += (i + 1 < profile.modes.size()) ? " },\n" : " }\n";
    }
    out += profile.modes.empty() ? "],\n" : "  ],\n";

    out += "  \"threadScaling\": [";
    if (!profile.threadScaling.empty()) out.push_back('\n');
    for (size_t i = 0; i < profile.threadScaling.size(); ++i) {
        const auto& p = profile.threadScaling[i];
        out += "    { \"threads\": ";  AppendJsonInt(out, p.threads);
        out += ", \"ms\": ";           AppendJsonDouble(out, p.ms);
        out += ", \"giter\": ";        AppendJsonDouble(out, p.giter);
        out += ", \"efficiency\": ";   AppendJsonDouble(out, p.efficiency);
        out += (i + 1 < profile.threadScaling.size()) ? " },\n" : " }\n";
    }
    out += profile.threadScaling.empty() ? "],\n" : "  ],\n";

    out += "  \"ilpScaling\": [";
    if (!profile.ilpScaling.empty()) out.push_back('\n');
    for (size_t i = 0; i < profile.ilpScaling.size(); ++i) {
        const auto& p = profile.ilpScaling[i];
        out += "    { \"unroll\": ";   AppendJsonInt(out, p.unroll);
        out += ", \"threads\": ";      AppendJsonInt(out, p.threads);
        out += ", \"ms\": ";           AppendJsonDouble(out, p.ms);
        out += ", \"giter\": ";        AppendJsonDouble(out, p.giter);
        out += (i + 1 < profile.ilpScaling.size()) ? " },\n" : " }\n";
    }
    out += profile.ilpScaling.empty() ? "]\n" : "  ]\n";

    out += "}\n";
    return out;
}

bool ParseBenchProfileJson(const std::string& jsonText, BenchProfile& out, std::string* error)
{
    std::string err;
    auto fail = [&](const std::string& msg) {
        if (error) *error = msg;
        return false;
    };

    JsonValue root;
    JsonParser parser(jsonText);
    if (!parser.ParseRoot(root, err)) return fail(err);
    if (!root.IsObject()) return fail("JSON root must be an object");

    const JsonObject& obj = root.AsObject();
    BenchProfile parsed;
    if (!ReadRequiredInt(obj, "schemaVersion", parsed.schemaVersion, 1, err)) return fail(err);
    if (parsed.schemaVersion < 1 || parsed.schemaVersion > 2) return fail("unsupported schemaVersion: " + std::to_string(parsed.schemaVersion));

    if (!ReadOptionalString(obj, "appVersion", parsed.appVersion, err)) return fail(err);
    if (!ReadOptionalString(obj, "gitHash", parsed.gitHash, err)) return fail(err);
    if (!ReadOptionalString(obj, "timestampUtc", parsed.timestampUtc, err)) return fail(err);
    if (!ReadRequiredString(obj, "cpuBrand", parsed.cpuBrand, err)) return fail(err);
    if (!ReadOptionalInt(obj, "physicalCores", parsed.physicalCores, 0, err)) return fail(err);
    if (!ReadOptionalInt(obj, "logicalThreads", parsed.logicalThreads, 0, err)) return fail(err);
    if (!ReadOptionalString(obj, "gpuName", parsed.gpuName, err)) return fail(err);
    if (!ReadOptionalString(obj, "scalingTier", parsed.scalingTier, err)) return fail(err);
    if (!ReadOptionalInt(obj, "modeWidth", parsed.modeWidth, 0, err) ||
        !ReadOptionalInt(obj, "modeHeight", parsed.modeHeight, 0, err) ||
        !ReadOptionalInt(obj, "modeIterations", parsed.modeIterations, 0, err) ||
        !ReadOptionalInt(obj, "scalingWidth", parsed.scalingWidth, 0, err) ||
        !ReadOptionalInt(obj, "scalingHeight", parsed.scalingHeight, 0, err) ||
        !ReadOptionalInt(obj, "scalingIterations", parsed.scalingIterations, 0, err)) return fail(err);

    if (auto it = obj.find("modes"); it != obj.end()) {
        if (!it->second.IsArray()) return fail("'modes' must be an array");
        for (const JsonValue& elem : it->second.AsArray()) {
            if (!elem.IsObject()) return fail("each entry in 'modes' must be an object");
            const JsonObject& mObj = elem.AsObject();
            BenchProfile::Mode m;
            if (!ReadRequiredString(mObj, "tier", m.tier, err)) return fail(err);
            if (!ReadOptionalInt(mObj, "threads", m.threads, 0, err)) return fail(err);
            if (!ReadOptionalInt(mObj, "unroll", m.unroll, 1, err)) return fail(err);
            if (!ReadRequiredDouble(mObj, "ms", m.ms, 0.0, err)) return fail(err);
            if (!ReadRequiredDouble(mObj, "giter", m.giter, 0.0, err)) return fail(err);
            parsed.modes.push_back(std::move(m));
        }
    }

    if (auto it = obj.find("threadScaling"); it != obj.end()) {
        if (!it->second.IsArray()) return fail("'threadScaling' must be an array");
        for (const JsonValue& elem : it->second.AsArray()) {
            if (!elem.IsObject()) return fail("each entry in 'threadScaling' must be an object");
            const JsonObject& tObj = elem.AsObject();
            BenchProfile::ThreadPoint pt;
            if (!ReadRequiredInt(tObj, "threads", pt.threads, 1, err)) return fail(err);
            if (!ReadRequiredDouble(tObj, "ms", pt.ms, 0.0, err)) return fail(err);
            if (!ReadRequiredDouble(tObj, "giter", pt.giter, 0.0, err)) return fail(err);
            if (!ReadOptionalDouble(tObj, "efficiency", pt.efficiency, 0.0, err)) return fail(err);
            parsed.threadScaling.push_back(pt);
        }
    }

    if (auto it = obj.find("ilpScaling"); it != obj.end()) {
        if (!it->second.IsArray()) return fail("'ilpScaling' must be an array");
        for (const JsonValue& elem : it->second.AsArray()) {
            if (!elem.IsObject()) return fail("each entry in 'ilpScaling' must be an object");
            const JsonObject& iObj = elem.AsObject();
            BenchProfile::IlpPoint pt;
            if (!ReadRequiredInt(iObj, "unroll", pt.unroll, 1, err)) return fail(err);
            if (!ReadOptionalInt(iObj, "threads", pt.threads, 1, err)) return fail(err);
            if (!ReadRequiredDouble(iObj, "ms", pt.ms, 0.0, err)) return fail(err);
            if (!ReadRequiredDouble(iObj, "giter", pt.giter, 0.0, err)) return fail(err);
            parsed.ilpScaling.push_back(pt);
        }
    }

    out = std::move(parsed);
    return true;
}

bool SaveBenchProfileJson(const fs::path& path, const BenchProfile& profile, std::string* error)
{
    std::error_code ec;
    if (path.has_parent_path()) fs::create_directories(path.parent_path(), ec);

    const std::string json = SerializeBenchProfileJson(profile);
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out.is_open()) {
        if (error) *error = "failed to open " + path.string() + " for writing";
        return false;
    }
    out.write(json.data(), (std::streamsize)json.size());
    out.flush();
    if (!out.good()) {
        if (error) *error = "failed to write " + path.string();
        return false;
    }
    return true;
}

bool LoadBenchProfileJson(const fs::path& path, BenchProfile& out, std::string* error)
{
    std::ifstream in(path, std::ios::binary);
    if (!in.is_open()) {
        if (error) *error = "failed to open " + path.string();
        return false;
    }
    std::ostringstream ss;
    ss << in.rdbuf();
    return ParseBenchProfileJson(ss.str(), out, error);
}

std::vector<BenchProfile> LoadAllBenchProfiles(const fs::path& dir)
{
    std::vector<BenchProfile> profiles;
    std::error_code ec;
    if (!fs::exists(dir, ec) || !fs::is_directory(dir, ec)) return profiles;

    std::vector<fs::path> files;
    for (const auto& entry : fs::directory_iterator(dir, ec)) {
        if (!entry.is_regular_file(ec)) continue;
        if (HasJsonExtension(entry.path())) files.push_back(entry.path());
    }
    std::sort(files.begin(), files.end());

    std::map<std::string, unsigned> counts;
    for (const fs::path& file : files) {
        BenchProfile p;
        if (!LoadBenchProfileJson(file, p)) continue;
        p.duplicateIndex = ++counts[BenchProfileDisplayLabel(p)];
        profiles.push_back(std::move(p));
    }
    return profiles;
}

// ---------------------------------------------------------------------------
// Metadata & Topology Helpers
// ---------------------------------------------------------------------------

std::string CurrentUtcTimestampIso8601()
{
    const std::time_t now = std::time(nullptr);
    std::tm utc{};
#ifdef _WIN32
    gmtime_s(&utc, &now);
#else
    gmtime_r(&now, &utc);
#endif
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%04d-%02d-%02dT%02d:%02d:%02dZ",
                  utc.tm_year + 1900, utc.tm_mon + 1, utc.tm_mday,
                  utc.tm_hour, utc.tm_min, utc.tm_sec);
    return buf;
}

std::string SanitizeProfileFilename(const std::string& name)
{
    std::string s = name.empty() ? "Unknown CPU" : name;
    for (char& c : s) {
        if (c == ',' || c == '\\' || c == '/' || c == ':' || c == '*' || c == '?' ||
            c == '"' || c == '<' || c == '>' || c == '|' || c == '\r' || c == '\n') {
            c = ' ';
        }
    }
    size_t p = 0;
    while (p < s.size() && (s[p] == ' ' || s[p] == '\t')) ++p;
    if (p > 0) s.erase(0, p);
    while (!s.empty() && (s.back() == ' ' || s.back() == '\t' || s.back() == '.')) s.pop_back();
    if (!s.empty() && (s[0] == '=' || s[0] == '+' || s[0] == '-' || s[0] == '@')) s[0] = '_';
    return s.empty() ? "Unknown CPU" : s;
}

fs::path UniqueProfilePath(const fs::path& dir, const std::string& stem, const std::string& extension)
{
    const std::string safe = SanitizeProfileFilename(stem);
    fs::path candidate = dir / (safe + extension);
    std::error_code ec;
    for (unsigned suffix = 2; fs::exists(candidate, ec); ++suffix)
        candidate = dir / (safe + "-" + std::to_string(suffix) + extension);
    return candidate;
}

std::string BenchProfileDisplayLabel(const BenchProfile& profile)
{
    std::string label = profile.cpuBrand.empty() ? "Unknown CPU" : profile.cpuBrand;
    if (!profile.gpuName.empty()) label += " / " + profile.gpuName;
    if (!profile.timestampUtc.empty()) label += " / " + profile.timestampUtc;
    if (profile.duplicateIndex > 1) label += " #" + std::to_string(profile.duplicateIndex);
    return label;
}

bool HasComparableModes(const BenchProfile& profile, int width, int height, int iterations)
{
    if (profile.modes.empty()) return false;
    if (profile.schemaVersion == 1 && !profile.modeWidth && !profile.modeHeight && !profile.modeIterations) return true;
    return profile.modeWidth == width && profile.modeHeight == height && profile.modeIterations == iterations;
}

bool IsCompatibleScalingWorkload(const BenchProfile& profile, int width, int height, int iterations)
{
    // Legacy v1 profiles have no provenance; keep them importable for existing users.
    if (profile.schemaVersion == 1 && profile.scalingWidth == 0 && profile.scalingHeight == 0 && profile.scalingIterations == 0) return true;
    return profile.scalingWidth == width && profile.scalingHeight == height && profile.scalingIterations == iterations;
}

Tier BestCpuTier(const CpuFeatures& cpu)
{
    static constexpr Tier kCpuOrder[] = {
        Tier::AVX10_2, Tier::AVX10_1, Tier::AVX512, Tier::AVX512VL,
        Tier::AVX2, Tier::FMA4, Tier::AVX,
        Tier::SSE41, Tier::SSE3, Tier::SSE2, Tier::SSE,
        Tier::AMD3DNow, Tier::MMX, Tier::Scalar
    };
    const GpuCaps noGpu{};
    for (Tier t : kCpuOrder) {
        if (TierSupported(t, cpu, noGpu) && GetTier(t).kernel != nullptr) return t;
    }
    return Tier::Scalar;
}

std::vector<int> BuildThreadSweepCounts(int physicalCores, int logicalThreads)
{
    const int maxT = std::max(1, logicalThreads);
    const int phys = physicalCores > 0 ? std::min(physicalCores, maxT) : maxT;
    std::vector<int> counts = { 1, 2, 4, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, phys, maxT };
    counts.erase(std::remove_if(counts.begin(), counts.end(), [&](int n) { return n < 1 || n > maxT; }), counts.end());
    std::sort(counts.begin(), counts.end());
    counts.erase(std::unique(counts.begin(), counts.end()), counts.end());
    return counts;
}

// ---------------------------------------------------------------------------
// ScalingRunner
// ---------------------------------------------------------------------------

ScalingRunner::~ScalingRunner()
{
    Cancel();
}

void ScalingRunner::Start(const CpuFeatures& cpu)
{
    Cancel();
    cancel_.store(false, std::memory_order_release);
    const Tier tier = BestCpuTier(cpu);
    {
        std::lock_guard<std::mutex> lock(mutex_);
        activeTier_ = tier;
        threadScaling_.clear();
        ilpScaling_.clear();
        progressFrac_ = 0.0f;
        progressText_ = "Starting scaling sweep...";
        statusText_.clear();
    }
    running_.store(true, std::memory_order_release);
    worker_ = std::thread(&ScalingRunner::WorkerMain, this, cpu);
}

void ScalingRunner::Cancel()
{
    cancel_.store(true, std::memory_order_release);
    if (worker_.joinable()) worker_.join();
    running_.store(false, std::memory_order_release);
}

bool ScalingRunner::HasResults() const
{
    std::lock_guard<std::mutex> lock(mutex_);
    return !threadScaling_.empty() || !ilpScaling_.empty();
}

std::string ScalingRunner::ProgressText() const
{
    std::lock_guard<std::mutex> lock(mutex_);
    return progressText_;
}

float ScalingRunner::ProgressFraction() const
{
    std::lock_guard<std::mutex> lock(mutex_);
    return progressFrac_;
}

std::string ScalingRunner::StatusText() const
{
    std::lock_guard<std::mutex> lock(mutex_);
    return statusText_;
}

Tier ScalingRunner::ActiveScalingTier() const
{
    std::lock_guard<std::mutex> lock(mutex_);
    return activeTier_;
}

std::vector<BenchProfile::ThreadPoint> ScalingRunner::ThreadScaling() const
{
    std::lock_guard<std::mutex> lock(mutex_);
    return threadScaling_;
}

std::vector<BenchProfile::IlpPoint> ScalingRunner::IlpScaling() const
{
    std::lock_guard<std::mutex> lock(mutex_);
    return ilpScaling_;
}

void ScalingRunner::WorkerMain(CpuFeatures cpu)
{
    const Tier tier = BestCpuTier(cpu);
    const KernelFn kernel = GetTier(tier).kernel;
    if (!kernel) {
        std::lock_guard<std::mutex> lock(mutex_);
        statusText_ = "No CPU kernel available.";
        progressText_.clear();
        running_.store(false, std::memory_order_release);
        return;
    }

    const int maxLogical = !cpu.logical.empty() ? (int)cpu.logical.size() : std::max(1, (int)std::thread::hardware_concurrency());
    const int physCores = cpu.physicalCores > 0 ? std::min(cpu.physicalCores, maxLogical) : maxLogical;
    const std::vector<int> threadCounts = BuildThreadSweepCounts(physCores, maxLogical);

    struct IlpCfg { int unroll; int threads; };
    std::vector<IlpCfg> ilpConfigs;
    for (int u : { 1, 2, 4 }) ilpConfigs.push_back({ u, 1 });
    if (maxLogical > 1) {
        for (int u : { 1, 2, 4 }) ilpConfigs.push_back({ u, maxLogical });
    }

    const int totalSteps = (int)threadCounts.size() + (int)ilpConfigs.size();
    int completedSteps = 0;

    std::vector<uint16_t> iters((size_t)kScaleW * kScaleH, 0);
    const int tilesX = (kScaleW + kScaleTile - 1) / kScaleTile;
    const int tilesY = (kScaleH + kScaleTile - 1) / kScaleTile;
    const int tileCount = tilesX * tilesY;

    ThreadPool pool;

    auto measure = [&](int threads, int unroll, double& bestMs, double& bestGiter) -> bool {
        if (cancel_.load(std::memory_order_acquire)) return false;
        pool.Resize(threads, cpu.spreadOrder, {});

        FractalParams params{};
        params.cx = kScaleCx;
        params.cy = kScaleCy;
        params.scale = kScaleSpan / (double)kScaleW;
        params.width = kScaleW;
        params.height = kScaleH;
        params.maxIter = kScaleIter;
        params.unroll = unroll;

        auto runOnce = [&]() -> double {
            pool.Start(tileCount, [&, params](int tile, int) {
                const int x0 = (tile % tilesX) * kScaleTile;
                const int y0 = (tile / tilesX) * kScaleTile;
                const int w = std::min(kScaleTile, params.width - x0);
                const int h = std::min(kScaleTile, params.height - y0);
                kernel(params, x0, y0, w, h, iters.data());
            });
            pool.Wait();
            return pool.LastJobMs();
        };

        // Warmup pass so caches and thread pool wakeups stabilize.
        runOnce();
        if (cancel_.load(std::memory_order_acquire)) return false;

        uint64_t totalIters = 0;
        for (uint16_t v : iters) totalIters += v;

        bestMs = 0.0;
        const int reps = (threads > 8) ? 5 : kScaleReps;
        for (int rep = 0; rep < reps; ++rep) {
            if (cancel_.load(std::memory_order_acquire)) return false;
            const double ms = runOnce();
            if (std::isfinite(ms) && ms > 0.0 && (bestMs <= 0.0 || ms < bestMs)) bestMs = ms;
        }
        bestGiter = (bestMs > 0.0) ? ((double)totalIters / (bestMs * 1e6)) : 0.0;
        return bestMs > 0.0;
    };

    double baseline1T = 0.0;
    for (int n : threadCounts) {
        if (cancel_.load(std::memory_order_acquire)) break;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            char buf[64];
            std::snprintf(buf, sizeof(buf), "Measuring %d / %d threads...", n, maxLogical);
            progressText_ = buf;
            progressFrac_ = (float)completedSteps / (float)std::max(1, totalSteps);
        }

        double ms = 0.0, giter = 0.0;
        if (!measure(n, 2, ms, giter)) break;
        if (n == 1) baseline1T = giter;
        const double eff = (baseline1T > 0.0) ? (giter / ((double)n * baseline1T)) : 0.0;

        ++completedSteps;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            threadScaling_.push_back({ n, ms, giter, eff });
            progressFrac_ = (float)completedSteps / (float)std::max(1, totalSteps);
        }
    }

    for (const IlpCfg& cfg : ilpConfigs) {
        if (cancel_.load(std::memory_order_acquire)) break;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            char buf[64];
            std::snprintf(buf, sizeof(buf), "Measuring ILP x%d (%dT)...", cfg.unroll, cfg.threads);
            progressText_ = buf;
            progressFrac_ = (float)completedSteps / (float)std::max(1, totalSteps);
        }

        double ms = 0.0, giter = 0.0;
        if (!measure(cfg.threads, cfg.unroll, ms, giter)) break;

        ++completedSteps;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            ilpScaling_.push_back({ cfg.unroll, cfg.threads, ms, giter });
            progressFrac_ = (float)completedSteps / (float)std::max(1, totalSteps);
        }
    }

    pool.Stop();

    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (cancel_.load(std::memory_order_acquire)) {
            progressText_ = "Cancelled.";
            statusText_ = "Scaling sweep cancelled.";
        } else {
            progressFrac_ = 1.0f;
            progressText_ = "Complete.";
            char buf[96];
            std::snprintf(buf, sizeof(buf), "%s  \xC2\xB7  %dx%d  \xC2\xB7  %d max iter", GetTier(tier).name, kScaleW, kScaleH, kScaleIter);
            statusText_ = buf;
        }
    }
    running_.store(false, std::memory_order_release);
}
