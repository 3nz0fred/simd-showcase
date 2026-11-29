#pragma once
// Self-updater: checks GitHub Releases for a newer build, downloads the win64
// zip, verifies it, swaps it in next to the running exe and restarts.
// All network work runs on a background thread; the UI polls GetStatus().
#include <cstdint>
#include <string>

namespace Updater {

enum class Channel { Stable, Nightly };   // Stable = newest vX.Y.Z release, Nightly = the rolling "latest" main build

enum class State { Idle, Checking, UpToDate, Available, Downloading, Ready, Installing, Error };

// Result of the maintainer-signature check (ECDSA P-256 over SHA-256 of the zip, see release_key.h).
//   Verified    a ".sig" asset matched an embedded public key
//   Unsigned    nothing to verify (nightly builds are CI-built and unsigned by design) or not checked yet
//   Invalid     a signature was present/required but did not verify: the install is refused
//   NotRequired legacy Stable release (older than 0.9.0): SHA-256 digest only
enum class SignatureStatus { Unsigned, Verified, Invalid, NotRequired };

struct Release {
    std::string tag;          // "v0.7.1" or "latest"
    std::string version;      // "0.7.1"
    std::string commit;       // short git hash the build came from (nightly), if known
    std::string notes;        // release notes (markdown as published)
    std::string publishedAt;  // ISO 8601
    std::string assetName;    // "simd-showcase-0.7.1-win64.zip"
    uint64_t assetSize = 0;
    std::string sha256;       // from the asset's "digest" field when GitHub provides it (64 hex chars)
    bool verified = false;    // true once the downloaded zip matched sha256
    SignatureStatus signatureStatus = SignatureStatus::Unsigned;
    bool hasSignature = false;   // the release carries "<zip>.sig"
};

struct Status {
    State state = State::Idle;
    Release latest;           // valid from Available onwards
    float progress = 0;       // 0..1 while Downloading
    std::string message;      // human-readable detail or error
    std::string lastChecked;  // local time of the last successful check
};

// Call once at start-up: removes *.old files left by a previous update and
// remembers the running version / git hash for comparisons.
void Init(const char* currentVersion, const char* gitHash);
void Shutdown();

void CheckAsync(Channel channel);   // -> UpToDate / Available / Error
void DownloadAsync();               // Available -> Downloading -> Ready / Error
// Ready -> swaps the new files in, relaunches the exe with the same command
// line and returns true (the caller should then exit). False + Error on failure.
bool InstallAndRestart();
Status GetStatus();

// Authentication (the repository may be private): anonymous first, then the
// GitHub CLI's token ("gh auth token") if gh is installed and logged in, then
// a personal access token the user pasted (stored DPAPI-encrypted per user).
void SetToken(const std::string& token);   // empty clears it
bool HasToken();
std::string AuthSource();                  // "anonymous", "GitHub CLI", "saved token" - whichever last worked

// Self-test for CI/dev: --updatetest checks both channels and prints the result.
// --updatetest --sigfile=<.sig> --zipfile=<zip> only verifies that local pair (exit 0 = Verified).
int RunUpdaterSelfTest();

} // namespace Updater
