// Self-updater - implementation pending.
#include "updater.h"
namespace Updater {
static Status g_status;
void Init(const char*, const char*) {}
void Shutdown() {}
void CheckAsync(Channel) {}
void DownloadAsync() {}
bool InstallAndRestart() { return false; }
Status GetStatus() { return g_status; }
void SetToken(const std::string&) {}
bool HasToken() { return false; }
std::string AuthSource() { return "anonymous"; }
int RunUpdaterSelfTest() { return 0; }
}
