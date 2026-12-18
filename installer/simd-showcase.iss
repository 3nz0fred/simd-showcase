; Inno Setup 6 script for SIMD Showcase.
; Build:  ISCC /DAppVersion=0.9.1 /DSourceDir=C:\path\to\dist installer\simd-showcase.iss
; SourceDir must contain simd_showcase.exe, README.md, CHANGELOG.md, LICENSE and LICENSE-dear-imgui.txt.
; Output: simd-showcase-<ver>-setup.exe (next to this script unless /O is given).

#ifndef AppVersion
  #error Pass /DAppVersion=x.y.z
#endif
#ifndef SourceDir
  #error Pass /DSourceDir=<folder containing simd_showcase.exe>
#endif

#define AppName "SIMD Showcase"
#define AppExe "simd_showcase.exe"

[Setup]
; Never change this GUID: it is how upgrades find the previous install.
AppId={{6F0B7C0E-3A5D-4B8E-9C1A-5D2E7F41A8B3}
AppName={#AppName}
AppVersion={#AppVersion}
AppVerName={#AppName} {#AppVersion}
AppPublisher=3nz0fred
AppPublisherURL=https://github.com/3nz0fred/simd-showcase
AppSupportURL=https://github.com/3nz0fred/simd-showcase/issues
AppUpdatesURL=https://github.com/3nz0fred/simd-showcase/releases
VersionInfoVersion={#AppVersion}
VersionInfoProductName={#AppName}
VersionInfoProductVersion={#AppVersion}
VersionInfoDescription={#AppName} Setup
; Per-user only: the install folder must stay writable without admin so the built-in updater can
; replace files in place. (An all-users install under Program Files would break that.)
PrivilegesRequired=lowest
DefaultDirName={autopf}\SIMD Showcase
DefaultGroupName={#AppName}
DisableProgramGroupPage=yes
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
SetupIconFile=..\resources\app.ico
UninstallDisplayIcon={app}\{#AppExe}
UninstallDisplayName={#AppName}
LicenseFile={#SourceDir}\LICENSE
OutputBaseFilename=simd-showcase-{#AppVersion}-setup
Compression=lzma2/ultra
SolidCompression=yes
WizardStyle=modern
CloseApplications=yes
RestartApplications=no

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"; Flags: unchecked

[Files]
Source: "{#SourceDir}\{#AppExe}"; DestDir: "{app}"; Flags: ignoreversion
Source: "{#SourceDir}\README.md"; DestDir: "{app}"; Flags: ignoreversion
Source: "{#SourceDir}\CHANGELOG.md"; DestDir: "{app}"; Flags: ignoreversion
Source: "{#SourceDir}\LICENSE"; DestDir: "{app}"; Flags: ignoreversion
Source: "{#SourceDir}\LICENSE-dear-imgui.txt"; DestDir: "{app}"; Flags: ignoreversion

[Icons]
Name: "{autoprograms}\{#AppName}"; Filename: "{app}\{#AppExe}"
Name: "{autodesktop}\{#AppName}"; Filename: "{app}\{#AppExe}"; Tasks: desktopicon

[Run]
Filename: "{app}\{#AppExe}"; Description: "Launch {#AppName}"; Flags: nowait postinstall skipifsilent

[UninstallDelete]
; Files the app and its self-updater create next to the exe after install.
Type: files; Name: "{app}\*.old"
Type: files; Name: "{app}\selftest.txt"
Type: files; Name: "{app}\updatetest.txt"
Type: files; Name: "{app}\startup.txt"

[Code]
procedure CurUninstallStepChanged(CurUninstallStep: TUninstallStep);
begin
  if CurUninstallStep = usPostUninstall then
  begin
    // Default is to keep settings, shader cache and updater data; silent uninstalls always keep them.
    if not UninstallSilent then
    begin
      if MsgBox('Also delete your SIMD Showcase settings and cached data?' + #13#10#13#10 +
                ExpandConstant('{userappdata}\SimdShowcase') + #13#10 +
                ExpandConstant('{localappdata}\SimdShowcase') + #13#10#13#10 +
                '(Saved benchmark results in Documents\SimdShowcase are never deleted.)',
                mbConfirmation, MB_YESNO or MB_DEFBUTTON2) = IDYES then
      begin
        DelTree(ExpandConstant('{userappdata}\SimdShowcase'), True, True, True);
        DelTree(ExpandConstant('{localappdata}\SimdShowcase'), True, True, True);
      end;
    end;
  end;
end;
