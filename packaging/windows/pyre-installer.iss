; Inno Setup script for Pyre Windows installer.
; Compile from nornir-pyre/packaging/windows after build-freeze.ps1.

; Version must be passed by build-installer.ps1 as /DMyAppVersion=...
; (reads nornir-pyre/pyproject.toml). Do not hardcode a release version here.
#ifndef MyAppVersion
  #error "Define MyAppVersion (run packaging/windows/build-installer.ps1)"
#endif

#define MyAppName "Pyre"
#define MyAppPublisher "Nornir"
#define MyAppURL "https://nornir.github.io/"
#define MyAppExeName "pyre.exe"
; ProgID for .stos files, and the pyre: link scheme (pyre://open?stos=<percent-encoded path>,
; parsed strictly by pyre/open_request.py).
#define StosProgId "Nornir.Pyre.stos"
#define UrlScheme "pyre"

#ifexist "dist\pyre\pyre.exe"
#else
  #error "Frozen bundle not found. Run build-freeze.ps1 first (expected dist\pyre\pyre.exe)."
#endif

[Setup]
AppId={{A1B2C3D4-E5F6-7890-ABCD-EF1234567890}
AppName={#MyAppName}
AppVersion={#MyAppVersion}
AppPublisher={#MyAppPublisher}
AppPublisherURL={#MyAppURL}
AppSupportURL={#MyAppPublisher}
AppUpdatesURL={#MyAppURL}
DefaultDirName={autopf}\Nornir\Pyre
DefaultGroupName=Nornir\Pyre
DisableProgramGroupPage=yes
OutputDir=dist\installer
OutputBaseFilename=Pyre-{#MyAppVersion}-Setup
Compression=lzma2/ultra64
SolidCompression=yes
WizardStyle=modern
ArchitecturesInstallIn64BitMode=x64compatible
PrivilegesRequired=admin
UninstallDisplayIcon={app}\{#MyAppExeName}
; Tell Explorer the .stos association changed.
ChangesAssociations=yes

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"; Flags: unchecked

[InstallDelete]
; An upgrade replaces the whole bundle. Files a newer bundle no longer has would stay otherwise: the old
; pyre-<version>.dist-info folders made an upgraded Pyre report the oldest version. Settings live in %APPDATA%.
Type: filesandordirs; Name: "{app}\_internal"

[Files]
Source: "dist\pyre\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"
Name: "{group}\{cm:UninstallProgram,{#MyAppName}}"; Filename: "{uninstallexe}"
Name: "{autodesktop}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"; Tasks: desktopicon

[Registry]
; .stos: list Pyre under Open with, and make it the default only when no program owns .stos yet.
; HKA is HKLM here (PrivilegesRequired=admin). A default the user picked (UserChoice) still wins.
Root: HKA; Subkey: "Software\Classes\.stos\OpenWithProgids"; ValueType: string; ValueName: "{#StosProgId}"; ValueData: ""; Flags: uninsdeletevalue
Root: HKA; Subkey: "Software\Classes\.stos"; ValueType: string; ValueName: ""; ValueData: "{#StosProgId}"; Flags: createvalueifdoesntexist
Root: HKA; Subkey: "Software\Classes\{#StosProgId}"; ValueType: string; ValueName: ""; ValueData: "Slice-to-slice transform (STOS)"; Flags: uninsdeletekey
Root: HKA; Subkey: "Software\Classes\{#StosProgId}\DefaultIcon"; ValueType: string; ValueName: ""; ValueData: "{app}\{#MyAppExeName},0"
Root: HKA; Subkey: "Software\Classes\{#StosProgId}\shell\open\command"; ValueType: string; ValueName: ""; ValueData: """{app}\{#MyAppExeName}"" ""%1"""
Root: HKA; Subkey: "Software\Classes\Applications\{#MyAppExeName}\SupportedTypes"; ValueType: string; ValueName: ".stos"; ValueData: ""; Flags: uninsdeletekey
; pyre: links from a web page (the review site's "Open in Pyre"). The browser passes the link as
; one quoted argument after --url; Pyre refuses the command line if anything else is on it.
Root: HKA; Subkey: "Software\Classes\{#UrlScheme}"; ValueType: string; ValueName: ""; ValueData: "URL:Pyre link"; Flags: uninsdeletekey
Root: HKA; Subkey: "Software\Classes\{#UrlScheme}"; ValueType: string; ValueName: "URL Protocol"; ValueData: ""
Root: HKA; Subkey: "Software\Classes\{#UrlScheme}\DefaultIcon"; ValueType: string; ValueName: ""; ValueData: "{app}\{#MyAppExeName},0"
Root: HKA; Subkey: "Software\Classes\{#UrlScheme}\shell\open\command"; ValueType: string; ValueName: ""; ValueData: """{app}\{#MyAppExeName}"" --url ""%1"""

[Run]
Filename: "{app}\{#MyAppExeName}"; Description: "{cm:LaunchProgram,{#StringChange(MyAppName, '&', '&&')}}"; Flags: nowait postinstall skipifsilent

[Code]
// Remove the .stos default only while it still names Pyre's ProgID; another program may own it now.
procedure CurUninstallStepChanged(CurUninstallStep: TUninstallStep);
var
  RootKey: Integer;
  Current: String;
begin
  if CurUninstallStep = usPostUninstall then
  begin
    if IsAdminInstallMode then
      RootKey := HKLM
    else
      RootKey := HKCU;
    if RegQueryStringValue(RootKey, 'Software\Classes\.stos', '', Current) and
       (CompareText(Current, '{#StosProgId}') = 0) then
      RegDeleteValue(RootKey, 'Software\Classes\.stos', '');
    RegDeleteKeyIfEmpty(RootKey, 'Software\Classes\.stos\OpenWithProgids');
    RegDeleteKeyIfEmpty(RootKey, 'Software\Classes\.stos');
  end;
end;
