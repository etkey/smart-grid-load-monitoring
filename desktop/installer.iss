; Inno Setup script for the Windows installer. Build: ISCC.exe /DAppVersion=1.1.0 desktop\installer.iss
#ifndef AppVersion
  #define AppVersion "1.1.0"
#endif

[Setup]
AppId={{8D6B2A1E-9C4F-4E7A-B1E2-4A7F9C3D8E12}
AppName=Smart Grid Load Monitoring
AppVersion={#AppVersion}
AppPublisher=Enes Talha Keles & Engin Celik
DefaultDirName={autopf}\SmartGridAnalysis
DefaultGroupName=Smart Grid Load Monitoring
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog
OutputDir=..\dist_installer
OutputBaseFilename=SmartGridAnalysis-Setup
Compression=lzma2/fast
SolidCompression=yes
WizardStyle=modern
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
SetupIconFile=icon.ico
UninstallDisplayIcon={app}\SmartGridAnalysis.exe

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"; Flags: unchecked

[Files]
Source: "..\dist\SmartGridAnalysis\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\Smart Grid Load Monitoring"; Filename: "{app}\SmartGridAnalysis.exe"
Name: "{group}\{cm:UninstallProgram,Smart Grid Load Monitoring}"; Filename: "{uninstallexe}"
Name: "{autodesktop}\Smart Grid Load Monitoring"; Filename: "{app}\SmartGridAnalysis.exe"; Tasks: desktopicon

[Run]
Filename: "{app}\SmartGridAnalysis.exe"; Description: "{cm:LaunchProgram,Smart Grid Load Monitoring}"; Flags: nowait postinstall skipifsilent
