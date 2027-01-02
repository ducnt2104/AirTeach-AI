; Inno Setup 6 Script for AirTeach AI (1-Click Vietnamese Teacher Installer)
; Must remain encoded as UTF-8 with BOM so Inno Setup renders Vietnamese diacritics accurately.

#define MyAppName "AirTeach AI"
#define MyAppVersion "3.0.0"
#define MyAppPublisher "AirTeach AI"
#define MyAppExeName "AirTeachAI.exe"

[Setup]
AppId={{8F4E2D1A-9C3B-4B7E-A123-7D8E9F0A1B2C}
AppName={#MyAppName}
AppVersion={#MyAppVersion}
AppVerName={#MyAppName} {#MyAppVersion}
AppPublisher={#MyAppPublisher}
DefaultDirName={autopf}\AirTeachAI
DefaultGroupName={#MyAppName}
DisableProgramGroupPage=yes
AllowNoIcons=yes
OutputDir=..\dist
OutputBaseFilename=AirTeachAI_Setup
SetupIconFile=..\assets\icons\airteach.ico
UninstallDisplayIcon={app}\AirTeachAI.exe
UninstallDisplayName={#MyAppName}
PrivilegesRequired=lowest
CloseApplications=force
WizardStyle=modern
Compression=lzma2/max
SolidCompression=yes
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
ShowLanguageDialog=no

[Languages]
Name: "vietnamese"; MessagesFile: "compiler:Default.isl"

[Messages]
SetupAppTitle=Cài đặt {#MyAppName}
SetupWindowTitle=Trình cài đặt {#MyAppName} {#MyAppVersion}
UninstallAppTitle=Gỡ cài đặt {#MyAppName}
UninstallAppFullTitle=Gỡ cài đặt {#MyAppName}
ButtonBack=< Quay lại
ButtonNext=Tiếp tục >
ButtonInstall=Cài đặt
ButtonCancel=Hủy bỏ
ButtonFinish=Hoàn tất
ButtonBrowse=Chọn thư mục...
ButtonYes=Có
ButtonNo=Không
ButtonOK=Đồng ý
ClickNext=Nhấn Tiếp tục để bắt đầu, hoặc Hủy bỏ để thoát trình cài đặt.
ExitSetupTitle=Thoát trình cài đặt
ExitSetupMessage=Quá trình cài đặt chưa hoàn tất. Thầy/cô có chắc chắn muốn thoát ngay bây giờ không?
WelcomeLabel1=Chào mừng đến với trình cài đặt {#MyAppName}
WelcomeLabel2=Trình hướng dẫn sẽ cài đặt {#MyAppName} phiên bản {#MyAppVersion} lên máy tính của thầy/cô.%n%nỨng dụng bảng dạy học thông minh không chạm, hình học không gian 3D và trợ lý giọng nói tiếng Việt sẵn sàng phục vụ tiết học chỉ sau vài cú nhấp chuột.
WizardSelectDir=Chọn thư mục cài đặt
SelectDirDesc=Thầy/cô muốn cài đặt {#MyAppName} vào đâu?
SelectDirLabel3=Trình cài đặt sẽ sao chép {#MyAppName} vào thư mục dưới đây.
SelectDirBrowseLabel=Nhấn Tiếp tục để dùng thư mục mặc định, hoặc chọn thư mục khác.
DiskSpaceGBLabel=Cần tối thiểu [gb] GB dung lượng ổ đĩa trống.
DiskSpaceMBLabel=Cần tối thiểu [mb] MB dung lượng ổ đĩa trống.
WizardSelectTasks=Tùy chọn biểu tượng nhanh
SelectTasksDesc=Chọn biểu tượng giúp thầy/cô mở ứng dụng nhanh trước giờ lên lớp.
SelectTasksLabel2=Đánh dấu các tùy chọn mong muốn rồi nhấn Tiếp tục:
WizardReady=Sẵn sàng cài đặt
ReadyDesc=Trình cài đặt đã sẵn sàng đưa {#MyAppName} lên máy tính của thầy/cô.
ReadyLabel1=Nhấn Cài đặt để bắt đầu, hoặc nhấn Quay lại nếu muốn thay đổi thư mục cài đặt.
ReadyLabel2a=Nhấn Cài đặt để tiếp tục.
ReadyLabel2b=Nhấn Cài đặt để bắt đầu quá trình cài đặt.
ReadyMemoDir=Thư mục cài đặt:
ReadyMemoTasks=Tùy chọn bổ sung:
WizardInstalling=Đang cài đặt {#MyAppName}
InstallingLabel=Xin vui lòng đợi trong giây lát trong khi trình cài đặt hoàn thiện {#MyAppName} trên máy tính...
FinishedHeadingLabel=Hoàn tất cài đặt {#MyAppName}
FinishedLabelNoIcons={#MyAppName} đã được cài đặt thành công trên máy tính của thầy/cô.
FinishedLabel={#MyAppName} đã được cài đặt thành công. Thầy/cô có thể mở ứng dụng từ biểu tượng ngoài màn hình nền hoặc nhấn Hoàn tất để khởi chạy ngay.
ClickFinish=Nhấn Hoàn tất để đóng trình cài đặt.
StatusExtractFiles=Đang giải nén tệp ứng dụng...
StatusCreateIcons=Đang tạo biểu tượng trên Màn hình nền và Start Menu...
StatusRunProgram=Đang hoàn tất thiết lập...
StatusUninstalling=Đang gỡ cài đặt %1...
ConfirmUninstall=Thầy/cô có chắc chắn muốn gỡ cài đặt hoàn toàn %1 và các tệp đi kèm không?
UninstallStatusLabel=Xin vui lòng đợi trong khi %1 được gỡ bỏ sạch khỏi máy tính...
UninstalledAll=%1 đã được gỡ cài đặt hoàn toàn khỏi máy tính.
UninstalledMost=Đã hoàn tất gỡ cài đặt %1. Một số tệp cá nhân vẫn được giữ lại.
SetupAborted=Quá trình cài đặt đã dừng lại.%n%nThầy/cô vui lòng kiểm tra lại và thử cài đặt lại sau.

[CustomMessages]
CreateDesktopIcon=Tạo biểu tượng trên Màn hình nền (Desktop)
AdditionalIcons=Biểu tượng truy cập nhanh:
LaunchProgram=Mở %1 ngay
LaunchAppNow=Mở ứng dụng ngay
UninstallProgram=Gỡ cài đặt %1

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"

[Files]
Source: "..\dist\AirTeachAI\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "..\assets\icons\airteach.ico"; DestDir: "{app}\assets\icons"; Flags: ignoreversion
Source: "..\assets\icons\airteach_256.png"; DestDir: "{app}\assets\icons"; Flags: ignoreversion
Source: "..\assets\icons\airteach_tray.png"; DestDir: "{app}\assets\icons"; Flags: ignoreversion

[Icons]
Name: "{group}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"; WorkingDir: "{app}"; IconFilename: "{app}\assets\icons\airteach.ico"
Name: "{group}\{cm:UninstallProgram,{#MyAppName}}"; Filename: "{uninstallexe}"; IconFilename: "{app}\assets\icons\airteach.ico"
Name: "{autodesktop}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"; WorkingDir: "{app}"; Tasks: desktopicon; IconFilename: "{app}\assets\icons\airteach.ico"

[Run]
Filename: "{app}\{#MyAppExeName}"; WorkingDir: "{app}"; Description: "Mở {#MyAppName} ngay"; Flags: nowait postinstall skipifsilent

[UninstallDelete]
Type: filesandordirs; Name: "{app}\__pycache__"
Type: filesandordirs; Name: "{app}\_internal\__pycache__"
Type: filesandordirs; Name: "{app}\src\__pycache__"
Type: filesandordirs; Name: "{app}\cv_engine\__pycache__"
Type: filesandordirs; Name: "{app}\_internal\src\__pycache__"
Type: filesandordirs; Name: "{app}\_internal\cv_engine\__pycache__"
Type: files; Name: "{app}\*.log"
Type: files; Name: "{app}\*.tmp"
Type: files; Name: "{app}\*.pyc"
Type: files; Name: "{app}\_internal\*.log"
Type: files; Name: "{app}\_internal\*.tmp"
Type: files; Name: "{app}\_internal\*.pyc"
