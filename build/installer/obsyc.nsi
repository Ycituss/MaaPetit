Unicode true
!include "MUI2.nsh"
!include "LogicLib.nsh"
!include "FileFunc.nsh"

Name "Obsyc"
OutFile "${OUTPUT_FILE}"
InstallDir "$LOCALAPPDATA\Programs\Obsyc"
InstallDirRegKey HKCU "Software\Obsyc" "InstallDir"
RequestExecutionLevel user
SetCompressor /SOLID lzma
!define UNINSTALL_KEY "Software\Microsoft\Windows\CurrentVersion\Uninstall\Obsyc"
!ifndef APP_PROJECT
  !define APP_PROJECT "Obsyc"
!endif
!ifndef RUN_REG_KEY
  !define RUN_REG_KEY "Software\Microsoft\Windows\CurrentVersion\Run"
!endif
!ifndef UPGRADE_STASH_PREFIX
  !define UPGRADE_STASH_PREFIX ".obsyc-upgrade-old"
!endif
!define MUI_ICON "${APP_ICON}"
!define MUI_UNICON "${APP_ICON}"
!define MUI_ABORTWARNING
!define MUI_COMPONENTSPAGE_NODESC
!define MUI_FINISHPAGE_RUN "$INSTDIR\Obsyc.exe"
!insertmacro MUI_PAGE_WELCOME
!insertmacro MUI_PAGE_COMPONENTS
; The built-in page rejects A:/ before .onVerifyInstDir. Read its raw edit on
; leave, normalize it, then retain both our policy and NSIS's disk-space check.
!define MUI_DIRECTORYPAGE_VERIFYONLEAVE
!define MUI_PAGE_CUSTOMFUNCTION_LEAVE DirectoryLeave
!insertmacro MUI_PAGE_DIRECTORY
!insertmacro MUI_PAGE_INSTFILES
!insertmacro MUI_PAGE_FINISH
!insertmacro MUI_UNPAGE_CONFIRM
!insertmacro MUI_UNPAGE_INSTFILES
!insertmacro MUI_LANGUAGE "SimpChinese"
!insertmacro MUI_LANGUAGE "English"

LangString Core ${LANG_SIMPCHINESE} "Obsyc 程序文件（必需）"
LangString Core ${LANG_ENGLISH} "Obsyc application (required)"
LangString StartMenu ${LANG_SIMPCHINESE} "开始菜单快捷方式"
LangString StartMenu ${LANG_ENGLISH} "Start menu shortcut"
LangString Desktop ${LANG_SIMPCHINESE} "桌面快捷方式"
LangString Desktop ${LANG_ENGLISH} "Desktop shortcut"
LangString Running ${LANG_SIMPCHINESE} "Obsyc、obsycd 或内置 Python 正在运行。请先关闭程序，再继续安装或卸载。"
LangString Running ${LANG_ENGLISH} "Obsyc, obsycd or the embedded Python runtime is running. Close it before installing or uninstalling."
LangString InvalidPath ${LANG_SIMPCHINESE} "请选择独立的用户可写目录。不能使用磁盘根目录、系统临时目录或 Program Files。"
LangString InvalidPath ${LANG_ENGLISH} "Choose a separate writable user folder, outside drive roots, Temp and Program Files."
LangString KeepData ${LANG_SIMPCHINESE} "是否同时删除本目录中的配置、缓存、日志、诊断导出包，以及当前 Windows 账户下 Obsyc 共享的系统凭据与配置加密主密钥？删除主密钥后，其他副本及历史备份中的加密字段可能无法恢复。选择“否”保留用户数据和凭据（推荐）。"
LangString KeepData ${LANG_ENGLISH} "Also delete configuration, cache, logs, debug exports, and shared Obsyc credentials & config master key in this Windows account? Removing the master key may lock encrypted fields in other copies and older backups. Choose No to keep data and credentials (recommended)."
LangString CleanupWarning ${LANG_SIMPCHINESE} "未能自动完成部分自启动计划任务或凭据清理（例如取消了管理员权限确认，或主程序已缺失）。卸载将继续进行；如需彻底清理，请参阅文档中的卸载 FAQ。"
LangString CleanupWarning ${LANG_ENGLISH} "Some scheduled autostart tasks or credentials could not be cleaned automatically (for example, elevation was cancelled or Obsyc.exe was missing). Uninstall will continue; see the uninstall FAQ for manual cleanup steps."
LangString InstallFailed ${LANG_SIMPCHINESE} "无法写入目标目录中的程序文件（磁盘空间不足、文件被占用或缺少写入权限）。请检查后重试。"
LangString InstallFailed ${LANG_ENGLISH} "Could not write application files to the target folder (disk full, file in use, or write permission denied). Please check and try again."
LangString UpgradeRestored ${LANG_SIMPCHINESE} "无法替换目标目录中的旧版程序文件（文件可能被占用或缺少写入权限）。原安装已自动恢复，请关闭相关程序后重试。"
LangString UpgradeRestored ${LANG_ENGLISH} "Could not replace existing application files in the target folder (a file may be in use or write permission was denied). The previous installation was restored; close any program using that folder and try again."
LangString UpgradeRestorePartial ${LANG_SIMPCHINESE} "升级写入失败，且部分旧版文件未能自动恢复，备份保留在以下文件夹中。请关闭占用程序后重新运行安装程序："
LangString UpgradeRestorePartial ${LANG_ENGLISH} "Upgrade failed and some previous files could not be restored automatically; backups remain in the folder below. Close any program using that folder and run the installer again:"
LangString UpgradeCleanupPartial ${LANG_SIMPCHINESE} "升级写入失败，旧版程序文件已恢复，但部分未能清理的新版文件仍留在目标目录中。请关闭占用程序后重新运行安装程序。"
LangString UpgradeCleanupPartial ${LANG_ENGLISH} "Upgrade failed. Previous application files were restored, but some newly written files could not be removed from the target folder. Close any program using that folder and run the installer again."

; Unlike NSIS GetFullPathName, the Win32 API accepts directories not yet on disk.
; Stack input/output; all registers and the incoming error flag are preserved.
!macro DefineNormalizePath PREFIX
Function ${PREFIX}NormalizePath
  Exch $0
  Push $1
  Push $2
  Push $3
  Push $4
  StrCpy $4 0
  ${If} ${Errors}
    StrCpy $4 1
  ${EndIf}
  System::Call 'kernel32::GetFullPathNameW(w r0, i ${NSIS_MAX_STRLEN}, w .r2, p 0) i.r1'
  ${If} $1 > 0
  ${AndIf} $1 < ${NSIS_MAX_STRLEN}
    StrCpy $0 $2
    ${Do}
      StrLen $1 $0
      ${If} $1 <= 3
        ${ExitDo}
      ${EndIf}
      StrCpy $3 $0 1 -1
      ${If} $3 != "\"
        ${ExitDo}
      ${EndIf}
      IntOp $1 $1 - 1
      StrCpy $0 $0 $1
    ${Loop}
  ${Else}
    StrCpy $0 ""
  ${EndIf}
  ${If} $4 = 1
    SetErrors
  ${Else}
    ClearErrors
  ${EndIf}
  Pop $4
  Pop $3
  Pop $2
  Pop $1
  Exch $0
FunctionEnd
!macroend
!insertmacro DefineNormalizePath ""
!insertmacro DefineNormalizePath "un."

!macro SafeDirectory PREFIX
Function ${PREFIX}VerifyDirectory
  Push $0
  Push $1
  Push $2
  Push $3
  Push $4
  Push $5
  StrCpy $4 "$INSTDIR"
  StrCmp $4 "" invalid
  System::Call 'shlwapi::PathGetDriveNumberW(w r4) i.r2'
  ${If} $2 < 0
    Goto invalid
  ${EndIf}
  StrCpy $2 $4 1 1
  StrCmp $2 ":" 0 invalid
  StrCpy $2 $4 1 2
  ${If} $2 != "\"
  ${AndIf} $2 != "/"
    Goto invalid
  ${EndIf}
  Push $4
  Call ${PREFIX}NormalizePath
  Pop $0
  !if "${PREFIX}" == "un."
    ${un.GetRoot} "$0" $1
  !else
    ${GetRoot} "$0" $1
  !endif
  StrCmp $0 "" invalid
  StrCmp $0 "$1\" invalid
  StrCmp $0 "$1" invalid
  StrCpy $2 $0 2
  StrCmp $2 "\\" invalid
  !insertmacro RejectTree "${PREFIX}" "$TEMP"
  !insertmacro RejectTree "${PREFIX}" "$PROGRAMFILES"
  !insertmacro RejectTree "${PREFIX}" "$PROGRAMFILES64"
  !insertmacro RejectTree "${PREFIX}" "$WINDIR"
  Pop $5
  Pop $4
  Pop $3
  Pop $2
  Pop $1
  Pop $0
  ClearErrors
  Return
invalid:
  Pop $5
  Pop $4
  Pop $3
  Pop $2
  Pop $1
  Pop $0
  SetErrors
FunctionEnd
!macroend
; $0 is the normalized candidate, $2 a normalized protected tree.
!macro RejectNormalizedTree
  ${If} $2 != ""
    StrCmp $0 $2 invalid
    StrCpy $3 "$2\"
    StrLen $5 $3
    StrCpy $5 $0 $5
    StrCmp $5 $3 invalid
  ${EndIf}
!macroend
!macro RejectTree PREFIX DIR
  Push "${DIR}"
  Call ${PREFIX}NormalizePath
  Pop $2
  !insertmacro RejectNormalizedTree
  ${If} $2 != ""
    ; Test both aliases, since an existing parent can have an 8.3 spelling.
    StrCpy $4 $2
    System::Call 'kernel32::GetLongPathNameW(w r4, w .r2, i ${NSIS_MAX_STRLEN}) i.r3'
    ${If} $3 > 0
    ${AndIf} $3 < ${NSIS_MAX_STRLEN}
      Push $2
      Call ${PREFIX}NormalizePath
      Pop $2
      !insertmacro RejectNormalizedTree
    ${EndIf}
    System::Call 'kernel32::GetShortPathNameW(w r4, w .r2, i ${NSIS_MAX_STRLEN}) i.r3'
    ${If} $3 > 0
    ${AndIf} $3 < ${NSIS_MAX_STRLEN}
      Push $2
      Call ${PREFIX}NormalizePath
      Pop $2
      !insertmacro RejectNormalizedTree
    ${EndIf}
  ${EndIf}
!macroend
!insertmacro SafeDirectory ""
!insertmacro SafeDirectory "un."

; Accept raw input only before it reaches the special $INSTDIR variable: NSIS
; strips '/' when that variable is expanded. Both entry points use this setter.
!macro DefineInstallDirectoryInput
Function SetInstallDirectory
  Exch $0
  Push $1
  Push $2
  System::Call 'shlwapi::PathGetDriveNumberW(w r0) i.r1'
  ${If} $1 < 0
    Goto invalid_input
  ${EndIf}
  StrCpy $1 $0 1 1
  StrCmp $1 ":" 0 invalid_input
  StrCpy $1 $0 1 2
  ${If} $1 != "\"
  ${AndIf} $1 != "/"
    Goto invalid_input
  ${EndIf}
  Push $0
  Call NormalizePath
  Pop $0
  StrCmp $0 "" invalid_input
  StrCpy $INSTDIR $0
  ; Do not accept a target changed by NSIS's remaining filename filtering.
  StrCmp $INSTDIR $0 0 invalid_input
  Call VerifyDirectory
  Goto input_done
invalid_input:
  SetErrors
input_done:
  Pop $2
  Pop $1
  Pop $0
FunctionEnd

Function InitInstallDirectory
  Push $0
  Push $1
  Push $2
  Push $3
  ; $CMDLINE no longer contains /D=. Windows retains the original command line.
  System::Call 'kernel32::GetCommandLineW() p.r0'
  System::Call 'kernel32::lstrlenW(p r0) i.r1'
  ${If} $1 >= ${NSIS_MAX_STRLEN}
    SetErrors
    Goto command_done
  ${EndIf}
  System::Call '*$0(&w${NSIS_MAX_STRLEN}.r0)'
  StrCpy $2 0
  ; Skip the executable, then whole space-delimited or quoted arguments. Like
  ; NSIS, /D= is case-sensitive, unquoted and consumes the rest (including spaces).
skip_argument:
  StrCpy $1 " "
  StrCpy $3 $0 1 $2
  ${If} $3 == '$\"'
    StrCpy $1 '$\"'
    IntOp $2 $2 + 1
  ${EndIf}
skip_character:
  StrCpy $3 $0 1 $2
  StrCmp $3 "" no_directory_argument
  IntOp $2 $2 + 1
  StrCmp $3 $1 next_argument
  Goto skip_character
next_argument:
  StrCpy $3 $0 1 $2
  StrCmp $3 "" no_directory_argument
  ${If} $3 == " "
    IntOp $2 $2 + 1
    Goto next_argument
  ${EndIf}
  StrCpy $3 $0 3 $2
  StrCmp $3 "/D=" directory_argument
  Goto skip_argument
directory_argument:
  IntOp $2 $2 + 3
  StrCpy $0 $0 "" $2
  Push $0
  Call SetInstallDirectory
  Goto command_done
no_directory_argument:
  ClearErrors
command_done:
  Pop $3
  Pop $2
  Pop $1
  Pop $0
FunctionEnd
!macroend
!insertmacro DefineInstallDirectoryInput

Function DirectoryLeave
  Push $0
  Push $1
  ; Read the control itself, not the already filtered $INSTDIR.
  System::Call 'user32::GetWindowTextLengthW(p $mui.DirectoryPage.Directory) i.r1'
  ${If} $1 >= ${NSIS_MAX_STRLEN}
    SetErrors
  ${Else}
    System::Call 'user32::GetWindowTextW(p $mui.DirectoryPage.Directory, w .r0, i ${NSIS_MAX_STRLEN})'
    Push $0
    Call SetInstallDirectory
  ${EndIf}
  ${IfNot} ${Errors}
    ; WM_SETTEXT also refreshes NSIS's path/disk-space status synchronously.
    SendMessage $mui.DirectoryPage.Directory ${WM_SETTEXT} 0 "STR:$INSTDIR"
    GetInstDirError $1
    ${If} $1 != 0
      SetErrors
    ${EndIf}
  ${EndIf}
  ${If} ${Errors}
    MessageBox MB_OK|MB_ICONSTOP "$(InvalidPath)"
    Pop $1
    Pop $0
    Abort
  ${EndIf}
  Pop $1
  Pop $0
FunctionEnd

; NSIS 3's Unicode System plugin is 32-bit, PROCESSENTRY32W is 556 bytes.
; The uninstall manifest is a static file whitelist. Files added by later in-app ZIP/patch
; updates may remain after uninstall; this avoids deleting user files outside the manifest.
; Uses only Windows APIs and the bundled System plugin (no nsProcess dependency).
!macro CheckRunning PREFIX
Function ${PREFIX}CheckRunning
  System::Call 'kernel32::CreateToolhelp32Snapshot(i 2, i 0) p.r0'
  StrCmp $0 -1 blocked
  System::Alloc 556
  Pop $1
  StrCmp $1 0 close_blocked
  System::Call '*$1(i 556)'
  System::Call 'kernel32::Process32FirstW(p r0, p r1) i.r3'
loop:
  StrCmp $3 0 done
  System::Call '*$1(i, i, i.r4)'
  System::Call '*$1(i, i, i, p, i, i, i, i, i, &w260.r2)'
  StrCmp $2 "Obsyc.exe" found
  StrCmp $2 "obsycd.exe" found
  StrCmp $INSTDIR "" next
  StrCmp $2 "python.exe" inspect_python
  StrCmp $2 "pythonw.exe" inspect_python
next:
  System::Call 'kernel32::Process32NextW(p r0, p r1) i.r3'
  Goto loop
inspect_python:
  System::Call 'kernel32::OpenProcess(i 0x1000, i 0, i r4) p.r5'
  StrCmp $5 0 next
  System::Alloc 1040
  Pop $6
  StrCmp $6 0 close_python
  System::Alloc 4
  Pop $7
  StrCmp $7 0 free_python_path
  System::Call '*$7(i 520)'
  System::Call 'kernel32::QueryFullProcessImageNameW(p r5, i 0, p r6, p r7) i.r8'
  StrCmp $8 0 free_python_length
  System::Call '*$6(&w520.r9)'
  Push "$INSTDIR"
  Call ${PREFIX}NormalizePath
  Pop $R0
  StrCmp $R0 "" free_python_length
  StrLen $R2 $R0
  IntOp $R2 $R2 - 1
  StrCpy $R3 $R0 1 $R2
  StrCmp $R3 "\" python_path_normalized
  StrCpy $R0 "$R0\"
python_path_normalized:
  StrLen $R2 $R0
  StrCpy $R3 $9 $R2
  StrCmp $R0 $R3 python_found
free_python_length:
  System::Free $7
free_python_path:
  System::Free $6
close_python:
  System::Call 'kernel32::CloseHandle(p r5)'
  Goto next
python_found:
  System::Free $7
  System::Free $6
  System::Call 'kernel32::CloseHandle(p r5)'
  Goto found
found:
  System::Free $1
close_blocked:
  System::Call 'kernel32::CloseHandle(p r0)'
blocked:
  IfSilent silent_abort
  MessageBox MB_OK|MB_ICONEXCLAMATION "$(Running)"
silent_abort:
  SetErrorLevel 1
  Abort
done:
  System::Free $1
  System::Call 'kernel32::CloseHandle(p r0)'
FunctionEnd
!macroend
!insertmacro CheckRunning ""
!insertmacro CheckRunning "un."

Function .onInit
  SetRegView 64
  SetShellVarContext current
  StrCpy $LANGUAGE ${LANG_ENGLISH}
  System::Call 'kernel32::GetUserDefaultUILanguage() i.r0'
  IntOp $0 $0 & 1023
  ${If} $0 == 4
    StrCpy $LANGUAGE ${LANG_SIMPCHINESE}
  ${EndIf}
  Call InitInstallDirectory
  ${If} ${Errors}
    MessageBox MB_OK|MB_ICONSTOP "$(InvalidPath)" /SD IDOK
    SetErrorLevel 1
    Abort
  ${EndIf}
  Call CheckRunning
FunctionEnd
Function .onVerifyInstDir
  ClearErrors
  Call VerifyDirectory
  IfErrors 0 +2
    Abort
FunctionEnd

Var /GLOBAL UpgradeStashDir
Var /GLOBAL UpgradeStashError
Var /GLOBAL UpgradeInstallPhase
Var /GLOBAL UpgradeRestoreError

; Upgrade stash state contract:
; - $UpgradeStashDir: non-empty path to same-volume stash dir when upgrading an existing install.
; - $UpgradeStashError: 1 if creating the stash dir or stashing any managed entry failed.
; - $UpgradeInstallPhase: 0 during stash phase (do not delete un-stashed old entries),
;                         1 during install phase (clean partial new entries before restoring).
; - $UpgradeRestoreError: 1 if any entry failed to restore during rollback.
Function BeginUpgradeStash
  Push $0
  StrCpy $UpgradeStashDir ""
  StrCpy $UpgradeStashError 0
  StrCpy $UpgradeInstallPhase 0
  StrCpy $UpgradeRestoreError 0
  ${IfNot} ${FileExists} "$INSTDIR\Obsyc.exe"
  ${AndIfNot} ${FileExists} "$INSTDIR\interface.json"
  ${AndIfNot} ${FileExists} "$INSTDIR\obsycd.exe"
  ${AndIfNot} ${FileExists} "$INSTDIR\${UPGRADE_STASH_PREFIX}*"
    Goto stash_done
  ${EndIf}
  ; Release any inherited CWD inside $INSTDIR before moving managed entries.
  SetOutPath "$TEMP"
  ClearErrors
  StrCpy $0 0
stash_probe:
  ${If} $0 == 0
    StrCpy $UpgradeStashDir "$INSTDIR\${UPGRADE_STASH_PREFIX}"
  ${Else}
    StrCpy $UpgradeStashDir "$INSTDIR\${UPGRADE_STASH_PREFIX}-$0"
  ${EndIf}
  ${If} ${FileExists} "$UpgradeStashDir\*.*"
  ${OrIf} ${FileExists} "$UpgradeStashDir"
    IntOp $0 $0 + 1
    ${If} $0 < 100
      Goto stash_probe
    ${EndIf}
    StrCpy $UpgradeStashDir ""
    StrCpy $UpgradeStashError 1
    Goto stash_done
  ${EndIf}
  ClearErrors
  CreateDirectory "$UpgradeStashDir"
  ${If} ${Errors}
  ${OrIfNot} ${FileExists} "$UpgradeStashDir\*.*"
    StrCpy $UpgradeStashDir ""
    StrCpy $UpgradeStashError 1
  ${EndIf}
stash_done:
  Pop $0
FunctionEnd

Function StashManagedEntry
  Exch $0
  ${If} $UpgradeStashDir != ""
  ${AndIf} $UpgradeStashError == 0
  ${AndIf} $0 != ""
    ${If} ${FileExists} "$INSTDIR\$0\*.*"
    ${OrIf} ${FileExists} "$INSTDIR\$0"
      ClearErrors
      Rename "$INSTDIR\$0" "$UpgradeStashDir\$0"
      ${If} ${Errors}
        StrCpy $UpgradeStashError 1
      ${EndIf}
    ${EndIf}
  ${EndIf}
  Pop $0
FunctionEnd

Function RestoreManagedEntry
  Exch $0
  Push $1
  ${If} $UpgradeStashDir != ""
  ${AndIf} $0 != ""
    StrCpy $1 0
    ${If} ${FileExists} "$UpgradeStashDir\$0\*.*"
    ${OrIf} ${FileExists} "$UpgradeStashDir\$0"
      StrCpy $1 1
    ${EndIf}
    ; During install phase, remove any partially written new entry even if it did not exist in the old install.
    ${If} $UpgradeInstallPhase == 1
    ${OrIf} $1 == 1
      ${If} ${FileExists} "$INSTDIR\$0\*.*"
        ClearErrors
        RMDir /r "$INSTDIR\$0"
        ${If} ${Errors}
          StrCpy $UpgradeRestoreError 1
        ${EndIf}
      ${ElseIf} ${FileExists} "$INSTDIR\$0"
        ClearErrors
        Delete "$INSTDIR\$0"
        ${If} ${Errors}
          StrCpy $UpgradeRestoreError 1
        ${EndIf}
      ${EndIf}
    ${EndIf}
    ${If} $1 == 1
      ClearErrors
      Rename "$UpgradeStashDir\$0" "$INSTDIR\$0"
      ${If} ${Errors}
        StrCpy $UpgradeRestoreError 1
      ${EndIf}
    ${EndIf}
  ${EndIf}
  Pop $1
  Pop $0
FunctionEnd

; Idempotent rollback: invoked from SEC_CORE error path and .onInstFailed (e.g. mid-stream WriteFile/cancel abort).
Function RollbackUpgradeStash
  ${If} $UpgradeStashDir != ""
    Push $0
    ; Move process CWD out of $INSTDIR\<subdir> (set by INSTALL_FILES SetOutPath) before RMDir /r.
    SetOutPath "$TEMP"
    ClearErrors
    !include "${RESTORE_MANAGED_ENTRIES}"
    ClearErrors
    RMDir "$UpgradeStashDir"
    ${If} ${Errors}
      StrCpy $UpgradeRestoreError 1
    ${EndIf}
    StrCpy $0 "$UpgradeStashDir"
    ClearErrors
    StrCpy $UpgradeStashDir ""
    ${IfNot} ${Silent}
      ${If} $UpgradeRestoreError == 0
        MessageBox MB_OK|MB_ICONEXCLAMATION "$(UpgradeRestored)"
      ${ElseIf} ${FileExists} "$0\*.*"
        MessageBox MB_OK|MB_ICONSTOP "$(UpgradeRestorePartial)$\r$\n$0"
      ${Else}
        MessageBox MB_OK|MB_ICONEXCLAMATION "$(UpgradeCleanupPartial)"
      ${EndIf}
    ${EndIf}
    Pop $0
  ${EndIf}
FunctionEnd

Function .onInstFailed
  Call RollbackUpgradeStash
FunctionEnd

Function CommitUpgradeStash
  Push $0
  Push $1
  SetOutPath "$TEMP"
  ${If} $UpgradeStashDir != ""
    ClearErrors
    RMDir /r "$UpgradeStashDir"
    ClearErrors
    StrCpy $UpgradeStashDir ""
  ${EndIf}
  ; Best-effort cleanup of any leftover stash directories from an earlier failed upgrade.
  ClearErrors
  FindFirst $0 $1 "$INSTDIR\${UPGRADE_STASH_PREFIX}*"
  ${DoWhile} $1 != ""
    ${If} $1 != "."
    ${AndIf} $1 != ".."
    ${AndIf} ${FileExists} "$INSTDIR\$1\*.*"
      ClearErrors
      RMDir /r "$INSTDIR\$1"
    ${EndIf}
    ClearErrors
    FindNext $0 $1
  ${Loop}
  ${If} $0 != ""
    FindClose $0
  ${EndIf}
  ClearErrors
  Pop $1
  Pop $0
FunctionEnd

Section "$(Core)" SEC_CORE
  SectionIn RO
  Call CheckRunning
  ClearErrors
  Call VerifyDirectory
  ${If} ${Errors}
    MessageBox MB_OK|MB_ICONSTOP "$(InvalidPath)" /SD IDOK
    SetErrorLevel 1
    Abort
  ${EndIf}
  Call BeginUpgradeStash
  ${If} $UpgradeStashError != 0
    Goto upgrade_rollback_abort
  ${EndIf}
  ${If} $UpgradeStashDir != ""
    !include "${STASH_MANAGED_ENTRIES}"
    ${If} $UpgradeStashError != 0
      Goto upgrade_rollback_abort
    ${EndIf}
  ${EndIf}
  ; Generated from a clean stage; never installs config/cache/logs/debug/debug_exports/assets/exports/screenshots.
  ; SetOverwrite try avoids NSIS's interactive Abort/Retry/Ignore dialog so file-open errors flow into rollback.
  StrCpy $UpgradeInstallPhase 1
  ClearErrors
  SetOverwrite try
  !include "${INSTALL_FILES}"
  SetOverwrite on
  ${If} ${Errors}
    Goto upgrade_rollback_abort
  ${EndIf}
  Call CommitUpgradeStash
  Goto core_files_ready
upgrade_rollback_abort:
  ${If} $UpgradeStashDir != ""
    Call RollbackUpgradeStash
  ${Else}
    ${IfNot} ${Silent}
      MessageBox MB_OK|MB_ICONSTOP "$(InstallFailed)"
    ${EndIf}
  ${EndIf}
  SetErrorLevel 1
  Abort
core_files_ready:
  SetOutPath "$INSTDIR"
  WriteUninstaller "$INSTDIR\Uninstall.exe"
  WriteRegStr HKCU "Software\Obsyc" "InstallDir" "$INSTDIR"
  WriteRegStr HKCU "${UNINSTALL_KEY}" "DisplayName" "Obsyc"
  WriteRegStr HKCU "${UNINSTALL_KEY}" "DisplayVersion" "${APP_VERSION}"
  WriteRegStr HKCU "${UNINSTALL_KEY}" "Publisher" "Obsyc contributors"
  WriteRegStr HKCU "${UNINSTALL_KEY}" "DisplayIcon" "$INSTDIR\Obsyc.exe"
  WriteRegStr HKCU "${UNINSTALL_KEY}" "UninstallString" '$\"$INSTDIR\Uninstall.exe$\"'
  WriteRegStr HKCU "${UNINSTALL_KEY}" "QuietUninstallString" '$\"$INSTDIR\Uninstall.exe$\" /S'
  WriteRegStr HKCU "${UNINSTALL_KEY}" "InstallLocation" "$INSTDIR"
  WriteRegDWORD HKCU "${UNINSTALL_KEY}" "EstimatedSize" ${APP_SIZE_KIB}
  WriteRegDWORD HKCU "${UNINSTALL_KEY}" "NoModify" 1
  WriteRegDWORD HKCU "${UNINSTALL_KEY}" "NoRepair" 1
SectionEnd
Section "$(StartMenu)" SEC_START
  CreateDirectory "$SMPROGRAMS\Obsyc"
  CreateShortcut "$SMPROGRAMS\Obsyc\Obsyc.lnk" "$INSTDIR\Obsyc.exe"
SectionEnd
Section /o "$(Desktop)" SEC_DESKTOP
  CreateShortcut "$DESKTOP\Obsyc.lnk" "$INSTDIR\Obsyc.exe"
SectionEnd

Function un.CleanLegacyRunKeys
  Push $0
  Push $1
  Push $2
  Push $3
  Push $4
  Push $5
  StrCpy $5 0
  ${If} ${Errors}
    StrCpy $5 1
  ${EndIf}
  ${If} $R6 != ""
    StrCpy $0 "$R6\Obsyc.exe"
    StrCpy $1 "mxu"
  clean_run_loop:
    ClearErrors
    ReadRegStr $2 HKCU "${RUN_REG_KEY}" "$1"
    ${IfNot} ${Errors}
    ${AndIf} $2 != ""
      StrCpy $3 $2 1 0
      ${If} $3 == '$\"'
        StrCpy $4 1
      find_closing_quote:
        StrCpy $3 $2 1 $4
        ${If} $3 == ""
          Goto clean_run_next
        ${EndIf}
        ${If} $3 != '$\"'
          IntOp $4 $4 + 1
          Goto find_closing_quote
        ${EndIf}
        IntOp $4 $4 - 1
        ${If} $4 > 0
          StrCpy $3 $2 $4 1
          Push $3
          Call un.NormalizePath
          Pop $3
          ${If} $3 != ""
          ${AndIf} $3 == $0
            DeleteRegValue HKCU "${RUN_REG_KEY}" "$1"
          ${EndIf}
        ${EndIf}
      ${Else}
        StrLen $4 $0
        StrCpy $3 $2 $4 0
        ${If} $3 == $0
          StrCpy $3 $2 1 $4
          ${If} $3 == ""
          ${OrIf} $3 == " "
          ${OrIf} $3 == "$\t"
            DeleteRegValue HKCU "${RUN_REG_KEY}" "$1"
          ${EndIf}
        ${EndIf}
      ${EndIf}
    ${EndIf}
  clean_run_next:
    ${If} $1 S== "mxu"
      StrCpy $1 "MXU"
      Goto clean_run_loop
    ${EndIf}
  ${EndIf}
  ${If} $5 = 1
    SetErrors
  ${Else}
    ClearErrors
  ${EndIf}
  Pop $5
  Pop $4
  Pop $3
  Pop $2
  Pop $1
  Pop $0
FunctionEnd

Function un.onInit
  SetRegView 64
  SetShellVarContext current
  Call un.CheckRunning
  ClearErrors
  Call un.VerifyDirectory
  IfErrors 0 +3
    SetErrorLevel 1
    Abort
FunctionEnd
Section "Uninstall"
  ; 1. Re-check running processes to close TOCTOU window after confirm page.
  Call un.CheckRunning
  ; 2. Normalize $INSTDIR into $R6.
  Push "$INSTDIR"
  Call un.NormalizePath
  Pop $R6
  ; 3. Initialize state flags and ask whether to remove user data.
  StrCpy $R8 1
  StrCpy $R5 0
  ${IfNot} ${Silent}
    MessageBox MB_YESNO|MB_ICONQUESTION|MB_DEFBUTTON2 "$(KeepData)" /SD IDNO IDNO keep_data_choice_done
    StrCpy $R8 0
  keep_data_choice_done:
  ${EndIf}
  ; 4. Credential cleanup guard: only the registered primary installation may clear shared OS credentials.
  ; ReadRegStr leaves the destination register untouched when the value is missing,
  ; so clear it and check the error flag before normalizing (NormalizePath of an
  ; empty string would resolve to the current directory, not to nothing).
  StrCpy $R7 0
  ${If} $R6 != ""
    StrCpy $0 ""
    ClearErrors
    ReadRegStr $0 HKCU "${UNINSTALL_KEY}" "InstallLocation"
    ${IfNot} ${Errors}
    ${AndIf} $0 != ""
      Push $0
      Call un.NormalizePath
      Pop $0
      ${If} $0 != ""
      ${AndIf} $0 == $R6
        StrCpy $R7 1
      ${EndIf}
    ${EndIf}
  ${EndIf}
  ; 5. Run maintenance cleanup before deleting Obsyc.exe and manifest files.
  ${If} $R6 != ""
    IfFileExists "$INSTDIR\Obsyc.exe" 0 missing_main_exe
      StrCpy $0 1
      ClearErrors
      ${If} ${Silent}
        ExecWait '"$INSTDIR\Obsyc.exe" --uninstall-cleanup --install-dir "$R6" --project "${APP_PROJECT}" --no-elevation' $0
      ${ElseIf} $R8 == 0
      ${AndIf} $R7 == 1
        ExecWait '"$INSTDIR\Obsyc.exe" --uninstall-cleanup --install-dir "$R6" --project "${APP_PROJECT}" --clear-credentials' $0
      ${Else}
        ExecWait '"$INSTDIR\Obsyc.exe" --uninstall-cleanup --install-dir "$R6" --project "${APP_PROJECT}"' $0
      ${EndIf}
      ${If} ${Errors}
      ${OrIf} $0 != 0
        StrCpy $R5 1
        ClearErrors
      ${EndIf}
      Goto cleanup_helper_done
    missing_main_exe:
      StrCpy $R5 1
    cleanup_helper_done:
    ${If} $R5 == 1
      Call un.CleanLegacyRunKeys
      ${IfNot} ${Silent}
        MessageBox MB_OK|MB_ICONEXCLAMATION "$(CleanupWarning)"
      ${EndIf}
    ${EndIf}
  ${EndIf}
  ; 6. Delete only the installed runtime manifest, not arbitrary user files.
  !include "${UNINSTALL_FILES}"
  Delete "$SMPROGRAMS\Obsyc\Obsyc.lnk"
  RMDir "$SMPROGRAMS\Obsyc"
  Delete "$DESKTOP\Obsyc.lnk"
  Delete "$INSTDIR\Uninstall.exe"
  ; 7. Delete runtime data directories only when user opted in interactively.
  IfSilent keep_data
  StrCmp $R8 1 keep_data
  RMDir /r "$INSTDIR\config"
  RMDir /r "$INSTDIR\cache"
  RMDir /r "$INSTDIR\logs"
  RMDir /r "$INSTDIR\debug"
  RMDir /r "$INSTDIR\debug_exports"
keep_data:
  ; 8. A portable copy must not remove another installation's registry entry.
  ; Same rule as step 4: clear the register and honor the read error before normalizing.
  StrCpy $0 ""
  ClearErrors
  ReadRegStr $0 HKCU "${UNINSTALL_KEY}" "InstallLocation"
  ${IfNot} ${Errors}
  ${AndIf} $0 != ""
    Push $0
    Call un.NormalizePath
    Pop $0
    ${If} $R6 != ""
    ${AndIf} $0 != ""
    ${AndIf} $0 == $R6
      DeleteRegKey HKCU "${UNINSTALL_KEY}"
    ${EndIf}
  ${EndIf}
  StrCpy $0 ""
  ClearErrors
  ReadRegStr $0 HKCU "Software\Obsyc" "InstallDir"
  ${IfNot} ${Errors}
  ${AndIf} $0 != ""
    Push $0
    Call un.NormalizePath
    Pop $0
    ${If} $R6 != ""
    ${AndIf} $0 != ""
    ${AndIf} $0 == $R6
      DeleteRegKey HKCU "Software\Obsyc"
    ${EndIf}
  ${EndIf}
  RMDir "$INSTDIR"
SectionEnd
