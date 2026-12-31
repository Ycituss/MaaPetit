#![forbid(unsafe_code)]

use super::*;

/// 核心退出收尾（无 Tauri 依赖）：清理 Agent 子进程并关闭鼠标守护。
/// 遥测由宿主释放各自的服务和单实例锁后再收尾。
///
/// 各子步骤均幂等，可安全在无头守护进程退出或桌面壳退出/重启中重复调用。
pub fn cleanup_core_before_exit(obsyc_state: Option<&ObsycState>) {
    if let Some(state) = obsyc_state {
        state.cleanup_all_agent_children();
    }
    #[cfg(windows)]
    obsyc_platform::shutdown_mouse_guard();
}
