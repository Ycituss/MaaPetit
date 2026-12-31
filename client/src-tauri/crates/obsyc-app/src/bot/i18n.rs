//! Fixed Bot command reply text, following the application language setting.
//!
//! Command names are accepted in every supported language (see `command.rs`),
//! while menu/status/start/stop/error text is selected here.

use obsyc_config::AppConfigState;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Lang {
    ZhCn,
    ZhTw,
    En,
    Ja,
    Ko,
    Vi,
}

impl Lang {
    /// Resolve the configured UI language. `system` uses the OS locale; unknown
    /// languages fall back to English like the interface does.
    pub fn from_config(config: &AppConfigState) -> Self {
        let snapshot = config.snapshot();
        let preference = snapshot.value["settings"]["language"]
            .as_str()
            .unwrap_or("system");
        Self::from_preference(preference)
    }

    pub fn from_preference(preference: &str) -> Self {
        match preference.trim() {
            "" | "system" => Self::from_locale(&sys_locale::get_locale().unwrap_or_default()),
            other => Self::from_locale(other),
        }
    }

    pub fn from_locale(locale: &str) -> Self {
        let lower = locale.to_ascii_lowercase();
        let mut parts = lower.split(['-', '_']);
        match parts.next().unwrap_or("") {
            "zh" if parts.any(|part| matches!(part, "tw" | "hant" | "hk" | "mo")) => Self::ZhTw,
            "zh" => Self::ZhCn,
            "ja" => Self::Ja,
            "ko" => Self::Ko,
            "vi" => Self::Vi,
            _ => Self::En,
        }
    }

    fn pick(
        self,
        zh_cn: &'static str,
        zh_tw: &'static str,
        en: &'static str,
        ja: &'static str,
        ko: &'static str,
        vi: &'static str,
    ) -> &'static str {
        match self {
            Self::ZhCn => zh_cn,
            Self::ZhTw => zh_tw,
            Self::En => en,
            Self::Ja => ja,
            Self::Ko => ko,
            Self::Vi => vi,
        }
    }

    pub fn menu_header(self) -> &'static str {
        self.pick(
            "Obsyc 指令：",
            "Obsyc 指令：",
            "Obsyc commands:",
            "Obsyc コマンド：",
            "Obsyc 명령:",
            "Lệnh Obsyc:",
        )
    }

    pub fn cmd_menu(self) -> &'static str {
        self.pick(
            "/菜单",
            "/選單",
            "/menu",
            "/メニュー",
            "/메뉴",
            "/menu",
        )
    }

    pub fn cmd_status(self) -> &'static str {
        self.pick(
            "/状态",
            "/狀態",
            "/status",
            "/ステータス",
            "/상태",
            "/status",
        )
    }

    pub fn cmd_start_example(self) -> &'static str {
        self.pick(
            "/开始自动流 1",
            "/開始自動流 1",
            "/start 1",
            "/開始 1",
            "/시작 1",
            "/start 1",
        )
    }

    pub fn cmd_stop(self) -> &'static str {
        self.pick(
            "/停止自动流",
            "/停止自動流",
            "/stop",
            "/終了",
            "/중지",
            "/stop",
        )
    }

    pub fn cmd_progress(self) -> &'static str {
        self.pick(
            "/钓鱼进度",
            "/釣魚進度",
            "/fish",
            "/釣り進捗",
            "/낚시",
            "/fish",
        )
    }

    pub fn cmd_summary(self) -> &'static str {
        self.pick(
            "/钓鱼小结",
            "/釣魚小結",
            "/summary",
            "/釣り小結",
            "/요약",
            "/summary",
        )
    }

    pub fn desc_menu(self) -> &'static str {
        self.pick(
            "显示本菜单",
            "顯示本選單",
            "Show this menu",
            "このメニューを表示",
            "이 메뉴 표시",
            "Hiển thị menu này",
        )
    }

    pub fn desc_status(self) -> &'static str {
        self.pick(
            "自动流运行状态",
            "自動流執行狀態",
            "Auto-flow running status",
            "自動フローの実行状態",
            "자동 흐름 실행 상태",
            "Trạng thái luồng tự động",
        )
    }

    pub fn desc_start(self) -> &'static str {
        self.pick(
            "启动（省略编号则启动当前自动流）",
            "啟動（省略編號則啟動目前自動流）",
            "Start (omit the number to start the current flow)",
            "起動（番号を省略すると現在の自動フローを起動）",
            "시작(번호를 생략하면 현재 자동 흐름 시작)",
            "Bắt đầu (bỏ số để bắt đầu luồng hiện tại)",
        )
    }

    pub fn desc_stop(self) -> &'static str {
        self.pick("停止", "停止", "Stop", "停止", "중지", "Dừng")
    }

    pub fn desc_progress(self) -> &'static str {
        self.pick(
            "本轮钓鱼进度小结",
            "本輪釣魚進度小結",
            "Current fishing progress",
            "現在の釣り進捗",
            "현재 낚시 진행",
            "Tiến độ câu cá hiện tại",
        )
    }

    pub fn desc_summary(self) -> &'static str {
        self.pick(
            "今日钓鱼小结",
            "今日釣魚小結",
            "Today's fishing summary",
            "本日の釣り小結",
            "오늘의 낚시 요약",
            "Tóm tắt câu cá hôm nay",
        )
    }

    pub fn flows_header(self) -> &'static str {
        self.pick(
            "自动流：",
            "自動流：",
            "Auto flows:",
            "自動フロー：",
            "자동 흐름:",
            "Luồng tự động:",
        )
    }

    pub fn status_header(self) -> &'static str {
        self.pick(
            "Obsyc 状态：",
            "Obsyc 狀態：",
            "Obsyc status:",
            "Obsyc ステータス：",
            "Obsyc 상태:",
            "Trạng thái Obsyc:",
        )
    }

    pub fn status_today_fishing_count(self, count: u64) -> String {
        match self {
            Self::ZhCn => format!("今日钓鱼：{count} 条"),
            Self::ZhTw => format!("今日釣魚：{count} 條"),
            Self::En => format!("Today's fishing: {count}"),
            Self::Ja => format!("本日の釣果：{count} 匹"),
            Self::Ko => format!("오늘의 낚시: {count}마리"),
            Self::Vi => format!("Câu cá hôm nay: {count}"),
        }
    }

    pub fn status_today_fishing_none(self) -> &'static str {
        self.pick(
            "今日钓鱼：暂无记录",
            "今日釣魚：暫無記錄",
            "Today's fishing: no records yet",
            "本日の釣果：記録なし",
            "오늘의 낚시: 기록 없음",
            "Câu cá hôm nay: chưa có bản ghi",
        )
    }

    pub fn status_today_fishing_multiple(self) -> &'static str {
        self.pick(
            "今日钓鱼：存在多个账号，无法确定当前游戏账号",
            "今日釣魚：存在多個帳號，無法確定目前遊戲帳號",
            "Today's fishing: multiple accounts found; active game account unknown",
            "本日の釣果：複数アカウントがあります。現在のゲームアカウントを特定できません",
            "오늘의 낚시: 계정이 여러 개입니다. 현재 게임 계정을 확인할 수 없습니다",
            "Câu cá hôm nay: có nhiều tài khoản, hãy kiểm tra tài khoản hiện tại trong Thống kê",
        )
    }

    pub fn status_today_fishing_unavailable(self) -> &'static str {
        self.pick(
            "今日钓鱼：读取失败",
            "今日釣魚：讀取失敗",
            "Today's fishing: unavailable",
            "本日の釣果：取得失敗",
            "오늘의 낚시: 읽기 실패",
            "Câu cá hôm nay: không đọc được",
        )
    }

    pub fn running(self) -> &'static str {
        self.pick(
            "运行中",
            "執行中",
            "running",
            "実行中",
            "실행 중",
            "đang chạy",
        )
    }

    pub fn idle(self) -> &'static str {
        self.pick("空闲", "閒置", "idle", "待機中", "대기 중", "rảnh")
    }

    pub fn no_instances(self) -> &'static str {
        self.pick(
            "Obsyc 配置里没有实例",
            "Obsyc 設定裡沒有執行個體",
            "No instances in the Obsyc configuration",
            "Obsyc の設定に自動フローがありません",
            "Obsyc 설정에 인스턴스가 없습니다",
            "Không có luồng tự động nào trong cấu hình Obsyc",
        )
    }

    pub fn index_from_one(self, len: usize) -> String {
        match self {
            Self::ZhCn => format!("编号必须从 1 开始（共 {len} 个）"),
            Self::ZhTw => format!("編號必須從 1 開始（共 {len} 個）"),
            Self::En => format!("The number must start at 1 ({len} total)"),
            Self::Ja => format!("番号は 1 から指定してください（全 {len} 件）"),
            Self::Ko => format!("번호는 1부터 시작해야 합니다(총 {len}개)"),
            Self::Vi => format!("Số phải bắt đầu từ 1 (tổng {len})"),
        }
    }

    pub fn index_out_of_range(self, arg: &str, len: usize) -> String {
        match self {
            Self::ZhCn => format!("没有编号 {arg} 的实例（共 {len} 个）"),
            Self::ZhTw => format!("沒有編號 {arg} 的執行個體（共 {len} 個）"),
            Self::En => format!("No instance numbered {arg} ({len} total)"),
            Self::Ja => format!("番号 {arg} の自動フローはありません（全 {len} 件）"),
            Self::Ko => format!("번호 {arg}인 인스턴스가 없습니다(총 {len}개)"),
            Self::Vi => format!("Không có luồng số {arg} (tổng {len})"),
        }
    }

    pub fn instance_not_found(self, arg: &str) -> String {
        match self {
            Self::ZhCn => format!("找不到实例：{arg}"),
            Self::ZhTw => format!("找不到執行個體：{arg}"),
            Self::En => format!("Instance not found: {arg}"),
            Self::Ja => format!("自動フローが見つかりません：{arg}"),
            Self::Ko => format!("인스턴스를 찾을 수 없습니다: {arg}"),
            Self::Vi => format!("Không tìm thấy luồng: {arg}"),
        }
    }

    pub fn instance_ambiguous(self) -> &'static str {
        self.pick(
            "匹配到多个自动流，请发送 /菜单 查看编号，再用编号重试。",
            "找到多個相符的自動流，請傳送 /選單 查看編號，再用編號重試。",
            "Multiple flows match. Send /menu to find the flow number, then retry using that number.",
            "複数の自動フローが該当します。/メニュー で番号を確認し、番号を指定して再試行してください。",
            "일치하는 자동 흐름이 여러 개입니다. /메뉴 명령으로 번호를 확인한 후 번호로 다시 시도하세요.",
            "Có nhiều luồng phù hợp. Gửi /menu để xem số thứ tự rồi thử lại bằng số đó.",
        )
    }

    pub fn already_running(self, name: &str) -> String {
        match self {
            Self::ZhCn => format!("⚠️ {name} 已经在运行了"),
            Self::ZhTw => format!("⚠️ {name} 已經在執行了"),
            Self::En => format!("⚠️ {name} is already running"),
            Self::Ja => format!("⚠️ {name} はすでに実行中です"),
            Self::Ko => format!("⚠️ {name}이(가) 이미 실행 중입니다"),
            Self::Vi => format!("⚠️ {name} đang chạy rồi"),
        }
    }

    pub fn start_permission(self, name: &str) -> String {
        match self {
            Self::ZhCn => {
                format!("⚠️ 启动失败：{name} 需要管理员权限，请以管理员身份运行 Obsyc 后再试。")
            }
            Self::ZhTw => {
                format!("⚠️ 啟動失敗：{name} 需要管理員權限，請以管理員身分執行 Obsyc 後再試。")
            }
            Self::En => format!(
                "⚠️ Start failed: {name} requires administrator privileges. Run Obsyc as administrator and try again."
            ),
            Self::Ja => format!(
                "⚠️ 起動に失敗しました：{name} には管理者権限が必要です。Obsyc を管理者として実行してから再試行してください。"
            ),
            Self::Ko => format!(
                "⚠️ 시작 실패: {name}에는 관리자 권한이 필요합니다. Obsyc을 관리자 권한으로 실행한 후 다시 시도하세요."
            ),
            Self::Vi => format!(
                "⚠️ Không thể bắt đầu: {name} cần quyền quản trị. Hãy chạy Obsyc bằng quyền quản trị rồi thử lại."
            ),
        }
    }

    pub fn read_state_failed(self) -> &'static str {
        self.pick(
            "❌ 读取运行状态失败",
            "❌ 讀取執行狀態失敗",
            "❌ Failed to read running state",
            "❌ 実行状態の取得に失敗しました",
            "❌ 실행 상태를 읽지 못했습니다",
            "❌ Không đọc được trạng thái chạy",
        )
    }

    pub fn instance_not_initialized(self, name: &str) -> String {
        match self {
            Self::ZhCn => format!("❌ 实例未初始化：{name}"),
            Self::ZhTw => format!("❌ 執行個體未初始化：{name}"),
            Self::En => format!("❌ Instance is not initialized: {name}"),
            Self::Ja => format!("❌ 自動フローが初期化されていません：{name}"),
            Self::Ko => format!("❌ 인스턴스가 초기화되지 않았습니다: {name}"),
            Self::Vi => format!("❌ Luồng chưa được khởi tạo: {name}"),
        }
    }

    pub fn not_running(self, name: &str) -> String {
        match self {
            Self::ZhCn => format!("当前没有在运行：{name}"),
            Self::ZhTw => format!("目前沒有在執行：{name}"),
            Self::En => format!("Not running: {name}"),
            Self::Ja => format!("現在実行中ではありません：{name}"),
            Self::Ko => format!("현재 실행 중이 아닙니다: {name}"),
            Self::Vi => format!("Hiện không chạy: {name}"),
        }
    }

    pub fn stop_sent(self, name: &str) -> String {
        match self {
            Self::ZhCn => format!("✅ 已发送停止：{name}"),
            Self::ZhTw => format!("✅ 已傳送停止：{name}"),
            Self::En => format!("✅ Stop requested: {name}"),
            Self::Ja => format!("✅ 停止を送信しました：{name}"),
            Self::Ko => format!("✅ 중지 요청을 보냈습니다: {name}"),
            Self::Vi => format!("✅ Đã gửi yêu cầu dừng: {name}"),
        }
    }

    pub fn stop_failed(self, name: &str) -> String {
        match self {
            Self::ZhCn => format!("❌ 停止失败：{name}"),
            Self::ZhTw => format!("❌ 停止失敗：{name}"),
            Self::En => format!("❌ Failed to stop: {name}"),
            Self::Ja => format!("❌ 停止に失敗しました：{name}"),
            Self::Ko => format!("❌ 중지하지 못했습니다: {name}"),
            Self::Vi => format!("❌ Không thể dừng: {name}"),
        }
    }

    pub fn unknown_command(self) -> &'static str {
        self.pick(
            "未知指令，发 /菜单 看看能用什么。",
            "未知指令，傳 /選單 查看可用指令。",
            "Unknown command. Send /menu to see what is available.",
            "不明なコマンドです。/メニュー で使用可能なコマンドを確認してください。",
            "알 수 없는 명령입니다. /메뉴 로 사용 가능한 명령을 확인하세요.",
            "Lệnh không xác định. Gửi /menu để xem các lệnh khả dụng.",
        )
    }

    pub fn control_disabled(self) -> &'static str {
        match self {
            Self::ZhCn => "远程启停控制未开启\n请在 Obsyc 设置 → 通知设置 中开启「允许 Bot 远程启停」后再试。",
            Self::ZhTw => "遠端啟停控制未開啟\n請在 Obsyc 設定 → 通知設定 中開啟「允許 Bot 遠端啟停」後再試。",
            Self::En => "Remote start/stop control is off\nEnable \"Allow Bot remote start/stop\" in Obsyc Settings → Notifications and try again.",
            Self::Ja => "リモート開始/停止制御は無効です\nObsyc の設定 → 通知設定 で「Bot のリモート開始/停止を許可」を有効にしてから再試行してください。",
            Self::Ko => "원격 시작/중지 제어가 꺼져 있습니다\nObsyc 설정 → 알림 설정에서 「Bot 원격 시작/중지 허용」을 켠 후 다시 시도하세요.",
            Self::Vi => "Điều khiển bắt đầu/dừng từ xa đang tắt\nHãy bật \"Cho phép Bot bắt đầu/dừng từ xa\" trong Obsyc Cài đặt → Thông báo rồi thử lại.",
        }
    }

    pub fn authorization_changed(self) -> &'static str {
        match self {
            Self::ZhCn => "指令授权或绑定已变更，请确认设置后重新发送指令。",
            Self::ZhTw => "指令授權或綁定已變更，請確認設定後重新傳送指令。",
            Self::En | Self::Vi => "Command permissions or account binding changed. Check your settings and send the command again.",
            Self::Ja => "コマンド権限または連携先が変更されました。設定を確認し、もう一度コマンドを送信してください。",
            Self::Ko => "명령 권한 또는 계정 연결이 변경되었습니다. 설정을 확인한 후 명령을 다시 보내세요.",
        }
    }

    pub fn menu_control_disabled_note(self) -> &'static str {
        self.pick(
            "远程启停控制：未开启（可在设置 → 通知设置中开启）",
            "遠端啟停控制：未開啟（可在設定 → 通知設定中開啟）",
            "Remote start/stop: off (enable in Settings → Notifications)",
            "リモート開始/停止：無効（設定 → 通知設定で有効化）",
            "원격 시작/중지: 꺼짐 (설정 → 알림 설정에서 활성화)",
            "Bắt đầu/dừng từ xa: đang tắt (bật trong Cài đặt → Thông báo)",
        )
    }

    pub fn start_ack(self, name: &str) -> String {
        match self {
            Self::ZhCn => format!("✅ 已提交启动请求：{name}"),
            Self::ZhTw => format!("✅ 已提交啟動請求：{name}"),
            Self::En => format!("✅ Start request submitted: {name}"),
            Self::Ja => format!("✅ 起動リクエストを送信しました：{name}"),
            Self::Ko => format!("✅ 시작 요청을 제출했습니다: {name}"),
            Self::Vi => format!("✅ Đã gửi yêu cầu bắt đầu: {name}"),
        }
    }

    pub fn start_started(self, name: &str) -> String {
        match self {
            Self::ZhCn => format!("✅ 自动流已启动：{name}"),
            Self::ZhTw => format!("✅ 自動流已啟動：{name}"),
            Self::En => format!("✅ Auto-flow started: {name}"),
            Self::Ja => format!("✅ 自動フローを起動しました：{name}"),
            Self::Ko => format!("✅ 자동 흐름을 시작했습니다: {name}"),
            Self::Vi => format!("✅ Luồng tự động đã bắt đầu: {name}"),
        }
    }

    pub fn start_cancelled(self, name: &str) -> String {
        match self {
            Self::ZhCn => format!("已取消启动：{name}"),
            Self::ZhTw => format!("已取消啟動：{name}"),
            Self::En => format!("Start cancelled: {name}"),
            Self::Ja => format!("起動をキャンセルしました：{name}"),
            Self::Ko => format!("시작이 취소되었습니다: {name}"),
            Self::Vi => format!("Đã hủy bắt đầu: {name}"),
        }
    }

    pub fn start_failed_preflight(self, name: &str) -> String {
        match self {
            Self::ZhCn => format!("⚠️ 启动失败：{name} 未通过启动前检查，请检查任务配置或游戏环境。"),
            Self::ZhTw => format!("⚠️ 啟動失敗：{name} 未通過啟動前檢查，請檢查任務設定或遊戲環境。"),
            Self::En => format!("⚠️ Start failed: {name} did not pass the pre-start check. Check the task settings or game environment."),
            Self::Ja => format!("⚠️ 起動に失敗しました：{name} は起動前チェックを通過しませんでした。タスク設定またはゲーム環境を確認してください。"),
            Self::Ko => format!("⚠️ 시작 실패: {name}이(가) 시작 전 검사를 통과하지 못했습니다. 작업 설정 또는 게임 환경을 확인하세요."),
            Self::Vi => format!("⚠️ Không thể bắt đầu: {name} chưa vượt qua bước kiểm tra trước khi chạy. Hãy kiểm tra cấu hình tác vụ hoặc môi trường trò chơi."),
        }
    }

    pub fn start_failed_busy(self, name: &str) -> String {
        match self {
            Self::ZhCn => format!("⚠️ 启动失败：{name} 当前正在启动或停止中，请稍后再试。"),
            Self::ZhTw => format!("⚠️ 啟動失敗：{name} 目前正在啟動或停止中，請稍後再試。"),
            Self::En => format!("⚠️ Start failed: {name} is currently starting or stopping. Try again later."),
            Self::Ja => format!("⚠️ 起動に失敗しました：{name} は現在起動または停止中です。しばらくしてから再試行してください。"),
            Self::Ko => format!("⚠️ 시작 실패: {name}이(가) 현재 시작 또는 중지 중입니다. 잠시 후 다시 시도하세요."),
            Self::Vi => format!("⚠️ Không thể bắt đầu: {name} đang trong quá trình bắt đầu hoặc dừng. Vui lòng thử lại sau."),
        }
    }

    pub fn start_failed_missing(self, name: &str) -> String {
        match self {
            Self::ZhCn => format!("⚠️ 启动失败：找不到自动流 {name}。"),
            Self::ZhTw => format!("⚠️ 啟動失敗：找不到自動流 {name}。"),
            Self::En => format!("⚠️ Start failed: auto-flow {name} was not found."),
            Self::Ja => format!("⚠️ 起動に失敗しました：自動フロー {name} が見つかりません。"),
            Self::Ko => format!("⚠️ 시작 실패: 자동 흐름 {name}을(를) 찾을 수 없습니다."),
            Self::Vi => format!("⚠️ Không thể bắt đầu: không tìm thấy luồng tự động {name}."),
        }
    }

    pub fn start_failed_unavailable(self) -> &'static str {
        self.pick(
            "⚠️ 启动失败：桌面端尚未就绪，请确认 Obsyc 正常运行。",
            "⚠️ 啟動失敗：桌面端尚未就緒，請確認 Obsyc 正常執行。",
            "⚠️ Start failed: the desktop app is not ready. Make sure Obsyc is running normally.",
            "⚠️ 起動に失敗しました：デスクトップ側の準備ができていません。Obsyc が正常に動作しているか確認してください。",
            "⚠️ 시작 실패: 데스크톱 앱이 준비되지 않았습니다. Obsyc이 정상 실행 중인지 확인하세요.",
            "⚠️ Không thể bắt đầu: ứng dụng máy tính chưa sẵn sàng. Hãy kiểm tra Obsyc đang chạy bình thường.",
        )
    }

    pub fn start_failed_generic(self, name: &str) -> String {
        match self {
            Self::ZhCn => format!("❌ 启动失败：{name}，请查看 Obsyc 日志。"),
            Self::ZhTw => format!("❌ 啟動失敗：{name}，請查看 Obsyc 日誌。"),
            Self::En => format!("❌ Start failed: {name}. Check the Obsyc logs."),
            Self::Ja => format!("❌ 起動に失敗しました：{name}。Obsyc のログを確認してください。"),
            Self::Ko => format!("❌ 시작 실패: {name}. Obsyc 로그를 확인하세요."),
            Self::Vi => format!("❌ Không thể bắt đầu: {name}. Hãy xem nhật ký Obsyc."),
        }
    }

    pub fn start_invalid(self, name: &str) -> String {
        match self {
            Self::ZhCn => format!("❌ 启动结果无效：{name}"),
            Self::ZhTw => format!("❌ 啟動結果無效：{name}"),
            Self::En => format!("❌ Invalid start result: {name}"),
            Self::Ja => format!("❌ 起動結果が無効です：{name}"),
            Self::Ko => format!("❌ 시작 결과가 올바르지 않습니다: {name}"),
            Self::Vi => format!("❌ Kết quả bắt đầu không hợp lệ: {name}"),
        }
    }

    pub fn start_queue_full(self) -> &'static str {
        self.pick(
            "⚠️ 启动请求过多，请稍后重试。",
            "⚠️ 啟動請求過多，請稍後重試。",
            "⚠️ Too many start requests. Try again later.",
            "⚠️ 起動リクエストが多すぎます。しばらくしてから再試行してください。",
            "⚠️ 시작 요청이 너무 많습니다. 잠시 후 다시 시도하세요.",
            "⚠️ Có quá nhiều yêu cầu bắt đầu. Vui lòng thử lại sau.",
        )
    }

    pub fn start_emit_failed(self) -> &'static str {
        self.pick(
            "❌ 启动请求发送失败：桌面端可能尚未就绪，请稍后重试。",
            "❌ 啟動請求傳送失敗：桌面端可能尚未就緒，請稍後重試。",
            "❌ Failed to send the start request: the desktop app may not be ready. Try again later.",
            "❌ 起動リクエストの送信に失敗しました：デスクトップ側の準備ができていない可能性があります。しばらくしてから再試行してください。",
            "❌ 시작 요청을 보내지 못했습니다: 데스크톱 앱이 준비되지 않았을 수 있습니다. 잠시 후 다시 시도하세요.",
            "❌ Không gửi được yêu cầu bắt đầu: ứng dụng máy tính có thể chưa sẵn sàng. Vui lòng thử lại sau.",
        )
    }

    pub fn start_timeout(self, name: &str) -> String {
        match self {
            Self::ZhCn => format!("⏱️ 启动请求超时：{name} 未收到桌面端结果，请确认 Obsyc 界面正常运行后重试。"),
            Self::ZhTw => format!("⏱️ 啟動請求逾時：{name} 未收到桌面端結果，請確認 Obsyc 介面正常執行後重試。"),
            Self::En => format!("⏱️ Start request timed out: no desktop result for {name}. Make sure the Obsyc UI is running normally, then retry."),
            Self::Ja => format!("⏱️ 起動リクエストがタイムアウトしました：{name} の結果がデスクトップ側から届きません。Obsyc の画面が正常に動作しているか確認して再試行してください。"),
            Self::Ko => format!("⏱️ 시작 요청 시간 초과: {name}의 데스크톱 결과를 받지 못했습니다. Obsyc 화면이 정상 실행 중인지 확인한 후 다시 시도하세요."),
            Self::Vi => format!("⏱️ Yêu cầu bắt đầu quá hạn: chưa nhận được kết quả từ máy tính cho {name}. Hãy kiểm tra giao diện Obsyc đang chạy bình thường rồi thử lại."),
        }
    }

    pub fn start_in_progress(self) -> &'static str {
        self.pick(
            "⚠️ 已有启动请求正在处理中，请稍候。",
            "⚠️ 已有啟動請求正在處理中，請稍候。",
            "⚠️ A start request is already being processed. Please wait.",
            "⚠️ 起動リクエストはすでに処理中です。しばらくお待ちください。",
            "⚠️ 이미 처리 중인 시작 요청이 있습니다. 잠시 기다려 주세요.",
            "⚠️ Đã có một yêu cầu bắt đầu đang được xử lý. Vui lòng chờ.",
        )
    }

    pub fn start_timeout_running(self, name: &str) -> String {
        match self {
            Self::ZhCn => format!("⏱️ 启动请求超时，但检测到自动流已在运行：{name}。请检查 Obsyc 界面状态。"),
            Self::ZhTw => format!("⏱️ 啟動請求逾時，但偵測到自動流已在執行：{name}。請檢查 Obsyc 介面狀態。"),
            Self::En => format!("⏱️ Start request timed out, but auto-flow {name} is already running. Check the Obsyc UI state."),
            Self::Ja => format!("⏱️ 起動リクエストはタイムアウトしましたが、自動フロー {name} はすでに実行中です。Obsyc の画面状態を確認してください。"),
            Self::Ko => format!("⏱️ 시작 요청 시간 초과: 자동 흐름 {name}이(가) 이미 실행 중입니다. Obsyc 화면 상태를 확인하세요."),
            Self::Vi => format!("⏱️ Yêu cầu bắt đầu quá hạn, nhưng luồng tự động {name} đang chạy. Hãy kiểm tra trạng thái giao diện Obsyc."),
        }
    }

    pub fn start_result(self, name: &str, status: &str, reason: Option<&str>) -> String {
        match status {
            "started" => self.start_started(name),
            "cancelled" => self.start_cancelled(name),
            "failed" => match reason {
                Some("permission") => self.start_permission(name),
                Some("preflight") => self.start_failed_preflight(name),
                Some("busy") => self.start_failed_busy(name),
                Some("missing") => self.start_failed_missing(name),
                Some("unavailable") => self.start_failed_unavailable().to_string(),
                _ => self.start_failed_generic(name),
            },
            _ => self.start_invalid(name),
        }
    }

    pub fn stats_queue_full(self) -> &'static str {
        self.pick(
            "⚠️ 统计请求过多，请稍后重试。",
            "⚠️ 統計請求過多，請稍後重試。",
            "⚠️ Too many stats requests. Try again later.",
            "⚠️ 統計リクエストが多すぎます。しばらくしてから再試行してください。",
            "⚠️ 통계 요청이 너무 많습니다. 잠시 후 다시 시도하세요.",
            "⚠️ Có quá nhiều yêu cầu thống kê. Vui lòng thử lại sau.",
        )
    }

    pub fn stats_emit_failed(self) -> &'static str {
        self.pick(
            "❌ 统计请求发送失败：桌面端可能尚未就绪，请稍后重试。",
            "❌ 統計請求傳送失敗：桌面端可能尚未就緒，請稍後重試。",
            "❌ Failed to send the stats request: the desktop app may not be ready. Try again later.",
            "❌ 統計リクエストの送信に失敗しました：デスクトップ側の準備ができていない可能性があります。しばらくしてから再試行してください。",
            "❌ 통계 요청을 보내지 못했습니다: 데스크톱 앱이 준비되지 않았을 수 있습니다. 잠시 후 다시 시도하세요.",
            "❌ Không gửi được yêu cầu thống kê: ứng dụng máy tính có thể chưa sẵn sàng. Vui lòng thử lại sau.",
        )
    }

    pub fn stats_timeout(self) -> &'static str {
        self.pick(
            "⏱️ 统计查询超时，请稍后重试。",
            "⏱️ 統計查詢逾時，請稍後重試。",
            "⏱️ The stats query timed out. Try again later.",
            "⏱️ 統計の取得がタイムアウトしました。しばらくしてから再試行してください。",
            "⏱️ 통계 조회 시간 초과. 잠시 후 다시 시도하세요.",
            "⏱️ Truy vấn thống kê quá hạn. Vui lòng thử lại sau.",
        )
    }

    pub fn button_start(self, index: usize) -> String {
        match self {
            Self::ZhCn => format!("开始 {index}"),
            Self::ZhTw => format!("開始 {index}"),
            Self::En => format!("Start {index}"),
            Self::Ja => format!("開始 {index}"),
            Self::Ko => format!("시작 {index}"),
            Self::Vi => format!("Bắt đầu {index}"),
        }
    }

    pub fn button_stop_index(self, index: usize) -> String {
        match self {
            Self::ZhCn => format!("停止 {index}"),
            Self::ZhTw => format!("停止 {index}"),
            Self::En => format!("Stop {index}"),
            Self::Ja => format!("停止 {index}"),
            Self::Ko => format!("중지 {index}"),
            Self::Vi => format!("Dừng {index}"),
        }
    }

    pub fn button_status(self) -> &'static str {
        self.pick(
            "状态", "狀態", "Status", "ステータス", "상태", "Trạng thái",
        )
    }

    pub fn button_menu(self) -> &'static str {
        self.pick("菜单", "選單", "Menu", "メニュー", "메뉴", "Menu")
    }

    pub fn button_progress(self) -> &'static str {
        self.pick(
            "钓鱼进度",
            "釣魚進度",
            "Fishing progress",
            "釣り進捗",
            "낚시 진행",
            "Tiến độ câu cá",
        )
    }

    pub fn button_summary(self) -> &'static str {
        self.pick(
            "钓鱼小结",
            "釣魚小結",
            "Fishing summary",
            "釣り小結",
            "낚시 요약",
            "Tóm tắt câu cá",
        )
    }

    pub fn upgrade_qq_tips(self) -> &'static str {
        self.pick(
            "请升级 QQ 客户端",
            "請升級 QQ 用戶端",
            "Please update the QQ client",
            "QQ クライアントを更新してください",
            "QQ 클라이언트를 업그레이드하세요",
            "Vui lòng nâng cấp ứng dụng QQ",
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolves_supported_and_system_locales() {
        assert_eq!(Lang::from_locale("zh-CN"), Lang::ZhCn);
        assert_eq!(Lang::from_locale("zh-Hant-TW"), Lang::ZhTw);
        assert_eq!(Lang::from_locale("en-US"), Lang::En);
        assert_eq!(Lang::from_locale("ja-JP"), Lang::Ja);
        assert_eq!(Lang::from_locale("ko-KR"), Lang::Ko);
        assert_eq!(Lang::from_locale("vi-VN"), Lang::Vi);
        assert_eq!(Lang::from_locale("fr-FR"), Lang::En);
        assert_eq!(Lang::from_preference("zh-TW"), Lang::ZhTw);
    }

    #[test]
    fn reply_text_follows_language() {
        assert!(Lang::En.start_ack("A").starts_with("✅ Start request submitted"));
        assert!(Lang::Ja.unknown_command().contains("/メニュー"));
        assert!(Lang::ZhTw.stop_sent("甲").contains("已傳送停止"));
        assert!(Lang::Ko.menu_header().contains("명령"));
        assert!(Lang::Vi.start_failed_unavailable().contains("Obsyc"));
        assert!(Lang::ZhCn.start_result("甲", "failed", Some("permission")).contains("管理员权限"));
        assert!(Lang::En.start_result("甲", "cancelled", None).contains("cancelled"));
        assert!(Lang::Ja.start_result("甲", "failed", Some("preflight")).contains("起動前チェック"));
    }

    #[test]
    fn menu_parts_avoid_qq_markdown_problem_characters() {
        for lang in [Lang::ZhCn, Lang::ZhTw, Lang::En, Lang::Ja, Lang::Ko, Lang::Vi] {
            assert!(lang.instance_ambiguous().contains(lang.cmd_menu()));
            for text in [
                lang.instance_ambiguous(),
                lang.cmd_menu(),
                lang.cmd_status(),
                lang.cmd_start_example(),
                lang.cmd_stop(),
                lang.cmd_progress(),
                lang.cmd_summary(),
                lang.desc_menu(),
                lang.desc_status(),
                lang.desc_start(),
                lang.desc_stop(),
                lang.desc_progress(),
                lang.desc_summary(),
                lang.flows_header(),
                lang.status_header(),
                lang.status_today_fishing_none(),
                lang.status_today_fishing_multiple(),
                lang.status_today_fishing_unavailable(),
                lang.menu_control_disabled_note(),
            ] {
                assert!(!text.contains('['), "unexpected bracket: {text}");
                assert!(!text.contains("  "), "unexpected double space: {text}");
            }
        }
    }
}
