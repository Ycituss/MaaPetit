use chrono::{DateTime, TimeZone};
use obsyc_account::{FishingMetric as Metric, FishingReportStats, FishingStop};
use obsyc_obsyc::{BuiltinTask, RunTrigger as Trigger};
use obsyc_notification::markdown_escape as esc;

// The host report renderer currently has Chinese and English templates.
pub(crate) fn report_locale(preference: Option<&str>, system: impl FnOnce() -> Option<String>) -> &'static str {
    let detected;
    let locale = match preference.map(str::trim) {
        None | Some("" | "system") => {
            detected = system();
            detected.as_deref().unwrap_or("en")
        }
        Some(explicit) => explicit,
    };
    match locale.split(['-', '_']).next() {
        Some(code) if code.eq_ignore_ascii_case("zh") => "zh-CN",
        _ => "en-US",
    }
}

#[derive(Clone, Copy)]
pub(crate) struct ReportJob(usize, Option<BuiltinTask>);

impl ReportJob {
    pub(crate) fn new(position: usize, task: Option<BuiltinTask>) -> Self {
        Self(position, task)
    }

    fn display(self, zh: bool) -> String {
        match self.1 {
            Some(task) => format!("#{} {}", self.0, task.label(zh)),
            None => format!("#{}", self.0),
        }
    }
}

const PLAIN_DIVIDER: &str = "──────────";

#[derive(Clone, Copy)]
pub enum ReportOutcome {
    Completed,
    Failed,
    Stopped,
    Rejected,
    Coastal,
    InlandLake,
    BazaarBridge,
    SixPond,
    TreeChopping(u64, Option<obsyc_obsyc::TreeCount>),
}

impl ReportOutcome {
    /// Leading icon of the QQ Markdown title; plain titles stay text-only.
    fn icon(self) -> &'static str {
        match self {
            Self::TreeChopping(..) => "🪵",
            Self::Completed => "✅",
            Self::Failed => "❌",
            Self::Stopped => "⏹️",
            Self::Rejected => "⚠️",
            Self::Coastal | Self::InlandLake | Self::BazaarBridge | Self::SixPond => "🎣",
        }
    }
}

/// Safe inputs for outbound notification and future on-demand reports.
pub struct RunReport {
    outcome: ReportOutcome,
    trigger: Trigger,
    start: i64,
    end: i64,
    expected: usize,
    succeeded: Vec<ReportJob>,
    failed: Vec<ReportJob>,
}

impl RunReport {
    pub fn new(outcome: ReportOutcome, trigger: Trigger, start: i64, end: i64) -> Self {
        Self {
            outcome,
            trigger,
            start,
            end,
            expected: 0,
            succeeded: Vec::new(),
            failed: Vec::new(),
        }
    }

    pub(crate) fn with_jobs(
        mut self,
        expected: usize,
        succeeded: Vec<ReportJob>,
        failed: Vec<ReportJob>,
    ) -> Self {
        self.expected = expected;
        self.succeeded = succeeded;
        self.failed = failed;
        self
    }

    /// Return one title and plain-text body. Callers own eligibility and delivery.
    pub fn render<T: TimeZone>(
        &self,
        zone: &T,
        language: Option<&str>,
        detailed: bool,
        include_fishing: bool,
        fishing: Option<&FishingReportStats>,
    ) -> (String, String) {
        let mut lines = ReportLines::default();
        let title = self.render_into(
            zone,
            language,
            detailed,
            include_fishing,
            fishing,
            &mut lines,
        );
        (title, lines.plain.join("\n"))
    }

    /// Plain title/body plus, when requested, a QQ Markdown layout of the same facts.
    pub(super) fn render_delivery<T: TimeZone>(
        &self,
        zone: &T,
        language: Option<&str>,
        detailed: bool,
        include_fishing: bool,
        fishing: Option<&FishingReportStats>,
        qq_markdown: bool,
    ) -> (String, String, Option<String>) {
        let mut lines = ReportLines {
            qq: qq_markdown.then(Vec::new),
            ..ReportLines::default()
        };
        let title = self.render_into(
            zone,
            language,
            detailed,
            include_fishing,
            fishing,
            &mut lines,
        );
        let markdown = lines.qq.map(|qq| qq.join("\n"));
        (title, lines.plain.join("\n"), markdown)
    }

    fn render_into<T: TimeZone>(
        &self,
        zone: &T,
        language: Option<&str>,
        detailed: bool,
        include_fishing: bool,
        fishing: Option<&FishingReportStats>,
        lines: &mut ReportLines,
    ) -> String {
        let text = Text {
            zh: report_locale(language, sys_locale::get_locale) == "zh-CN",
        };
        let start = DateTime::from_timestamp_millis(self.start)
            .map(|time| time.with_timezone(zone).naive_local());
        let end = DateTime::from_timestamp_millis(self.end)
            .map(|time| time.with_timezone(zone).naive_local());
        let date = start.as_ref().map(|time| time.format("%m-%d").to_string());
        let source = match self.trigger {
            Trigger::Manual => text.get("手动", "Manual"),
            Trigger::Schedule => text.get("定时", "Scheduled"),
            Trigger::Startup => text.get("自启动", "Startup"),
        };
        let status = match self.outcome {
            ReportOutcome::TreeChopping(minutes, count) => {
                use obsyc_obsyc::TreeCount::*;
                let title = text.get("自动砍树进度", "Auto tree chopping progress");
                let mut body = if text.zh {
                    format!("任务仍在运行 · 已计时 {minutes} 分钟")
                } else {
                    format!("Task still running · Timer: {minutes} min")
                };
                if let Some(count) = count {
                    let detail = match (text.zh, count) {
                        (true, Points(n)) => format!("本次任务已完成 {n} 处砍树点"),
                        (true, Actions(n)) => format!("本次盲砍已执行 {n} 个点位"),
                        (true, Confirmed(n)) => format!("本次任务已确认砍树 {n} 棵"),
                        (false, Points(n)) => format!("Chopping points completed: {n}"),
                        (false, Actions(n)) => format!("Blind chopping points attempted: {n}"),
                        (false, Confirmed(n)) => format!("Trees confirmed: {n}"),
                    };
                    body.push('\n');
                    body.push_str(&detail);
                }
                if let Some(qq) = &mut lines.qq {
                    qq.push(format!("{} **{title}**\n\n{body}", self.outcome.icon()));
                }
                lines.plain.push(body);
                return title.to_owned();
            }
            ReportOutcome::Completed => text.get("运行完成", "Completed"),
            ReportOutcome::Failed => text.get("任务失败", "Failed"),
            ReportOutcome::Stopped => text.get("已停止", "Stopped"),
            ReportOutcome::Rejected => text.get("启动未完成", "Start failed"),
            ReportOutcome::Coastal => text.get("海岸巡逻进度", "Coastal fishing progress"),
            ReportOutcome::InlandLake => text.get("鱼塘钓鱼进度", "Inland lake fishing progress"),
            ReportOutcome::SixPond => text.get("双排六池钓鱼进度", "Six-Pond Fishing progress"),
            ReportOutcome::BazaarBridge => text.get(
                "星空街市绕桥钓鱼进度",
                "Galactic Bazaar Bridge fishing progress",
            ),
        };
        let title = match (text.zh, date.as_deref()) {
            (true, Some(date)) => format!("【{status}】{source} · {date}"),
            (true, None) => format!("【{status}】{source}"),
            (false, Some(date)) => format!("{status} · {source} · {date}"),
            (false, None) => format!("{status} · {source}"),
        };
        let seconds = self.end.saturating_sub(self.start).max(0) as u64 / 1000;
        let elapsed = text.duration(seconds);
        let elapsed = if text.zh {
            format!("约 {elapsed}")
        } else {
            format!("about {elapsed}")
        };
        let time_line = match (start, end) {
            (Some(start), _) if matches!(self.outcome, ReportOutcome::Rejected) => {
                start.format("%H:%M").to_string()
            }
            (Some(start), Some(end)) => {
                let first = start.format("%H:%M");
                let last = end.format(if start.date() == end.date() {
                    "%H:%M"
                } else {
                    "%m-%d %H:%M"
                });
                format!("{first}–{last} · {elapsed}")
            }
            _ => elapsed,
        };
        let date_time = match date.as_deref() {
            Some(date) => format!("{date} {time_line}"),
            None => time_line.clone(),
        };
        lines.plain.push(time_line);
        if let Some(qq) = lines.qq.as_mut() {
            let icon = self.outcome.icon();
            if detailed {
                qq.push(format!("### {icon} {}", esc(status)));
                qq.push(String::new());
                qq.push(format!("> {} · {}", esc(source), esc(&date_time)));
            } else {
                qq.push(format!("**{icon} {}** · {}", esc(status), esc(source)));
                qq.push(String::new());
                qq.push(format!("> {}", esc(&date_time)));
            }
        }

        let has_jobs = self.jobs(text, detailed, lines);
        let progress = matches!(
            self.outcome,
            ReportOutcome::Coastal
                | ReportOutcome::InlandLake
                | ReportOutcome::BazaarBridge
                | ReportOutcome::SixPond
        );
        if include_fishing && !matches!(self.outcome, ReportOutcome::Rejected) {
            match fishing {
                Some(stats) => {
                    lines.start_section(detailed, has_jobs);
                    text.fishing(stats, progress, detailed, lines);
                }
                None if progress => {
                    lines.start_section(detailed, has_jobs);
                    lines.push(
                        text.get(
                            "钓鱼统计暂不可用",
                            "Fishing statistics are temporarily unavailable",
                        )
                        .into(),
                    );
                }
                None => (),
            }
        }
        lines.blank();
        lines.push(text.get("Obsyc 敬上", "Regards, Obsyc").into());
        title
    }

    fn jobs(&self, text: Text, detailed: bool, lines: &mut ReportLines) -> bool {
        if matches!(self.outcome, ReportOutcome::Rejected) {
            if !detailed {
                return false;
            }
            lines.start_section(true, false);
            lines.push(
                text.get(
                    "请在本地检查配置和运行状态",
                    "Check configuration and run state locally",
                )
                .into(),
            );
            return true;
        }
        if self.expected == 0 {
            return false;
        }
        lines.start_section(detailed, false);
        let passed = self.succeeded.len();
        let failed = self.failed.len();
        // Keep the separator and the list together when escaping Markdown:
        // the first # is mid-line, not a heading marker.
        if failed > 0 {
            let head = if detailed {
                text.job_count("失败", "Failed", failed)
            } else if passed > 0 {
                text.get("失败", "Failed").to_owned()
            } else {
                format!("{} {failed}/{}", text.get("失败", "Failed"), self.expected)
            };
            let list = text.jobs(&self.failed, 5);
            lines.push_pair(
                format!("✗ {head}{list}"),
                format!("❌ **{}**{}", esc(&head), esc(&list)),
            );
        }
        if passed > 0 {
            let head = if detailed {
                text.job_count("成功", "Succeeded", passed)
            } else {
                format!(
                    "{} {passed}/{}",
                    text.get("成功", "Succeeded"),
                    self.expected
                )
            };
            let list = text.jobs(&self.succeeded, 10);
            lines.push_pair(
                format!("✓ {head}{list}"),
                format!("✅ {}{}", esc(&head), esc(&list)),
            );
        }
        if !detailed {
            if failed == 0 && passed == 0 {
                lines.push(format!(
                    "{} 0/{}",
                    text.get("成功", "Succeeded"),
                    self.expected
                ));
            }
            return true;
        }
        if passed + failed == 0 {
            lines.push(
                text.get("暂无已确认的任务结果", "No confirmed job results yet")
                    .into(),
            );
        }
        if matches!(self.outcome, ReportOutcome::Failed) {
            if passed + failed < self.expected {
                lines.push(
                    text.get("部分任务未取得最终结果", "Some jobs have no final result")
                        .into(),
                );
            }
            lines.push(
                text.get("请在本地检查运行记录", "Check the local run history")
                    .into(),
            );
        }
        true
    }
}

#[derive(Default)]
struct ReportLines {
    plain: Vec<String>,
    qq: Option<Vec<String>>,
}

impl ReportLines {
    fn push(&mut self, line: String) {
        if let Some(qq) = self.qq.as_mut() {
            qq.push(esc(&line));
        }
        self.plain.push(line);
    }

    fn push_pair(&mut self, plain: String, qq: String) {
        if let Some(target) = self.qq.as_mut() {
            target.push(qq);
        }
        self.plain.push(plain);
    }

    /// Paragraph break between report subsections.
    fn blank(&mut self) {
        self.push_pair(String::new(), String::new());
    }

    /// Start a major report section (jobs or fishing).
    fn start_section(&mut self, detailed: bool, has_prior_section: bool) {
        if detailed {
            self.plain.push(PLAIN_DIVIDER.into());
            if let Some(qq) = self.qq.as_mut() {
                qq.push(String::new());
                if has_prior_section {
                    qq.push("***".into());
                    qq.push(String::new());
                }
            }
        } else if !has_prior_section {
            if let Some(qq) = self.qq.as_mut() {
                qq.push(String::new());
            }
        }
    }
}

type Tier = (Metric, &'static str, &'static str);

#[derive(Clone, Copy)]
struct Text {
    zh: bool,
}

impl Text {
    fn get(self, zh: &'static str, en: &'static str) -> &'static str {
        if self.zh {
            zh
        } else {
            en
        }
    }

    fn duration(self, seconds: u64) -> String {
        let mut parts = Vec::new();
        for (value, unit) in [
            (seconds / 3600, self.get("小时", "h")),
            (seconds % 3600 / 60, self.get("分钟", "min")),
            (seconds % 60, self.get("秒", "s")),
        ] {
            if value > 0 {
                parts.push(format!("{value} {unit}"));
            }
        }
        if parts.is_empty() {
            return self.get("0 秒", "0 s").into();
        }
        parts.join(" ")
    }

    fn jobs(self, jobs: &[ReportJob], limit: usize) -> String {
        let list = jobs
            .iter()
            .take(limit)
            .map(|job| job.display(self.zh))
            .collect::<Vec<_>>()
            .join(self.get("、", ", "));
        let left = self.remaining(jobs.len().saturating_sub(limit));
        format!("{}{list}{left}", self.get("：", ": "))
    }

    fn job_count(self, zh: &'static str, en: &'static str, count: usize) -> String {
        if self.zh {
            format!("{zh} {count} 项")
        } else {
            format!("{en} {count}")
        }
    }

    fn remaining(self, count: usize) -> String {
        if count == 0 {
            return String::new();
        }
        if self.zh {
            format!("（另 {count} 项）")
        } else {
            format!(" ({count} more)")
        }
    }

    /// Format a recorded metric with its coverage note. Unrecorded metrics are
    /// always omitted; fully recorded zeros are omitted unless `include_zero`.
    fn format_metric(
        self,
        stats: &FishingReportStats,
        metric: Metric,
        include_zero: bool,
    ) -> Option<String> {
        let (value, recorded) = stats.metric(metric)?;
        let total = stats.sessions();
        if !include_zero && value == 0 && recorded == total {
            return None;
        }
        let formatted = match metric {
            Metric::Duration => self.duration(value),
            Metric::Eats if self.zh => format!("{value} 次"),
            _ => value.to_string(),
        };
        let coverage = if recorded == total {
            String::new()
        } else if self.zh {
            format!("（仅 {recorded}/{total} 场有记录）")
        } else {
            format!(" ({recorded}/{total} sessions recorded)")
        };
        Some(format!("{formatted}{coverage}"))
    }

    fn value(self, stats: &FishingReportStats, metric: Metric) -> Option<String> {
        self.format_metric(stats, metric, false)
    }

    fn labeled(self, stats: &FishingReportStats, metric: Metric, label: &str) -> Option<String> {
        self.value(stats, metric)
            .map(|value| format!("{label} {value}"))
    }

    fn labeled_recorded(
        self,
        stats: &FishingReportStats,
        metric: Metric,
        label: &str,
    ) -> Option<String> {
        self.format_metric(stats, metric, true)
            .map(|value| format!("{label} {value}"))
    }

    /// Catches per hour, matching the client `calcCatchesPerHour` rule (>= 30s
    /// active duration) and requiring complete duration coverage across sessions.
    fn efficiency(self, stats: &FishingReportStats) -> Option<String> {
        let (_, catches) = stats.counts();
        let (duration_secs, recorded) = stats.metric(Metric::Duration)?;
        if recorded != stats.sessions() {
            return None;
        }
        let tenths = hourly_tenths(catches, duration_secs);
        if tenths == 0 {
            return None;
        }
        let number = if tenths.is_multiple_of(10) {
            format!("{}", tenths / 10)
        } else {
            format!("{}.{}", tenths / 10, tenths % 10)
        };
        Some(format!("{number} {}", self.get("条/时", "fish/h")))
    }

    fn fishing(
        self,
        stats: &FishingReportStats,
        progress: bool,
        detailed: bool,
        lines: &mut ReportLines,
    ) {
        let (casts, catches) = stats.counts();
        let tiers: [Tier; 3] = [
            (Metric::Radiant, self.get("炫彩", "Radiant"), "🌈"),
            (Metric::Gold, self.get("金品质", "Gold quality"), "🟡"),
            (Metric::Purple, self.get("紫品质", "Purple quality"), "🟣"),
        ];
        let caught = if self.zh {
            format!("渔获 {catches}")
        } else {
            format!("Catches {catches}")
        };
        let rate = self.efficiency(stats);
        if !detailed {
            let mut plain_core = vec![caught.clone()];
            let mut qq_core = vec![format!("**{}**", esc(&caught))];
            if let Some(rate) = &rate {
                plain_core.push(rate.clone());
                qq_core.push(esc(rate));
            }
            if let Some(eats) = self.labeled(stats, Metric::Eats, self.get("进食", "Ate")) {
                plain_core.push(eats.clone());
                qq_core.push(esc(&eats));
            }
            lines.push_pair(
                plain_core.join(" · "),
                format!("🐟 {}", qq_core.join(" · ")),
            );

            let mut plain_rarity = Vec::new();
            let mut qq_rarity = Vec::new();
            for &(metric, label, _) in &tiers {
                if let Some(value) = self.value(stats, metric) {
                    plain_rarity.push(format!("{label} {value}"));
                    qq_rarity.push(format!("{} **{}**", esc(label), esc(&value)));
                }
            }
            if !plain_rarity.is_empty() {
                lines.push_pair(
                    plain_rarity.join(" · "),
                    format!("✨ {}", qq_rarity.join(" · ")),
                );
            }
            return;
        }
        let duration = self.value(stats, Metric::Duration);
        if progress {
            let mut heading = self.get("本场累计", "Session total").to_owned();
            if let Some(duration) = duration {
                heading.push_str(" · ");
                heading.push_str(&duration);
            }
            lines.push_pair(heading.clone(), format!("**{}**", esc(&heading)));
        } else {
            let count = stats.sessions();
            let mut heading = if self.zh {
                format!("钓鱼小结 · {count} 场")
            } else if count == 1 {
                "Fishing summary · 1 session".into()
            } else {
                format!("Fishing summary · {count} sessions")
            };
            if let Some(duration) = duration {
                heading.push_str(" · ");
                heading.push_str(&duration);
            }
            lines.push_pair(heading.clone(), format!("**🎣 {}**", esc(&heading)));
        }
        let casts_part = format!("{} {casts}", self.get("抛竿", "Casts"));
        match rate {
            Some(rate) => {
                let rate_label = self.get("效率", "Rate");
                lines.push_pair(
                    format!("{caught} / {casts_part} · {rate_label} {rate}"),
                    format!(
                        "**{}** / {} · {} **{}**",
                        esc(&caught),
                        esc(&casts_part),
                        esc(rate_label),
                        esc(&rate),
                    ),
                );
            }
            None => {
                lines.push_pair(
                    format!("{caught} / {casts_part}"),
                    format!("**{}** / {}", esc(&caught), esc(&casts_part)),
                );
            }
        }
        let mut activity: Vec<_> = [
            (Metric::Escaped, self.get("逃脱", "Escaped")),
            (Metric::Timeouts, self.get("超时", "Timeouts")),
        ]
        .into_iter()
        .filter_map(|(metric, label)| self.labeled(stats, metric, label))
        .collect();
        if let Some(eats) = self.labeled_recorded(stats, Metric::Eats, self.get("进食", "Ate")) {
            activity.push(eats);
        }
        if !activity.is_empty() {
            lines.push(activity.join(" · "));
        }

        let mut details = Vec::new();
        let radiant_promoted = self.value(stats, Metric::Radiant).is_some()
            || !stats.rare_names(Metric::Radiant).is_empty();
        self.quality(stats, tiers, &mut details);
        let mut extras: Vec<(&str, String, bool)> = Vec::new();
        if !radiant_promoted {
            if let Some(value) = self.format_metric(stats, Metric::Radiant, true) {
                extras.push((self.get("炫彩", "Radiant"), value, false));
            }
        }
        for (metric, label) in [
            (Metric::GoldEdge, self.get("金边", "Gold border")),
            (Metric::New, self.get("新鱼种", "New species")),
        ] {
            if let Some(value) = self.value(stats, metric) {
                extras.push((label, value, true));
            }
        }
        if !extras.is_empty() {
            let plain_extra = extras
                .iter()
                .map(|(label, value, _)| format!("{label} {value}"))
                .collect::<Vec<_>>()
                .join(" · ");
            let qq_extra = extras
                .iter()
                .map(|(label, value, bold)| {
                    if *bold {
                        format!("{} **{}**", esc(label), esc(value))
                    } else {
                        format!("{} {}", esc(label), esc(value))
                    }
                })
                .collect::<Vec<_>>()
                .join(" · ");
            details.push((plain_extra, format!("✨ {qq_extra}")));
        }
        self.recognition(stats, &mut details);
        if let Some(reason) = stats.stop().filter(|_| !progress) {
            let reason = match reason {
                FishingStop::CatchLimit { count } if self.zh => format!("已钓够 {count} 条"),
                FishingStop::CatchLimit { count } => format!("Catch target reached ({count})"),
                FishingStop::Manual => self.get("手动停止", "Manually stopped").into(),
                FishingStop::Stamina => self.get("体力耗尽", "Stamina depleted").into(),
                FishingStop::FoodDepleted => {
                    self.get("快捷栏已无食物", "Out of food in the quick bar").into()
                }
                FishingStop::FoodUnassigned => {
                    self.get("快捷栏未配置食物", "No food assigned to the quick bar").into()
                }
                FishingStop::CoopEnergy => {
                    self.get("联机生机值已耗尽", "Co-op energy depleted").into()
                }
                FishingStop::TimeLimit { minutes } if self.zh => format!("已达到 {minutes} 分钟"),
                FishingStop::TimeLimit { minutes } => format!("Time limit reached ({minutes} min)"),
                FishingStop::NoCatch { minutes } if self.zh => {
                    format!("连续 {minutes} 分钟未有鱼获")
                }
                FishingStop::NoCatch { minutes } => {
                    format!("No catch for {minutes} consecutive min")
                }
            };
            let line = format!("{} · {reason}", self.get("停止原因", "Stop reason"));
            details.push((line.clone(), format!("⏹️ {}", esc(&line))));
        }
        if !details.is_empty() {
            lines.blank();
            for (plain, qq) in details {
                lines.push_pair(plain, qq);
            }
        }
    }

    /// One row per rarity: the count and the identified fish names together.
    fn quality(
        self,
        stats: &FishingReportStats,
        tiers: [Tier; 3],
        out: &mut Vec<(String, String)>,
    ) {
        let mut remaining = 10;
        let sep = self.get("｜", ": ");
        for (tier, label, icon) in tiers {
            let names = stats.rare_names(tier);
            let count = self.value(stats, tier);
            if names.is_empty() && count.is_none() {
                continue;
            }
            let head = match count {
                Some(count) => format!("{label} {count}"),
                None => label.to_owned(),
            };
            let shown = names.len().min(remaining);
            if shown == 0 {
                out.push((head.clone(), format!("{icon} **{}**", esc(&head))));
            } else {
                remaining -= shown;
                let list = names
                    .iter()
                    .take(shown)
                    .map(|(name, count)| format!("{name} ×{count}"))
                    .collect::<Vec<_>>()
                    .join(self.get("、", ", "));
                let tail = format!("{list}{}", self.remaining(names.len() - shown));
                out.push((
                    format!("{head}{sep}{tail}"),
                    format!("{icon} **{}**{sep}{}", esc(&head), esc(&tail)),
                ));
            }
        }
    }

    fn recognition(self, stats: &FishingReportStats, out: &mut Vec<(String, String)>) {
        let (on, off) = stats.recognition();
        if on > 0 {
            if let Some(line) = self.labeled(
                stats,
                Metric::Unidentified,
                self.get("未识别渔获", "Unidentified catches"),
            ) {
                let escaped = esc(&line);
                out.push((line, escaped));
            }
        }
        if off > 0 {
            let line: String = if off == stats.sessions() {
                self.get("鱼名识别关闭", "Fish identification disabled")
                    .into()
            } else if self.zh {
                format!("{off}/{} 场关闭鱼名识别", stats.sessions())
            } else {
                format!(
                    "Identification disabled in {off}/{} sessions",
                    stats.sessions()
                )
            };
            let escaped = esc(&line);
            out.push((line, escaped));
        }
        if on + off < stats.sessions() {
            let line: String = self
                .get(
                    "部分场次缺少鱼名识别设置记录",
                    "Some sessions lack identification settings",
                )
                .into();
            let escaped = esc(&line);
            out.push((line, escaped));
        }
    }
}

fn hourly_tenths(catches: u64, seconds: u64) -> u128 {
    if seconds < 30 {
        return 0;
    }
    (u128::from(catches) * 36_000 + u128::from(seconds / 2)) / u128::from(seconds)
}

#[cfg(test)]
mod tests {
    use super::*;
    use chrono::Utc;
    use serde_json::{json, Value};

    #[test]
    fn hourly_rates_match_client() {
        let cases: Vec<(u64, Option<u64>, u64)> = serde_json::from_str(include_str!(
            "../../../../tests/fishingRates.json"
        ))
        .unwrap();
        for (count, seconds, expected) in cases {
            assert_eq!(
                hourly_tenths(count, seconds.unwrap_or_default()),
                u128::from(expected)
            );
        }
    }

    #[test]
    fn hourly_rate_handles_the_largest_ledger_count_without_wrapping() {
        assert_eq!(hourly_tenths(u64::MAX, 30), u128::from(u64::MAX) * 1200);
        assert_eq!(hourly_tenths(1, u64::MAX), 0);
    }

    #[test]
    fn report_preference_precedes_system_and_falls_back_to_english() {
        for pref in [None, Some("system"), Some("")] {
            assert_eq!(report_locale(pref, || Some("zh_Hant_TW".into())), "zh-CN");
            assert_eq!(report_locale(pref, || Some("en-GB".into())), "en-US");
            assert_eq!(report_locale(pref, || None), "en-US");
        }
        for (pref, expected) in [("zh-TW", "zh-CN"), ("en-US", "en-US"), ("xx", "en-US")] {
            assert_eq!(report_locale(Some(pref), || unreachable!()), expected);
        }
    }

    #[test]
    fn absent_statistics_use_the_same_fallback_as_the_preview() {
        let report = example_report(false);
        for (preference, template) in [("zh-TW", "zh-CN"), ("ja-JP", "en-US"), ("xx", "en-US")] {
            assert_eq!(
                report.render_delivery(&Utc, Some(preference), true, true, None, true),
                report.render_delivery(&Utc, Some(template), true, false, None, true),
            );
        }
    }

    fn example_report(progress: bool) -> RunReport {
        let start = Utc
            .with_ymd_and_hms(2026, 12, 16, 9, 0, 0)
            .unwrap()
            .timestamp_millis();
        if progress {
            RunReport::new(
                ReportOutcome::BazaarBridge,
                Trigger::Manual,
                start,
                start + 1_800_000,
            )
        } else {
            RunReport::new(
                ReportOutcome::Failed,
                Trigger::Schedule,
                start,
                start + 2_100_000,
            )
            .with_jobs(
                2,
                vec![ReportJob::new(
                    1,
                    BuiltinTask::named("fishing_bazaar_bridge"),
                )],
                vec![ReportJob::new(2, BuiltinTask::named("claim_mail"))],
            )
        }
    }

    #[tokio::test]
    async fn preview_examples_match_the_host_renderer() {
        let root = std::env::temp_dir().join(uuid::Uuid::new_v4().to_string());
        let ledger = root.join("config/fishing_stats");
        std::fs::create_dir_all(&ledger).unwrap();
        std::fs::File::create(ledger.join("store.lock")).unwrap();
        let mut row = json!({
            "session_id": "one", "mode": "bazaar_bridge", "status": "running",
            "casts": 52, "catches": 48, "duration_secs": 1800,
            "radiant_catches": 1, "gold_rarity_catches": 3, "purple_catches": 7,
            "gold_catches": 1, "new_catches": 2, "escaped": 3, "timeouts": 1, "eats": 2,
            "record_harvest": true, "unidentified_catches": 0,
            "fish": {"金鳟":2,"红鲑":1,"虹鳟":7},
            "fish_rarity": {"金鳟":"gold","红鲑":"gold","虹鳟":"purple"},
            "radiant_fish": {"金鳟":1},
            "meta": {"obsyc_run_id":"example","obsyc_task_id":7}
        });
        let active = obsyc_account::track_fishing_run("example");
        let mut examples = serde_json::Map::new();
        let tree = RunReport::new(ReportOutcome::TreeChopping(30, Some(obsyc_obsyc::TreeCount::Points(47))), Trigger::Manual, 0, 0);
        for language in ["zh-CN", "en-US"] {
            let (title, content, markdown) =
                tree.render_delivery(&Utc, Some(language), false, false, None, true);
            assert_eq!(
                (title.clone(), content.clone()),
                tree.render(&Utc, Some(language), true, true, None)
            );
            examples.insert(
                format!("tree/{language}"),
                json!({ "title": title, "content": content, "markdown": markdown }),
            );
        }
        for (name, progress) in [("progress", true), ("failure", false)] {
            if !progress {
                row["status"] = json!("completed");
            }
            std::fs::write(
                ledger.join("default.json"),
                json!({
                    "schema_version":1,"days":{"2026-12-16":{"sessions":[row]}}
                })
                .to_string(),
            )
            .unwrap();
            let mode = progress.then_some("bazaar_bridge");
            let stats = obsyc_account::fishing_report_stats(&root, "example", &[7], mode)
                .await
                .unwrap();
            let report = example_report(progress);
            for language in ["zh-CN", "en-US"] {
                for (detail, detailed) in [("compact", false), ("detailed", true)] {
                    for (include, stats_enabled) in [("with", true), ("without", false)] {
                        let (title, content, markdown) = report.render_delivery(
                            &Utc,
                            Some(language),
                            detailed,
                            stats_enabled,
                            Some(&stats),
                            true,
                        );
                        assert_eq!(
                            (title.clone(), content.clone()),
                            report.render(
                                &Utc,
                                Some(language),
                                detailed,
                                stats_enabled,
                                Some(&stats),
                            )
                        );
                        examples.insert(
                            format!("{name}/{language}/{detail}/{include}"),
                            json!({
                                "title": title,
                                "content": content,
                                "markdown": markdown.unwrap(),
                            }),
                        );
                    }
                }
            }
        }
        row["status"] = json!("running");
        std::fs::write(
            ledger.join("default.json"),
            json!({"schema_version":1,"days":{"2026-12-16":{"sessions":[row]}}}).to_string(),
        )
        .unwrap();
        drop(active);
        assert!(obsyc_account::fishing_report_stats(
            &root,
            "example",
            &[7],
            Some("bazaar_bridge")
        )
        .await
        .is_none());
        std::fs::remove_dir_all(root).unwrap();
        let expected: Value = serde_json::from_str(include_str!(
            "../../../../src/notifications/reportExamples.json"
        ))
        .unwrap();
        assert_eq!(Value::Object(examples), expected);
    }

    #[tokio::test]
    async fn only_the_last_settled_code_reaches_detailed_reports() {
        let dir = tempfile::tempdir().unwrap();
        let ledger = dir.path().join("config/fishing_stats");
        std::fs::create_dir_all(&ledger).unwrap();
        std::fs::write(ledger.join("store.lock"), "").unwrap();
        let report = RunReport::new(ReportOutcome::Completed, Trigger::Manual, 0, 180_000);
        for (code, zh, en) in [
            ("catch_limit", "已钓够 3 条", "Catch target reached (3)"),
            ("food_depleted", "快捷栏已无食物", "Out of food in the quick bar"),
            ("food_unassigned", "快捷栏未配置食物", "No food assigned to the quick bar"),
            ("unknown", "停止原因", "Stop reason"),
        ] {
            let row = |id, end, label| json!({
                "session_id": id, "mode": "coastal", "status": "completed",
                "casts": 3, "catches": 3, "ended_at": end, "stop_reason": label,
                "meta": {"obsyc_run_id": "target", "obsyc_task_id": 31}
            });
            let first = row("a", "2026-12-16T10:40:33Z", "体力耗尽");
            let mut last = row("b", "2026-12-16T10:43:30Z", "local private diagnostic");
            last["reason_code"] = json!(code);
            if matches!(code, "catch_limit" | "unknown") {
                last["reason_value"] = json!(3);
            }
            std::fs::write(
                ledger.join("default.json"),
                json!({"schema_version":1,"days":{"today":{"sessions":[last, first]}}}).to_string(),
            )
            .unwrap();
            let stats = obsyc_account::fishing_report_stats(dir.path(), "target", &[31], None)
                .await
                .unwrap();
            for (lang, expected) in [("zh-CN", zh), ("en-US", en)] {
                let (_, plain, markdown) =
                    report.render_delivery(&Utc, Some(lang), true, true, Some(&stats), true);
                for text in [plain, markdown.unwrap()] {
                    assert_eq!(text.contains(expected), code != "unknown", "{text}");
                    assert!(!text.contains("local private") && !text.contains("体力耗尽"));
                    assert!(!text.contains("Stamina depleted"));
                }
            }
        }
    }

    #[tokio::test]
    async fn timed_fishing_stop_appears_only_in_detailed_final_reports() {
        let root = std::env::temp_dir().join(uuid::Uuid::new_v4().to_string());
        let ledger = root.join("config/fishing_stats");
        std::fs::create_dir_all(&ledger).unwrap();
        std::fs::File::create(ledger.join("store.lock")).unwrap();
        std::fs::write(
            ledger.join("default.json"),
            json!({"schema_version":1,"days":{"2026-12-16":{"sessions":[{
                "session_id":"timed","mode":"inland_lake","status":"completed",
                "casts":11,"catches":11,"ended_at":"2026-12-16T10:44:43Z",
                "duration_secs":183,"gold_rarity_catches":0,"purple_catches":4,
                "radiant_catches":0,"gold_catches":0,"new_catches":0,"escaped":0,"timeouts":0,
                "eats":0,"record_harvest":true,"unidentified_catches":0,
                "fish":{"虹鳟":2,"太阳鱼":1,"彩石鳑鲏":1},
                "fish_rarity":{"虹鳟":"purple","太阳鱼":"purple","彩石鳑鲏":"purple"},
                "stop_reason":"已达到 3 分钟",
                "meta":{"obsyc_run_id":"timed","obsyc_task_id":215},
            }]}}})
            .to_string(),
        )
        .unwrap();
        let stats = obsyc_account::fishing_report_stats(&root, "timed", &[215], None)
            .await
            .unwrap();
        std::fs::remove_dir_all(root).unwrap();

        let start = Utc
            .with_ymd_and_hms(2026, 12, 16, 10, 41, 39)
            .unwrap()
            .timestamp_millis();
        let report = RunReport::new(
            ReportOutcome::Completed,
            Trigger::Manual,
            start,
            start + 185_000,
        )
        .with_jobs(1, vec![ReportJob::new(1, None)], Vec::new());
        let (title, plain, qq) =
            report.render_delivery(&Utc, Some("zh-CN"), true, true, Some(&stats), true);
        assert_eq!(
            (title, plain.clone()),
            report.render(&Utc, Some("zh-CN"), true, true, Some(&stats))
        );
        // Zero gold/escaped/unidentified are left out; recorded radiant/eats remain explicit.
        assert!(!plain.contains("金品质"));
        assert!(!plain.contains("逃脱"));
        assert!(!plain.contains("未识别渔获"));
        assert!(plain.contains("效率 216.4 条/时"));
        assert!(plain.contains("进食 0 次"));
        assert!(plain.contains("炫彩 0"));
        assert!(plain.contains("紫品质 4｜虹鳟 ×2、太阳鱼 ×1、彩石鳑鲏 ×1"));
        assert!(plain.contains("已达到 3 分钟"));
        assert_eq!(
            qq.unwrap(),
            concat!(
                "### ✅ 运行完成\n\n",
                "> 手动 · 12-16 10:41–10:44 · 约 3 分钟 5 秒\n\n",
                "✅ 成功 1 项：#1\n\n",
                "***\n\n",
                "**🎣 钓鱼小结 · 1 场 · 3 分钟 3 秒**\n",
                "**渔获 11** / 抛竿 11 · 效率 **216.4 条/时**\n",
                "进食 0 次\n\n",
                "🟣 **紫品质 4**｜虹鳟 ×2、太阳鱼 ×1、彩石鳑鲏 ×1\n",
                "✨ 炫彩 0\n",
                "⏹️ 停止原因 · 已达到 3 分钟\n\n",
                "Obsyc 敬上",
            )
        );
        let progress_report = RunReport::new(
            ReportOutcome::InlandLake,
            Trigger::Manual,
            start,
            start + 60_000,
        );
        for (report, detailed, include, markdown) in [
            (&report, false, true, true),
            (&report, true, false, true),
            (&report, true, true, false),
            (&progress_report, true, true, true),
            (&progress_report, false, true, false),
        ] {
            assert_eq!(
                report
                    .render_delivery(
                        &Utc,
                        Some("zh-CN"),
                        detailed,
                        include,
                        Some(&stats),
                        markdown
                    )
                    .2
                    .is_some(),
                markdown
            );
        }
        let (_, compact, compact_qq) =
            report.render_delivery(&Utc, Some("zh-CN"), false, true, Some(&stats), true);
        assert_eq!(
            compact,
            concat!(
                "10:41–10:44 · 约 3 分钟 5 秒\n",
                "✓ 成功 1/1：#1\n",
                "渔获 11 · 216.4 条/时\n",
                "紫品质 4\n\n",
                "Obsyc 敬上",
            )
        );
        assert_eq!(
            compact_qq.unwrap(),
            concat!(
                "**✅ 运行完成** · 手动\n\n",
                "> 12-16 10:41–10:44 · 约 3 分钟 5 秒\n\n",
                "✅ 成功 1/1：#1\n",
                "🐟 **渔获 11** · 216.4 条/时\n",
                "✨ 紫品质 **4**\n\n",
                "Obsyc 敬上",
            )
        );

        for (language, reason) in [
            ("zh-CN", "停止原因 · 已达到 3 分钟"),
            ("en-US", "Stop reason · Time limit reached (3 min)"),
        ] {
            let final_report =
                RunReport::new(ReportOutcome::Completed, Trigger::Manual, 0, 180_000);
            let progress = RunReport::new(ReportOutcome::InlandLake, Trigger::Manual, 0, 180_000);
            let (_, detailed) = final_report.render(&Utc, Some(language), true, true, Some(&stats));
            assert!(detailed.lines().any(|line| line == reason));
            for (report, detailed, include) in [
                (&final_report, false, true),
                (&final_report, true, false),
                (&progress, true, true),
            ] {
                let (_, body) =
                    report.render(&Utc, Some(language), detailed, include, Some(&stats));
                assert!(!body.lines().any(|line| line == reason));
            }
        }
    }

    #[test]
    fn scheduled_failure_never_promotes_unknown_labels_or_changes_plain_for_qq() {
        let start = Utc
            .with_ymd_and_hms(2026, 12, 31, 23, 59, 0)
            .unwrap()
            .timestamp_millis();
        let unknown = BuiltinTask::named(
            "claim_mail\ntoken=secret123456 https://example.invalid C:\\Private",
        );
        assert!(unknown.is_none());
        let report = RunReport::new(
            ReportOutcome::Failed,
            Trigger::Schedule,
            start,
            start + 120_000,
        )
        .with_jobs(1, vec![], vec![ReportJob::new(1, unknown)]);
        for (language, expected) in [
            ("zh-CN", "【任务失败】定时 · 12-31"),
            ("en-US", "Failed · Scheduled · 12-31"),
        ] {
            let render = |qq| report.render_delivery(&Utc, Some(language), true, true, None, qq);
            let (title, plain, extra) = render(false);
            assert!(extra.is_none());
            assert_eq!(title, expected);
            let (heading, body, markdown) = render(true);
            assert_eq!((&heading, &body), (&title, &plain));
            let markdown = markdown.unwrap();
            assert!(markdown.starts_with("### "));
            assert!(!plain.contains("**"));
            for text in [&plain, &markdown] {
                assert!(text.contains("01-01"));
                assert!(text.contains("#1"));
                for secret in ["claim_mail", "secret123456", "example.invalid", "Private"] {
                    assert!(!text.contains(secret));
                }
            }
        }
    }

    #[test]
    fn failure_and_success_lists_have_independent_limits_in_both_formats() {
        let jobs = |positions: std::ops::RangeInclusive<usize>| {
            positions.map(|i| ReportJob::new(i, None)).collect()
        };
        let report = RunReport::new(ReportOutcome::Failed, Trigger::Manual, 0, 1000).with_jobs(
            18,
            jobs(7..=18),
            jobs(1..=6),
        );
        for detailed in [true, false] {
            let (_, plain, markdown) =
                report.render_delivery(&Utc, Some("zh-CN"), detailed, false, None, true);
            for text in [plain, markdown.unwrap()] {
                let (failed, passed) = text.split_once("#7").unwrap();
                assert!(failed.contains("#5（另 1 项）"));
                assert!(!text.contains("#6"));
                assert!(passed.contains("#16（另 2 项）"));
                assert!(!text.contains("#17"));
            }
        }
    }

    #[test]
    fn final_statuses_and_cross_day_time_use_native_evidence() {
        let start = Utc
            .with_ymd_and_hms(2026, 12, 16, 23, 55, 0)
            .unwrap()
            .timestamp_millis();
        let end = start + 600_000;
        for (outcome, title) in [
            (ReportOutcome::Completed, "Completed"),
            (ReportOutcome::Stopped, "Stopped"),
            (ReportOutcome::InlandLake, "Inland lake fishing progress"),
            (ReportOutcome::SixPond, "Six-Pond Fishing progress"),
        ] {
            let (heading, body) = RunReport::new(outcome, Trigger::Manual, start, end).render(
                &Utc,
                Some("en-US"),
                true,
                true,
                None,
            );
            assert_eq!(heading, format!("{title} · Manual · 12-16"));
            assert!(body.starts_with("23:55–12-17 00:05 · about 10 min"));
            assert_eq!(
                body.contains("temporarily unavailable"),
                matches!(outcome, ReportOutcome::InlandLake | ReportOutcome::SixPond)
            );
        }
        let (title, body) = RunReport::new(
            ReportOutcome::Rejected,
            Trigger::Schedule,
            start,
            start,
        )
        .render(&Utc, Some("en-US"), true, true, None);
        assert_eq!(title, "Start failed · Scheduled · 12-16");
        assert_eq!(
            body.lines().collect::<Vec<_>>(),
            [
                "23:55",
                PLAIN_DIVIDER,
                "Check configuration and run state locally",
                "",
                "Regards, Obsyc",
            ]
        );
        let (_, compact, compact_qq) =
            RunReport::new(ReportOutcome::Rejected, Trigger::Schedule, start, start)
                .render_delivery(&Utc, Some("en-US"), false, true, None, true);
        assert_eq!(compact, "23:55\n\nRegards, Obsyc");
        assert_eq!(
            compact_qq.unwrap(),
            "**⚠️ Start failed** · Scheduled\n\n> 12-16 23:55\n\nRegards, Obsyc"
        );
    }

    #[test]
    fn no_catch_stop_reason_renders_in_zh_and_en_reports() {
        let dir = tempfile::tempdir().unwrap();
        let fishing_root = dir.path().join("config").join("fishing_stats");
        let fishing_dir = fishing_root.join("CN");
        std::fs::create_dir_all(&fishing_dir).unwrap();
        std::fs::write(fishing_root.join("store.lock"), []).unwrap();
        let journal = serde_json::json!({
            "schema_version": 1,
            "account_key": "CN:1",
            "days": {
                "2026-12-16": {
                    "sessions": [{
                        "session_id": "nc-1",
                        "status": "completed",
                        "mode": "coastal",
                        "started_at": "2026-12-16T01:00:00Z",
                        "ended_at": "2026-12-16T01:05:00Z",
                        "casts": 6,
                        "catches": 0,
                        "reason_code": "no_catch",
                        "reason_value": 5,
                        "stop_reason": "连续 5 分钟未有鱼获",
                        "meta": {"obsyc_run_id": "run-nc", "obsyc_task_id": 1}
                    }]
                }
            }
        });
        std::fs::write(fishing_dir.join("1.json"), journal.to_string()).unwrap();

        let rt = tokio::runtime::Runtime::new().unwrap();
        let stats = rt
            .block_on(obsyc_account::fishing_report_stats(
                dir.path(),
                "run-nc",
                &[1],
                None,
            ))
            .unwrap();
        let start = Utc
            .with_ymd_and_hms(2026, 12, 16, 1, 0, 0)
            .unwrap()
            .timestamp_millis();
        let end = start + 300_000;
        let report = RunReport::new(ReportOutcome::Completed, Trigger::Manual, start, end);

        let (_, zh_body) = report.render(&Utc, Some("zh-CN"), true, true, Some(&stats));
        assert!(zh_body.contains("停止原因 · 连续 5 分钟未有鱼获"));

        let (_, en_body) = report.render(&Utc, Some("en-US"), true, true, Some(&stats));
        assert!(en_body.contains("Stop reason · No catch for 5 consecutive min"));
    }
}
