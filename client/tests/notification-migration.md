# 自动通知断言迁移索引

左栏使用旧用例的唯一名称片段。即使随后删除旧 TS 入口，仍能用名称定位原规则。右栏记录现在由谁负责，以及停止沿用的旧假设。手测指界面触发的单渠道测试，回归用例在 IPC 边界用桩替代外部投递。

```mermaid
flowchart LR
  O[旧业务断言] --> T[仅测试调用的 TS 报告、筛选和批量发送]
  H[报告和投递断言] --> R[宿主报告及授权复核]
  S[订阅断言] --> P[计划令牌和回执结算]
  M[手测断言] --> I[单渠道测试 IPC]
```

## notificationReport.test.ts

报告由 obsyc-app 的 report.rs 和 delivery.rs 生成。内置任务身份由 obsyc-obsyc 的 submitted.rs 校验。宿主只使用原生执行证据和可信内置名称。

| 旧用例 | 对应生产链用例及取舍 |
|---|---|
| renders unverified completion | `final_statuses_and_cross_day_time_use_native_evidence`、`preview_examples_match_the_host_renderer` 覆盖终态和双语输出。浏览器不再根据推测的完成状态或本地 ID 生成报告。 |
| shows the named Chinese title | `scheduled_failure_never_promotes_unknown_labels_or_changes_plain_for_qq`、`preview_examples_match_the_host_renderer` 核对中文标题、时间和落款。账号名不进入标题。 |
| omits source, profile and advice | `final_statuses_and_cross_day_time_use_native_evidence` 精确核对精简拒绝报告的正文和 QQ 文本。宿主保留触发类型，不展示用户配置名。 |
| keeps failure evidence first | `failure_and_success_lists_have_independent_limits_in_both_formats` 覆盖失败优先、分组截断和余量。鱼获按宿主统计分组，见 `preview_examples_match_the_host_renderer`，不复刻旧 TS 的配额。 |
| filters known credentials | `native_ids_are_scoped_and_do_not_follow_queue_edits` 校验入口与键名，`scheduled_failure_never_promotes_unknown_labels_or_changes_plain_for_qq` 核对凭据、网址、路径和未知标签均不出现在标题及两种正文。 |
| escapes filtered report fields | obsyc-notification 的 `markdown_escape_keeps_midline_hashes_and_escapes_block_markers` 与宿主 `preview_examples_match_the_host_renderer` 保护转义和统计内容。六项固定版式只存在于旧渲染器。 |
| distinguishes missing and partial metrics | `absent_statistics_use_the_same_fallback_as_the_preview`、`missing_evidence_and_disabled_statistics_leave_the_report_enabled`、`timed_fishing_stop_appears_only_in_detailed_final_reports` 检查统计缺失、关闭及有记录的指标。 |
| dates both formats by local task end | `scheduled_failure_never_promotes_unknown_labels_or_changes_plain_for_qq` 覆盖跨年两种格式。标题使用本地开始日，正文展示跨日结束时间。 |
| separates the fishing summary and sign-off | `preview_examples_match_the_host_renderer` 比较完整预览和实际输出，包含空行和落款。 |
| keeps fish names and stop reasons out | `timed_fishing_stop_appears_only_in_detailed_final_reports`、`preview_examples_match_the_host_renderer` 按详细度区分统计和停止原因。 |
| dates progress and stopped titles | `final_statuses_and_cross_day_time_use_native_evidence` 和 `bazaar_progress_and_final_share_owned_counts_across_local_receivers` 检查进度、停止、统计归属及时间。 |
| 提交前失败与异步启动 | `stopped_and_rejected_runs_use_distinct_preferences`、`final_statuses_and_cross_day_time_use_native_evidence` 和 `named_failures_send_once_per_run_in_both_layouts` 分别覆盖开关、启动拒绝和运行失败，取消前端合并不同事实的假设。 |
| 对实例名、策略名、时段 | 宿主报告只接收枚举、时间、可信任务及统计。任意策略和时段字段不再传入，`scheduled_failure_never_promotes_unknown_labels_or_changes_plain_for_qq` 覆盖未知标签回退。 |

## qqMarkdownDelivery.test.ts

| 旧用例 | 对应生产链用例及取舍 |
|---|---|
| uses the selected format once | 原手测入口保留，丢回复后不探测旧 IPC。 |
| uses the report template language | 原手测入口保留，按模板语言测试。 |
| keeps plain and webhook channels unchanged | `only_markdown_targets_receive_decorated_notices_once` 与 `scheduled_failure_never_promotes_unknown_labels_or_changes_plain_for_qq` 验证仅 QQ Markdown 渠道接收专用正文。 |
| preserves multiline reminder lines | subscriptionNotification.test.ts 的 `settles one %s request` 检查多行原文，obsyc-notification 的 `qq_shopping_markdown_preserves_all_ten_item_and_code_pairs` 与 `markdown_keeps_paragraphs_inside_messages_only` 检查十组商品、星空码、转义及分段。 |
| reports shopping delivery success | `settles mixed receipts independently of reply order`、`settles one %s request` 覆盖部分受理和原计划。微信也可被宿主授权为订阅目标，去掉旧的前端排除规则。 |
| isolates invalid fields | 保留真实手测清理非法字段的断言。自动目标交给 `malformed_channels_are_ineligible` 和 `mixed_grants_keep_the_original_recipients_but_only_submit_authorized_targets`。 |
| skips disabled channels | `locked_header_and_disabled_channel_are_ineligible` 拦截自动发送，`tests disabled QQ drafts once in %s format` 保留禁用草稿的两种手测格式。 |
| only appends the opted-in Weixin | `weixin_plans_preserve_opaque_ids_and_reject_missing_or_replaced_targets`、`queued_targets_keep_only_their_original_grants_at_submission` 约束原授权，前端不自行追加微信。 |
| pauses only the explicitly revoked session | `revocation_during_destination_lookup_wins_over_a_stale_snapshot` 和 subscriptionNotification.test.ts 中 `clears the matching WeChat session`、`settles an old plan`、`settles one %s request` 保护撤权、同 ID 恢复和换绑。 |
| deduplicates manual Weixin tests | 保留手测去重和失效句柄断言。 |
| ignores a second click | 保留两种快速回执的点击窗口断言。 |

## 旧渠道筛选器

| 旧用例 | 对应生产链用例及取舍 |
|---|---|
| aggregatorItemSubscriptions.test.ts 的 checks that notification channels are enabled and configured | automatic_targets.rs 的 `malformed_channels_are_ineligible`、`locked_header_and_disabled_channel_are_ineligible`、`total_and_event_switch_changes_invalidate_only_related_plans` 及 subscription_notifications.rs 的 `desk_subscription_submits_the_batch_once_through_the_host` 覆盖自动资格和投递。 |
| notificationConfig.test.ts 的 preserves the original IDs | `legacy_and_reserved_ids_round_trip_through_plan_and_dispatch` 检查宿主计划与回执 ID。继续测试配置读取、保存、保留 ID 和编辑器校验，取消浏览器筛选器决定投递资格的假设。 |
