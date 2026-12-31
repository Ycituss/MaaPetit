import { archiveRadius, type FailureFeedback } from './taskFailureFeedback';
import type { AppState } from '@/stores/types';
import type { ClientConfigDiagnosticSnapshot } from './diagnosticContext';
import { formatLocalDateTime, redactSensitiveText } from './logFormatter';
import { feedbackNotificationSecrets, sanitizeNotificationText } from './notificationText';
import { STARTUP_FREE_NOTICE_LOG_ID } from './runtimeLogPersistence';

export const feedbackUrl =
  'https://github.com/Ycituss/Obsyc/issues/new?template=bug_report.yml';

const reportRadius = 10;
const recentLimit = 2 * reportRadius + 1;

export interface FeedbackNode {
  timestamp: number;
  taskId: number;
  event: string;
  name: string;
}

export type FeedbackDraft = Record<'problem' | 'steps' | 'expected' | 'display' | 'phase', string>;

// 先在同一份原文上识别已配置的完整密钥、路径和 URL，以免局部替换后只遮住密钥前半段。
function cleanFeedbackLine(text: string, maxLength: number, secrets?: string[]) {
  // Agent 和 Focus 可能将 {image} 展开为原始截图，反馈日志只保留文字。
  const plain = text.replace(/data:image\/[\w.+-]+;base64,[a-z0-9+/=]+/gi, '***');
  const cleaned = sanitizeNotificationText(plain, maxLength, secrets);
  // 行长限制可能截断带引号的字段。缺少结束引号时一直遮到行尾。
  return redactSensitiveText(cleaned).replace(
    /\b(?:uid|account|user[_-]?name|open[_-]?id|app[_-]?(?:id|secret)|auth|session|token|password|secret|bot[_-]?token|chat[_-]?id|message[_-]?thread[_-]?id|send[_-]?key|device[_-]?key|api[_-]?key|cookie|authorization|headers|body|url)["']\s*[:=：]\s*(?:"(?:\\.|[^"\\])*(?:"|$)|'(?:\\.|[^'\\])*(?:'|$)|[^,;}\]]+)/gi,
    '***',
  );
}

// 只在打开或刷新时读取当前页签。复制时不再读取实时日志，确保复制内容与预览一致。
export function captureFeedback(
  state: Pick<
    AppState,
    'activeInstanceId' | 'instances' | 'instanceTaskRunStatus' | 'instanceLogs' | 'externalNotification'
  >,
  context: ClientConfigDiagnosticSnapshot,
  failure?: FailureFeedback,
  nodes: FeedbackNode[] = [],
) {
  const id = state.activeInstanceId;
  const active = state.instances.find((item) => item.id === id);
  const secrets = feedbackNotificationSecrets(state.externalNotification.configs);
  const clean = (text: string) => cleanFeedbackLine(text, 300, secrets);
  const tasks = failure
    ? [{ name: clean(failure.taskName), status: 'failed' }]
    : active?.selectedTasks.flatMap((task) => {
        const status = state.instanceTaskRunStatus[active.id]?.[task.id];
        return status === 'failed' || status === 'running'
          ? [{ name: clean(task.taskName), status }]
          : [];
      }) ?? [];

  const entries = failure ? failure.logs : [];
  if (!failure && active) {
    const recent = state.instanceLogs[active.id] ?? [];
    for (let i = recent.length - 1; i >= 0 && entries.length < recentLimit; i--) {
      const entry = recent[i];
      if (entry.id === STARTUP_FREE_NOTICE_LOG_ID || entry.taskEvent?.kind === 'unassigned') continue;
      if (entry.type === 'error' || entry.type === 'warning') entries.push(entry);
    }
    entries.reverse();
  }
  const center = failure ? entries.findIndex((entry) => entry.taskEvent?.kind === 'failed') : -1;
  const lines = entries.map(({ type, timestamp, message, taskEvent }, index) => {
    // 失败行的展示名可能是用户自定义别名。报告只使用任务标识及框架返回的错误。
    const text = taskEvent?.kind === 'failed'
      ? ['Tasker.Task.Failed', taskEvent.name, taskEvent.error].filter(Boolean).join(' ')
      : message;
    return `${index === center ? '>>> ' : ''}[${formatLocalDateTime(timestamp)}] [${type}] ${clean(text)}`;
  });
  // 节点只填补失败前的空位，避免高频回调挤掉 Agent 异常和子任务提示。
  const extra = nodes.map(({ timestamp, taskId, event, name }) => ({
    timestamp,
    line: `[${formatLocalDateTime(new Date(timestamp))}] [node] ${clean(`${event} ${name} (task_id=${taskId})`)}`,
  }));
  const windowLogs = (radius: number) => {
    if (center < 0) return lines;
    const start = Math.max(0, center - radius);
    const end = center + radius + 1;
    if (!extra.length || center >= radius) return lines.slice(start, end);
    const before = lines.slice(0, center).map((line, i) => ({ timestamp: entries[i].timestamp.getTime(), line }));
    const merged = [...before, ...extra.slice(center - radius)].sort((a, b) => a.timestamp - b.timestamp);
    return [...merged.map((item) => item.line), ...lines.slice(center, end)];
  };
  const logs = windowLogs(reportRadius);
  const archiveLogs = windowLogs(archiveRadius);

  const values = new Map(context.entries.map(({ key, value }) => [key, value]));
  const system = ['os', 'osVersion', 'arch'].map((key) => values.get(key)).filter(Boolean).join(' ');
  const environment = [
    ['Obsyc', values.get('projectVersion')],
    ['MXU', values.get('clientVersion')],
    ['ObsycFramework', values.get('obsycfwVersion')],
    ['OS', system],
    ['Elevated', values.get('elevated')],
    ['HDR capture', values.get('hdrCaptureMode')],
    ['Integrity', values.get('integritySummary') ?? values.get('integrityStatus')],
  ].flatMap(([key, value]) => value ? [`${key}: ${clean(value)}`] : []);
  const execution = failure && {
    taskId: failure.taskId,
    start: failure.startedAt && formatLocalDateTime(failure.startedAt),
    end: failure.failedAt && formatLocalDateTime(failure.failedAt),
  };
  return { environment, tasks, logs, archiveLogs, execution };
}

export function formatFeedback(
  draft: FeedbackDraft,
  snapshot: ReturnType<typeof captureFeedback>,
  includeLogs: boolean,
  t: (key: string) => string,
) {
  const block = (key: string, body: string) => `[${t('feedback.' + key)}] ${body.trim() || '—'}`;
  const clean = (text: string) => text.split(/\r?\n/)
    .map((line) => cleanFeedbackLine(line, 2000)).join('\n');
  const tasks = snapshot.tasks.map(({ name, status }) => `${name} (${t('taskItem.status.' + status)})`);
  const run = snapshot.execution;
  const sections = [
    block('problem', clean(draft.problem)),
    block('steps', clean(draft.steps)),
    block('expected', clean(draft.expected)),
    block('environment', [
      snapshot.environment.join(' · '),
      `${t('feedback.display')}: ${clean(draft.display).trim() || '—'}`,
    ].filter(Boolean).join('\n')),
    block('tasks', [
      tasks.join(' · '),
      run?.taskId !== undefined && `task_id: ${run.taskId}`,
      run?.start && `${t('feedback.startedAt')}: ${run.start}`,
      run?.end && `${t('feedback.failedAt')}: ${run.end}`,
      run && !run.start && t('feedback.incomplete'),
      `${t('feedback.phase')}: ${clean(draft.phase).trim() || '—'}`,
    ].filter(Boolean).join('\n')),
  ];
  if (includeLogs) {
    sections.push([`[${t(run ? 'feedback.context' : 'feedback.logs')}]`, snapshot.logs.join('\n') || (run ? '—' : t('feedback.noLogs'))].join('\n'));
  }
  return sections.join('\n\n');
}
