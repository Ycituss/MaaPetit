import type { ProjectInterface, SelectedTask } from '@/types/interface';

export const START_GAME_TASK_NAME = 'start_game';

export const LEGACY_START_GAME_PRETASK_NAMES = [
  '__MXU_PRETASK__start_game',
  '__MXU_PRETASK__start_game_macos',
] as const;

/** 判断任务名是否为「启动游戏」（含旧版 pretask 伪任务名）。 */
export function isStartGameTaskName(taskName: string | undefined): boolean {
  return (
    taskName === START_GAME_TASK_NAME ||
    taskName === '__MXU_PRETASK__start_game' ||
    taskName === '__MXU_PRETASK__start_game_macos'
  );
}

/** 将历史配置中的启动游戏 pretask 伪任务名无感迁移为标准普通任务名 `start_game`。 */
export function normalizeLegacyTaskName(taskName: string): string {
  return isStartGameTaskName(taskName) ? START_GAME_TASK_NAME : taskName;
}

/** 提取启动游戏任务的超时配置（秒），异常或缺失时回退默认值 900。 */
export function getStartGameTimeoutSeconds(task: SelectedTask): number {
  const opt = task.optionValues?.StartGameTimeout;
  if (opt?.type === 'input') {
    const parsed = Number(opt.values?.seconds?.trim());
    if (Number.isFinite(parsed) && parsed >= 30 && parsed <= 900) {
      return Math.trunc(parsed);
    }
  }
  return 900;
}

/**
 * 构造桌面端交互式连接阶段执行 `obsyc.agent.start_game` 所需的解释器与参数。
 * 复用 `interface.json` 声明的 agent Python 入口，并按原 pretask 协议追加单行紧凑 JSON 选项。
 */
export function buildStartGameLaunchCommand(
  task: SelectedTask,
  pi: ProjectInterface | null | undefined,
): { program: string; args: string[]; timeout: number } {
  const agent = Array.isArray(pi?.agent) ? pi?.agent[0] : pi?.agent;
  const program = agent?.child_exec?.trim() || './python/python.exe';
  const programOpt = task.optionValues?.StartGameProgram;
  const path = programOpt?.type === 'input' ? (programOpt.values?.path ?? '') : '';
  const timeout = getStartGameTimeoutSeconds(task);
  const serialized = JSON.stringify({
    StartGameProgram: { path },
    StartGameTimeout: { seconds: String(timeout) },
  });
  return {
    program,
    args: ['-m', 'obsyc.agent.start_game', serialized],
    timeout,
  };
}
