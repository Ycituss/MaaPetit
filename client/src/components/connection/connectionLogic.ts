import type { GamescopeInstance } from '@/types/obsyc';
import type { getLinuxDiscoveryNeeds } from '@/services/controller';

/** 将 uinput 尺寸输入字符串解析为正整数；空串或非法输入返回 undefined */
export function parseUinputDimension(value: string): number | undefined {
  const trimmed = value.trim();
  if (!trimmed) return undefined;
  const n = Number.parseInt(trimmed, 10);
  return Number.isFinite(n) && n > 0 ? n : undefined;
}

export function isEligibleGamescopeInstance(
  instance: GamescopeInstance,
  needs: ReturnType<typeof getLinuxDiscoveryNeeds>,
) {
  if (needs.needGamescopeNode && instance.pipewire_node_id === 0) return false;
  if (needs.needEisSocket && !instance.eis_socket_path) return false;
  return true;
}

// Linux：判断给定选择是否满足当前配置所需的全部设备
export function isLinuxReady(
  linuxNeeds: ReturnType<typeof getLinuxDiscoveryNeeds> | null,
  instance: GamescopeInstance | null,
  wlr: string | null,
) {
  if (!linuxNeeds) return false;
  if (linuxNeeds.needGamescopeNode || linuxNeeds.needEisSocket) {
    if (!instance || !isEligibleGamescopeInstance(instance, linuxNeeds)) return false;
  }
  return !linuxNeeds.needWlrSocket || !!wlr;
}
