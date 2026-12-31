import { useEffect } from 'react';
import { useObsycCallbackLogger, useObsycAgentLogger } from './useObsycCallbackLogger';
import { useStarOrderReminder } from './useStarOrderReminder';
import { startGlobalCallbackListener } from '@/services/callbackCache';

export function useObsycLogListeners() {
  // 启用 OBSYC 回调日志监听
  useObsycCallbackLogger();
  useStarOrderReminder();
  useObsycAgentLogger();

  useEffect(() => {
    void startGlobalCallbackListener().catch(() => {});
  }, []);
}
