export const deliveryStatuses = ['accepted', 'failed', 'partial', 'unknown', 'not_attempted'] as const;
export type DeliveryStatus = typeof deliveryStatuses[number];
export const deliveryPhases = ['validation', 'token', 'connect', 'send', 'response', 'finished'] as const;
export type DeliveryPhase = typeof deliveryPhases[number];
export const segmentStates = ['not_started', 'in_flight', 'accepted', 'rejected', 'unknown'] as const;
export type SegmentState = typeof segmentStates[number];

/** Closed set of typed error codes emitted by `obsyc_notification::DeliveryCode`. */
export const deliveryErrorCodes = [
  'private_webhook_denied',
  'invalid_config',
  'invalid_url',
  'client_init',
  'token_failed',
  'deadline',
  'request_failed',
  'webhook_http_error',
  'telegram_rejected',
  'telegram_rate_limited',
  'telegram_unconfirmed',
  'bark_rejected',
  'bark_rate_limited',
  'bark_unavailable',
  'bark_unconfirmed',
  'server_chan_max_rejected',
  'server_chan_max_rate_limited',
  'server_chan_max_unavailable',
  'server_chan_max_unconfirmed',
  'qq_rejected',
  'qq_response_unconfirmed',
  'weixin_candidate',
  'weixin_too_long',
  'weixin_revoked',
  'weixin_changed',
  'weixin_rejected',
  'desktop_unavailable',
  'desktop_unconfirmed',
  'weixin_unconfirmed',
  'response_read_failed',
  'interrupted',
] as const;
export type DeliveryErrorCode = typeof deliveryErrorCodes[number];

export interface ChannelDeliveryResult {
  id: string;
  type: string;
  success: boolean;
  error: string | null;
  status: DeliveryStatus;
  phase: DeliveryPhase | null;
  acceptedSegments: number;
  totalSegments: number | null;
  currentSegment: { index: number | null; state: SegmentState };
  safeErrorCode: DeliveryErrorCode | null;
}

export type DeliveryTarget = Pick<ChannelDeliveryResult, 'type' | 'id'>;

export function channelKey({ type, id }: DeliveryTarget) {
  return JSON.stringify([type, id]);
}

export type HistorySource = 'completed' | 'failed' | 'stopped' | 'startFailed'
  | 'treeChoppingProgress' | 'fishingProgress' | 'fishingNoCatch' | 'radiantCatch' | 'shopping' | 'vegetablePrice' | 'starOrder' | 'fertilizerReady' | 'test';

type Evidence = Omit<ChannelDeliveryResult, 'id' | 'type' | 'success' | 'error'>;

export type HistoryChannel = { id: string; type: 'customWebhook' | 'qqBot' | 'serverChanMax' | 'telegram' | 'bark' | 'clawbotLive' | 'systemNotification' | 'other' }
  & (Evidence | { status?: undefined });

export interface NotificationRequest {
  requestId: string;
  source: HistorySource;
  runId: string | null;
  startedAt: number;
  finishedAt: number | null;
  channels: HistoryChannel[];
  omittedChannels?: number;
}

export interface NotificationHistorySnapshot {
  automatic: NotificationRequest[];
  tests: NotificationRequest[];
}
