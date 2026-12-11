import { invoke } from '@tauri-apps/api/core';
import { useAppStore } from '@/stores/appStore';
import type { LastNotificationDispatch } from '@/stores/types';
import type { ExternalNotificationConfig } from '@/types/config';
import { loggers } from '@/utils/logger';
import i18n from '@/i18n';

const log = loggers.app;

interface ChannelResult {
  id: string;
  type: string;
  success: boolean;
  error?: string | null;
}

function recordDispatch(
  total: number,
  ok: number,
  failures: LastNotificationDispatch['failures'],
  source: LastNotificationDispatch['source'],
): void {
  useAppStore.getState().setLastNotificationDispatch({
    at: Date.now(),
    ok,
    total,
    failures,
    source,
  });
}

/**
 * 向已配置的外部通知渠道分发一条消息（运行结果通知、定时启动失败通知共用）。
 * 只负责发送与失败日志；是否启用、投递条件（sendWhenComplete / sendWhenError）
 * 由调用方按场景判断。发送失败不抛错，不影响调用方主流程。
 * 发送结果写入内存态 `lastNotificationDispatch`，供设置页展示「最近一次发送」。
 */
export async function dispatchExternalNotification(
  configs: ExternalNotificationConfig[],
  title: string,
  content: string,
  source: LastNotificationDispatch['source'] = 'run',
): Promise<void> {
  if (configs.length === 0) return;
  try {
    const channelResults = await invoke<ChannelResult[]>('send_external_notifications', {
      configs,
      title,
      content,
    });
    const failures: LastNotificationDispatch['failures'] = [];
    for (const channelResult of channelResults) {
      if (!channelResult.success) {
        failures.push({
          id: channelResult.id,
          type: channelResult.type,
          error: channelResult.error ?? null,
        });
        log.warn(i18n.t('notificationReport.reportDispatchError'));
      }
    }
    recordDispatch(channelResults.length, channelResults.length - failures.length, failures, source);
  } catch {
    const message = i18n.t('notificationReport.reportDispatchError');
    log.warn(message);
    recordDispatch(
      configs.length,
      0,
      configs.map((config) => ({ id: config.id, type: config.type, error: message })),
      source,
    );
  }
}
