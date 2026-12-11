import { createElement } from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { expect, it, vi } from 'vitest';
import { NotificationSection } from '@/components/settings/NotificationSection';
import { defaultExternalNotificationSettings } from '@/types/config';

const settings = vi.hoisted(() => ({
  detailLevel: 'detailed' as 'detailed' | 'compact',
}));

vi.mock('@/utils/paths', async (importOriginal) => ({
  ...await importOriginal<typeof import('@/utils/paths')>(),
  isTauri: () => true,
}));

vi.mock('react-i18next', () => ({
  useTranslation: () => ({ t: (key: string) => key }),
}));

vi.mock('@/stores/appStore', async () => {
  const { defaultExternalNotificationSettings } = await import('@/types/config');
  return {
    useAppStore: (select: (state: unknown) => unknown) => select({
      externalNotification: {
        configs: [],
        delivery: { ...defaultExternalNotificationSettings.delivery, detailLevel: settings.detailLevel },
      },
    }),
  };
});

function fishingToggle(markup: string): string | undefined {
  return markup.match(
    /<button[^>]*aria-label="notificationReport\.includeFishingStats"[^>]*>/,
  )?.[0];
}

function activeDetailLabel(markup: string): string | undefined {
  return markup.match(
    /<button[^>]*aria-pressed="true"[^>]*>(notificationReport\.detail(?:Compact|Detailed))<\/button>/,
  )?.[1];
}

it('keeps fishing statistics enabled in both detail modes', () => {
  expect(defaultExternalNotificationSettings.delivery.includeFishingStats).toBe(true);

  settings.detailLevel = 'compact';
  const compact = renderToStaticMarkup(createElement(NotificationSection));
  const compactToggle = fishingToggle(compact);
  expect(compactToggle).toBeDefined();
  expect(compactToggle).toContain('aria-pressed="true"');
  expect(compactToggle).not.toContain('disabled=""');
  expect(activeDetailLabel(compact)).toBe('notificationReport.detailCompact');
  expect(compact).not.toContain('<select');
  expect(compact).not.toContain('type="checkbox"');

  settings.detailLevel = 'detailed';
  const detailed = renderToStaticMarkup(createElement(NotificationSection));
  const detailedToggle = fishingToggle(detailed);
  expect(detailedToggle).toBeDefined();
  expect(detailedToggle).toContain('aria-pressed="true"');
  expect(detailedToggle).not.toContain('disabled=""');
  expect(activeDetailLabel(detailed)).toBe('notificationReport.detailDetailed');
});
