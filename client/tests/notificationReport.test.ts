import { afterEach, describe, expect, it, vi } from 'vitest';
import i18n from '@/i18n';
import { legacyWebhookPreviewLength } from '@/utils/legacyWebhookPreview';
import { buildNotificationPreview, buildNotificationReport } from '@/utils/notificationReport';
import { renderPlain } from '@/utils/notificationRenderers';

vi.mock('@/i18n', async () => {
  const { createInstance } = await import('i18next');
  const { default: en } = await import('@/i18n/locales/en-US');
  const { default: zh } = await import('@/i18n/locales/zh-CN');
  const instance = createInstance();
  await instance.init({
    lng: 'en-US',
    fallbackLng: 'en-US',
    resources: { 'en-US': { translation: en }, 'zh-CN': { translation: zh } },
    interpolation: { escapeValue: false },
  });
  return { default: instance };
});

afterEach(async () => { await i18n.changeLanguage('en-US'); });

describe('plain notification report', () => {
  it('renders unverified completion in English and Chinese', async () => {
    const facts = {
      kind: 'run_result',
      completeness: 'unknown',
      tasks: [{ taskId: 1, label: 'Daily', seenSucceeded: true, seenFailed: false }],
    } as const;
    const report = buildNotificationReport(facts);
    expect(report.eventId).toMatch(/^[0-9a-f]{32}$/);
    expect(report.eventId).not.toBe(buildNotificationReport(facts).eventId);
    expect(renderPlain(report)).toMatchInlineSnapshot(`
      {
        "content": "Profile: Unknown
      Source was not recorded.
      Confirmed: 1 successful · 0 failed · 0 conflicting
      Overall task completion could not be verified.
      Completed: Daily

      Regards, MaaPetit",
        "title": "MaaPetit: Run ended with no recorded failures",
      }
    `);
    await i18n.changeLanguage('zh-CN');
    expect(renderPlain(report)).toMatchInlineSnapshot(`
      {
        "content": "配置：未知
      来源未记录。
      已确认成功 1 项 · 失败 0 项 · 状态冲突 0 项
      无法确认本轮所有任务的完成情况。
      已完成：Daily

      MaaPetit敬上",
        "title": "MaaPetit：运行结束，未记录失败",
      }
    `);
  });

  it('shows the named Chinese title, recorded task timestamps and closing line', async () => {
    await i18n.changeLanguage('zh-CN');
    const sample = buildNotificationPreview();
    const preview = renderPlain(sample);
    expect(preview.title).toBe('MaaPetit：日常领奖，1个任务未完成。');
    expect(preview.content).toContain('任务时间：09:00:12 至 09:10:24（约 10 分钟）');
    expect(preview.content.endsWith('\nMaaPetit敬上')).toBe(true);
    expect(preview.content).toContain('配置：日常领奖');
    const compact = renderPlain(sample, { detailLevel: 'compact' });
    expect(compact.title).toBe(preview.title);
    expect(compact.content).not.toMatch(/配置：|来源：|已确认成功|建议|请|无法确认|抛竿|金边|新鱼|逃脱|超时|稀有/);
    expect(compact.content).toContain('已完成：领取奖励');
    expect(compact.content).toContain('渔获：8\n用时：10 分钟\n品质：金 0 · 紫 0');
    expect(compact.content).not.toContain('按重叠场次估算');
    expect(renderPlain(sample, { detailLevel: 'compact', includeFishingStats: false }).content).not.toContain('渔获：');
  });

  it('omits source, profile and advice from compact scheduled startup failures', async () => {
    await i18n.changeLanguage('zh-CN');
    const report = buildNotificationReport({
      kind: 'schedule_start_failed',
      instanceName: '日常领奖',
      source: { kind: 'schedule', policyName: '早间计划', slotLabel: '09:00' },
    });
    expect(renderPlain(report, { detailLevel: 'compact' }).content)
      .toBe('定时启动未完成。\n\nMaaPetit敬上');
  });

  it('keeps failure evidence first and caps failures, successes and rare fish independently', () => {
    const sample = buildNotificationPreview();
    if (sample.kind !== 'run_result' || !sample.fishing) throw Error('Missing sample fishing data');
    const fishing = {
      ...sample.fishing,
      fishNames: { ...sample.fishing.fishNames, status: 'complete' as const },
      rareFish: Array.from({ length: 12 }, (_, i) => ({
        name: 'Rare ' + (i + 1) + '!', rarity: 'gold' as const, count: 1,
      })),
    };
    const report = buildNotificationReport({
      kind: 'run_result',
      completeness: 'unknown',
      instanceName: 'My config',
      fishing,
      tasks: [
        ...Array.from({ length: 11 }, (_, i) => ({
          taskId: i, label: 'Success ' + (i + 1) + '!', seenSucceeded: true, seenFailed: false,
        })),
        ...Array.from({ length: 7 }, (_, i) => ({
          taskId: i + 11, label: 'Failure ' + (i + 1) + '!', seenSucceeded: i === 0, seenFailed: true,
        })),
      ],
    });
    const { content } = renderPlain(report);
    expect(content.indexOf('Failure 1!')).toBeLessThan(content.indexOf('Success 1!'));
    expect(content.indexOf('Success 1!')).toBeLessThan(content.indexOf('Rare 1!'));
    expect(content).toContain('2 additional items with failure evidence');
    expect(content).toContain('1 additional successful tasks');
    expect(content).toContain('2 additional entries');
    expect(content).not.toMatch(/Failure 6!|Success 11!|Rare 11!/);
    expect(content).toMatch(/overlap/i);
    const compact = renderPlain(report, { detailLevel: 'compact' }).content;
    expect(compact).toContain('Failure 1!');
    expect(compact).toContain('Success 1!');
    expect(compact).toContain('1 additional successful tasks');
    expect(compact).not.toMatch(/My config|Profile:|Source was|Confirmed:|Overall task completion|Success 11!|Rare 1!|overlap/i);
    expect(renderPlain(report, { includeFishingStats: false }).content).not.toContain('Rare 1!');
  });

  it('filters known credentials, URLs, local paths and unknown callback entries before rendering', () => {
    const report = buildNotificationReport({
      kind: 'run_result',
      completeness: 'unknown',
      instanceName: 'label https://private.example/secret',
      source: { kind: 'schedule', policyName: 'C:\\User Files\\private.txt', slotLabel: 'uid=987654' },
      tasks: [{
        taskId: 1, label: 'Daily short-credential',
        entry: '/home/private/file.log', seenSucceeded: false, seenFailed: true,
      }],
    }, ['short-credential']);
    const secrets = /private|short-credential|987654/;
    expect(JSON.stringify(report)).not.toMatch(secrets);
    expect(renderPlain(report).content).not.toMatch(secrets);
    expect(renderPlain(buildNotificationPreview()).content).not.toMatch(secrets);
  });
});

describe('legacy GET preview', () => {
  it('counts the encoded UTF-8 URL without exposing the template or expanding inserted placeholders', () => {
    const template = ' https://test.invalid/鱼?title={title}&c={content}&t={time} ';
    const expected = 'https://test.invalid/%E9%B1%BC?title=%E9%B1%BC%21&c=%7Btitle%7D%F0%9F%A6%80&t={time}';
    expect(legacyWebhookPreviewLength(template, { title: '鱼!', content: '{title}🦀' }))
      .toBe(Buffer.byteLength(expected));
  });

  it.each([2000, 2001, 4096, 4097, 8192])('returns the full %i-byte sample length', (size) => {
    const base = 'https://test.invalid/?q=';
    expect(legacyWebhookPreviewLength(base + '{content}', {
      title: '', content: 'a'.repeat(size - base.length),
    })).toBe(size);
  });
});
