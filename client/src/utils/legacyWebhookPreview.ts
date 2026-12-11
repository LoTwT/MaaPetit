import type { PlainNotification } from '@/utils/notificationRenderers';

/** Match Rust urlencoding::encode, which leaves only RFC 3986 unreserved characters. */
function encodePlaceholder(value: string): string {
  return encodeURIComponent(value.replace(/[\uD800-\uDFFF]/gu, '\uFFFD')).replace(/[!'()*]/g,
    (character) => '%' + character.charCodeAt(0).toString(16).toUpperCase(),
  );
}

export function legacyWebhookPreviewLength(template: string, { title, content }: PlainNotification): number {
  const url = template.trim()
    .replaceAll('{title}', () => encodePlaceholder(title))
    .replaceAll('{content}', () => encodePlaceholder(content));
  try {
    return new TextEncoder().encode(new URL(url).href).length;
  } catch {
    // Show the expanded template length while an invalid address is being edited.
    return new TextEncoder().encode(url).length;
  }
}
