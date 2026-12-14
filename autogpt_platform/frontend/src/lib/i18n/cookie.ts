import { locales, type Locale } from "@/i18n";

export const LOCALE_COOKIE_NAME = "NEXT_LOCALE";

/**
 * Persists the user's chosen locale in a cookie so server components and
 * middleware can read it on the next request without a locale in the URL.
 * next-intl's own `setLocale` works with URL-based routing; since AutoGPT
 * keeps locale in a cookie (no `/es/...` prefix), we set it here.
 */
export function setLocaleCookie(locale: Locale): void {
  if (typeof document === "undefined") return;
  const value = (locales as readonly string[]).includes(locale) ? locale : "en";
  document.cookie = `${LOCALE_COOKIE_NAME}=${value}; path=/; max-age=31536000; samesite=lax`;
}
