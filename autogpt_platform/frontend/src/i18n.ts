import { getRequestConfig } from "next-intl/server";
import { cookies } from "next/headers";

export const locales = ["en", "es", "zh"] as const;
export type Locale = (typeof locales)[number];
export const defaultLocale: Locale = "en";

export function isLocale(value: string): value is Locale {
  return (locales as readonly string[]).includes(value);
}

export async function getLocale(): Promise<Locale> {
  const stored = (await cookies()).get("NEXT_LOCALE")?.value;
  return stored && isLocale(stored) ? stored : defaultLocale;
}

async function loadMessages(locale: Locale) {
  switch (locale) {
    case "es":
      return (await import("../messages/es.json")).default;
    case "zh":
      return (await import("../messages/zh.json")).default;
    case "en":
    default:
      return (await import("../messages/en.json")).default;
  }
}

export default getRequestConfig(async () => {
  const locale = await getLocale();
  return {
    locale,
    messages: await loadMessages(locale),
  };
});
