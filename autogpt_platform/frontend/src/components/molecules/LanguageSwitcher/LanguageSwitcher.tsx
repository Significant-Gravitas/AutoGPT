"use client";

import { Globe02Icon } from "@hugeicons/core-free-icons";
import { Icon } from "@/components/atoms/Icon/Icon";
import {
  SidebarMenu,
  SidebarMenuButton,
  SidebarMenuItem,
} from "@/components/molecules/Sidebar/Sidebar";
import { useLocale, useTranslations } from "next-intl";
import { useRouter } from "next/navigation";
import { locales, type Locale } from "@/i18n";
import { setLocaleCookie } from "@/lib/i18n/cookie";

const LOCALE_LABELS: Record<Locale, string> = {
  en: "English",
  es: "Español",
  zh: "中文",
};

export function LanguageSwitcher() {
  const t = useTranslations("language");
  const locale = useLocale() as Locale;
  const router = useRouter();

  function handleLocaleChange() {
    const next = (locales as readonly Locale[]).find((l) => l !== locale);
    if (!next) return;
    setLocaleCookie(next);
    router.refresh();
  }

  return (
    <SidebarMenu>
      <SidebarMenuItem>
        <SidebarMenuButton
          tooltip={t("switch")}
          isActive={false}
          variant="nav"
          className="cursor-pointer"
          onClick={handleLocaleChange}
        >
          <Icon icon={Globe02Icon} tone="emphasis-soft" className="size-4" />
          <span className="truncate">
            {t("label")}: {LOCALE_LABELS[locale]}
          </span>
        </SidebarMenuButton>
      </SidebarMenuItem>
    </SidebarMenu>
  );
}
