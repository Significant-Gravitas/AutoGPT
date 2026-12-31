"use client";

import { SectionSidebar } from "@/components/layout/SectionNav/SectionSidebar";
import { useSettingsSidebar } from "./useSettingsSidebar";

export function SettingsSidebar() {
  const { groups } = useSettingsSidebar();
  return <SectionSidebar groups={groups} className="w-[237px]" />;
}
