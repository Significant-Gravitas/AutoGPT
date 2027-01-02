"use client";

import { Settings01Icon } from "@hugeicons/core-free-icons";
import { SectionMobileNav } from "@/components/layout/SectionNav/SectionMobileNav";
import { useSettingsSidebar } from "../SettingsSidebar/useSettingsSidebar";
import { useOrgAnswers } from "./useOrgAnswers";

export function SettingsMobileNav() {
  const { groups, org } = useSettingsSidebar(useOrgAnswers());
  return (
    <SectionMobileNav
      groups={groups}
      namedOwnerID={org?.id}
      sectionName="Settings"
      sectionIcon={Settings01Icon}
    />
  );
}
