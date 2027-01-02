"use client";

import { SlidersHorizontalIcon } from "@hugeicons/core-free-icons";
import { SectionMobileNav } from "@/components/layout/SectionNav/SectionMobileNav";
import { useAdminSidebar } from "../AdminSidebar/useAdminSidebar";

export function AdminMobileNav() {
  const { items } = useAdminSidebar();
  return (
    <SectionMobileNav
      groups={[{ items }]}
      sectionName="Admin"
      sectionIcon={SlidersHorizontalIcon}
      showBackLink
    />
  );
}
