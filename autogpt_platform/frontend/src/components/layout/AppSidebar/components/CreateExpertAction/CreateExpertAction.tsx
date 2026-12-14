"use client";

import { Icon } from "@/components/atoms/Icon/Icon";
import {
  SidebarMenuAction,
  useSidebar,
} from "@/components/molecules/Sidebar/Sidebar";
import { CreateExpertDialog } from "@/components/organisms/CreateExpertDialog/CreateExpertDialog";
import { Add01Icon } from "@hugeicons/core-free-icons";
import { useState } from "react";

// Beside the Team link, shown on hover and focus: creating an expert from
// anywhere, without going to the team page first.
export function CreateExpertAction() {
  const [isOpen, setIsOpen] = useState(false);
  const { setOpenMobile } = useSidebar();

  return (
    <>
      <SidebarMenuAction
        showOnHover
        aria-label="Create an Expert"
        title="Create an Expert"
        onClick={() => setIsOpen(true)}
      >
        <Icon icon={Add01Icon} tone="emphasis-soft" />
      </SidebarMenuAction>
      <CreateExpertDialog
        open={isOpen}
        onClose={() => setIsOpen(false)}
        // On a phone the sidebar is a sheet over the page: it has to go too,
        // or it covers the chat that just opened.
        onCreated={() => setOpenMobile(false)}
      />
    </>
  );
}
