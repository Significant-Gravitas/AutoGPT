import {
  BrainIcon,
  Building03Icon,
  Calculator01Icon,
  Database01Icon,
  DollarSignIcon,
  File02Icon,
  Pulse01Icon,
  ReceiptTextIcon,
  Robot01Icon,
  ShieldKeyIcon,
  SlidersHorizontalIcon,
  UserIcon,
  UserMultipleIcon,
} from "@hugeicons/core-free-icons";

import { isTestDataSurfaceEnabled } from "../../test-data/helpers";
import type { IconSvgElement } from "@hugeicons/react";

export interface AdminNavItem {
  label: string;
  href: string;
  Icon: IconSvgElement;
}

// Built per call so the local-only Test Data link follows the live
// environment check instead of the value at module load.
export function getAdminNavItems(): AdminNavItem[] {
  return [
    { label: "Users", href: "/admin/users", Icon: UserIcon },
    {
      label: "Organization Access",
      href: "/admin/organizations",
      Icon: Building03Icon,
    },
    {
      label: "Marketplace Management",
      href: "/admin/marketplace",
      Icon: UserMultipleIcon,
    },
    { label: "User Spending", href: "/admin/spending", Icon: DollarSignIcon },
    {
      label: "System Diagnostics",
      href: "/admin/diagnostics",
      Icon: Pulse01Icon,
    },
    {
      label: "Platform Costs",
      href: "/admin/platform-costs",
      Icon: ReceiptTextIcon,
    },
    {
      label: "Execution Analytics",
      href: "/admin/execution-analytics",
      Icon: File02Icon,
    },
    { label: "Bot Analytics", href: "/admin/bots", Icon: Robot01Icon },
    {
      label: "Block Cost Estimates",
      href: "/admin/block-cost-estimates",
      Icon: Calculator01Icon,
    },
    { label: "Memory Inspector", href: "/admin/memory", Icon: BrainIcon },
    { label: "OAuth Apps", href: "/admin/oauth-apps", Icon: ShieldKeyIcon },
    {
      label: "Admin settings",
      href: "/admin/settings",
      Icon: SlidersHorizontalIcon,
    },
    // Test data seeding only exists on local stacks; hide the entry point
    // everywhere else so cloud admins don't hit a guaranteed 403/404.
    ...(isTestDataSurfaceEnabled()
      ? [{ label: "Test Data", href: "/admin/test-data", Icon: Database01Icon }]
      : []),
  ];
}
