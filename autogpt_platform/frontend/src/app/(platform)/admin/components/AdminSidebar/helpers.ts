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
  UserIcon,
  UserMultipleIcon,
} from "@hugeicons/core-free-icons";

import { environment } from "@/services/environment";
import { isTestDataSurfaceEnabled } from "../../test-data/helpers";
import type { IconSvgElement } from "@hugeicons/react";

export interface AdminNavItem {
  label: string;
  href: string;
  Icon: IconSvgElement;
}

// Where an admin lands: the menu entry and the bare /admin route both go here.
export const ADMIN_HOME_HREF = "/admin/users";

// Built per call so the environment-dependent links follow the live check
// instead of the value at module load.
export function getAdminNavItems(): AdminNavItem[] {
  // Marketplace review and per-user spending are tools for whoever operates
  // the hosted platform; a self-hosted install has nothing to act on there.
  const cloudOnly: AdminNavItem[] = environment.isCloud()
    ? [
        {
          label: "Marketplace Management",
          href: "/admin/marketplace",
          Icon: UserMultipleIcon,
        },
        {
          label: "User Spending",
          href: "/admin/spending",
          Icon: DollarSignIcon,
        },
      ]
    : [];
  return [
    { label: "Users", href: ADMIN_HOME_HREF, Icon: UserIcon },
    {
      label: "Organization Access",
      href: "/admin/organizations",
      Icon: Building03Icon,
    },
    ...cloudOnly,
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
    // Test data seeding only exists on local stacks; hide the entry point
    // everywhere else so cloud admins don't hit a guaranteed 403/404.
    ...(isTestDataSurfaceEnabled()
      ? [{ label: "Test Data", href: "/admin/test-data", Icon: Database01Icon }]
      : []),
  ];
}
