import {
  BrainIcon,
  ChartIncreaseIcon,
  CreditCardIcon,
  Folder01Icon,
  Key01Icon,
  MessageMultiple01Icon,
  PlugSocketIcon,
  SlidersHorizontalIcon,
  UserIcon,
  UserMultiple02Icon,
} from "@hugeicons/core-free-icons";
import type { IconSvgElement } from "@hugeicons/react";

interface SettingsNavItem {
  label: string;
  href: string;
  Icon: IconSvgElement;
}

export const BILLING: SettingsNavItem = {
  label: "Billing",
  href: "/settings/billing",
  Icon: CreditCardIcon,
};

// Where a team organization has no Billing, as payments are off.
export const SPEND: SettingsNavItem = {
  label: "Spend",
  href: "/settings/spend",
  Icon: CreditCardIcon,
};

export const MEMBERS: SettingsNavItem = {
  label: "Members",
  href: "/settings/organization",
  Icon: UserMultiple02Icon,
};

// Only with Local PC and projects on.
export const PROJECTS: SettingsNavItem = {
  label: "Projects",
  href: "/settings/projects",
  Icon: Folder01Icon,
};

// In an organization, Billing is the organization's instead.
export const yourNavItems: SettingsNavItem[] = [
  { label: "Profile", href: "/settings/profile", Icon: UserIcon },
  {
    label: "Account",
    href: "/settings/account",
    Icon: SlidersHorizontalIcon,
  },
  {
    label: "Memory",
    href: "/settings/memory",
    Icon: BrainIcon,
  },
  BILLING,
  {
    label: "Integrations",
    href: "/settings/integrations",
    Icon: PlugSocketIcon,
  },
  PROJECTS,
  { label: "Bots", href: "/settings/bots", Icon: MessageMultiple01Icon },
  { label: "AutoGPT API Keys", href: "/settings/api-keys", Icon: Key01Icon },
  {
    label: "Creator Dashboard",
    href: "/settings/creator-dashboard",
    Icon: ChartIncreaseIcon,
  },
];
