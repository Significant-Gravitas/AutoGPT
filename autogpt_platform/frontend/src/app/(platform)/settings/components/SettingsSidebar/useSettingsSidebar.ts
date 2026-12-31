import { useIsBillingEnabled } from "@/hooks/useIsBillingEnabled";
import { useOrganizationPlaces } from "@/components/layout/Navbar/components/OrganizationSwitcher/useOrganizationPlaces";
import { usePathname } from "next/navigation";
import { settingsNavItems } from "./helpers";

export function useSettingsSidebar() {
  const pathname = usePathname();
  // The person's own place is no organization to set up.
  const { isInOrganization } = useOrganizationPlaces();
  const isBillingEnabled = useIsBillingEnabled();

  const items = settingsNavItems
    .filter((item) => item.href !== "/settings/billing" || isBillingEnabled)
    .filter((item) => !item.isForOrganization || isInOrganization)
    .map((item) => ({
      ...item,
      isActive:
        pathname === item.href ||
        (item.href !== "/settings" && pathname.startsWith(`${item.href}/`)),
    }));

  return { items };
}
