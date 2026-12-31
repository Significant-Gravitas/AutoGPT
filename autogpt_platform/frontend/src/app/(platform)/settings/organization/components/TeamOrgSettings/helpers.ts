// The "General" tab keeps the internal `profile` id so existing ?tab=profile
// deep links stay valid; only the visible label changed. Spend keeps `billing`
// for the same reason.
const TABS = ["profile", "members", "teams", "billing"] as const;

type OrgSettingsTab = (typeof TABS)[number];

// An old link to the Invitations tab opens Members, where invitations are now.
// One to a tab that isn't there opens General: an installation with Billing has
// no Spend here.
export function resolveTab(
  requested: string | null,
  hasSpendTab: boolean,
): OrgSettingsTab {
  if (requested === "invitations") return "members";
  if (requested === "billing" && !hasSpendTab) return "profile";
  return TABS.find((tab) => tab === requested) ?? "profile";
}
