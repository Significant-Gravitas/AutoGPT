// The "General" tab keeps the internal `profile` id so existing ?tab=profile
// deep links stay valid; only the visible label changed. Spend keeps `billing`
// for the same reason.
const TABS = ["profile", "members", "teams", "billing"] as const;

type OrgSettingsTab = (typeof TABS)[number];

// An old link to the Invitations tab opens Members, where invitations are now.
// One to a tab that doesn't exist opens General.
export function resolveTab(requested: string | null): OrgSettingsTab {
  if (requested === "invitations") return "members";
  return TABS.find((tab) => tab === requested) ?? "profile";
}
