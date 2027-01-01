import { PAGE_TITLES } from "@/playwright/journeys/route-table";
import { render, screen } from "@/tests/integrations/test-utils";
import type { Metadata } from "next";
import type { ReactNode } from "react";
import { describe, expect, test } from "vitest";
import ExpertLayout, {
  metadata as expertMetadata,
} from "../experts/[expertId]/layout";
import AutopilotLayout, {
  metadata as autopilotMetadata,
} from "../experts/autopilot/layout";
import FollowupsLayout, {
  metadata as followupsMetadata,
} from "../library/followups/layout";
import SkillsLayout, {
  metadata as skillsMetadata,
} from "../library/skills/layout";
import CreatorDashboardLayout, {
  metadata as creatorDashboardMetadata,
} from "../profile/(user)/dashboard/layout";
import ProfileSettingsLayout, {
  metadata as profileSettingsMetadata,
} from "../profile/(user)/settings/layout";
import SettingsAccountLayout, {
  metadata as accountMetadata,
} from "../settings/account/layout";
import SettingsBillingLayout, {
  metadata as billingMetadata,
} from "../settings/billing/layout";
import SettingsCreatorDashboardLayout, {
  metadata as settingsCreatorDashboardMetadata,
} from "../settings/creator-dashboard/layout";
import SettingsMemoryLayout, {
  metadata as memoryMetadata,
} from "../settings/memory/layout";
import SettingsSpendLayout, {
  metadata as spendMetadata,
} from "../settings/spend/layout";
import TeamExpertLayout, {
  metadata as teamExpertMetadata,
} from "../teams/[teamId]/experts/layout";

// These client pages name their tab in Next's metadata, from a layout beside
// each: a title they set in an effect lasted under a second on a full load
// (#17588). Each title is the one the route crawl checks the page's tab for.

interface RouteLayout {
  route: string;
  Layout: (props: { children: ReactNode }) => ReactNode;
  metadata: Metadata;
}

const LAYOUTS: RouteLayout[] = [
  {
    route: "/library/followups",
    Layout: FollowupsLayout,
    metadata: followupsMetadata,
  },
  {
    route: "/library/skills",
    Layout: SkillsLayout,
    metadata: skillsMetadata,
  },
  {
    route: "/profile/dashboard",
    Layout: CreatorDashboardLayout,
    metadata: creatorDashboardMetadata,
  },
  {
    route: "/profile/settings",
    Layout: ProfileSettingsLayout,
    metadata: profileSettingsMetadata,
  },
  {
    route: "/settings/account",
    Layout: SettingsAccountLayout,
    metadata: accountMetadata,
  },
  {
    route: "/settings/billing",
    Layout: SettingsBillingLayout,
    metadata: billingMetadata,
  },
  {
    route: "/settings/creator-dashboard",
    Layout: SettingsCreatorDashboardLayout,
    metadata: settingsCreatorDashboardMetadata,
  },
  {
    route: "/settings/memory",
    Layout: SettingsMemoryLayout,
    metadata: memoryMetadata,
  },
  {
    route: "/settings/spend",
    Layout: SettingsSpendLayout,
    metadata: spendMetadata,
  },
];

describe.each(LAYOUTS)("$route", ({ route, Layout, metadata }) => {
  test("names the tab with the title the route crawl checks for", () => {
    expect(PAGE_TITLES[route]).toEqual(expect.any(String));
    expect(metadata.title).toBe(PAGE_TITLES[route]);
  });

  test("renders its page", () => {
    render(
      <Layout>
        <p>The page itself</p>
      </Layout>,
    );

    expect(screen.getByText("The page itself")).toBeDefined();
  });
});

// The layout above each of these gives no title, for the list page to name its
// own tab: without one here, the tab would have none.
describe.each([
  {
    route: "/experts/[expertId]",
    Layout: ExpertLayout,
    metadata: expertMetadata,
  },
  {
    route: "/experts/autopilot",
    Layout: AutopilotLayout,
    metadata: autopilotMetadata,
  },
  {
    route: "/teams/[teamId]/experts/[expertId]",
    Layout: TeamExpertLayout,
    metadata: teamExpertMetadata,
  },
])("$route", ({ Layout, metadata }) => {
  test("keeps the site's name in the tab, and renders its page", () => {
    expect(metadata.title).toBe("AutoGPT Platform");
    render(
      <Layout>
        <p>The page itself</p>
      </Layout>,
    );

    expect(screen.getByText("The page itself")).toBeDefined();
  });
});
