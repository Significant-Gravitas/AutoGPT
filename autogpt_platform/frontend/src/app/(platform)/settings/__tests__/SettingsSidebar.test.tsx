import type { AnchorHTMLAttributes, ReactNode } from "react";
import { useOrgTeamStore } from "@/services/org-team/store";
import { render, screen, within } from "@/tests/integrations/test-utils";
import { beforeEach, describe, expect, it, vi } from "vitest";

let mockIsBillingEnabled = true;
let mockIsBillingResolved = true;
let mockSkillLearningEnabled = false;
let mockLocalPcEnabled = false;
let mockProjectsEnabled = false;
vi.mock("@/services/feature-flags/use-get-flag", async (importOriginal) => {
  const actual =
    await importOriginal<
      typeof import("@/services/feature-flags/use-get-flag")
    >();
  return {
    ...actual,
    useGetFlag: (flag: string) =>
      flag === "SHOW_ORG_SETTINGS"
        ? process.env.NEXT_PUBLIC_FORCE_FLAG_SHOW_ORG_SETTINGS === "true"
        : (flag === "dream-skill-learning-enabled" &&
            mockSkillLearningEnabled) ||
          (flag === "local-pc-executor" && mockLocalPcEnabled) ||
          (flag === "local-pc-projects" && mockProjectsEnabled),
  };
});
vi.mock("@/hooks/useIsBillingEnabled", () => ({
  useIsBillingEnabled: () => mockIsBillingEnabled,
  useBillingStatus: () => ({
    isBillingEnabled: mockIsBillingEnabled,
    isResolved: mockIsBillingResolved,
  }),
}));

type MockLinkProps = AnchorHTMLAttributes<HTMLAnchorElement> & {
  children: ReactNode;
  href: string;
};

const { usePathnameMock } = vi.hoisted(() => ({
  usePathnameMock: vi.fn(() => "/settings/profile"),
}));

vi.mock("next/navigation", () => ({
  useRouter: () => ({
    push: vi.fn(),
    replace: vi.fn(),
    prefetch: vi.fn(),
    back: vi.fn(),
    forward: vi.fn(),
    refresh: vi.fn(),
  }),
  usePathname: usePathnameMock,
  useSearchParams: () => new URLSearchParams(),
  useParams: () => ({}),
}));

vi.mock("next/link", () => ({
  __esModule: true,
  default: function MockLink({ children, href, ...props }: MockLinkProps) {
    return (
      <a href={href} {...props}>
        {children}
      </a>
    );
  },
  useLinkStatus: () => ({ pending: false }),
}));

import {
  PERSONAL_ORG,
  TEAM_ORG,
  seedActiveOrg,
} from "../organization/__tests__/fixtures";
import { SettingsSidebar } from "../components/SettingsSidebar/SettingsSidebar";

const expectedItems = [
  { label: "Profile", href: "/settings/profile" },
  { label: "Account", href: "/settings/account" },
  { label: "Billing", href: "/settings/billing" },
  { label: "Integrations", href: "/settings/integrations" },
  { label: "AutoGPT API Keys", href: "/settings/api-keys" },
  { label: "Creator Dashboard", href: "/settings/creator-dashboard" },
];

describe("SettingsSidebar", () => {
  beforeEach(() => {
    usePathnameMock.mockReturnValue("/settings/profile");
    process.env.NEXT_PUBLIC_FORCE_FLAG_SHOW_ORG_SETTINGS = "false";
    mockIsBillingEnabled = true;
    mockIsBillingResolved = true;
    mockSkillLearningEnabled = false;
    mockLocalPcEnabled = false;
    mockProjectsEnabled = false;
    useOrgTeamStore.setState({ orgs: [], activeOrgID: null });
  });

  it.each([
    [false, false],
    [true, false],
    [false, true],
  ])(
    "leaves Projects out with Local PC %s and projects %s",
    (localPc, projects) => {
      mockLocalPcEnabled = localPc;
      mockProjectsEnabled = projects;
      render(<SettingsSidebar />);
      expect(screen.queryByRole("link", { name: "Projects" })).toBeNull();
    },
  );

  it("shows Projects with Local PC and projects on", () => {
    mockLocalPcEnabled = true;
    mockProjectsEnabled = true;
    render(<SettingsSidebar />);
    expect(
      screen.getByRole("link", { name: "Projects" }).getAttribute("href"),
    ).toBe("/settings/projects");
  });

  it("shows personal learning settings when Graphiti is disabled", () => {
    mockSkillLearningEnabled = true;
    render(<SettingsSidebar />);
    expect(
      screen.getByRole("link", { name: "Memory" }).getAttribute("href"),
    ).toBe("/settings/memory");
  });

  it("leaves Billing out on a self-hosted install without payments", () => {
    mockIsBillingEnabled = false;
    render(<SettingsSidebar />);

    expect(screen.queryByRole("link", { name: /billing/i })).toBeNull();
    expect(screen.getByRole("link", { name: /integrations/i })).toBeDefined();
  });

  it("renders a Back link to /copilot and all 6 nav items with correct hrefs", () => {
    render(<SettingsSidebar />);

    const back = screen.getByRole("link", { name: /back/i });
    expect(back.getAttribute("href")).toBe("/copilot");

    for (const { label, href } of expectedItems) {
      const link = screen.getByRole("link", { name: new RegExp(label, "i") });
      expect(link.getAttribute("href")).toBe(href);
    }
    expect(screen.queryByRole("link", { name: /organization/i })).toBeNull();
  });

  it("marks the nav item matching the current pathname as active", () => {
    usePathnameMock.mockReturnValue("/settings/billing");
    render(<SettingsSidebar />);

    const billing = screen.getByRole("link", { name: /billing/i });
    expect(billing.getAttribute("aria-current")).toBe("page");

    const profile = screen.getByRole("link", { name: /profile/i });
    expect(profile.getAttribute("aria-current")).toBeNull();
  });

  it("treats nested paths under a nav item as active", () => {
    usePathnameMock.mockReturnValue("/settings/integrations/google");
    render(<SettingsSidebar />);

    const integrations = screen.getByRole("link", { name: /integrations/i });
    expect(integrations.getAttribute("aria-current")).toBe("page");
  });

  const linksOf = (list: HTMLElement) =>
    within(list)
      .getAllByRole("link")
      .map((link) => [link.textContent, link.getAttribute("href")]);

  it("keeps your pages and the organization's apart", () => {
    process.env.NEXT_PUBLIC_FORCE_FLAG_SHOW_ORG_SETTINGS = "true";
    usePathnameMock.mockReturnValue("/settings/organization");
    seedActiveOrg(TEAM_ORG);
    render(<SettingsSidebar />);

    expect(linksOf(screen.getByRole("group", { name: "You" }))).toEqual([
      ["Profile", "/settings/profile"],
      ["Account", "/settings/account"],
      ["Memory", "/settings/memory"],
      ["Integrations", "/settings/integrations"],
      ["Bots", "/settings/bots"],
      ["AutoGPT API Keys", "/settings/api-keys"],
      ["Creator Dashboard", "/settings/creator-dashboard"],
    ]);
    expect(linksOf(screen.getByRole("group", { name: "Acme Inc" }))).toEqual([
      ["Members", "/settings/organization"],
      ["Billing", "/settings/billing"],
    ]);
    expect(
      screen
        .getByRole("link", { name: "Members" })
        .getAttribute("aria-current"),
    ).toBe("page");
  });

  it("has Spend instead of Billing for an organization where payments are off", () => {
    process.env.NEXT_PUBLIC_FORCE_FLAG_SHOW_ORG_SETTINGS = "true";
    mockIsBillingEnabled = false;
    seedActiveOrg(TEAM_ORG);
    render(<SettingsSidebar />);
    expect(linksOf(screen.getByRole("group", { name: "Acme Inc" }))).toEqual([
      ["Members", "/settings/organization"],
      ["Spend", "/settings/spend"],
    ]);
  });

  it.each([
    ["/settings/spend", "Spend"],
    ["/settings/organization", "Members"],
  ])("marks one of the organization's pages as open at %s", (path, open) => {
    process.env.NEXT_PUBLIC_FORCE_FLAG_SHOW_ORG_SETTINGS = "true";
    mockIsBillingEnabled = false;
    usePathnameMock.mockReturnValue(path);
    seedActiveOrg(TEAM_ORG);
    render(<SettingsSidebar />);
    expect(
      screen
        .getAllByRole("link")
        .filter((link) => link.getAttribute("aria-current") === "page")
        .map((link) => link.textContent),
    ).toEqual([open]);
  });

  it("names neither Billing nor Spend until it knows whether payments are on", () => {
    process.env.NEXT_PUBLIC_FORCE_FLAG_SHOW_ORG_SETTINGS = "true";
    mockIsBillingEnabled = false;
    mockIsBillingResolved = false;
    seedActiveOrg(TEAM_ORG);
    render(<SettingsSidebar />);
    expect(linksOf(screen.getByRole("group", { name: "Acme Inc" }))).toEqual([
      ["Members", "/settings/organization"],
    ]);
  });

  it.each([
    ["in your own place", PERSONAL_ORG, "true"],
    ["while organizations are off", TEAM_ORG, "false"],
  ])("stays one list %s", (_, org, flag) => {
    process.env.NEXT_PUBLIC_FORCE_FLAG_SHOW_ORG_SETTINGS = flag;
    seedActiveOrg(org);
    render(<SettingsSidebar />);
    expect(screen.queryByRole("group")).toBeNull();
    expect(linksOf(screen.getByRole("navigation"))).toHaveLength(8);
    expect(
      screen.queryByRole("link", { name: /organization|members/i }),
    ).toBeNull();
  });
});
