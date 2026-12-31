import type { AnchorHTMLAttributes, ReactNode } from "react";
import { render, screen } from "@/tests/integrations/test-utils";
import { beforeEach, describe, expect, it, vi } from "vitest";

let mockIsBillingEnabled = true;
let mockSkillLearningEnabled = false;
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
        : flag === "dream-skill-learning-enabled" && mockSkillLearningEnabled,
  };
});
vi.mock("@/hooks/useIsBillingEnabled", () => ({
  useIsBillingEnabled: () => mockIsBillingEnabled,
  useBillingStatus: () => ({
    isBillingEnabled: mockIsBillingEnabled,
    isResolved: true,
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

import { type Org, useOrgTeamStore } from "@/services/org-team/store";
import { SettingsSidebar } from "../components/SettingsSidebar/SettingsSidebar";

const expectedItems = [
  { label: "Profile", href: "/settings/profile" },
  { label: "Account", href: "/settings/account" },
  { label: "Billing", href: "/settings/billing" },
  { label: "Integrations", href: "/settings/integrations" },
  { label: "AutoGPT API Keys", href: "/settings/api-keys" },
  { label: "Creator Dashboard", href: "/settings/creator-dashboard" },
];

const ACME: Org = {
  id: "org-acme",
  name: "Acme",
  slug: "acme",
  avatarUrl: null,
  isPersonal: false,
  memberCount: 12,
};
const OWN: Org = { ...ACME, id: "org-own", isPersonal: true, memberCount: 1 };

function openPlace({ id }: Org) {
  useOrgTeamStore.setState({
    activeOrgID: id,
    orgs: [OWN, ACME],
    isLoaded: true,
  });
}

describe("SettingsSidebar", () => {
  beforeEach(() => {
    usePathnameMock.mockReturnValue("/settings/profile");
    process.env.NEXT_PUBLIC_FORCE_FLAG_SHOW_ORG_SETTINGS = "false";
    mockIsBillingEnabled = true;
    mockSkillLearningEnabled = false;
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

  it("shows organization settings in an organization", () => {
    process.env.NEXT_PUBLIC_FORCE_FLAG_SHOW_ORG_SETTINGS = "true";
    openPlace(ACME);
    render(<SettingsSidebar />);

    expect(
      screen.getByRole("link", { name: /organization/i }).getAttribute("href"),
    ).toBe("/settings/organization");
  });

  it.each([
    ["in your own place", "true", OWN],
    ["with organizations off", "false", ACME],
  ])("leaves organization settings out %s", (_, flag, active) => {
    process.env.NEXT_PUBLIC_FORCE_FLAG_SHOW_ORG_SETTINGS = flag;
    openPlace(active);
    render(<SettingsSidebar />);

    expect(screen.queryByRole("link", { name: /organization/i })).toBeNull();
    expect(screen.getByRole("link", { name: "Account" })).toBeDefined();
  });
});
