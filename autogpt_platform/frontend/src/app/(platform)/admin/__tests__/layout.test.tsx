import { render, screen } from "@/tests/integrations/test-utils";
import { afterEach, describe, expect, it, vi } from "vitest";
import * as testDataHelpers from "../test-data/helpers";
import AdminLayout from "../layout";

const ADMIN_LINKS = [
  { text: "Users", href: "/admin/users" },
  { text: "Marketplace Management", href: "/admin/marketplace" },
  { text: "User Spending", href: "/admin/spending" },
  { text: "System Diagnostics", href: "/admin/diagnostics" },
  { text: "Platform Costs", href: "/admin/platform-costs" },
  { text: "Execution Analytics", href: "/admin/execution-analytics" },
  { text: "Bot Analytics", href: "/admin/bots" },
  { text: "Block Cost Estimates", href: "/admin/block-cost-estimates" },
  { text: "Memory Inspector", href: "/admin/memory" },
  { text: "OAuth Apps", href: "/admin/oauth-apps" },
];

describe("AdminLayout", () => {
  afterEach(() => {
    vi.restoreAllMocks();
    vi.unstubAllEnvs();
  });

  it("renders child content", () => {
    render(
      <AdminLayout>
        <div>Test Child</div>
      </AdminLayout>,
    );
    expect(screen.getByText("Test Child")).toBeDefined();
  });

  it("renders every admin sidebar link with the correct href", () => {
    render(
      <AdminLayout>
        <div />
      </AdminLayout>,
    );
    const links = screen.getAllByRole("link");
    for (const { text, href } of ADMIN_LINKS) {
      const link = links.find((el) => el.getAttribute("href") === href);
      expect(link).toBeDefined();
      expect(link?.textContent).toContain(text);
    }
  });

  it.each(["LOCAL", "CLOUD"])(
    "lists the same pages when running as %s",
    (behaveAs) => {
      vi.stubEnv("NEXT_PUBLIC_BEHAVE_AS", behaveAs);
      render(
        <AdminLayout>
          <div />
        </AdminLayout>,
      );

      const hrefs = screen
        .getAllByRole("link")
        .map((link) => link.getAttribute("href"));
      expect(hrefs).toEqual(
        expect.arrayContaining(ADMIN_LINKS.map(({ href }) => href)),
      );
    },
  );

  it("shows the Test Data link on a local stack", () => {
    vi.spyOn(testDataHelpers, "isTestDataSurfaceEnabled").mockReturnValue(true);
    render(
      <AdminLayout>
        <div />
      </AdminLayout>,
    );
    const link = screen
      .getAllByRole("link")
      .find((el) => el.getAttribute("href") === "/admin/test-data");
    expect(link).toBeDefined();
  });

  it("hides the Test Data link outside a local stack", () => {
    vi.spyOn(testDataHelpers, "isTestDataSurfaceEnabled").mockReturnValue(
      false,
    );
    render(
      <AdminLayout>
        <div />
      </AdminLayout>,
    );
    const link = screen
      .getAllByRole("link")
      .find((el) => el.getAttribute("href") === "/admin/test-data");
    expect(link).toBeUndefined();
  });
});
