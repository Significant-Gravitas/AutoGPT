import {
  getGetV2GetMarketplaceSkillMockHandler200,
  getGetV2ListMarketplaceSkillsMockHandler200,
  getGetV2ListMarketplaceSkillsResponseMock,
  getPostV2InstallMarketplaceSkillMockHandler200,
  getGetV2GetMarketplaceSkillMockHandler404,
  getPostV2InstallMarketplaceSkillMockHandler401,
} from "@/app/api/__generated__/endpoints/store/store.msw";
import { getGetV1ListCredentialsMockHandler200 } from "@/app/api/__generated__/endpoints/integrations/integrations.msw";
import type { CredentialsMetaResponse } from "@/app/api/__generated__/models/credentialsMetaResponse";
import type { MarketplaceSkillDetails } from "@/app/api/__generated__/models/marketplaceSkillDetails";
import { server } from "@/mocks/mock-server";
import { useOrgTeamStore } from "@/services/org-team/store";
import { HttpResponse, http } from "msw";
import {
  act,
  configure,
  render,
  screen,
  waitFor,
} from "@/tests/integrations/test-utils";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, test, vi } from "vitest";

import { SkillPage } from "../components/SkillPage";

// These pages wait on several queries before anything renders, and CI is
// slower than a dev machine; the testing-library default is one second.
configure({ asyncUtilTimeout: 10000 });

const mockUseAuth = vi.hoisted(() => vi.fn());
const mockNotFound = vi.hoisted(() => vi.fn());

vi.mock("next/navigation", () => ({
  useRouter: () => ({
    back: vi.fn(),
    forward: vi.fn(),
    prefetch: vi.fn(),
    push: vi.fn(),
    refresh: vi.fn(),
    replace: vi.fn(),
  }),
  usePathname: () => "/marketplace/skills/outreach-playbook",
  useSearchParams: () => new URLSearchParams(),
  useParams: () => ({ slug: "outreach-playbook" }),
  notFound: mockNotFound,
}));

vi.mock("@/lib/auth/hooks/useAuth", () => ({ useAuth: mockUseAuth }));

const outreach: MarketplaceSkillDetails = {
  slug: "outreach-playbook",
  name: "outreach-playbook",
  title: "Outreach playbook",
  description: "Run cold outreach that gets replies.",
  categories: ["sales"],
  required_providers: ["google"],
  install_count: 3,
  creator: null,
  creator_avatar: null,
  skill_listing_version_id: "version-1",
  body: [
    "# Outreach playbook",
    "Four sentences, no more.",
    "## Before writing anything",
    "### Research",
    "Look for a **trigger** and record it as `trigger_note`.",
    "- No greeting beyond their first name",
    "1. The trigger, stated as a fact",
  ].join("\n\n"),
  triggers: ["cold email"],
  updated_at: new Date("2026-09-07T00:00:00Z"),
};

const googleCredential = {
  id: "cred-1",
  provider: "google",
  type: "oauth2",
  title: "Google",
} as CredentialsMetaResponse;

/** The user's own skills, which is where "Added" comes from. Mutable so a
 *  test can let the install land the way the app does. */
const userSkills: Array<{ name: string; description: string }> = [];

function userSkillsHandler() {
  return http.get("/api/proxy/api/skills", () => HttpResponse.json(userSkills));
}

function renderPage(credentials: CredentialsMetaResponse[]) {
  server.use(
    getGetV2GetMarketplaceSkillMockHandler200(outreach),
    getPostV2InstallMarketplaceSkillMockHandler200({
      name: "outreach-playbook",
      required_providers: ["google"],
    }),
    getGetV1ListCredentialsMockHandler200(credentials),
    userSkillsHandler(),
  );
  render(<SkillPage slug="outreach-playbook" />);
}

describe("Marketplace skill page", () => {
  beforeEach(() => {
    mockUseAuth.mockReturnValue({ user: { id: "user-1" }, isLoggedIn: true });
    mockNotFound.mockClear();

    userSkills.length = 0;
    server.use(userSkillsHandler());
  });

  test("loads skill instructions without a rollout flag", async () => {
    renderPage([]);
    expect(await screen.findByText(/Four sentences, no more/)).toBeDefined();
    expect(mockNotFound).not.toHaveBeenCalled();
  });

  test("shows the instructions experts will follow", async () => {
    renderPage([]);

    expect(
      await screen.findByText("Run cold outreach that gets replies."),
    ).toBeDefined();
    // The SKILL.md renders as prose, not as a wall of raw markdown: its own
    // "# Outreach playbook" becomes a heading rather than literal text.
    expect(await screen.findByText(/Four sentences, no more/)).toBeDefined();
    // The body's own leading "# Outreach playbook" is dropped, so the title
    // is the page's <h1> and nothing repeats it.
    expect(
      screen.getAllByRole("heading", { name: "Outreach playbook" }),
    ).toHaveLength(1);
  });

  test("links a vendored skill to its source and shows its license", async () => {
    server.use(
      getGetV2GetMarketplaceSkillMockHandler200({
        ...outreach,
        source_repo: "coreyhaines31/marketingskills",
        source_url:
          "https://github.com/coreyhaines31/marketingskills/tree/abc/skills/cold-email",
        license: "MIT",
      }),
      getGetV1ListCredentialsMockHandler200([]),
      userSkillsHandler(),
    );
    render(<SkillPage slug="outreach-playbook" />);

    const source = await screen.findByRole("link", {
      name: "coreyhaines31/marketingskills",
    });
    expect(source.getAttribute("href")).toBe(
      "https://github.com/coreyhaines31/marketingskills/tree/abc/skills/cold-email",
    );
    expect(await screen.findByText("License: MIT")).toBeDefined();
  });

  test("names the MCP services it works with as the catalog does, with the first one's logo", async () => {
    // Added already, so the page also offers to connect them.
    userSkills.push({ name: "outreach-playbook", description: "Installed" });
    server.use(
      getGetV2GetMarketplaceSkillMockHandler200({
        ...outreach,
        // The catalog calls mcp_apollo_io "Apollo.io", not "Apollo Io".
        required_providers: ["mcp_amplitude", "mcp_apollo_io"],
      }),
      // No "More skills" shelf, whose cards say "Works with" too.
      getGetV2ListMarketplaceSkillsMockHandler200(
        getGetV2ListMarketplaceSkillsResponseMock({ skills: [] }),
      ),
      getGetV1ListCredentialsMockHandler200([]),
      userSkillsHandler(),
    );
    render(<SkillPage slug="outreach-playbook" />);

    const worksWith = await screen.findByText(/^Works with/);
    expect(worksWith.textContent).toMatch(
      /^Works with\s*Amplitude and Apollo\.io$/,
    );
    expect(
      worksWith
        .querySelector('[data-slot="integration-logo"]')
        ?.getAttribute("src"),
    ).toBe("/integrations/amplitude.png");
    expect(
      (await screen.findByTestId("skill-connect-step")).textContent,
    ).toContain("Its steps use Amplitude and Apollo.io.");
  });

  test("shows a creator skill license without a source repo", async () => {
    server.use(
      getGetV2GetMarketplaceSkillMockHandler200({
        ...outreach,
        source_repo: null,
        source_url: null,
        license: "Proprietary",
      }),
      getGetV1ListCredentialsMockHandler200([]),
      userSkillsHandler(),
    );
    render(<SkillPage slug="outreach-playbook" />);

    expect(await screen.findByText("License: Proprietary")).toBeDefined();
  });

  test("installs in one click and offers the connect step afterwards", async () => {
    renderPage([]);

    const button = await screen.findByTestId(
      "skill-install-button",
      undefined,
      {
        timeout: 10000,
      },
    );
    server.use(
      http.get("/api/proxy/api/skills", () =>
        HttpResponse.json([
          { name: "outreach-playbook", description: "Installed copy" },
        ]),
      ),
    );
    await userEvent.click(button);

    expect(await screen.findByText("Installed")).toBeDefined();
    const connectStep = await screen.findByTestId("skill-connect-step");
    // The unconnected case is the normal path, so it must not read as a
    // failure: no error/warning wording, and the install already succeeded.
    expect(connectStep.textContent).toMatch(/Connect when you first need it/);
    expect(connectStep.textContent).not.toMatch(/error|required|must|cannot/i);
  });

  test("offers no connect step when the integration is already connected", async () => {
    renderPage([googleCredential]);

    const button = await screen.findByTestId(
      "skill-install-button",
      undefined,
      {
        timeout: 10000,
      },
    );
    server.use(
      http.get("/api/proxy/api/skills", () =>
        HttpResponse.json([
          { name: "outreach-playbook", description: "Installed copy" },
        ]),
      ),
    );
    await userEvent.click(button);

    expect(await screen.findByText("Installed")).toBeDefined();
    expect(screen.queryByTestId("skill-connect-step")).toBeNull();
  });

  test("sends a signed-out visitor to sign up, and back here afterwards", async () => {
    mockUseAuth.mockReturnValue({ user: null, isLoggedIn: false });
    renderPage([]);

    const cta = await screen.findByRole("link", { name: "Install skill" });
    expect(cta.getAttribute("href")).toBe(
      "/signup?next=%2Fmarketplace%2Fskills%2Foutreach-playbook",
    );
    expect(screen.queryByTestId("skill-install-button")).toBeNull();
  });

  test("marks a skill the user already has without them clicking", async () => {
    userSkills.push({ name: "outreach-playbook", description: "Installed" });
    renderPage([]);

    expect(
      await screen.findByText("Installed", undefined, {
        timeout: 10000,
      }),
    ).toBeDefined();
    expect(screen.queryByTestId("skill-install-button")).toBeNull();
  });

  // The page renders before the workspace has loaded, and the user's own
  // skills wait for it: until they answer, Add would install it again.
  test("offers no install before the workspace loads, then marks a skill the user already has", async () => {
    userSkills.push({ name: "outreach-playbook", description: "Installed" });
    useOrgTeamStore.setState({ isLoaded: false });
    renderPage([]);

    expect(
      await screen.findByRole("heading", { name: "Outreach playbook" }),
    ).toBeDefined();
    expect(screen.queryByTestId("skill-install-button")).toBeNull();

    act(() => useOrgTeamStore.setState({ isLoaded: true }));

    expect(await screen.findByText("Installed")).toBeDefined();
    expect(screen.queryByTestId("skill-install-button")).toBeNull();
  });

  test("renders every part of the SKILL.md, not just its paragraphs", async () => {
    renderPage([]);

    expect(await screen.findByText("Before writing anything")).toBeDefined();
    expect(await screen.findByText("Research")).toBeDefined();
    expect(await screen.findByText("trigger")).toBeDefined();
    expect(await screen.findByText("trigger_note")).toBeDefined();
    expect(
      await screen.findByText("No greeting beyond their first name"),
    ).toBeDefined();
    expect(
      await screen.findByText("The trigger, stated as a fact"),
    ).toBeDefined();
  });

  test("is a 404 when the listing is gone, not an error card", async () => {
    server.use(getGetV2GetMarketplaceSkillMockHandler404());
    render(<SkillPage slug="outreach-playbook" />);

    await waitFor(() => expect(mockNotFound).toHaveBeenCalled());
  });

  test("keeps the panel usable when the install fails", async () => {
    renderPage([]);
    await screen.findByTestId("skill-install-button", undefined, {
      timeout: 10000,
    });
    // A rejected install must not leave an unhandled rejection or a stuck
    // spinner: the button comes back and no success state is claimed.
    server.use(getPostV2InstallMarketplaceSkillMockHandler401());

    await userEvent.click(screen.getByTestId("skill-install-button"));

    expect(await screen.findByTestId("skill-install-button")).toBeDefined();
    expect(screen.queryByText("Installed")).toBeNull();
    expect(screen.queryByTestId("skill-connect-step")).toBeNull();
  });

  test("shows no connect step before the skill is installed", async () => {
    renderPage([]);

    await screen.findByTestId("skill-install-button", undefined, {
      timeout: 10000,
    });

    expect(screen.queryByTestId("skill-connect-step")).toBeNull();
  });

  test("stops offering an MCP service once the user has signed in to it", async () => {
    userSkills.push({ name: "outreach-playbook", description: "Installed" });
    server.use(
      getGetV2GetMarketplaceSkillMockHandler200({
        ...outreach,
        required_providers: ["mcp_amplitude"],
      }),
      getGetV1ListCredentialsMockHandler200([]),
    );
    const firstVisit = render(<SkillPage slug="outreach-playbook" />);
    expect(
      (await screen.findByTestId("skill-connect-step")).textContent,
    ).toMatch(/Amplitude/);
    firstVisit.unmount();

    // Signed in to Amplitude's EU server, one of its catalog entry's URLs.
    server.use(
      getGetV1ListCredentialsMockHandler200([
        mcpSignIn("https://mcp.eu.amplitude.com/mcp", "mcp_amplitude"),
      ]),
    );
    render(<SkillPage slug="outreach-playbook" />);

    expect(await screen.findByText("Installed")).toBeDefined();
    await waitFor(() =>
      expect(screen.queryByTestId("skill-connect-step")).toBeNull(),
    );
  });

  test("still offers an MCP service when the sign-in is to another server", async () => {
    userSkills.push({ name: "outreach-playbook", description: "Installed" });
    server.use(
      getGetV2GetMarketplaceSkillMockHandler200({
        ...outreach,
        required_providers: ["mcp_amplitude", "mcp_linear"],
      }),
      getGetV1ListCredentialsMockHandler200([
        mcpSignIn("https://mcp.linear.app/mcp", "mcp_linear"),
      ]),
    );
    render(<SkillPage slug="outreach-playbook" />);

    await waitFor(() =>
      expect(screen.getByTestId("skill-connect-step").textContent).not.toMatch(
        /Linear/,
      ),
    );
    expect(screen.getByTestId("skill-connect-step").textContent).toMatch(
      /Amplitude/,
    );
  });
});

/** An MCP sign-in as the credentials list returns it: provider "mcp", its
 *  server as the host, and the catalog entry the backend matched it to. */
function mcpSignIn(host: string, catalogEntry: string) {
  return {
    id: `cred-${catalogEntry}`,
    provider: "mcp",
    type: "oauth2",
    title: `MCP: ${new URL(host).hostname}`,
    host,
    mcp_catalog_entry: catalogEntry,
  } as CredentialsMetaResponse;
}
