import { http, HttpResponse } from "msw";
import { useContext, useLayoutEffect, useState } from "react";
import { afterEach, beforeEach, expect, it, vi } from "vitest";

import { ORG_ID } from "@/app/(platform)/teams/__tests__/fixtures";
import {
  GRACE,
  serveTeam,
  signInAs,
  signOut,
} from "@/app/(platform)/teams/[teamId]/__tests__/place";
import { useAyrshareConnect } from "@/components/contextual/CredentialsInput/components/AyrshareConnectButton/useAyrshareConnect";
import { useDeviceAuthConnect } from "@/components/contextual/DeviceAuth/useDeviceAuthConnect";
import { useMCPConnectPanel } from "@/components/contextual/IntegrationsPanel/components/ConnectServiceDialog/components/DetailView/useMCPConnectPanel";
import { useMicrosoftConnection } from "@/components/contextual/MicrosoftConnection/useMicrosoftConnection";
import { server } from "@/mocks/mock-server";
import { useOrgTeamStore } from "@/services/org-team/store";
import {
  act,
  fireEvent,
  render,
  screen,
  waitFor,
} from "@/tests/integrations/test-utils";

import { ConnectionsOrgContext } from "../connections-org";
import CredentialsProvider, {
  CredentialsActionsContext,
  CredentialsOfOrganization,
  CredentialsProvidersContext,
} from "../credentials-provider";

const BIRCH = "org-birch";
const CEDAR = "org-cedar";

vi.mock("@/lib/oauth-popup", async (importOriginal) => ({
  ...(await importOriginal<typeof import("@/lib/oauth-popup")>()),
  preOpenOAuthPopup: vi.fn(() => null),
  openOAuthPopup: vi.fn(() => ({
    promise: Promise.resolve({ code: "a-code", state: "a-state" }),
    cleanup: { abort: vi.fn() },
    popupBlocked: false,
    fallbackBlocked: false,
  })),
}));

function DeviceCode() {
  const { connect } = useDeviceAuthConnect({
    provider: "github",
    onSuccess: vi.fn(),
  });
  return <button onClick={() => void connect()}>Device code</button>;
}

function Social() {
  const { connect } = useAyrshareConnect();
  return <button onClick={() => void connect()}>Social</button>;
}

function MCP() {
  const { handleConnect } = useMCPConnectPanel({
    onSuccess: vi.fn(),
    initialServerURL: "https://mcp.test/mcp",
  });
  return <button onClick={() => void handleConnect()}>MCP</button>;
}

function Microsoft() {
  useMicrosoftConnection({});
  return null;
}

let asked: string[] = [];

/** What was asked about connections, and of which organization. */
const places = (path: RegExp) =>
  asked.filter((each) => path.test(each)).map((each) => each.split(" ")[0]);

beforeEach(() => {
  asked = [];
  signInAs(GRACE);
  const [acme] = useOrgTeamStore.getState().orgs;
  useOrgTeamStore.setState({
    orgs: [
      acme,
      { ...acme, id: BIRCH, name: "Birch", slug: "birch" },
      { ...acme, id: CEDAR, name: "Cedar", slug: "cedar" },
    ],
    activeOrgID: BIRCH,
    activeTeamID: null,
  });
  serveTeam();
  const microsoft = { id: "ms-1", provider: "microsoft", type: "oauth2" };
  server.use(
    http.all("*/api/*", ({ request }) => {
      const path = new URL(request.url).pathname.replace("/api/proxy", "");
      asked.push(`${request.headers.get("X-Org-Id") ?? "none"} ${path}`);
    }),
    http.get("*/api/integrations/providers", () =>
      HttpResponse.json([{ name: "stripe", description: "Stripe" }]),
    ),
    http.get("*/api/integrations/providers/system", () =>
      HttpResponse.json([]),
    ),
    http.get("*/api/integrations/credentials", ({ request }) =>
      HttpResponse.json([
        {
          id: "stripe-1",
          provider: "stripe",
          type: "api_key",
          title: `A key in ${request.headers.get("X-Org-Id")}`,
        },
      ]),
    ),
    http.get("*/api/integrations/microsoft/credentials", () =>
      HttpResponse.json([microsoft]),
    ),
    http.post("*/api/integrations/*", () =>
      HttpResponse.json({ detail: "Not here" }, { status: 400 }),
    ),
    http.get("*/api/integrations/ayrshare/*", () =>
      HttpResponse.json({ detail: "Not here" }, { status: 400 }),
    ),
    http.post("*/api/mcp/*", () =>
      HttpResponse.json({ detail: "Not here" }, { status: 400 }),
    ),
  );
});
afterEach(signOut);

function renderInAcme(children: React.ReactNode) {
  render(
    <CredentialsProvider>
      <CredentialsOfOrganization organizationID={ORG_ID}>
        {children}
      </CredentialsOfOrganization>
    </CredentialsProvider>,
  );
}

it.each([
  ["Device code", <DeviceCode key="a" />, /device/],
  ["Social", <Social key="b" />, /ayrshare/],
  ["MCP", <MCP key="c" />, /\/mcp\/oauth/],
])("connects by %s in the organization around it", async (name, way, path) => {
  renderInAcme(way);
  fireEvent.click(screen.getByRole("button", { name }));
  await waitFor(() => expect(places(path).length).toBeGreaterThan(0));
  expect(new Set(places(path))).toEqual(new Set([ORG_ID]));
});

it("reads and checks a Microsoft account of the organization around it", async () => {
  renderInAcme(<Microsoft />);
  await waitFor(() => expect(places(/microsoft\/check/).length).toBe(1));
  expect(new Set(places(/microsoft/))).toEqual(new Set([ORG_ID]));
});

/** Each list that was ever shown, and as whose. */
const shown: { orgID: string | null; titles: string[] }[] = [];

function Keys() {
  const providers = useContext(CredentialsProvidersContext);
  const orgID = useContext(ConnectionsOrgContext);
  const keys = providers?.stripe?.savedCredentials ?? [];
  useLayoutEffect(() => {
    shown.push({ orgID, titles: keys.map(({ title }) => title ?? "") });
  });
  const actions = useContext(CredentialsActionsContext);
  const [typed, setTyped] = useState("");
  return (
    <>
      <input
        aria-label="Typed"
        value={typed}
        onChange={(event) => setTyped(event.target.value)}
      />
      <button
        onClick={() =>
          actions?.upsert("stripe", {
            id: "made",
            provider: "stripe",
            type: "api_key",
            title: "Just made",
            scopes: null,
            username: null,
          })
        }
      >
        Make one
      </button>
      <ul>
        {providers?.stripe?.savedCredentials.map(({ id, title }) => (
          <li key={id}>{title}</li>
        )) ?? <li>On their way</li>}
      </ul>
    </>
  );
}

it("keeps what is inside when the workflow turns out to be another organization's", async () => {
  let know = (_id: string) => {};
  function Workflow() {
    const [organizationID, setOrganizationID] = useState<string | null>(null);
    know = setOrganizationID;
    return (
      <CredentialsOfOrganization organizationID={organizationID}>
        <Keys />
      </CredentialsOfOrganization>
    );
  }
  render(
    <CredentialsProvider>
      <Workflow />
    </CredentialsProvider>,
  );
  expect(await screen.findByText(`A key in ${BIRCH}`)).toBeDefined();
  fireEvent.change(screen.getByLabelText("Typed"), {
    target: { value: "Half a word" },
  });

  act(() => know(ORG_ID));
  // Never the open one's for the other's.
  expect(screen.getByText("On their way")).toBeDefined();
  expect(await screen.findByText(`A key in ${ORG_ID}`)).toBeDefined();
  fireEvent.click(screen.getByRole("button", { name: "Make one" }));
  expect(await screen.findByText("Just made")).toBeDefined();
  act(() => know(CEDAR));
  expect(screen.getByText("On their way")).toBeDefined();
  expect(await screen.findByText(`A key in ${CEDAR}`)).toBeDefined();
  expect(screen.queryByText("Just made")).toBeNull();
  const wrong = shown.filter(
    ({ orgID, titles }) =>
      orgID !== null &&
      titles.some((title) => /^A key in/.test(title) && !title.endsWith(orgID)),
  );
  expect(wrong).toEqual([]);
  expect(screen.getByLabelText("Typed")).toHaveProperty("value", "Half a word");
});

it("stays with the open one for an organization the person isn't in", async () => {
  render(
    <CredentialsProvider>
      <CredentialsOfOrganization organizationID="org-unknown">
        <Keys />
      </CredentialsOfOrganization>
    </CredentialsProvider>,
  );
  expect(await screen.findByText(`A key in ${BIRCH}`)).toBeDefined();
  expect(places(/integrations\/credentials$/)).toEqual([BIRCH]);
});
