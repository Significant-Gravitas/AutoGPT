import { server } from "@/mocks/mock-server";
import { useAutomationCreditsBalance } from "@/services/org-team/useAutomationCreditsBalance";
import { Key, storage } from "@/services/storage/local-storage";
import { render, screen, waitFor } from "@/tests/integrations/test-utils";
import { act } from "@testing-library/react";
import { http, HttpResponse } from "msw";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { useOrgTeamStore } from "../store";

const ACME = {
  id: "acme",
  name: "Acme",
  slug: "acme",
  avatarUrl: null,
  isPersonal: false,
  memberCount: 4,
};
const asked: (string | null)[] = [];

// Billing's balance.
function Balance() {
  const { balanceCents, isLoading } = useAutomationCreditsBalance();
  return <p>{isLoading ? "Loading" : balanceCents}</p>;
}

beforeEach(() => {
  asked.length = 0;
  vi.stubEnv("NEXT_PUBLIC_FORCE_FLAG_SHOW_ORG_SETTINGS", "true");
  useOrgTeamStore.setState({ isLoaded: false });
  server.use(
    http.get("*/api/credits", ({ request }) => {
      const org = request.headers.get("X-Org-Id");
      asked.push(org);
      return HttpResponse.json({ credits: org === ACME.id ? 70000 : 1200 });
    }),
  );
});

afterEach(() => {
  vi.unstubAllEnvs();
  window.localStorage.clear();
});

function openAcme() {
  act(() =>
    useOrgTeamStore.setState({
      orgs: [ACME],
      activeOrgID: ACME.id,
      isLoaded: true,
    }),
  );
}

it("waits for the company that was open last, and asks for its balance alone", async () => {
  storage.set(Key.ACTIVE_ORG, ACME.id);
  storage.set(Key.LAST_ORGANIZATION, JSON.stringify(ACME));
  render(<Balance />);
  expect(screen.getByText("Loading")).toBeDefined();

  openAcme();

  expect(await screen.findByText("70000")).toBeDefined();
  expect(asked).toEqual([ACME.id]);
});

it("asks for and shows somebody's own balance at once where their own place was open last", async () => {
  storage.set(Key.ACTIVE_ORG, "own-sam");
  render(<Balance />);

  expect(await screen.findByText("1200")).toBeDefined();
  expect(useOrgTeamStore.getState().isLoaded).toBe(false);
});

it("does the same where organizations are off", async () => {
  vi.stubEnv("NEXT_PUBLIC_FORCE_FLAG_SHOW_ORG_SETTINGS", "false");
  render(<Balance />);

  expect(await screen.findByText("1200")).toBeDefined();
});

it("asks, but shows nothing yet, in a browser that remembers no place", async () => {
  render(<Balance />);
  await waitFor(() => expect(asked).toEqual([null]));
  expect(screen.getByText("Loading")).toBeDefined();

  act(() => useOrgTeamStore.setState({ isLoaded: true }));

  expect(await screen.findByText("1200")).toBeDefined();
});
