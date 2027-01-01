import { getGetV1GetUserCreditsQueryKey } from "@/app/api/__generated__/endpoints/credits/credits";
import { server } from "@/mocks/mock-server";
import { useAutomationCreditsBalance } from "@/services/org-team/useAutomationCreditsBalance";
import { Key, storage } from "@/services/storage/local-storage";
import { render, screen, waitFor } from "@/tests/integrations/test-utils";
import { QueryClient } from "@tanstack/react-query";
import { act } from "@testing-library/react";
import { http, HttpResponse } from "msw";
import { afterEach, beforeEach, expect, it, onTestFinished, vi } from "vitest";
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

// Billing's balance, and beside it whether it says that it is loading.
function Balance() {
  const { balanceCents, isLoading } = useAutomationCreditsBalance();
  return (
    <>
      <p>{isLoading ? "Loading" : "Loaded"}</p>
      <p>Balance: {balanceCents ?? "none"}</p>
    </>
  );
}

/** With their own balance already in the cache, as a page read it before. */
function renderWithOwnBalance() {
  const queryClient = new QueryClient();
  queryClient.setQueryData(getGetV1GetUserCreditsQueryKey(), {
    status: 200,
    data: { credits: 1200 },
  });
  render(<Balance />, { queryClient });
}

function expectNoBalance() {
  expect(screen.getByText("Balance: none")).toBeDefined();
  expect(screen.getByText("Loading")).toBeDefined();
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

// Open, with its teams still to come.
function openAcme() {
  act(() => useOrgTeamStore.setState({ orgs: [ACME], activeOrgID: ACME.id }));
}

it("waits for the company that was open last, and asks for its balance alone", async () => {
  storage.set(Key.ACTIVE_ORG, ACME.id);
  storage.set(Key.LAST_ORGANIZATION, JSON.stringify(ACME));
  renderWithOwnBalance();
  expectNoBalance();

  openAcme();

  expect(await screen.findByText("Balance: 70000")).toBeDefined();
  expect(asked).toEqual([ACME.id]);
});

it("asks for and shows somebody's own balance at once where their own place was open last", async () => {
  storage.set(Key.ACTIVE_ORG, "own-sam");
  useOrgTeamStore.setState({ personalOrgID: "own-sam" });
  render(<Balance />);

  expect(await screen.findByText("Balance: 1200")).toBeDefined();
  expect(useOrgTeamStore.getState().isLoaded).toBe(false);
});

it("shows nothing where only an id is saved, until it is known to be their own", async () => {
  storage.set(Key.ACTIVE_ORG, "own-sam");
  renderWithOwnBalance();
  expectNoBalance();

  act(() => useOrgTeamStore.setState({ personalOrgID: "own-sam" }));

  expect(await screen.findByText("Balance: 1200")).toBeDefined();
});

it("never shows it where the saved id is a company's, whose balance comes next", async () => {
  storage.set(Key.ACTIVE_ORG, ACME.id);
  renderWithOwnBalance();
  expectNoBalance();

  act(() => useOrgTeamStore.setState({ personalOrgID: "own-sam" }));
  expectNoBalance();
  openAcme();

  expect(await screen.findByText("Balance: 70000")).toBeDefined();
  expect(asked.at(-1)).toBe(ACME.id);
});

it("asks for nothing of their own once the saved id is known to be a company's", async () => {
  storage.set(Key.ACTIVE_ORG, ACME.id);
  useOrgTeamStore.setState({ personalOrgID: "own-sam" });
  render(<Balance />);
  expectNoBalance();

  openAcme();

  expect(await screen.findByText("Balance: 70000")).toBeDefined();
  expect(asked).toEqual([ACME.id]);
});

it("does the same where organizations are off, even with a company still remembered", async () => {
  vi.stubEnv("NEXT_PUBLIC_FORCE_FLAG_SHOW_ORG_SETTINGS", "false");
  storage.set(Key.LAST_ORGANIZATION, JSON.stringify(ACME));
  render(<Balance />);

  expect(await screen.findByText("Balance: 1200")).toBeDefined();
});

it("asks, but shows nothing yet, in a browser that remembers no place", async () => {
  render(<Balance />);
  await waitFor(() => expect(asked).toEqual([null]));
  expectNoBalance();

  act(() => useOrgTeamStore.setState({ isLoaded: true }));

  expect(await screen.findByText("Balance: 1200")).toBeDefined();
});

it("doesn't show a balance it already has while the flags are still to come", async () => {
  vi.stubEnv("NEXT_PUBLIC_FORCE_FLAG_SHOW_ORG_SETTINGS", "");
  vi.stubEnv("NEXT_PUBLIC_PW_TEST", "false");
  let answerFlags = () => {};
  const areFlagsIn = new Promise<void>((resolve) => (answerFlags = resolve));
  onTestFinished(() => answerFlags());
  server.use(
    http.get("*/api/feature-flags", async () => {
      await areFlagsIn;
      return HttpResponse.json({
        flags: { SHOW_ORG_SETTINGS: false },
        configured: true,
      });
    }),
  );
  renderWithOwnBalance();
  expectNoBalance();

  act(() => answerFlags());

  expect(await screen.findByText("Balance: 1200")).toBeDefined();
});
