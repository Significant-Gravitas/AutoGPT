import userEvent from "@testing-library/user-event";
import { http, HttpResponse } from "msw";
import { NuqsTestingAdapter } from "nuqs/adapters/testing";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { server } from "@/mocks/mock-server";
import {
  render,
  screen,
  waitFor,
  within,
} from "@/tests/integrations/test-utils";

import {
  GRACE,
  NICHOLAS,
  serveTeam,
  signInAs,
  signOut,
} from "../[teamId]/__tests__/place";
import AllTeamsPage from "../page";
import { DESIGN, GENERAL } from "./fixtures";

vi.mock("next/navigation", async (importOriginal) => {
  const actual = await importOriginal<typeof import("next/navigation")>();
  return {
    ...actual,
    useRouter: () => ({ push: vi.fn(), replace: vi.fn(), prefetch: vi.fn() }),
    usePathname: () => "/teams",
    useSearchParams: () => new URLSearchParams(),
  };
});

const TITLE = "Teams moved here from Settings";
const onUrlUpdate = vi.fn();

function openPage(searchParams: string) {
  render(
    <NuqsTestingAdapter
      searchParams={searchParams}
      hasMemory
      resetUrlUpdateQueueOnMount={false}
      onUrlUpdate={onUrlUpdate}
    >
      <AllTeamsPage />
    </NuqsTestingAdapter>,
  );
}

beforeEach(() => {
  onUrlUpdate.mockClear();
  signInAs(NICHOLAS);
  serveTeam();
  server.use(
    http.get("/api/proxy/api/orgs/:orgId/workspaces", () =>
      HttpResponse.json([GENERAL, DESIGN]),
    ),
  );
});

afterEach(signOut);

describe("The line after an old link", () => {
  it("says where Teams went, until it is closed", async () => {
    openPage("?moved=1");

    const note = within(
      await screen.findByRole("complementary", { name: TITLE }),
    );
    expect(
      await note.findByText(
        "Make one with New team. Open a team to change its members and settings.",
      ),
    ).toBeDefined();
    // A reload doesn't bring it back.
    await waitFor(() =>
      expect(onUrlUpdate).toHaveBeenLastCalledWith(
        expect.objectContaining({ queryString: "" }),
      ),
    );
    expect(screen.getByText(TITLE)).toBeDefined();

    await userEvent.click(note.getByRole("button", { name: "Dismiss" }));
    expect(screen.queryByText(TITLE)).toBeNull();
  });

  it("tells a member what they can do here", async () => {
    signInAs(GRACE);
    openPage("?moved=1");

    expect(
      await screen.findByText(
        "Join a team here. Open one of yours to see who is in it.",
      ),
    ).toBeDefined();
  });

  it("isn't there for anyone who comes another way", async () => {
    openPage("");

    // Like the line, it waits for what the person may do.
    await screen.findByRole("button", { name: "New team" });
    expect(screen.queryByText(TITLE)).toBeNull();
  });
});
