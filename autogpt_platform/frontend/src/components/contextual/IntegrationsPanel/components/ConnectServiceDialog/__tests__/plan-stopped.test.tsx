import { QueryClient } from "@tanstack/react-query";
import userEvent from "@testing-library/user-event";
import { http, HttpResponse } from "msw";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { STOPPED } from "@/app/(platform)/components/PlanLine/__tests__/serve-plan";
import { getGetV1ListProvidersMockHandler200 } from "@/app/api/__generated__/endpoints/integrations/integrations.msw";
import type { OrgPlanResponse } from "@/app/api/__generated__/models/orgPlanResponse";
import { server } from "@/mocks/mock-server";
import { useOrgTeamStore } from "@/services/org-team/store";
import { leaveCompany, openCompany } from "@/tests/integrations/company";
import {
  render,
  screen,
  waitFor,
  within,
} from "@/tests/integrations/test-utils";

import { ConnectServiceDialog } from "../ConnectServiceDialog";

// One that stands under "Popular", and one under "More services".
const SERVICES = ["github", "zerobounce"];

beforeEach(() => {
  openCompany();
  useOrgTeamStore.setState(({ orgs }) => ({
    orgs: [...orgs, { ...orgs[0], id: "org-other", name: "Other" }],
  }));
  server.use(
    getGetV1ListProvidersMockHandler200(
      SERVICES.map((name) => ({
        name,
        description: `About ${name}`,
        supported_auth_types: ["api_key"],
      })) as never,
    ),
  );
});
afterEach(leaveCompany);

/** Opens it while Acme is open, for `orgID` or for whatever is open. */
async function openFor(
  plans: Record<string, OrgPlanResponse["state"]>,
  orgID?: string,
) {
  const asked = vi.fn();
  server.use(
    http.get("*/api/orgs/:orgID/plan", ({ params }) => {
      const id = String(params.orgID);
      asked(id);
      return HttpResponse.json({
        org_id: id,
        state: plans[id],
        tier: null,
        ends_at: null,
        full_access_until: null,
        seats: null,
        seats_in_use: null,
        owner_name: "Nicholas",
        can_renew: false,
      });
    }),
  );
  const queryClient = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  });
  render(
    <ConnectServiceDialog
      open
      onOpenChange={vi.fn()}
      askWhose={orgID ? { orgID, preset: null } : undefined}
    />,
    { queryClient },
  );
  const dialog = within(await screen.findByRole("dialog"));
  const row = (name: string) => ({ name: new RegExp(`About ${name}`) });
  await dialog.findByRole("button", row(SERVICES[0]));
  await waitFor(() => expect(asked).toHaveBeenCalledWith(orgID ?? "org-acme"));
  // Answered, too: until then nothing is off.
  await waitFor(() => expect(queryClient.isFetching()).toBe(0));
  return () =>
    SERVICES.map((name) =>
      dialog.getByRole<HTMLButtonElement>("button", row(name)),
    );
}

describe("The services to connect once a plan has stopped", () => {
  it.each(STOPPED)("are off, and say why: %s", async (state, reason) => {
    const rows = await openFor({ "org-acme": state });
    await waitFor(() =>
      expect(rows().every(({ disabled }) => disabled)).toBe(true),
    );
    await userEvent.hover(screen.getAllByTestId("read-only-reason")[0]);
    expect((await screen.findByRole("tooltip")).textContent).toContain(reason);
  });

  it("follow the organization they are connected for, not the open one", async () => {
    const rows = await openFor(
      { "org-acme": "active", "org-other": "ended" },
      "org-other",
    );
    await waitFor(() =>
      expect(rows().every(({ disabled }) => disabled)).toBe(true),
    );
  });

  it("stay on where that organization's plan runs", async () => {
    const rows = await openFor(
      { "org-acme": "ended", "org-other": "active" },
      "org-other",
    );
    expect(rows().some(({ disabled }) => disabled)).toBe(false);
  });
});
