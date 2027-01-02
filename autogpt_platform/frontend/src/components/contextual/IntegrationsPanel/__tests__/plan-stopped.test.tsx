import { QueryClient } from "@tanstack/react-query";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import {
  RUNNING,
  servePlan,
} from "@/app/(platform)/components/PlanLine/__tests__/serve-plan";
import {
  getGetV1ListCredentialsMockHandler200,
  getGetV1ListProvidersMockHandler200,
} from "@/app/api/__generated__/endpoints/integrations/integrations.msw";
import { getGetV2ListOrganizationMembersMockHandler } from "@/app/api/__generated__/endpoints/orgs/orgs.msw";
import { server } from "@/mocks/mock-server";
import { useOrgTeamStore } from "@/services/org-team/store";
import { leaveCompany, openCompany } from "@/tests/integrations/company";
import {
  render,
  screen,
  waitFor,
  within,
} from "@/tests/integrations/test-utils";

import { IntegrationsPanel } from "../IntegrationsPanel";

beforeEach(() => {
  // The day the plan ended reads without its year in the same year only.
  vi.useFakeTimers({
    toFake: ["Date"],
    now: new Date("2026-12-23T18:00:00Z"),
  });
  openCompany();
  server.use(
    getGetV1ListProvidersMockHandler200([
      {
        name: "github",
        description: "Code and issues",
        supported_auth_types: ["oauth2"],
      } as never,
    ]),
    getGetV1ListCredentialsMockHandler200([
      {
        id: "cred-1",
        provider: "notion",
        type: "api_key",
        title: "Team wiki",
      } as never,
    ]),
    getGetV2ListOrganizationMembersMockHandler([
      {
        id: "member-nicholas",
        user_id: "user-nicholas",
        email: "nicholas@example.com",
        name: "Nicholas",
        is_owner: true,
        is_you: false,
        is_admin: true,
        is_billing_manager: false,
        joined_at: new Date("2026-12-01T00:00:00Z"),
      },
    ]),
  );
});

afterEach(() => {
  leaveCompany();
  vi.useRealTimers();
});

const isDisabled = (button: HTMLElement) =>
  (button as HTMLButtonElement).disabled;
const theLine = () =>
  screen.queryAllByRole("button", { name: /^Ask Nicholas/ });

/** Opens it and waits until everything it asks for is answered. */
async function openSettled(row = "More for Team wiki") {
  const queryClient = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  });
  render(<IntegrationsPanel />, { queryClient });
  await screen.findByRole("button", { name: row });
  await waitFor(() => expect(queryClient.isFetching()).toBe(0));
}

describe("Integrations once the organization's plan has stopped", () => {
  it.each([
    [
      "ended",
      "Acme's plan ended on Dec 20, so nothing new can be connected until it's renewed. Removing still works.",
      "Read-only until Acme's plan is renewed",
    ],
    [
      "none",
      "Acme has no plan yet, so nothing new can be connected until it has one. Removing still works.",
      "Starts when Acme has a plan",
    ],
    [
      "canceled",
      "Acme's plan was canceled, so nothing new can be connected until it has a new one. Removing still works.",
      "Starts again when Acme has a plan",
    ],
  ] as const)("connects nothing new: %s", async (state, line, reason) => {
    servePlan(state);
    render(<IntegrationsPanel />);

    expect(await screen.findByText(new RegExp(line))).toBeDefined();
    expect(theLine()).toHaveLength(1);
    await screen.findByRole("button", { name: /^ChatGPT/ });
    await screen.findByRole("button", { name: /^GitHub.*Code and issues$/i });
    const off = screen
      .getAllByTestId("read-only-reason")
      .flatMap((wrapper) => within(wrapper).getAllByRole("button"));
    expect(off.every(isDisabled)).toBe(true);
    const names = off.map((button) => button.textContent ?? "");
    for (const name of [
      "Connect Service",
      "ChatGPT",
      "Microsoft 365 Copilot",
      "Grok",
      "Code and issues",
    ]) {
      expect(names.some((each) => each.includes(name))).toBe(true);
    }

    await userEvent.hover(screen.getAllByTestId("read-only-reason")[0]);
    expect((await screen.findByRole("tooltip")).textContent).toContain(reason);

    // What is there can still be given away or removed.
    await userEvent.click(
      await screen.findByRole("button", { name: "More for Team wiki" }),
    );
    for (const name of ["Give to a team…", "Remove"]) {
      const action = await screen.findByRole("menuitem", { name });
      expect(action.getAttribute("aria-disabled")).toBeNull();
    }
  });

  it.each(RUNNING)(
    "changes nothing while work can start: %s",
    async (state) => {
      const asked = servePlan(state);
      await openSettled();
      expect(asked).toHaveBeenCalled();
      expect(
        screen
          .getAllByRole("button", { name: "Connect Service" })
          .some(isDisabled),
      ).toBe(false);
      expect(screen.queryByTestId("read-only-reason")).toBeNull();
    },
  );

  it("changes nothing for somebody in their own place", async () => {
    useOrgTeamStore.setState(({ orgs }) => ({
      orgs: orgs.map((org) => ({ ...org, isPersonal: true })),
    }));
    const asked = servePlan("none");
    await openSettled("Delete Team wiki");
    expect(asked).not.toHaveBeenCalled();
    const chatGPT = await screen.findByRole("button", { name: /^ChatGPT/ });
    expect(isDisabled(chatGPT)).toBe(false);
    expect(screen.queryByTestId("read-only-reason")).toBeNull();
    expect(theLine()).toHaveLength(0);
  });
});
