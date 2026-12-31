import { useAuthStore } from "@/lib/auth/hooks/useAuthStore";
import type { User } from "@/lib/auth/types";
import { server } from "@/mocks/mock-server";
import { useOrgTeamStore, type Org } from "@/services/org-team/store";
import { render, screen, waitFor } from "@/tests/integrations/test-utils";
import { http, HttpResponse } from "msw";
import { NuqsTestingAdapter } from "nuqs/adapters/testing";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { useIsReadOnlyGraph } from "../../../hooks/useIsReadOnlyGraph";
import { ReadOnlyBanner } from "../ReadOnlyBanner";

// A company-wide workflow comes whole to every member, so only the company's
// setting and the person's role say whether the builder may change it.

vi.mock("@/lib/auth/hooks/useAuth", () => ({
  useAuth: () => ({ user: { id: "me" }, isUserLoading: false }),
}));

const ACME: Org = {
  id: "org-1",
  name: "Acme",
  slug: "acme",
  avatarUrl: null,
  isPersonal: false,
  memberCount: 12,
};

function team(id: string, name: string, isDefault = false) {
  return {
    id,
    name,
    slug: id,
    isDefault,
    joinPolicy: "OPEN",
    orgId: "org-1",
    memberCount: 5,
  };
}

function Builder() {
  const { isReadOnly } = useIsReadOnlyGraph();
  return (
    <>
      <output data-testid="read-only">{String(isReadOnly)}</output>
      {isReadOnly && <ReadOnlyBanner />}
    </>
  );
}

const asked = vi.fn();

function openWorkflow({
  isAdmin = false,
  managers,
  membersStatus = 200,
}: {
  isAdmin?: boolean;
  managers?: Org["companyWorkflowManagers"];
  membersStatus?: number;
}) {
  useAuthStore.setState({ user: { id: "me" } as User });
  useOrgTeamStore.setState({
    activeOrgID: "org-1",
    activeTeamID: null,
    orgs: [{ ...ACME, companyWorkflowManagers: managers }],
    teams: [team("team-home", "General", true), team("team-a", "Design")],
    isLoaded: true,
  });
  server.use(
    http.get("*/api/orgs/org-1/members", () => {
      asked("role");
      return HttpResponse.json(
        [{ id: "m-1", user_id: "me", is_owner: false, is_admin: isAdmin }],
        { status: membersStatus },
      );
    }),
    http.get("*/api/graphs/graph-1", () => {
      asked("workflow");
      return HttpResponse.json({
        id: "graph-1",
        version: 1,
        user_id: null,
        owner_type: "ORG",
        organization_id: "org-1",
        team_id: null,
      });
    }),
    http.get("*/api/library/agents/by-graph/graph-1", () =>
      HttpResponse.json({ id: "lib-1", graph_id: "graph-1", name: "Digest" }),
    ),
  );
  render(
    <NuqsTestingAdapter searchParams="?flowID=graph-1">
      <Builder />
    </NuqsTestingAdapter>,
  );
}

beforeEach(() => {
  asked.mockClear();
  window.localStorage.clear();
  process.env.NEXT_PUBLIC_FORCE_FLAG_SHOW_ORG_SETTINGS = "true";
});

afterEach(() => {
  delete process.env.NEXT_PUBLIC_FORCE_FLAG_SHOW_ORG_SETTINGS;
});

describe("a company-wide workflow in the builder", () => {
  it.each([undefined, "ADMINS"] as const)(
    "is read-only for a member, with the setting %s, and says who changes it",
    async (managers) => {
      openWorkflow({ managers });

      expect(
        await screen.findByText(/This workflow belongs to all of Acme\./),
      ).toBeDefined();
      expect(
        await screen.findByText(
          /Acme's owner and admins change it\. Duplicate it to a team to change your own\./,
        ),
      ).toBeDefined();
      expect(
        screen.getByRole("button", { name: "Duplicate to General" }),
      ).toBeDefined();
      expect(
        screen.getByText(
          "The 5 members of General can run and change the duplicate.",
        ),
      ).toBeDefined();
    },
  );

  it("can be changed by an admin", async () => {
    openWorkflow({ isAdmin: true });

    await waitFor(() => expect(asked).toHaveBeenCalledWith("role"));
    await waitFor(() => expect(asked).toHaveBeenCalledTimes(2));
    expect(screen.getByTestId("read-only").textContent).toBe("false");
  });

  it("can be changed by every member where the setting says so", async () => {
    openWorkflow({ managers: "MEMBERS" });

    await waitFor(() => expect(asked).toHaveBeenCalledTimes(2));
    expect(screen.getByTestId("read-only").textContent).toBe("false");
  });

  it("is read-only while the person's role can't be read", async () => {
    openWorkflow({ membersStatus: 500 });

    expect(
      await screen.findByText(/This workflow belongs to all of Acme\./),
    ).toBeDefined();
  });
});
