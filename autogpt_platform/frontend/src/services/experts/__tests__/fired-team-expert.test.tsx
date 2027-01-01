import type { TeamExpert } from "@/app/api/__generated__/models/teamExpert";
import { getGetTeamExpertResponseMock200 } from "@/app/api/__generated__/endpoints/experts/experts.msw";
import { server } from "@/mocks/mock-server";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { act, renderHook, waitFor } from "@testing-library/react";
import { http, HttpResponse } from "msw";
import type { ReactNode } from "react";
import { expect, it } from "vitest";
import { useTeamExpertActions } from "../useTeamExpertActions";
import { useTeamExperts } from "../useTeamExperts";

const BASE = getGetTeamExpertResponseMock200();
const MARIA: TeamExpert = {
  ...BASE.expert,
  id: "maria",
  name: "Maria",
  organization_id: "org-acme",
  team_id: "t-design",
  setup_status: "ready",
};
const OTTILIE: TeamExpert = { ...MARIA, id: "ottilie", name: "Ottilie" };

function useRow() {
  const { experts } = useTeamExperts("org-acme", "t-design");
  return {
    names: experts?.map(({ name }) => name),
    actions: useTeamExpertActions(MARIA),
  };
}

it("closes the question, and takes a fired expert off the team's list, without waiting for the list", async () => {
  let isFired = false;
  server.use(
    http.get("*/api/orgs/org-acme/workspaces/t-design/experts", () =>
      isFired
        ? HttpResponse.json({ detail: "Try later" }, { status: 503 })
        : HttpResponse.json({
            experts: [MARIA, OTTILIE],
            permissions: BASE.permissions,
          }),
    ),
    http.delete("*/api/orgs/org-acme/workspaces/t-design/experts/maria", () => {
      isFired = true;
      return new HttpResponse(null, { status: 204 });
    }),
  );
  // With the app's own retries, as in the browser.
  const queryClient = new QueryClient();
  const { result } = renderHook(useRow, {
    wrapper: ({ children }: { children: ReactNode }) => (
      <QueryClientProvider client={queryClient}>{children}</QueryClientProvider>
    ),
  });
  await waitFor(() =>
    expect(result.current.names).toEqual(["Maria", "Ottilie"]),
  );
  act(() => result.current.actions.openFire());

  act(() => result.current.actions.fire());

  await waitFor(() => expect(result.current.actions.isFireOpen).toBe(false));
  await waitFor(() => expect(result.current.names).toEqual(["Ottilie"]));
});
