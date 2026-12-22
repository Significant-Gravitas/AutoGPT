import type { GraphExecutionJobInfo } from "@/app/api/__generated__/models/graphExecutionJobInfo";
import type { CredentialsProvidersContextType } from "@/providers/agent-credentials/credentials-provider";
import { server } from "@/mocks/mock-server";
import { useOrgTeamStore } from "@/services/org-team/store";
import { http, HttpResponse } from "msw";
import { afterEach, expect, test } from "vitest";
import { findDeletedKeys } from "../SelectedScheduleView/components/EditScheduleModal/find-deleted-keys";

afterEach(() => useOrgTeamStore.getState().clearContext());

test.each([
  ["saved-org", "saved-team"],
  [null, null],
])(
  "refreshes a schedule's credentials in its saved scope %s/%s after navigation",
  async (organizationId, teamId) => {
    useOrgTeamStore.setState({
      activeOrgID: "navigation-org",
      activeTeamID: "navigation-team",
      isLoaded: true,
    });
    const requests: (string | null)[][] = [];
    server.use(
      http.get("*/api/integrations/credentials", ({ request }) => {
        requests.push([
          request.headers.get("X-Org-Id"),
          request.headers.get("X-Team-Id"),
        ]);
        return HttpResponse.json([
          {
            id: "saved-key",
            provider: "firecrawl",
            type: "api_key",
            title: "Saved key",
          },
        ]);
      }),
    );
    const schedule = {
      organization_id: organizationId,
      team_id: teamId,
      input_credentials: {
        key: { id: "saved-key", provider: "firecrawl", type: "api_key" },
      },
    } as unknown as GraphExecutionJobInfo;
    const providers = {
      firecrawl: { savedCredentials: [] },
    } as unknown as CredentialsProvidersContextType;
    const result = await findDeletedKeys(schedule, providers);
    expect(requests).toEqual([[organizationId, teamId]]);
    expect(result.deletedKeys).toEqual([]);
    expect(result.keysUnread).toBe(false);
  },
);
