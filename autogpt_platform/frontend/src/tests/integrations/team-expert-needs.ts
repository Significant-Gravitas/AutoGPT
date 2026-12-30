import type { HomeAttentionItem } from "@/app/api/__generated__/models/homeAttentionItem";
import type { HomeTeamExpertAction } from "@/app/api/__generated__/models/homeTeamExpertAction";
import { server } from "@/mocks/mock-server";
import { http, HttpResponse } from "msw";

/** One of Home's items about Maria, an expert of the team Design at Acme. */
export function mariaNeeds(
  action: HomeTeamExpertAction["action"],
  title: string,
  description: string,
  over: Partial<HomeTeamExpertAction> = {},
): HomeAttentionItem {
  const isPersonsPause = over.paused_by_a_person ?? false;
  return {
    id: `team-${action}-${over.routine_id ?? "maria"}`,
    kind: action === "approve_more" ? "approval" : "paused",
    priority: isPersonsPause ? "normal" : "high",
    title,
    description,
    why_it_matters: "Its work doesn't run.",
    expert: { id: "maria", name: "Maria", role: "Marketing", avatar_url: null },
    primary_action: { label: "Open team", href: "/team" },
    team_expert: {
      action,
      organization_id: "org-acme",
      team_id: "design",
      expert_id: "maria",
      routine_id: null,
      paused_by_a_person: isPersonsPause,
      ...over,
    },
  };
}

/** Home's list, read anew each time it is asked for. */
export function serveNeeds(read: () => HomeAttentionItem[]) {
  server.use(
    http.get("*/api/home", () => HttpResponse.json({ attention: read() })),
  );
}
