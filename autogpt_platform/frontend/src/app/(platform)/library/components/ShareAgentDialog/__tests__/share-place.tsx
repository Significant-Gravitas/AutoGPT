import { servePlan } from "@/app/(platform)/components/PlanLine/__tests__/serve-plan";
import type { LibraryAgent } from "@/app/api/__generated__/models/libraryAgent";
import type { TeamResponse } from "@/app/api/__generated__/models/teamResponse";
import { Toaster } from "@/components/molecules/Toast/toaster";
import { server } from "@/mocks/mock-server";
import { useAuthStore } from "@/lib/auth/hooks/useAuthStore";
import { useOrgTeamStore } from "@/services/org-team/store";
import {
  fireEvent,
  render,
  screen,
  within,
} from "@/tests/integrations/test-utils";
import type { QueryClient } from "@tanstack/react-query";
import { http, HttpResponse } from "msw";
import { useState } from "react";
import { ShareAgentDialog } from "../ShareAgentDialog";

export const NOW = new Date(2026, 11, 22, 12);
const API = "http://localhost:3000/api/proxy/api";
const GRANTS_URL = `${API}/orgs/org-1/graphs/graph-1/grants`;

export const day = (month: number, date: number, hour = 9) =>
  new Date(2026, month - 1, date, hour).toISOString();

// Days travel as text, as the server sends them.
type SentTeam = Omit<TeamResponse, "created_at" | "last_used_at"> & {
  created_at: string;
  last_used_at: string | null;
};

export function team(id: string, more: Partial<SentTeam> = {}): SentTeam {
  return {
    id,
    name: id[0].toUpperCase() + id.slice(1),
    slug: id,
    description: null,
    is_default: false,
    join_policy: "OPEN",
    org_id: "org-1",
    member_count: 4,
    is_member: true,
    created_at: day(3, 3),
    last_used_at: null,
    ...more,
  };
}

export const PLATFORM = team("platform");
export const DESIGN = team("design", { member_count: 5 });
export const SALES = team("sales", { is_member: false });
export const FINANCE = team("finance", {
  member_count: 3,
  join_policy: "PRIVATE",
});
export const GENERAL = team("general", { is_default: true, member_count: 12 });
const TEAMS = [GENERAL, PLATFORM, DESIGN, SALES, FINANCE];

export function grant(teamId: string, more: Record<string, unknown> = {}) {
  return {
    id: `grant-${teamId}`,
    agent_graph_id: "graph-1",
    agent_graph_version: 2,
    follow_latest: false,
    principal_type: "TEAM",
    principal_id: teamId,
    capability: "VIEW",
    credential_mode: "CONSUMER",
    org_id: "org-1",
    created_by_user_id: "nicholas",
    created_at: day(12, 11),
    ...more,
  };
}

export function version(
  number: number,
  savedAt: string,
  more: Record<string, unknown> = {},
) {
  return {
    id: "graph-1",
    version: number,
    is_active: false,
    name: "Release notes draft",
    description: "",
    user_id: null,
    owner_type: "TEAM",
    created_by_user_id: "lee",
    created_at: savedAt,
    organization_id: "org-1",
    team_id: "platform",
    ...more,
  };
}

const HISTORY = [
  version(3, day(12, 20), { is_active: true, created_by_user_id: "nicholas" }),
  version(2, day(12, 11)),
  version(1, day(11, 2)),
];

function member(id: string, name: string, isAdmin = false) {
  return {
    id: `m-${id}`,
    user_id: id,
    email: `${id}@acme.com`,
    name,
    is_owner: id === "nicholas",
    is_admin: isAdmin,
    is_billing_manager: false,
    joined_at: day(3, 3),
  };
}

/** Somebody in a team, who may be one of its admins. */
export const inTeam = (id: string, name: string | null, isAdmin = false) => ({
  id: `tm-${id}`,
  user_id: id,
  email: `${id}@acme.com`,
  name,
  is_admin: isAdmin,
  is_billing_manager: false,
  joined_at: day(3, 3),
});

export const MEMBERS = [
  member("nicholas", "Nicholas"),
  member("lee", "Lee Chen"),
  member("nadia", "Nadia Rahman", true),
  member("mo", "Mo Haddad"),
  member("lee-b", "Lee Brown"),
  member("sam", "Sam Okafor"),
];

type Failure = { failsWith: number; detail?: string };
const isFailure = (answer: unknown): answer is Failure =>
  typeof answer === "object" && answer !== null && "failsWith" in answer;
const reply = (answer: unknown) =>
  isFailure(answer)
    ? HttpResponse.json(
        { detail: answer.detail ?? "error" },
        { status: answer.failsWith },
      )
    : HttpResponse.json(answer as object);

/** A made-up server that keeps who has the workflow, as the real one does. */
export class ShareServer {
  grants: ReturnType<typeof grant>[] = [];
  teams = TEAMS;
  versions: unknown = HISTORY;
  /** The version the workflow is on. */
  active = 3;
  /** Who is in the workflow's team. */
  teamMembers: unknown = [
    inTeam("mo", "Mo Haddad"),
    inTeam("nicholas", "Nicholas"),
    inTeam("lee", "Lee Chen", true),
  ];
  /** What it says beside the list, when they may not share. */
  standing: Record<string, unknown> = {};
  listing: Failure | null = null;
  members: unknown = MEMBERS;
  /** Holds the organization's members back until they're let go. */
  holdMembers: Promise<void> | null = null;
  /** Holds the list back until it's let go. */
  holdListing: Promise<void> | null = null;
  share: Failure | "lost" | null = null;
  stop: Failure | "lost" | null = null;
  /** Holds each share back until it's let go. */
  hold: Promise<void> | null = null;
  shares: Record<string, unknown>[] = [];
  stops: string[] = [];
  /** Every request the box made. */
  requests: string[] = [];

  listen() {
    servePlan("active");
    server.use(
      http.all(`${API}/*`, ({ request }) => {
        if (/\/(orgs|graphs)\//.test(request.url))
          this.requests.push(request.url);
      }),
      http.get(`${API}/orgs/org-1/workspaces`, () => reply(this.teams)),
      http.get(`${API}/orgs/org-1/members`, async () => {
        await this.holdMembers;
        return reply(this.members);
      }),
      http.get(`${API}/orgs/org-1/workspaces/platform/members`, () =>
        reply(this.teamMembers),
      ),
      http.get(`${API}/graphs/graph-1/versions`, () => reply(this.versions)),
      http.get(GRANTS_URL, async () => {
        await this.holdListing;
        return reply(
          this.listing ?? {
            grants: this.grants,
            may_share: true,
            cannot_share_reason: null,
            team_to_join: null,
            ...this.standing,
          },
        );
      }),
      http.post(GRANTS_URL, async ({ request }) => {
        const body = (await request.json()) as Record<string, unknown>;
        this.shares.push(body);
        await this.hold;
        if (isFailure(this.share)) return reply(this.share);
        const teamId = String(body.principal_id);
        const old = this.grants.find((held) => held.principal_id === teamId);
        const made = grant(teamId, {
          // A share that ended and began again is a new one.
          id: old?.id ?? `grant-${teamId}-${this.shares.length}`,
          agent_graph_version: body.graph_version ?? this.active,
          capability: body.capability,
          follow_latest: body.follow_latest,
          created_at: old?.created_at ?? NOW.toISOString(),
        });
        this.grants = old
          ? this.grants.map((held) => (held === old ? made : held))
          : [...this.grants, made];
        return this.share === "lost" ? HttpResponse.error() : reply(made);
      }),
      http.delete(`${GRANTS_URL}/:grantId`, ({ params }) => {
        this.stops.push(String(params.grantId));
        if (isFailure(this.stop)) return reply(this.stop);
        this.grants = this.grants.filter(({ id }) => id !== params.grantId);
        return this.stop === "lost"
          ? HttpResponse.error()
          : new HttpResponse(null, { status: 204 });
      }),
    );
  }
}

export const WORKFLOW = {
  id: "library-1",
  graph_id: "graph-1",
  graph_version: 3,
  name: "Release notes draft",
  owner_type: "TEAM",
  organization_id: "org-1",
  team_id: "platform",
  creator_name: "Unknown",
  can_access_graph: true,
} as unknown as LibraryAgent;

export function seedPerson(userId = "nicholas") {
  useAuthStore.setState({
    user: { id: userId, email: `${userId}@acme.com` } as never,
  });
  useOrgTeamStore.setState({
    activeOrgID: "org-1",
    activeTeamID: null,
    orgs: [
      {
        id: "org-1",
        name: "Acme",
        slug: "acme",
        avatarUrl: null,
        isPersonal: false,
        memberCount: 12,
      },
    ],
    teams: [],
    isLoaded: true,
  });
}

export const sharedWith = () =>
  screen.findByRole("region", { name: "Shared with" });
export const addATeam = () =>
  screen.findByRole("region", { name: "Add a team" });

export const rowOf = async (name: string) =>
  within(await sharedWith())
    .getAllByRole("listitem")
    .find((row) => row.textContent?.includes(name)) as HTMLElement;

/** Everything about a team's access, behind its level. */
export async function openTerms(name: string) {
  const trigger = within(await rowOf(name)).getByRole("button", {
    name: /^Can (run|view)\./,
  });
  if (window.innerWidth < 1024) fireEvent.click(trigger);
  else fireEvent.keyDown(trigger, { key: "Enter" });
  return trigger;
}

/** The box as its callers hold it: open until it closes itself. */
function Box({ agent }: { agent: LibraryAgent }) {
  const [isOpen, setIsOpen] = useState(true);
  return (
    <ShareAgentDialog agent={agent} isOpen={isOpen} setIsOpen={setIsOpen} />
  );
}

export function openBox(
  agent: LibraryAgent = WORKFLOW,
  queryClient?: QueryClient,
) {
  return render(
    <>
      <Box agent={agent} />
      <Toaster />
    </>,
    { queryClient },
  );
}
