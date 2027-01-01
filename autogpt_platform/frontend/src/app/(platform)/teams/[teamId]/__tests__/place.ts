import {
  getListExpertIdentitiesMockHandler,
  getListExpertsMockHandler,
  getListExpertsResponseMock,
} from "@/app/api/__generated__/endpoints/experts/experts.msw";
import { getGetV1ListUserApiKeysMockHandler200 } from "@/app/api/__generated__/endpoints/api-keys/api-keys.msw";
import { getGetV2ListSessionsMockHandler } from "@/app/api/__generated__/endpoints/chat/chat.msw";
import { getGetV1ListAllExecutionsMockHandler200 } from "@/app/api/__generated__/endpoints/graphs/graphs.msw";
import {
  getGetV2ListLibraryAgentsMockHandler,
  getGetV2ListLibraryAgentsResponseMock,
} from "@/app/api/__generated__/endpoints/library/library.msw";
import {
  getGetV2GetOrganizationDetailsMockHandler,
  getGetV2GetOrganizationDetailsResponseMock,
  getGetV2GetWorkspaceDetailsMockHandler,
  getGetV2ListOrganizationMembersMockHandler,
  getGetV2ListWorkspaceMembersMockHandler,
  getPostV2RecordWorkspaceUseMockHandler,
} from "@/app/api/__generated__/endpoints/orgs/orgs.msw";
import { getGetV2ListPendingInvitationsMockHandler } from "@/app/api/__generated__/endpoints/invitations/invitations.msw";
import { getListWorkspaceFilesMockHandler } from "@/app/api/__generated__/endpoints/workspace/workspace.msw";
import type { APIKeyInfo } from "@/app/api/__generated__/models/aPIKeyInfo";
import type { ExpertIdentity } from "@/app/api/__generated__/models/expertIdentity";
import type { InvitationResponse } from "@/app/api/__generated__/models/invitationResponse";
import type { LibraryAgent } from "@/app/api/__generated__/models/libraryAgent";
import type { OrgMemberResponse } from "@/app/api/__generated__/models/orgMemberResponse";
import type { SessionSummaryResponse } from "@/app/api/__generated__/models/sessionSummaryResponse";
import type { TeamMemberResponse } from "@/app/api/__generated__/models/teamMemberResponse";
import type { TeamResponse } from "@/app/api/__generated__/models/teamResponse";
import type { WorkspaceFileItem } from "@/app/api/__generated__/models/workspaceFileItem";
import { useAuthStore } from "@/lib/auth/hooks/useAuthStore";
import { server } from "@/mocks/mock-server";

import {
  DESIGN,
  ORG_ID,
  ORG_NAME,
  openCompany,
} from "../../__tests__/fixtures";

interface Person {
  id: string;
  name: string | null;
  email: string;
  role?: Partial<OrgMemberResponse>;
}

/** Acme's people: Nicholas owns it, Elena is one of its admins, Priya looks
 *  after its billing, and Nadia is Design's team admin. */
export const NICHOLAS: Person = {
  id: "user-nicholas",
  name: "Nicholas",
  email: "nicholas@acme.test",
  role: { is_owner: true },
};
export const ELENA: Person = {
  id: "user-elena",
  name: "Elena Petrova",
  email: "elena@acme.test",
  role: { is_admin: true },
};
export const PRIYA: Person = {
  id: "user-priya",
  name: "Priya Shah",
  email: "priya@acme.test",
  role: { is_billing_manager: true },
};
export const NADIA: Person = {
  id: "user-nadia",
  name: "Nadia Rahman",
  email: "nadia@acme.test",
};
export const GRACE: Person = {
  id: "user-grace",
  name: "Grace Kim",
  email: "grace@acme.test",
};
export const LEE: Person = {
  id: "user-lee",
  name: "Lee Chen",
  email: "lee@acme.test",
};
export const EVERYONE = [NICHOLAS, ELENA, PRIYA, NADIA, GRACE, LEE];

export function orgMember(person: Person): OrgMemberResponse {
  return {
    id: `org-member-${person.id}`,
    user_id: person.id,
    name: person.name,
    email: person.email,
    is_owner: false,
    is_admin: false,
    is_billing_manager: false,
    is_you: false,
    joined_at: new Date("2026-01-01T00:00:00Z"),
    ...person.role,
  };
}

export function teamMember(
  person: Person,
  fields: Partial<TeamMemberResponse> = {},
): TeamMemberResponse {
  return {
    id: `team-member-${person.id}`,
    user_id: person.id,
    name: person.name,
    email: person.email,
    is_admin: false,
    is_billing_manager: false,
    joined_at: new Date("2026-06-18T00:00:00Z"),
    ...fields,
  };
}

export function chat(
  fields: Partial<SessionSummaryResponse> & { id: string },
): SessionSummaryResponse {
  return {
    created_at: "2026-12-01T10:00:00Z",
    updated_at: "2026-12-02T10:00:00Z",
    title: null,
    chat_status: "idle",
    is_processing: false,
    source_platform: null,
    is_pinned: false,
    is_multiplayer: false,
    expert_id: null,
    organization_id: ORG_ID,
    team_id: DESIGN.id,
    ...fields,
  };
}

export function workflow(
  fields: Partial<LibraryAgent> & { id: string; name: string },
): LibraryAgent {
  return {
    ...getGetV2ListLibraryAgentsResponseMock().agents[0],
    creator_name: "Nadia Rahman",
    last_run_at: null,
    organization_id: ORG_ID,
    team_id: DESIGN.id,
    ...fields,
  };
}

export function file(name: string): WorkspaceFileItem {
  return {
    id: `file-${name}`,
    name,
    path: `/${name}`,
    mime_type: "text/plain",
    size_bytes: 10,
    origin: "uploaded",
    created_at: "2026-12-01T10:00:00Z",
  };
}

export function apiKey(fields: Partial<APIKeyInfo>): APIKeyInfo {
  return {
    id: "key-1",
    user_id: GRACE.id,
    name: "Site",
    head: "agpt",
    tail: "x1",
    scopes: [],
    status: "ACTIVE",
    created_at: new Date("2026-06-01T00:00:00Z"),
    ...fields,
  };
}

export function expert(name: string): ExpertIdentity {
  return {
    id: `expert-${name.toLowerCase()}`,
    name,
    avatar_url: null,
    role: "Research",
    job_title: `${name}'s job`,
    is_archived: false,
  };
}

/** Everyone Design has, its team admin among them. */
export const DESIGN_MEMBERS = [
  teamMember(NADIA, {
    is_admin: true,
    joined_at: new Date("2026-03-03T00:00:00Z"),
  }),
  teamMember(NICHOLAS, { joined_at: new Date("2026-03-04T00:00:00Z") }),
  teamMember(LEE),
  teamMember(GRACE, { joined_at: new Date("2026-07-07T00:00:00Z") }),
];

interface Place {
  team?: TeamResponse;
  members?: TeamMemberResponse[];
  chats?: SessionSummaryResponse[];
  chatTotal?: number;
  files?: WorkspaceFileItem[];
  hasMoreFiles?: boolean;
  workflows?: LibraryAgent[];
  workflowTotal?: number;
  invitations?: InvitationResponse[];
  keys?: APIKeyInfo[];
  experts?: ExpertIdentity[];
  // What Acme says about itself.
  about?: string | null;
  // The team the experts work in: this one unless a test says.
  expertsTeamID?: string | null;
}

/** One team's page as the server answers for it. */
export function serveTeam({
  team = DESIGN,
  members = DESIGN_MEMBERS,
  chats = [],
  chatTotal = chats.length,
  files = [],
  hasMoreFiles = false,
  workflows = [],
  workflowTotal = workflows.length,
  invitations = [],
  keys = [],
  experts = [],
  expertsTeamID = team.id,
  about = null,
}: Place = {}) {
  server.use(
    getGetV2GetWorkspaceDetailsMockHandler(team),
    getGetV2ListWorkspaceMembersMockHandler(members),
    getGetV2ListOrganizationMembersMockHandler(EVERYONE.map(orgMember)),
    getGetV2GetOrganizationDetailsMockHandler({
      ...getGetV2GetOrganizationDetailsResponseMock(),
      id: ORG_ID,
      name: ORG_NAME,
      description: about,
    }),
    getPostV2RecordWorkspaceUseMockHandler(),
    getGetV2ListSessionsMockHandler({ sessions: chats, total: chatTotal }),
    getListWorkspaceFilesMockHandler({ files, has_more: hasMoreFiles }),
    getGetV2ListPendingInvitationsMockHandler(invitations),
    getGetV1ListUserApiKeysMockHandler200(keys),
    getListExpertIdentitiesMockHandler(experts),
    getListExpertsMockHandler(
      experts.map((each) => ({
        ...getListExpertsResponseMock()[0],
        ...each,
        color: undefined,
        created_at: undefined,
        organization_id: ORG_ID,
        team_id: expertsTeamID,
      })),
    ),
    getGetV2ListLibraryAgentsMockHandler({
      agents: workflows,
      pagination: {
        total_items: workflowTotal,
        total_pages: 1,
        current_page: 1,
        page_size: 24,
      },
    }),
    getGetV1ListAllExecutionsMockHandler200([]),
  );
}

/** Acme open, organizations on, and this person signed in. */
export function signInAs(person: Person) {
  process.env.NEXT_PUBLIC_FORCE_FLAG_SHOW_ORG_SETTINGS = "true";
  window.localStorage.clear();
  openCompany();
  useAuthStore.setState({
    user: { id: person.id, email: person.email, user_metadata: {} },
    isUserLoading: false,
    hasLoadedUser: true,
  });
}

export function signOut() {
  delete process.env.NEXT_PUBLIC_FORCE_FLAG_SHOW_ORG_SETTINGS;
  useAuthStore.setState({ user: null, hasLoadedUser: false });
}
