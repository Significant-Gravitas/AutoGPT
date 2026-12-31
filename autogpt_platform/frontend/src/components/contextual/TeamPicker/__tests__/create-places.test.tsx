import { getPostV1CreateNewApiKeyResponseMock } from "@/app/api/__generated__/endpoints/api-keys/api-keys.msw";
import { getPostV2CreateFolderResponseMock } from "@/app/api/__generated__/endpoints/folders/folders.msw";
import { getPostV1CreateNewGraphResponseMock } from "@/app/api/__generated__/endpoints/graphs/graphs.msw";
import {
  getGetV2GetLibraryAgentByGraphIdMockHandler,
  getGetV2ListLibraryAgentsMockHandler,
  getGetV2ListLibraryAgentsResponseMock,
  getPostV2AddMarketplaceAgentResponseMock,
  getPostV2ForkLibraryAgentResponseMock,
} from "@/app/api/__generated__/endpoints/library/library.msw";
import { getPostV1CreateExecutionScheduleResponseMock } from "@/app/api/__generated__/endpoints/schedules/schedules.msw";
import { getGetV2GetSpecificAgentMockHandler } from "@/app/api/__generated__/endpoints/store/store.msw";
import { CronSchedulerDialog } from "@/app/(platform)/build/components/BuilderActions/components/CronSchedulerDialog/CronSchedulerDialog";
import { NewSaveControl } from "@/app/(platform)/build/components/NewControlPanel/NewSaveControl/NewSaveControl";
import { ReadOnlyBanner } from "@/app/(platform)/build/components/ReadOnlyBanner/ReadOnlyBanner";
import { useControlPanelStore } from "@/app/(platform)/build/stores/controlPanelStore";
import LibraryFolderCreationDialog from "@/app/(platform)/library/components/LibraryFolderCreationDialog/LibraryFolderCreationDialog";
import LibraryImportDialog from "@/app/(platform)/library/components/LibraryImportDialog/LibraryImportDialog";
import { AddToLibraryButton } from "@/app/(platform)/marketplace/components/AddToLibraryButton/AddToLibraryButton";
import { CreateAPIKeyDialog } from "@/app/(platform)/settings/api-keys/components/CreateAPIKeyDialog/CreateAPIKeyDialog";
import { TooltipProvider } from "@/components/atoms/Tooltip/BaseTooltip";
import { server } from "@/mocks/mock-server";
import { useMemberTeams } from "@/providers/org-team/useMemberTeams";
import { ORG_HEADER_NAME, TEAM_HEADER_NAME } from "@/services/org-team/headers";
import { useOrgTeamStore } from "@/services/org-team/store";
import {
  act,
  fireEvent,
  render,
  screen,
  waitFor,
} from "@/tests/integrations/test-utils";
import userEvent from "@testing-library/user-event";
import { QueryClient } from "@tanstack/react-query";
import { http, HttpResponse, type JsonBodyType } from "msw";
import { NuqsTestingAdapter } from "nuqs/adapters/testing";
import type { ReactElement } from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { getLastUsedTeam, setLastUsedTeam, type TeamMemory } from "../helpers";

// Where something new is saved decides who can see it, so each place that
// makes something must send it to the team it shows. The eighth, a new chat on
// Home, is in copilot/__tests__/new-chat-team.test.tsx.

vi.mock("@/lib/auth/hooks/useAuth", () => ({
  useAuth: () => ({
    user: { id: "user-1" },
    isLoggedIn: true,
    isUserLoading: false,
  }),
}));

// The picker's virtualised emoji list renders nothing under happy-dom.
vi.mock("@/app/(platform)/library/components/LazyEmojiPicker", () => ({
  LazyEmojiPicker: (props: { onEmojiSelect: (emoji: string) => void }) => (
    <button type="button" onClick={() => props.onEmojiSelect("📁")}>
      Pick 📁
    </button>
  ),
}));

interface Place {
  name: string;
  memory: TeamMemory;
  searchParams?: string;
  screen: ReactElement;
  // What opens it, for a place that starts closed.
  trigger?: string;
  shown: () => string | null | undefined;
  path: string;
  answer: () => JsonBodyType;
  fill?: () => Promise<void>;
  submit: string | RegExp;
}

const WORKFLOW_FILE = JSON.stringify({
  name: "Morning digest",
  description: "Reads the news",
  nodes: [],
  links: [],
});

function inPicker(name: string) {
  return () => screen.queryByRole("combobox", { name })?.textContent;
}

async function press(name: string | RegExp) {
  const button = await screen.findByRole("button", { name });
  await waitFor(() => expect(button).toHaveProperty("disabled", false));
  await userEvent.click(button);
}

const PLACES: Place[] = [
  {
    name: "a first save in the builder",
    path: "graphs",
    answer: () => ({ ...getPostV1CreateNewGraphResponseMock() }),
    memory: "new-work",
    screen: <NewSaveControl />,
    shown: inPicker("Team"),
    fill: async () => {
      await userEvent.type(screen.getByLabelText("Name"), "Morning digest");
    },
    submit: "Save Workflow",
  },
  {
    name: "a duplicate in the builder",
    path: "library/agents/:id/fork",
    answer: () => ({ ...getPostV2ForkLibraryAgentResponseMock() }),
    memory: "new-work",
    searchParams: "?flowID=graph-1",
    screen: <ReadOnlyBanner />,
    shown: inPicker("Duplicate into team"),
    submit: "Duplicate",
  },
  {
    name: "a schedule in the builder",
    // It offers a team only before the workflow is saved, when it has no id.
    path: "graphs//schedules",
    answer: () => ({ ...getPostV1CreateExecutionScheduleResponseMock() }),
    memory: "new-work",
    screen: (
      <CronSchedulerDialog
        open
        setOpen={() => {}}
        inputs={{}}
        credentials={{}}
        defaultCronExpression="0 9 * * *"
      />
    ),
    shown: inPicker("Team"),
    fill: async () => {
      await userEvent.type(screen.getByLabelText("Schedule Name"), "Mornings");
    },
    submit: "Done",
  },
  {
    name: "a new folder",
    path: "library/folders",
    answer: () => ({ ...getPostV2CreateFolderResponseMock() }),
    memory: "new-work",
    screen: <LibraryFolderCreationDialog />,
    trigger: "Create folder",
    shown: inPicker("Team"),
    fill: async () => {
      await userEvent.type(screen.getByLabelText("Folder name"), "Invoices");
      fireEvent.click(screen.getByRole("combobox", { name: "Folder color" }));
      fireEvent.click(await screen.findByRole("option", { name: "Blue" }));
      await press("Pick 📁");
    },
    submit: "Create",
  },
  {
    name: "an imported workflow",
    path: "graphs",
    answer: () => ({ ...getPostV1CreateNewGraphResponseMock() }),
    memory: "new-work",
    screen: <LibraryImportDialog isOpen onOpenChange={() => {}} />,
    shown: inPicker("Team"),
    fill: async () => {
      const input = document.querySelector<HTMLInputElement>(
        '[role="tabpanel"][data-state="active"] input[type="file"]',
      );
      if (!input) throw new Error("no file input");
      await userEvent.upload(
        input,
        new File([WORKFLOW_FILE], "workflow.json", {
          type: "application/json",
        }),
      );
    },
    submit: "Upload",
  },
  {
    name: "an add from the marketplace",
    path: "library/agents",
    answer: () => ({ ...getPostV2AddMarketplaceAgentResponseMock() }),
    memory: "new-work",
    screen: (
      <AddToLibraryButton
        creatorSlug="creator"
        agentSlug="digest"
        agentName="Digest"
        agentGraphID="graph-1"
      />
    ),
    shown: () =>
      screen
        .queryByRole("button", { name: /^Add Digest to/ })
        ?.textContent?.replace("Add to ", ""),
    submit: /^Add Digest to/,
  },
  {
    name: "a new API key",
    path: "api-keys",
    answer: () => ({ ...getPostV1CreateNewApiKeyResponseMock() }),
    memory: "api-key",
    screen: <CreateAPIKeyDialog open onOpenChange={() => {}} />,
    shown: inPicker("Restrict to team"),
    fill: async () => {
      await userEvent.type(screen.getByLabelText("Name"), "CI key");
      fireEvent.click(screen.getAllByRole("checkbox")[0]);
    },
    submit: "Create Key",
  },
];

function team(id: string, name: string, orgId = "org-1") {
  return {
    id,
    name,
    slug: name.toLowerCase(),
    isDefault: name === "General",
    joinPolicy: "OPEN",
    orgId,
  };
}

const GENERAL = team("team-general", "General");
const DESIGN = team("team-design", "Design");
const FINANCE = team("team-finance", "Finance");

function organization(id: string, name: string) {
  return {
    id,
    name,
    slug: id,
    avatarUrl: null,
    isPersonal: false,
    memberCount: 3,
  };
}

let sent: { org: string | null; team: string | null }[] = [];
let queryClient: QueryClient;

beforeEach(() => {
  vi.stubEnv("NEXT_PUBLIC_FORCE_FLAG_SHOW_ORG_SETTINGS", "true");
  window.localStorage.clear();
  sent = [];
  queryClient = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  });
  // An import opens the builder with a page load.
  vi.spyOn(window.location, "href", "set").mockImplementation(() => {});
  useControlPanelStore.setState({ saveControlOpen: true });
  useOrgTeamStore.setState({
    activeOrgID: "org-1",
    activeTeamID: null,
    orgs: [organization("org-1", "Acme"), organization("org-2", "Globex")],
    teams: [GENERAL, DESIGN, FINANCE],
    isLoaded: true,
  });
  server.use(
    getGetV2GetLibraryAgentByGraphIdMockHandler(),
    getGetV2GetSpecificAgentMockHandler(),
    getGetV2ListLibraryAgentsMockHandler(
      getGetV2ListLibraryAgentsResponseMock({ agents: [] }),
    ),
  );
});

afterEach(() => {
  vi.unstubAllEnvs();
  vi.restoreAllMocks();
});

// Notes where the place sends what it makes.
function open(place: Place, workspace?: ReactElement) {
  server.use(
    http.post(`*/api/proxy/api/${place.path}`, ({ request }) => {
      sent.push({
        org: request.headers.get(ORG_HEADER_NAME),
        team: request.headers.get(TEAM_HEADER_NAME),
      });
      return HttpResponse.json(place.answer());
    }),
  );
  render(
    <NuqsTestingAdapter searchParams={place.searchParams ?? ""}>
      <TooltipProvider>
        {workspace}
        {place.screen}
      </TooltipProvider>
    </NuqsTestingAdapter>,
    { queryClient },
  );
  if (place.trigger) {
    fireEvent.click(screen.getByRole("button", { name: place.trigger }));
  }
}

async function shows(place: Place, name: string) {
  await waitFor(() => expect(place.shown()).toBe(name));
}

async function createsIn(place: Place, org: string, teamId: string | null) {
  await place.fill?.();
  await press(place.submit);
  await waitFor(() => expect(sent).toEqual([{ org, team: teamId }]));
  // Nothing is left on its way when the test ends.
  await waitFor(() => expect(queryClient.isMutating()).toBe(0));
}

// Loads the open organization's teams, as the app does around every page.
function Workspace() {
  useMemberTeams({ enabled: true });
  return null;
}

function answerTeams(answer: () => Response | Promise<Response>) {
  server.use(http.get("*/api/orgs/org-1/workspaces", answer));
}

function listTeams() {
  return HttpResponse.json(
    [GENERAL, DESIGN].map(({ id, name, slug, isDefault, orgId }) => ({
      id,
      name,
      slug,
      description: null,
      is_default: isDefault,
      join_policy: "OPEN",
      org_id: orgId,
      member_count: 3,
      is_member: true,
      created_at: "2026-01-01T00:00:00Z",
    })),
  );
}

async function sendsNothing(place: Place) {
  const button = await screen.findByRole("button", { name: place.submit });
  expect(button).toHaveProperty("disabled", true);
  fireEvent.click(button);
  // The builder saves with this too.
  fireEvent.keyDown(window, { key: "s", ctrlKey: true });
  await waitFor(() => expect(queryClient.isMutating()).toBe(0));
  expect(sent).toEqual([]);
}

describe.each(PLACES)("$name", (place) => {
  it("makes nothing while the teams load, nor when they can't be, until they are there", async () => {
    setLastUsedTeam("org-1", DESIGN.id, place.memory);
    useOrgTeamStore.setState({ teams: [], isLoaded: false, isOrgOpen: true });
    let fail: (() => void) | undefined;
    answerTeams(
      () =>
        new Promise((resolve) => {
          fail = () => resolve(HttpResponse.json({}, { status: 500 }));
        }),
    );
    open(place, <Workspace />);
    await place.fill?.();
    await sendsNothing(place);

    await waitFor(() => expect(fail).toBeDefined());
    fail?.();
    const retry = await screen.findByRole("button", { name: /Try again$/ });
    await sendsNothing(place);

    answerTeams(listTeams);
    await userEvent.click(retry);
    await shows(place, "Design");
    expect(screen.queryByRole("button", { name: /Try again$/ })).toBeNull();
    await press(place.submit);
    await waitFor(() =>
      expect(sent).toEqual([{ org: "org-1", team: DESIGN.id }]),
    );
    await waitFor(() => expect(queryClient.isMutating()).toBe(0));
  });

  it("starts in General when no team was picked", async () => {
    open(place);

    await shows(place, "General");
    await createsIn(place, "org-1", GENERAL.id);
  });

  it("goes to the team picked last, also when that changes while it is open", async () => {
    setLastUsedTeam("org-1", DESIGN.id, place.memory);
    open(place);
    await shows(place, "Design");

    act(() => setLastUsedTeam("org-1", FINANCE.id, place.memory));

    await shows(place, "Finance");
    await createsIn(place, "org-1", FINANCE.id);
  });

  it("goes to the new organization's team right after a switch", async () => {
    setLastUsedTeam("org-1", DESIGN.id, place.memory);
    setLastUsedTeam("org-2", "team-ops", place.memory);
    open(place);
    await shows(place, "Design");

    act(() => useOrgTeamStore.getState().setActiveOrg("org-2"));
    expect(place.shown()).not.toBe("Design");
    act(() =>
      useOrgTeamStore.setState({
        teams: [
          team("team-general-2", "General", "org-2"),
          team("team-ops", "Ops", "org-2"),
        ],
        isLoaded: true,
      }),
    );

    await shows(place, "Ops");
    await createsIn(place, "org-2", "team-ops");
    expect(getLastUsedTeam("org-1", place.memory)).toBe(DESIGN.id);
  });

  it("goes to General after the person leaves the team", async () => {
    setLastUsedTeam("org-1", DESIGN.id, place.memory);
    open(place);
    await shows(place, "Design");

    act(() => useOrgTeamStore.getState().setTeams([GENERAL, FINANCE]));

    await shows(place, "General");
    await createsIn(place, "org-1", GENERAL.id);
  });

  it("goes to General when the picked team no longer exists", async () => {
    setLastUsedTeam("org-1", "team-gone", place.memory);
    open(place);

    await shows(place, "General");
    await createsIn(place, "org-1", GENERAL.id);
    expect(getLastUsedTeam("org-1", place.memory)).toBeNull();
  });
});

it("saves a workflow that has its team already, also when the teams can't be loaded", async () => {
  useOrgTeamStore.setState({ teams: [], isOrgOpen: true });
  const [save] = PLACES;
  open({ ...save, searchParams: "?flowID=graph-1" });

  expect(
    await screen.findByRole("button", { name: save.submit }),
  ).toHaveProperty("disabled", false);
  expect(screen.queryByText("We couldn't load your teams.")).toBeNull();
});

describe("the save shortcut in the builder", () => {
  const [save] = PLACES;

  function pressShortcut() {
    fireEvent.keyDown(window, { key: "s", ctrlKey: true });
  }

  beforeEach(() => useControlPanelStore.setState({ saveControlOpen: false }));

  it("shows the team of a new workflow first, and saves there when pressed again", async () => {
    setLastUsedTeam("org-1", DESIGN.id);
    open(save);

    pressShortcut();
    await shows(save, "Design");
    expect(sent).toEqual([]);

    pressShortcut();
    await waitFor(() =>
      expect(sent).toEqual([{ org: "org-1", team: DESIGN.id }]),
    );
    await waitFor(() => expect(queryClient.isMutating()).toBe(0));
  });

  it("saves at once in the person's own organization", async () => {
    useOrgTeamStore.setState({
      orgs: [{ ...organization("org-1", "Personal"), isPersonal: true }],
      teams: [GENERAL],
    });
    open(save);

    pressShortcut();
    await waitFor(() => expect(sent).toEqual([{ org: "org-1", team: null }]));
    await waitFor(() => expect(queryClient.isMutating()).toBe(0));
  });

  it("opens nothing for a workflow that is saved already", async () => {
    open({ ...save, searchParams: "?flowID=graph-1" });

    pressShortcut();
    expect(useControlPanelStore.getState().saveControlOpen).toBe(false);
  });
});

describe("a pick in one place", () => {
  it("is the team of every other place open on the page", async () => {
    const [save, duplicate] = PLACES;
    open(save);
    open(duplicate);
    await shows(duplicate, "General");

    fireEvent.click(await screen.findByRole("combobox", { name: "Team" }));
    fireEvent.click(await screen.findByRole("option", { name: "Design" }));

    await shows(save, "Design");
    await shows(duplicate, "Design");
    expect(getLastUsedTeam("org-1")).toBe(DESIGN.id);
  });

  it("leaves the team of an API key alone, and the other way around", async () => {
    const apiKey = PLACES[PLACES.length - 1];
    setLastUsedTeam("org-1", DESIGN.id);
    open(apiKey);
    await shows(apiKey, "General");

    fireEvent.click(screen.getByRole("combobox", { name: "Restrict to team" }));
    fireEvent.click(await screen.findByRole("option", { name: "Finance" }));

    await shows(apiKey, "Finance");
    expect(getLastUsedTeam("org-1", "api-key")).toBe(FINANCE.id);
    expect(getLastUsedTeam("org-1")).toBe(DESIGN.id);
  });
});
