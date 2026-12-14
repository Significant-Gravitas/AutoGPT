import { getCreateRaisedExpertMockHandler } from "@/app/api/__generated__/endpoints/experts/experts.msw";
import {
  getGetV2ListLibraryAgentsMockHandler200,
  getGetV2ListLibraryAgentsResponseMock200,
} from "@/app/api/__generated__/endpoints/library/library.msw";
import { getListCopilotSkillsMockHandler } from "@/app/api/__generated__/endpoints/skills/skills.msw";
import {
  getGetV2ListMarketplaceSkillsMockHandler200,
  getGetV2ListStoreAgentsMockHandler200,
} from "@/app/api/__generated__/endpoints/store/store.msw";
import type { Expert } from "@/app/api/__generated__/models/expert";
import type { LibraryAgent } from "@/app/api/__generated__/models/libraryAgent";
import type { RaiseResult } from "@/app/api/__generated__/models/raiseResult";
import { Toaster } from "@/components/molecules/Toast/toaster";
import { server } from "@/mocks/mock-server";
import {
  fireEvent,
  render,
  screen,
  waitFor,
  within,
} from "@/tests/integrations/test-utils";
import { expectTypingKept } from "@/tests/integrations/typing";
import userEvent from "@testing-library/user-event";
import { delay, HttpResponse, http } from "msw";
import { afterEach, beforeEach, expect, test, vi } from "vitest";
import { CreateExpertButton } from "../CreateExpertButton";
import { CreateExpertDialog } from "../CreateExpertDialog";

const { pushMock, invalidateRosterMock } = vi.hoisted(() => ({
  pushMock: vi.fn(),
  invalidateRosterMock: vi.fn(() => Promise.resolve([])),
}));

vi.mock("@/services/experts/invalidate-experts", () => ({
  invalidateExpertRosterQueries: invalidateRosterMock,
}));

vi.mock("next/navigation", () => ({
  useRouter: () => ({ push: pushMock, replace: vi.fn() }),
  usePathname: () => "/team",
  useSearchParams: () => new URLSearchParams(),
  useParams: () => ({}),
}));

const createdExpert = {
  id: "raised-1",
  name: "Nova",
  avatar_url: null,
  role: "Assistant",
  tagline: null,
  bio: null,
  skills: [],
  identity: "I'm Nova, an AI Expert created by you.",
  voice_preferences: "",
  boundaries: "",
  protected_soul_rules: [],
  is_template: false,
  source_template_id: null,
  is_archived: false,
  workflows: [],
} as Expert;

const KICKOFF_URL = "/copilot?expertId=raised-1&kickoff=1";

function created(overrides: Partial<RaiseResult> = {}): RaiseResult {
  return { expert: createdExpert, failed_attachments: [], ...overrides };
}

/** Answers the create request and records what each one sent. */
function captureCreate(result: RaiseResult = created()) {
  const requests: Record<string, unknown>[] = [];
  server.use(
    getCreateRaisedExpertMockHandler(async (info) => {
      requests.push((await info.request.json()) as Record<string, unknown>);
      return result;
    }),
  );
  return requests;
}

function failCreate(status: number, detail: unknown) {
  let count = 0;
  server.use(
    http.post("*/api/experts/raise", () => {
      count += 1;
      return HttpResponse.json({ detail }, { status });
    }),
  );
  return { count: () => count };
}

function emptyPage() {
  return { total_items: 0, total_pages: 1, current_page: 1, page_size: 3 };
}

function libraryWorkflows(names: string[]) {
  const base = getGetV2ListLibraryAgentsResponseMock200();
  return getGetV2ListLibraryAgentsMockHandler200({
    ...base,
    agents: names.map(
      (name, index) => ({ id: `library-${index + 1}`, name }) as LibraryAgent,
    ),
  });
}

async function openDialog() {
  render(
    <>
      <CreateExpertButton />
      <Toaster />
    </>,
  );
  await userEvent.click(
    screen.getByRole("button", { name: "Create an Expert" }),
  );
  return screen.findByRole("dialog");
}

function nameField() {
  return screen.getByLabelText("Name") as HTMLInputElement;
}

function createButton() {
  return screen.getByRole("button", {
    name: "Create expert",
  }) as HTMLButtonElement;
}

async function chooseOption(combobox: string, option: string) {
  fireEvent.click(screen.getByRole("combobox", { name: combobox }));
  fireEvent.click(await screen.findByRole("option", { name: option }));
}

async function openAdvanced() {
  await userEvent.click(
    screen.getByRole("button", { name: "Add more advanced options" }),
  );
  return screen.findByLabelText("Job title");
}

beforeEach(() => {
  // Nothing to suggest unless a test says so, which keeps the advanced view to
  // its own fields.
  server.use(
    getGetV2ListStoreAgentsMockHandler200({
      agents: [],
      pagination: emptyPage(),
    }),
    libraryWorkflows([]),
    getGetV2ListMarketplaceSkillsMockHandler200({
      skills: [],
      pagination: emptyPage(),
    }),
    getListCopilotSkillsMockHandler([]),
  );
});

afterEach(() => {
  vi.clearAllMocks();
});

test("opens in place with the few fields a quick expert needs", async () => {
  const dialog = await openDialog();

  expect(within(dialog).getByText("Create an Expert")).toBeDefined();
  expect(nameField().value).toBe("");
  expect(screen.getByRole("combobox", { name: "Role" }).textContent).toContain(
    "General",
  );
  expect(screen.getByLabelText("Description")).toBeDefined();
  expect(screen.getByRole("button", { name: "Regenerate" })).toBeDefined();
  expect(
    screen.getByRole("button", { name: "Upload a picture" }),
  ).toBeDefined();
  // The rest waits behind the link.
  expect(screen.queryByLabelText("Job title")).toBeNull();
  expect(screen.queryByRole("combobox", { name: "Weekly budget" })).toBeNull();
  expect(createButton().disabled).toBe(true);
  expect(pushMock).not.toHaveBeenCalled();
});

test("a name alone creates the expert and opens their chat", async () => {
  const requests = captureCreate();
  await openDialog();

  await userEvent.type(nameField(), "Nova");
  await userEvent.click(createButton());

  await waitFor(() => expect(pushMock).toHaveBeenCalledWith(KICKOFF_URL));
  expect(requests).toHaveLength(1);
  expect(requests[0]).toMatchObject({
    name: "Nova",
    role: "Assistant",
    color: "amber-300",
    job_title: null,
    about: null,
    voice_preferences: null,
    weekly_budget: null,
    attachments: [],
  });
  expect(requests[0].avatar_url).toBeTruthy();
});

test("refreshes the roster before opening the chat, so the hello is not dropped", async () => {
  captureCreate();
  await openDialog();

  await userEvent.type(nameField(), "Nova");
  await userEvent.click(createButton());

  await waitFor(() => expect(pushMock).toHaveBeenCalledWith(KICKOFF_URL));
  expect(invalidateRosterMock).toHaveBeenCalledTimes(1);
  expect(invalidateRosterMock.mock.invocationCallOrder[0]).toBeLessThan(
    pushMock.mock.invocationCallOrder[0],
  );
});

test("says what is happening from Create until the chat takes over", async () => {
  server.use(
    getCreateRaisedExpertMockHandler(async () => {
      await delay(50);
      return created();
    }),
  );
  await openDialog();

  await userEvent.type(nameField(), "Nova");
  await userEvent.click(createButton());

  const status = await screen.findByRole("status");
  expect(status.textContent).toContain("Creating Nova");
  expect(status.textContent).toContain("Saving their name, role and avatar");
  expect(screen.queryByLabelText("Name")).toBeNull();

  await waitFor(() => expect(pushMock).toHaveBeenCalledWith(KICKOFF_URL));
  // The form does not come back for a second send while the page changes.
  expect(screen.getByRole("status").textContent).toContain("Creating Nova");
  expect(screen.queryByRole("button", { name: "Create expert" })).toBeNull();
});

test("sends the role and description that were filled in", async () => {
  const requests = captureCreate();
  await openDialog();

  await userEvent.type(nameField(), "  Kepler ");
  await chooseOption("Role", "Research");
  await userEvent.type(
    screen.getByLabelText("Description"),
    "Tracks competitor pricing every week. ",
  );
  await userEvent.click(createButton());

  await waitFor(() => expect(requests).toHaveLength(1));
  expect(requests[0]).toMatchObject({
    name: "Kepler",
    role: "Researcher",
    color: "lime-300",
    about: "Tracks competitor pricing every week.",
  });
});

test("the advanced options add a job title, voice and budget to the same expert", async () => {
  const requests = captureCreate();
  await openDialog();
  await userEvent.type(nameField(), "Nova");

  await userEvent.type(await openAdvanced(), "Chief of Staff");
  await chooseOption("Writing voice", "Warm and detailed");
  expect(screen.getByText(/I dug into this for you/)).toBeDefined();
  await chooseOption("Weekly budget", "$10 a week");

  // Stepping back and forth keeps both views' answers.
  await userEvent.click(screen.getByRole("button", { name: "Back" }));
  expect(nameField().value).toBe("Nova");
  await userEvent.click(
    screen.getByRole("button", { name: "Add more advanced options" }),
  );
  expect((screen.getByLabelText("Job title") as HTMLInputElement).value).toBe(
    "Chief of Staff",
  );

  await userEvent.click(createButton());

  await waitFor(() => expect(requests).toHaveLength(1));
  expect(requests[0]).toMatchObject({
    name: "Nova",
    job_title: "Chief of Staff",
    weekly_budget: 1000,
  });
  expect(requests[0].voice_preferences).toContain(
    "Preferred writing style: Warm and detailed.",
  );
});

test("a custom budget that is not an amount is asked for again, not sent", async () => {
  const requests = captureCreate();
  await openDialog();
  await userEvent.type(nameField(), "Nova");
  await openAdvanced();
  await chooseOption("Weekly budget", "Custom amount");
  await userEvent.click(screen.getByRole("button", { name: "Back" }));

  // Create from the first view lands on the field that needs fixing.
  await userEvent.click(createButton());

  expect(await screen.findByText(/Enter a dollar amount/)).toBeDefined();
  expect(requests).toHaveLength(0);

  await userEvent.type(
    screen.getByLabelText("Weekly budget in dollars"),
    "7.50",
  );
  expect(screen.queryByText(/Enter a dollar amount/)).toBeNull();
  await userEvent.click(createButton());

  await waitFor(() => expect(requests).toHaveLength(1));
  expect(requests[0]).toMatchObject({ weekly_budget: 750 });
});

test("a workflow added in the advanced options is attached", async () => {
  const requests = captureCreate();
  server.use(libraryWorkflows(["Lead finder"]));
  await openDialog();
  await userEvent.type(nameField(), "Nova");
  await openAdvanced();

  await userEvent.click(
    await screen.findByRole("button", { name: "Add Lead finder" }),
  );
  expect(
    screen.getByRole("button", { name: "Remove Lead finder" }),
  ).toBeDefined();
  expect(
    (
      screen.getByRole("button", {
        name: "Added Lead finder",
      }) as HTMLButtonElement
    ).disabled,
  ).toBe(true);

  await userEvent.click(createButton());

  await waitFor(() => expect(requests).toHaveLength(1));
  expect(requests[0].attachments).toEqual([
    { kind: "workflow", source: "library", id: "library-1" },
  ]);
});

test("Enter in a search box searches instead of creating the expert", async () => {
  const requests = captureCreate();
  await openDialog();
  await userEvent.type(nameField(), "Nova");
  await openAdvanced();

  await userEvent.type(
    screen.getByRole("searchbox", {
      name: "Search marketplace and library workflows",
    }),
    "leads{Enter}",
  );

  expect(await screen.findByText("No matching workflows.")).toBeDefined();
  expect(requests).toHaveLength(0);
  expect(pushMock).not.toHaveBeenCalled();
});

test("a rapid double-click on Create sends a single request", async () => {
  const requests = captureCreate();
  await openDialog();
  await userEvent.type(nameField(), "Nova");

  const button = createButton();
  await Promise.all([userEvent.click(button), userEvent.click(button)]);

  await waitFor(() => expect(pushMock).toHaveBeenCalled());
  expect(requests).toHaveLength(1);
});

test("a failed create brings the form back as it was, ready to retry", async () => {
  const failure = failCreate(500, "Create failed");
  await openDialog();
  await userEvent.type(nameField(), "Nova");
  await userEvent.type(screen.getByLabelText("Description"), "Finds leads.");
  await userEvent.click(createButton());

  expect(await screen.findByText("Couldn't create Nova")).toBeDefined();
  expect(pushMock).not.toHaveBeenCalled();
  await waitFor(() => expect(nameField().value).toBe("Nova"));
  expect(
    (screen.getByLabelText("Description") as HTMLTextAreaElement).value,
  ).toBe("Finds leads.");

  await userEvent.click(createButton());
  await waitFor(() => expect(failure.count()).toBe(2));
});

test.each([400, 422, 503])(
  "shows the server's own recovery message when creation fails (%s)",
  async (status) => {
    failCreate(
      status,
      "Upload this image again through the appearance picker so it can be reviewed.",
    );
    await openDialog();
    await userEvent.type(nameField(), "Nova");
    await userEvent.click(createButton());

    expect(
      await screen.findByText(
        "Upload this image again through the appearance picker so it can be reviewed.",
      ),
    ).toBeDefined();
    expect(pushMock).not.toHaveBeenCalled();
  },
);

test("says the team is full on the active expert limit", async () => {
  failCreate(409, { code: "active_expert_limit", limit: 20 });
  await openDialog();
  await userEvent.type(nameField(), "Nova");
  await userEvent.click(createButton());

  expect(await screen.findByText("Your team is full")).toBeDefined();
  expect(pushMock).not.toHaveBeenCalled();
});

test("distinguishes the lifetime limit for created Experts", async () => {
  failCreate(409, { code: "raised_expert_lifetime_limit", limit: 100 });
  await openDialog();
  await userEvent.type(nameField(), "Nova");
  await userEvent.click(createButton());

  expect(
    await screen.findByText("Expert creation limit reached"),
  ).toBeDefined();
  expect(screen.getByText(/Contact support/)).toBeDefined();
  expect(pushMock).not.toHaveBeenCalled();
});

test("names what failed to attach and still opens the chat", async () => {
  captureCreate(
    created({
      failed_attachments: [
        {
          kind: "workflow",
          source: "marketplace",
          id: "listing-1",
          reason: "installation_failed",
        },
      ],
    }),
  );
  await openDialog();
  await userEvent.type(nameField(), "Nova");
  await userEvent.click(createButton());

  expect(await screen.findByText(/some tools didn't attach/)).toBeDefined();
  await waitFor(() => expect(pushMock).toHaveBeenCalledWith(KICKOFF_URL));
});

test("Cancel closes the dialog and the next one starts empty", async () => {
  await openDialog();
  await userEvent.type(nameField(), "Nova");

  await userEvent.click(screen.getByRole("button", { name: "Cancel" }));
  await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());

  await userEvent.click(
    screen.getByRole("button", { name: "Create an Expert" }),
  );
  await screen.findByRole("dialog");
  expect(nameField().value).toBe("");
});

test("a role from a link opens the form on that role", async () => {
  render(
    <CreateExpertDialog open onClose={() => {}} initialRole="researcher" />,
  );

  await screen.findByRole("dialog");
  expect(screen.getByRole("combobox", { name: "Role" }).textContent).toContain(
    "Research",
  );
});

test("keeps the caret where the user is typing a name", async () => {
  await openDialog();
  await userEvent.type(nameField(), "Nva");

  await expectTypingKept(nameField(), "o", 1);
});
