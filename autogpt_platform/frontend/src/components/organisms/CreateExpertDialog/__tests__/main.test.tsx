import { getCreateRaisedExpertMockHandler } from "@/app/api/__generated__/endpoints/experts/experts.msw";
import {
  getGetV2ListLibraryAgentsMockHandler200,
  getGetV2ListLibraryAgentsResponseMock200,
} from "@/app/api/__generated__/endpoints/library/library.msw";
import {
  getListCopilotSkillsMockHandler,
  getListCopilotSkillsResponseMock200,
  getUploadCopilotSkillMockHandler,
} from "@/app/api/__generated__/endpoints/skills/skills.msw";
import {
  getGetV2ListMarketplaceSkillsMockHandler200,
  getGetV2ListStoreAgentsMockHandler200,
  getGetV2ListStoreAgentsResponseMock200,
} from "@/app/api/__generated__/endpoints/store/store.msw";
import type { Expert } from "@/app/api/__generated__/models/expert";
import type { LibraryAgent } from "@/app/api/__generated__/models/libraryAgent";
import type { RaiseResult } from "@/app/api/__generated__/models/raiseResult";
import { Toaster } from "@/components/molecules/Toast/toaster";
import { useAuthStore } from "@/lib/auth/hooks/useAuthStore";
import { server } from "@/mocks/mock-server";
import {
  act,
  fireEvent,
  render,
  screen,
  waitFor,
  within,
} from "@/tests/integrations/test-utils";
import { expectTypingKept } from "@/tests/integrations/typing";
import userEvent from "@testing-library/user-event";
import { delay, HttpResponse, http } from "msw";
import { QueryClient } from "@tanstack/react-query";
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
  let finishRefresh = () => {};
  invalidateRosterMock.mockImplementationOnce(
    () =>
      new Promise<never[]>((resolve) => {
        finishRefresh = () => resolve([]);
      }),
  );
  await openDialog();

  try {
    await userEvent.type(nameField(), "Nova");
    await userEvent.click(createButton());

    await waitFor(() => expect(invalidateRosterMock).toHaveBeenCalledTimes(1));
    // Time for a navigation that did not wait for the refresh to show itself.
    await delay(50);
    expect(pushMock).not.toHaveBeenCalled();
  } finally {
    finishRefresh();
  }

  await waitFor(() => expect(pushMock).toHaveBeenCalledWith(KICKOFF_URL));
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
  // The form fades out under the loader rather than vanishing.
  await waitFor(() => expect(screen.queryByLabelText("Name")).toBeNull());

  await waitFor(() => expect(pushMock).toHaveBeenCalledWith(KICKOFF_URL));
  // The form does not come back for a second send while the page changes.
  expect(screen.queryByRole("button", { name: "Create expert" })).toBeNull();
});

test("closes once the chat has taken over, when what opened it stays on screen", async () => {
  captureCreate();
  await openDialog();
  await userEvent.type(nameField(), "Nova");
  await userEvent.click(createButton());

  await waitFor(() => expect(pushMock).toHaveBeenCalledWith(KICKOFF_URL));
  await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());

  await userEvent.click(
    screen.getByRole("button", { name: "Create an Expert" }),
  );
  await screen.findByRole("dialog");
  expect(nameField().value).toBe("");
  expect(createButton()).toBeDefined();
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

async function openWorkflowPicker() {
  await openAdvanced();
  await userEvent.click(
    screen.getByRole("button", { name: "Choose workflows" }),
  );
  return screen.findByRole("heading", { name: "Choose workflows" });
}

// The view being left is still fading out when the next one arrives, so a
// control both have is looked up inside the picker.
async function leavePicker() {
  const picker = await screen.findByRole("group", { name: "Workflows" });
  await userEvent.click(within(picker).getByRole("button", { name: "Back" }));
}

test("workflows ticked in the picker are attached", async () => {
  const requests = captureCreate();
  server.use(libraryWorkflows(["Lead finder", "Inbox triage"]));
  await openDialog();
  await userEvent.type(nameField(), "Nova");
  await openWorkflowPicker();

  await userEvent.click(
    await screen.findByRole("checkbox", { name: "Lead finder" }),
  );
  await userEvent.click(screen.getByRole("checkbox", { name: "Inbox triage" }));
  expect(
    await screen.findByRole("checkbox", { name: "Lead finder", checked: true }),
  ).toBeDefined();

  await userEvent.click(screen.getByRole("button", { name: "Done" }));

  expect(
    await screen.findByRole("heading", { name: "Create an Expert" }),
  ).toBeDefined();
  expect(
    await screen.findByRole("button", { name: "Choose workflows, 2 chosen" }),
  ).toBeDefined();

  await userEvent.click(createButton());

  await waitFor(() => expect(requests).toHaveLength(1));
  expect(requests[0].attachments).toEqual([
    { kind: "workflow", source: "library", id: "library-1" },
    { kind: "workflow", source: "library", id: "library-2" },
  ]);
});

test("ticking a chosen workflow again takes it back off", async () => {
  const requests = captureCreate();
  server.use(libraryWorkflows(["Lead finder"]));
  await openDialog();
  await userEvent.type(nameField(), "Nova");
  await openWorkflowPicker();

  const row = await screen.findByRole("checkbox", { name: "Lead finder" });
  await userEvent.click(row);
  await userEvent.click(
    await screen.findByRole("checkbox", { name: "Lead finder", checked: true }),
  );
  await leavePicker();

  expect(
    await screen.findByRole("button", { name: "Choose workflows" }),
  ).toBeDefined();

  await userEvent.click(createButton());

  await waitFor(() => expect(requests).toHaveLength(1));
  expect(requests[0].attachments ?? []).toEqual([]);
});

test("what was filled in is still there after a trip to the picker", async () => {
  await openDialog();
  await userEvent.type(nameField(), "Nova");
  await userEvent.type(await openAdvanced(), "Chief of Staff");
  await userEvent.click(
    screen.getByRole("button", { name: "Choose workflows" }),
  );
  await leavePicker();

  expect(
    ((await screen.findByLabelText("Job title")) as HTMLInputElement).value,
  ).toBe("Chief of Staff");
});

test("a reopened dialog starts on its first view", async () => {
  await openDialog();
  await openWorkflowPicker();
  await userEvent.click(screen.getByRole("button", { name: "Close" }));
  await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());

  await userEvent.click(
    screen.getByRole("button", { name: "Create an Expert" }),
  );

  expect(
    await screen.findByRole("heading", { name: "Create an Expert" }),
  ).toBeDefined();
  expect(await screen.findByLabelText("Name")).toBeDefined();
});

test("Enter in the search box searches instead of creating the expert", async () => {
  const requests = captureCreate();
  await openDialog();
  await userEvent.type(nameField(), "Nova");
  await openWorkflowPicker();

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

test("stays up with no way to dismiss it while the expert is being created", async () => {
  let finishCreate = () => {};
  const held = new Promise<void>((resolve) => {
    finishCreate = resolve;
  });
  let requestCount = 0;
  server.use(
    getCreateRaisedExpertMockHandler(async () => {
      requestCount += 1;
      await held;
      return created();
    }),
  );
  await openDialog();

  try {
    expect(screen.getByRole("button", { name: "Close" })).toBeDefined();
    await userEvent.type(nameField(), "Nova");
    await userEvent.click(createButton());

    await screen.findByRole("status");
    expect(screen.queryByRole("button", { name: "Close" })).toBeNull();
    await userEvent.keyboard("{Escape}");
    expect(screen.getByRole("status").textContent).toContain("Creating Nova");
  } finally {
    finishCreate();
  }

  await waitFor(() => expect(pushMock).toHaveBeenCalledWith(KICKOFF_URL));
  expect(requestCount).toBe(1);
});

test("a different account signing in starts the form over", async () => {
  const signedIn = useAuthStore.getState().user;
  act(() =>
    useAuthStore.setState({ user: { id: "user-a" } as typeof signedIn }),
  );
  try {
    await openDialog();
    await userEvent.type(nameField(), "Nova");
    await userEvent.type(
      screen.getByLabelText(/description/i),
      "Private notes",
    );

    act(() =>
      useAuthStore.setState({ user: { id: "user-b" } as typeof signedIn }),
    );

    await waitFor(() => expect(nameField().value).toBe(""));
    expect(
      (screen.getByLabelText(/description/i) as HTMLTextAreaElement).value,
    ).toBe("");
  } finally {
    act(() => useAuthStore.setState({ user: signedIn }));
  }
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

test("a chosen skill stays on show when the skill lists later come back empty", async () => {
  const [skill] = getListCopilotSkillsResponseMock200();
  server.use(
    getListCopilotSkillsMockHandler([{ ...skill, name: "Brand voice" }]),
  );
  const queryClient = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  });
  render(<CreateExpertButton />, { queryClient });
  await userEvent.click(
    screen.getByRole("button", { name: "Create an Expert" }),
  );
  await screen.findByRole("dialog");
  await userEvent.click(
    screen.getByRole("button", { name: "Add more advanced options" }),
  );
  await userEvent.click(
    await screen.findByRole("button", { name: "Choose skills" }),
  );
  await userEvent.click(
    await screen.findByRole("checkbox", { name: "Brand voice" }),
  );
  await userEvent.click(screen.getByRole("button", { name: "Done" }));
  await screen.findByRole("button", { name: "Choose skills, 1 chosen" });

  server.use(getListCopilotSkillsMockHandler([]));
  await act(async () => {
    await queryClient.invalidateQueries();
  });

  // Still there to review or take off: it would be sent either way.
  expect(
    screen.getByRole("button", { name: "Choose skills, 1 chosen" }),
  ).toBeDefined();
});

test("a skill uploaded from the computer is chosen and sent with the expert", async () => {
  const [skill] = getListCopilotSkillsResponseMock200();
  const uploaded = { ...skill, name: "Brand voice" };
  server.use(
    getListCopilotSkillsMockHandler([{ ...skill, name: "Meeting notes" }]),
    getUploadCopilotSkillMockHandler(uploaded),
  );
  const requests = captureCreate();
  await openDialog();
  await userEvent.type(nameField(), "Nova");
  await userEvent.click(
    screen.getByRole("button", { name: "Add more advanced options" }),
  );
  await userEvent.click(
    await screen.findByRole("button", { name: "Choose skills" }),
  );

  const file = new File(
    ["---\nname: Brand voice\ndescription: Writes in our voice.\n---\nBody"],
    "SKILL.md",
    { type: "text/markdown" },
  );
  await userEvent.upload(screen.getByTestId("skill-upload-input"), file);

  const skills = screen.getByRole("group", { name: "Skills" });
  expect(
    await within(skills).findByRole("button", { name: "Remove Brand voice" }),
  ).toBeDefined();
  // Uploading is not sending: the form is still there to finish.
  expect(requests).toHaveLength(0);

  await userEvent.click(screen.getByRole("button", { name: "Done" }));
  await userEvent.click(
    await screen.findByRole("button", { name: "Create expert" }),
  );
  await waitFor(() => expect(requests).toHaveLength(1));
  expect(requests[0].attachments).toEqual([
    { kind: "skill", source: "library", id: "Brand voice" },
  ]);
});

test("skills can be opened with nothing to choose from, so one can still be uploaded", async () => {
  await openDialog();
  await userEvent.type(nameField(), "Nova");
  await openAdvanced();

  await userEvent.click(
    await screen.findByRole("button", { name: "Choose skills" }),
  );

  expect(
    await screen.findByText(
      "No skills to choose from yet. Upload one to add it.",
    ),
  ).toBeDefined();
  expect(screen.getByRole("button", { name: "Upload skill" })).toBeDefined();
});

test("a list that fails to load says so and loads on Try Again, without sending the form", async () => {
  const requests = captureCreate();
  server.use(
    http.get("*/api/library/agents", () =>
      HttpResponse.json({ detail: "boom" }, { status: 500 }),
    ),
  );
  await openDialog();
  await userEvent.type(nameField(), "Nova");
  await openAdvanced();
  await userEvent.click(
    await screen.findByRole("button", { name: "Choose workflows" }),
  );

  expect(
    await screen.findByText("We could not load workflows to choose from."),
  ).toBeDefined();
  expect(screen.queryByText("No workflows to choose from yet.")).toBeNull();

  server.use(libraryWorkflows(["Weekly report"]));
  await userEvent.click(screen.getByRole("button", { name: "Try Again" }));

  expect(await screen.findByText("Weekly report")).toBeDefined();
  expect(
    screen.queryByText("We could not load workflows to choose from."),
  ).toBeNull();
  expect(requests).toHaveLength(0);
  expect(pushMock).not.toHaveBeenCalled();
});

test("Create waits for a skill still uploading after its picker is closed", async () => {
  const [skill] = getListCopilotSkillsResponseMock200();
  let finishUpload = () => {};
  const held = new Promise<void>((resolve) => {
    finishUpload = resolve;
  });
  server.use(
    getUploadCopilotSkillMockHandler(async () => {
      await held;
      return { ...skill, name: "Brand voice" };
    }),
  );
  const requests = captureCreate();
  await openDialog();
  await userEvent.type(nameField(), "Nova");
  await openAdvanced();
  await userEvent.click(
    await screen.findByRole("button", { name: "Choose skills" }),
  );

  try {
    const file = new File(
      ["---\nname: brand-voice\ndescription: How we write\n---\nBody"],
      "SKILL.md",
      { type: "text/markdown" },
    );
    await userEvent.upload(screen.getByTestId("skill-upload-input"), file);
    await userEvent.click(screen.getByRole("button", { name: "Done" }));

    await screen.findByLabelText("Job title");
    expect(createButton().disabled).toBe(true);
    expect(requests).toHaveLength(0);
  } finally {
    finishUpload();
  }

  await screen.findByRole("button", { name: "Choose skills, 1 chosen" });
  await waitFor(() => expect(createButton().disabled).toBe(false));
  await userEvent.click(createButton());

  await waitFor(() => expect(pushMock).toHaveBeenCalledWith(KICKOFF_URL));
  expect(requests[0].attachments).toEqual([
    { kind: "skill", source: "library", id: "Brand voice" },
  ]);
});

test("one list failing keeps the other's results and offers a retry for the rest", async () => {
  server.use(
    http.get("*/api/store/agents", () =>
      HttpResponse.json({ detail: "boom" }, { status: 500 }),
    ),
    libraryWorkflows(["Weekly report"]),
  );
  await openDialog();
  await userEvent.type(nameField(), "Nova");
  await openAdvanced();
  await userEvent.click(
    await screen.findByRole("button", { name: "Choose workflows" }),
  );

  expect(await screen.findByText("Weekly report")).toBeDefined();
  expect(
    await screen.findByText("Some workflows could not be loaded."),
  ).toBeDefined();

  const [storeAgent] = getGetV2ListStoreAgentsResponseMock200().agents;
  server.use(
    getGetV2ListStoreAgentsMockHandler200({
      agents: [{ ...storeAgent, agent_name: "Lead finder" }],
      pagination: emptyPage(),
    }),
  );
  await userEvent.click(screen.getByRole("button", { name: "Try Again" }));

  // The card also hides while the retry runs, so the row that only the retry
  // can bring is what shows it succeeded.
  expect(await screen.findByText("Lead finder")).toBeDefined();
  expect(screen.queryByText("Some workflows could not be loaded.")).toBeNull();
  expect(screen.getByText("Weekly report")).toBeDefined();
  expect(pushMock).not.toHaveBeenCalled();
});
