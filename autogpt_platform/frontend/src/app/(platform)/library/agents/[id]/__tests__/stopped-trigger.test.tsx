import {
  getGetV2GetLibraryAgentMockHandler,
  getGetV2GetLibraryAgentResponseMock,
  getGetV2ListTriggerAgentsMockHandler,
} from "@/app/api/__generated__/endpoints/library/library.msw";
import { getGetV1ListGraphExecutionsMockHandler } from "@/app/api/__generated__/endpoints/graphs/graphs.msw";
import { getGetV1ListExecutionSchedulesForAGraphMockHandler } from "@/app/api/__generated__/endpoints/schedules/schedules.msw";
import {
  getGetV2GetASpecificPresetMockHandler,
  getGetV2ListPresetsMockHandler,
} from "@/app/api/__generated__/endpoints/presets/presets.msw";
import type { LibraryAgentPreset } from "@/app/api/__generated__/models/libraryAgentPreset";
import { server } from "@/mocks/mock-server";
import {
  CredentialsProvidersContext,
  type CredentialsProviderData,
} from "@/providers/agent-credentials/credentials-provider";
import { render, screen, waitFor } from "@/tests/integrations/test-utils";
import userEvent from "@testing-library/user-event";
import { http, HttpResponse } from "msw";
import { NuqsTestingAdapter } from "nuqs/adapters/testing";
import { expect, test, vi } from "vitest";
import { NewAgentLibraryView } from "../components/NewAgentLibraryView/NewAgentLibraryView";

vi.mock("next/navigation", async (importOriginal) => ({
  ...(await importOriginal<typeof import("next/navigation")>()),
  useParams: () => ({ id: "agent-1" }),
  useRouter: () => ({ push: vi.fn(), replace: vi.fn(), refresh: vi.fn() }),
  usePathname: () => "/library/agents/agent-1",
  useSearchParams: () => new URLSearchParams(),
}));

const MASK = "_node_input_mask_abc123";
const OLD_LOGIN = login("old-login");
const LOST_LOGIN =
  "This trigger stopped, and a login it used was disconnected. Pick another login and save to start it again.";
const NEW_LOGIN = login("new-login");
const THIRD_LOGIN = login("third-login");
const NOTES_LOGIN = login("notes-login", "linear");

function login(id: string, provider = "github") {
  return { id, provider, type: "api_key" as const, title: id };
}

function makeTrigger(overrides: Partial<LibraryAgentPreset> = {}) {
  return {
    id: "preset-1",
    user_id: "user-1",
    graph_id: "graph-1",
    graph_version: 1,
    name: "On push",
    description: "",
    inputs: { [MASK]: { repo: "acme/site", credentials: OLD_LOGIN } },
    credentials: { github_credentials: OLD_LOGIN },
    is_active: true,
    webhook_id: null,
    webhook: null,
    created_at: new Date("2026-01-01T00:00:00.000Z"),
    updated_at: new Date("2026-01-01T00:00:00.000Z"),
    ...overrides,
  } as LibraryAgentPreset;
}

function renderPage(args: {
  trigger: LibraryAgentPreset;
  /** Null while they are loading. */
  logins: ReturnType<typeof login>[] | null;
  selected?: boolean;
  /** Whether the workflow can't run without its second login. */
  notesRequired?: boolean;
}) {
  const patches: Record<string, unknown>[] = [];
  server.use(
    getGetV2GetLibraryAgentMockHandler(
      getGetV2GetLibraryAgentResponseMock({
        id: "agent-1",
        graph_id: "graph-1",
        name: "Issue digest",
        is_hidden: false,
        organization_id: null,
        team_id: null,
        input_schema: { type: "object", properties: {}, required: [] },
        credentials_input_schema: {
          type: "object",
          properties: {
            github_credentials: {
              title: "GitHub",
              type: "object",
              credentials_provider: ["github"],
              credentials_types: ["api_key"],
            },
            ...(args.trigger.credentials?.notes && {
              notes: {
                title: "Notes",
                type: "object",
                credentials_provider: ["linear"],
                credentials_types: ["api_key"],
              },
            }),
          },
          required: args.notesRequired
            ? ["github_credentials", "notes"]
            : ["github_credentials"],
        },
        trigger_setup_info: {
          provider: "github",
          credentials_input_name: "credentials",
          config_schema: { type: "object", properties: {}, required: [] },
        },
      }),
    ),
    getGetV1ListGraphExecutionsMockHandler({
      executions: [],
      pagination: {
        total_items: 0,
        total_pages: 0,
        current_page: 1,
        page_size: 20,
      },
    }),
    getGetV1ListExecutionSchedulesForAGraphMockHandler([]),
    getGetV2ListTriggerAgentsMockHandler([]),
    getGetV2ListPresetsMockHandler({
      presets: [args.trigger],
      pagination: {
        total_items: 1,
        total_pages: 1,
        current_page: 1,
        page_size: 100,
      },
    }),
    getGetV2GetASpecificPresetMockHandler(args.trigger),
    http.patch("/api/proxy/api/library/presets/:id", async ({ request }) => {
      patches.push((await request.json()) as Record<string, unknown>);
      return HttpResponse.json({ ...args.trigger, webhook_id: "webhook-2" });
    }),
  );
  const [github, linear] = ["github", "linear"].map((provider) => {
    const logins = args.logins?.filter((l) => l.provider === provider);
    return {
      provider,
      providerName: provider,
      savedCredentials: logins,
      allProviderCredentials: logins,
    } as unknown as CredentialsProviderData;
  });
  render(
    <NuqsTestingAdapter
      searchParams={
        args.selected
          ? "activeTab=triggers&activeItem=preset-1"
          : "activeTab=triggers"
      }
    >
      <CredentialsProvidersContext.Provider
        value={args.logins && { github, linear }}
      >
        <NewAgentLibraryView />
      </CredentialsProvidersContext.Provider>
    </NuqsTestingAdapter>,
  );
  return patches;
}

test("a trigger that stopped stays under Triggers, marked as stopped", async () => {
  renderPage({ trigger: makeTrigger(), logins: [] });

  const item = await screen.findByTestId("library-trigger-item-preset-1");
  expect(item.textContent).toContain("On push");
  expect(item.textContent).toContain("Stopped");
});

test("it says that its login was disconnected and what to do", async () => {
  renderPage({ trigger: makeTrigger(), logins: [NEW_LOGIN], selected: true });

  expect(
    await screen.findByText(
      "This trigger stopped, and a login it used was disconnected. Pick another login and save to start it again.",
    ),
  ).toBeDefined();
});

test("picking another login and saving starts it with that one", async () => {
  const patches = renderPage({
    trigger: makeTrigger(),
    logins: [NEW_LOGIN, THIRD_LOGIN],
    selected: true,
  });

  await userEvent.selectOptions(
    await screen.findByRole("combobox", { name: "Select Github credential" }),
    NEW_LOGIN.id,
  );
  await userEvent.click(screen.getByRole("button", { name: "Save changes" }));

  await waitFor(() => expect(patches).toHaveLength(1));
  // The server puts the login into the trigger's own settings.
  expect(patches[0]).toEqual({
    inputs: makeTrigger().inputs,
    credentials: { github_credentials: NEW_LOGIN },
  });
});

test.each([
  ["none is left", []],
  ["one other is left", [NEW_LOGIN]],
  ["several others are left", [NEW_LOGIN, THIRD_LOGIN]],
])(
  "with its login gone, a new name alone doesn't start it: %s",
  async (_, logins) => {
    const patches = renderPage({
      trigger: makeTrigger(),
      logins,
      selected: true,
    });

    await screen.findByText(LOST_LOGIN);
    await userEvent.type(await screen.findByDisplayValue("On push"), "!");
    await userEvent.click(screen.getByRole("button", { name: "Save changes" }));

    await waitFor(() => expect(patches).toEqual([{ name: "On push!" }]));
  },
);

test.each([
  ["that its workflow needs", true, "notes"],
  ["that its workflow can do without", false, "notes"],
  ["of a step that isn't there any more", false, "old_step"],
])(
  "a new name is saved when another login is gone %s",
  async (_, notesRequired, field) => {
    const trigger = makeTrigger({
      credentials: { github_credentials: OLD_LOGIN, [field]: NOTES_LOGIN },
    });
    const patches = renderPage({
      trigger,
      logins: [OLD_LOGIN],
      selected: true,
      notesRequired,
    });

    await screen.findByText(
      notesRequired
        ? LOST_LOGIN
        : "This trigger has stopped. Save it to start it again.",
    );
    await userEvent.type(await screen.findByDisplayValue("On push"), "!");
    await userEvent.click(screen.getByRole("button", { name: "Save changes" }));

    // Never the login that is gone: the server would refuse the save.
    await waitFor(() => expect(patches).toHaveLength(1));
    expect(patches[0]).toEqual({
      name: "On push!",
      ...(!notesRequired && {
        inputs: trigger.inputs,
        credentials: { github_credentials: OLD_LOGIN },
      }),
    });
  },
);

test("the only other login is there to pick, and starts it once picked", async () => {
  const patches = renderPage({
    trigger: makeTrigger(),
    logins: [NEW_LOGIN],
    selected: true,
  });

  await userEvent.selectOptions(
    await screen.findByRole("combobox", { name: "Select Github credential" }),
    NEW_LOGIN.id,
  );
  await userEvent.click(screen.getByRole("button", { name: "Save changes" }));

  await waitFor(() => expect(patches).toHaveLength(1));
  expect(patches[0].credentials).toEqual({ github_credentials: NEW_LOGIN });
});

test.each([
  ["its logins are there", [OLD_LOGIN, NOTES_LOGIN], undefined],
  ["its logins are loading", null, undefined],
  ["another login it used is gone", [OLD_LOGIN], OLD_LOGIN],
  [
    "that one is gone and one other is left",
    [OLD_LOGIN, login("n2", "linear")],
    OLD_LOGIN,
  ],
  [
    "that one is gone and several others are left",
    [OLD_LOGIN, login("n2", "linear"), login("n3", "linear")],
    OLD_LOGIN,
  ],
])(
  "a trigger that runs keeps to what its form shows: %s",
  async (_, logins, left) => {
    const trigger = makeTrigger({
      webhook_id: "webhook-1",
      credentials: { github_credentials: OLD_LOGIN, notes: NOTES_LOGIN },
    });
    const patches = renderPage({ trigger, logins, selected: true });

    await userEvent.type(await screen.findByDisplayValue("On push"), "!");
    await userEvent.click(screen.getByRole("button", { name: "Save changes" }));

    await waitFor(() => expect(patches).toHaveLength(1));
    expect(patches[0]).toEqual({
      name: "On push!",
      ...(left && {
        inputs: trigger.inputs,
        credentials: { github_credentials: left },
      }),
    });
  },
);

test("until the logins are known, a new name is saved without starting it", async () => {
  const patches = renderPage({
    trigger: makeTrigger(),
    logins: null,
    selected: true,
  });

  expect(await screen.findByText("This trigger has stopped.")).toBeDefined();
  await userEvent.type(await screen.findByDisplayValue("On push"), "!");
  await userEvent.click(screen.getByRole("button", { name: "Save changes" }));

  await waitFor(() => expect(patches).toEqual([{ name: "On push!" }]));
});

test("with its login still there, it doesn't blame the login, and saving starts it", async () => {
  const patches = renderPage({
    trigger: makeTrigger(),
    logins: [OLD_LOGIN],
    selected: true,
  });

  expect(
    await screen.findByText(
      "This trigger has stopped. Save it to start it again.",
    ),
  ).toBeDefined();
  await userEvent.click(screen.getByRole("button", { name: "Save changes" }));

  await waitFor(() => expect(patches).toHaveLength(1));
  expect(patches[0]).toEqual({
    inputs: makeTrigger().inputs,
    credentials: makeTrigger().credentials,
  });
});

test("a trigger that runs says nothing of the kind", async () => {
  renderPage({
    trigger: makeTrigger({ webhook_id: "webhook-1" }),
    logins: [OLD_LOGIN],
    selected: true,
  });

  await screen.findByText("Trigger Details");
  expect(screen.queryByText("Stopped")).toBeNull();
});
