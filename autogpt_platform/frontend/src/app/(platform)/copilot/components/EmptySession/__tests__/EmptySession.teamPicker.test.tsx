import { useOrgTeamStore } from "@/services/org-team/store";
import { render, screen } from "@/tests/integrations/test-utils";
import { NuqsTestingAdapter } from "nuqs/adapters/testing";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { EmptySession } from "../EmptySession";

vi.mock("@/services/feature-flags/use-get-flag", async (importOriginal) => {
  const actual =
    await importOriginal<
      typeof import("@/services/feature-flags/use-get-flag")
    >();
  return {
    ...actual,
    useGetFlag: (flag: string) => flag === actual.Flag.SHOW_ORG_SETTINGS,
    useFlagStatus: () => ({ enabled: false, ready: true }),
  };
});

vi.mock("@/lib/auth/hooks/useAuth", () => ({
  useAuth: () => ({
    user: { email: "ada@example.com" },
    isUserLoading: false,
    isLoggedIn: true,
  }),
}));

vi.mock(
  "@/app/api/__generated__/endpoints/chat/chat",
  async (importOriginal) => {
    const actual =
      await importOriginal<
        typeof import("@/app/api/__generated__/endpoints/chat/chat")
      >();
    return {
      ...actual,
      useGetV2GetSuggestedPrompts: () => ({
        data: undefined,
        isLoading: false,
      }),
    };
  },
);

vi.mock("@/app/(platform)/copilot/components/ChatInput/ChatInput", () => ({
  ChatInput: ({
    placeholder,
    describedBy,
  }: {
    placeholder: string;
    describedBy?: string;
  }) => (
    <textarea
      aria-label="Message"
      {...{ placeholder }}
      aria-describedby={describedBy}
    />
  ),
}));

vi.mock("../components/SuggestionThemes/SuggestionThemes", () => ({
  SuggestionThemes: () => null,
}));

vi.mock("@/components/ui/dot-distortion-shader", () => ({
  DotDistortionShader: () => null,
}));
vi.mock("@/components/ui/text-generate-effect", () => ({
  TextGenerateEffect: ({ words }: { words: string }) => <div>{words}</div>,
}));

function team(
  id: string,
  name: string,
  joinPolicy = "OPEN",
  isDefault = false,
) {
  return { id, name, slug: id, isDefault, joinPolicy, orgId: "org-1" };
}

const LONG_NAME = "Customer Success & Renewals, EMEA";

function openOrganization(isPersonal = false) {
  useOrgTeamStore.setState({
    activeOrgID: "org-1",
    activeTeamID: null,
    orgs: [
      {
        id: "org-1",
        name: "Acme",
        slug: "acme",
        avatarUrl: null,
        isPersonal,
        memberCount: 3,
      },
    ],
    teams: [
      team("general", "General", "OPEN", true),
      team("design", "Design"),
      team("finance", "Finance", "PRIVATE"),
      team("success", LONG_NAME),
    ],
    isLoaded: true,
  });
}

function renderHome(
  createTeamId: string | null,
  { canSelectCreateTeam = true, isTeamContextReady = true } = {},
) {
  return render(
    <NuqsTestingAdapter>
      <EmptySession
        createTeamId={createTeamId}
        onCreateTeamChange={vi.fn()}
        isTeamContextReady={isTeamContextReady}
        canSelectCreateTeam={canSelectCreateTeam}
        isCreatingSession={false}
        onCreateSession={vi.fn()}
        onSend={vi.fn()}
      />
    </NuqsTestingAdapter>,
  );
}

const TEAM_CHIP = /^Starting in /;

/** What is read out with the composer: the line under it. */
function ownerLine(composer: HTMLElement) {
  const id = composer.getAttribute("aria-describedby");
  return id ? document.getElementById(id)?.textContent : null;
}

describe("EmptySession team picker", () => {
  beforeEach(() => openOrganization());

  it.each([
    [
      "no team",
      null,
      "Acme",
      "Only you see this chat. Workflows Otto makes belong to all of Acme: anyone here can run and change them.",
      "What should Acme work on?",
    ],
    [
      "the team everyone is in",
      "general",
      "General",
      "Only you see this chat. Workflows Otto makes belong to General, the team everyone at Acme is in.",
      "What should General work on?",
    ],
    [
      "a team",
      "design",
      "Design",
      "Only you see this chat. Workflows Otto makes belong to Design.",
      "What should Design work on?",
    ],
    [
      "a private team",
      "finance",
      "Finance",
      "Only you see this chat. Workflows Otto makes belong to Finance, a private team.",
      "What should Finance work on?",
    ],
    [
      "a team with a long name",
      "success",
      LONG_NAME,
      `Only you see this chat. Workflows Otto makes belong to ${LONG_NAME}.`,
      "What should we work on?",
    ],
  ])(
    "names %s in the sentence, the line and the placeholder",
    async (_, teamID, name, line, placeholder) => {
      renderHome(teamID);

      const chip = await screen.findByRole("button", { name: TEAM_CHIP });
      expect(chip.getAttribute("aria-label")).toBe(
        `Starting in ${name}. Change where this chat starts`,
      );
      const sentence = screen.getByText("Tell about your work in");
      expect(sentence.contains(chip)).toBe(true);
      const composer = screen.getByRole("textbox", { name: "Message" });
      expect(composer.getAttribute("placeholder")).toBe(placeholder);
      expect(ownerLine(composer)).toBe(line);
    },
  );

  it("offers no place to pick when something else decides where the chat goes", async () => {
    renderHome(null, { canSelectCreateTeam: false });

    const composer = await screen.findByRole("textbox", { name: "Message" });
    expect(screen.queryByRole("button", { name: TEAM_CHIP })).toBeNull();
    expect(ownerLine(composer)).toBe(
      "Only you see this chat. Workflows Otto makes belong to all of Acme: anyone here can run and change them.",
    );
    expect(composer.getAttribute("placeholder")).toBe(
      "What should we work on?",
    );
  });

  it("holds the chip's place while the teams load", async () => {
    renderHome(null, { canSelectCreateTeam: false, isTeamContextReady: false });

    expect(
      await screen.findByRole("status", { name: "Loading teams" }),
    ).toBeDefined();
    expect(screen.queryByRole("button", { name: TEAM_CHIP })).toBeNull();
  });

  it("changes nothing in a personal account", async () => {
    openOrganization(true);
    renderHome(null, { canSelectCreateTeam: false });

    const composer = await screen.findByRole("textbox", { name: "Message" });
    expect(screen.queryByRole("button", { name: TEAM_CHIP })).toBeNull();
    expect(ownerLine(composer)).toBeNull();
    expect(screen.queryByText(/Only you see/)).toBeNull();
    const tail = screen.getByText(", and it will find what to automate.");
    expect(tail.className).toBe("");
    expect(composer.getAttribute("placeholder")).toMatch(/What's your role/);
  });
});
