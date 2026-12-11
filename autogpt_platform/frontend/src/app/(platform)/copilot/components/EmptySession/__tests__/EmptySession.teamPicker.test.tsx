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
  ChatInput: () => <div data-testid="chat-input" />,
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

describe("EmptySession team picker", () => {
  beforeEach(() => {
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
          memberCount: 3,
        },
      ],
      teams: [
        {
          id: "team-a",
          name: "Growth",
          slug: "growth",
          isDefault: false,
          joinPolicy: "OPEN",
          orgId: "org-1",
        },
      ],
      isLoaded: true,
    });
  });

  it("labels the new chat's team choice Team", async () => {
    render(
      <NuqsTestingAdapter>
        <EmptySession
          createTeamId={null}
          onCreateTeamChange={vi.fn()}
          isTeamContextReady
          canSelectCreateTeam
          isCreatingSession={false}
          onCreateSession={vi.fn()}
          onSend={vi.fn()}
        />
      </NuqsTestingAdapter>,
    );

    expect(await screen.findByRole("combobox", { name: "Team" })).toBeDefined();
  });

  it("offers no team when something else decides where the chat goes", async () => {
    render(
      <NuqsTestingAdapter>
        <EmptySession
          createTeamId={null}
          onCreateTeamChange={vi.fn()}
          isTeamContextReady
          canSelectCreateTeam={false}
          isCreatingSession={false}
          onCreateSession={vi.fn()}
          onSend={vi.fn()}
        />
      </NuqsTestingAdapter>,
    );

    // The picker renders with the composer, once the greeting check is done.
    expect(await screen.findByTestId("chat-input")).toBeDefined();
    expect(screen.queryByRole("combobox", { name: "Team" })).toBeNull();
  });
});
