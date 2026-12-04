import {
  getGetV2GetLibraryAgentByGraphIdMockHandler,
  getPostV2ForkLibraryAgentMockHandler,
} from "@/app/api/__generated__/endpoints/library/library.msw";
import type { LibraryAgent } from "@/app/api/__generated__/models/libraryAgent";
import {
  CreateSurface,
  setLastUsedTeam,
} from "@/components/contextual/TeamPicker/helpers";
import { server } from "@/mocks/mock-server";
import { TEAM_HEADER_NAME } from "@/services/org-team/headers";
import { useOrgTeamStore } from "@/services/org-team/store";
import {
  fireEvent,
  render,
  screen,
  waitFor,
} from "@/tests/integrations/test-utils";
import { NuqsTestingAdapter } from "nuqs/adapters/testing";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { ReadOnlyBanner } from "../ReadOnlyBanner";

vi.mock("@/lib/supabase/hooks/useSupabase", () => ({
  useSupabase: () => ({ user: { id: "user-owner" } }),
}));

const TEAM = {
  id: "team-a",
  name: "Growth",
  slug: "growth",
  isDefault: false,
  joinPolicy: "closed",
  orgId: "org-1",
};

const LIB_AGENT = {
  id: "lib-1",
  graph_id: "graph-1",
  name: "My Agent",
} as LibraryAgent;

function renderBanner() {
  return render(
    <NuqsTestingAdapter searchParams={{ flowID: "graph-1" }}>
      <ReadOnlyBanner />
    </NuqsTestingAdapter>,
  );
}

beforeEach(() => {
  window.localStorage.clear();
  useOrgTeamStore.setState({
    activeOrgID: "org-1",
    activeTeamID: null,
    orgs: [],
    teams: [TEAM],
    isLoaded: true,
  });
  server.use(getGetV2GetLibraryAgentByGraphIdMockHandler(() => LIB_AGENT));
});

afterEach(() => vi.unstubAllEnvs());

describe("ReadOnlyBanner duplicate into team", () => {
  it("offers no team to duplicate into while teams are hidden, even with rollout on", async () => {
    vi.stubEnv("NEXT_PUBLIC_FORCE_FLAG_SHOW_ORG_SETTINGS", "true");

    renderBanner();

    const duplicateBtn = await screen.findByRole("button", {
      name: /Duplicate/,
    });
    await waitFor(() =>
      expect(duplicateBtn.hasAttribute("disabled")).toBe(false),
    );
    expect(
      screen.queryByRole("combobox", { name: "Duplicate into team" }),
    ).toBeNull();
  });

  it("forks without a team header when Organization is kept", async () => {
    vi.stubEnv("NEXT_PUBLIC_FORCE_FLAG_SHOW_ORG_SETTINGS", "true");
    let sentTeamHeader: string | null = "unset";
    const forkSpy = vi.fn();
    server.use(
      getPostV2ForkLibraryAgentMockHandler((info) => {
        forkSpy();
        sentTeamHeader = info.request.headers.get(TEAM_HEADER_NAME);
        return { ...LIB_AGENT, id: "lib-2", graph_id: "graph-2" };
      }),
    );

    renderBanner();

    const duplicateBtn = await screen.findByRole("button", {
      name: /Duplicate/,
    });
    await waitFor(() =>
      expect(duplicateBtn.hasAttribute("disabled")).toBe(false),
    );
    fireEvent.click(duplicateBtn);

    await waitFor(() => expect(forkSpy).toHaveBeenCalledTimes(1));
    expect(sentTeamHeader).toBeNull();
  });

  it("keeps personal duplication available and ignores a saved team with rollout off", async () => {
    vi.stubEnv("NEXT_PUBLIC_FORCE_FLAG_SHOW_ORG_SETTINGS", "false");
    const personalTeam = {
      ...TEAM,
      id: "team-personal",
      name: "Personal",
      isDefault: true,
    };
    useOrgTeamStore.setState({
      activeTeamID: TEAM.id,
      teams: [personalTeam, TEAM],
    });
    setLastUsedTeam("org-1", CreateSurface.BuilderDuplicate, TEAM.id);
    let sentTeamHeader: string | null = null;
    const forkSpy = vi.fn();
    server.use(
      getPostV2ForkLibraryAgentMockHandler((info) => {
        forkSpy();
        sentTeamHeader = info.request.headers.get(TEAM_HEADER_NAME);
        return { ...LIB_AGENT, id: "lib-2", graph_id: "graph-2" };
      }),
    );

    renderBanner();

    const duplicateBtn = await screen.findByRole("button", {
      name: /Duplicate/,
    });
    await waitFor(() =>
      expect(duplicateBtn.hasAttribute("disabled")).toBe(false),
    );
    expect(
      screen.queryByRole("combobox", { name: "Duplicate into team" }),
    ).toBeNull();
    fireEvent.click(duplicateBtn);

    await waitFor(() => expect(forkSpy).toHaveBeenCalledTimes(1));
    expect(sentTeamHeader).toBe(personalTeam.id);
  });
});
