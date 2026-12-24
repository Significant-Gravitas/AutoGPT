import userEvent from "@testing-library/user-event";
import { NuqsTestingAdapter, type UrlUpdateEvent } from "nuqs/adapters/testing";
import { afterEach, beforeEach, expect, it, vi } from "vitest";

import {
  getGetV2ListLibraryFoldersMockHandler,
  getGetV2ListLibraryFoldersResponseMock,
} from "@/app/api/__generated__/endpoints/folders/folders.msw";
import {
  getGetV2ListFavoriteLibraryAgentsMockHandler,
  getGetV2ListLibraryAgentsMockHandler,
} from "@/app/api/__generated__/endpoints/library/library.msw";
import type { LibraryFolder } from "@/app/api/__generated__/models/libraryFolder";
import { server } from "@/mocks/mock-server";
import { useOrgTeamStore } from "@/services/org-team/store";
import { act, render, screen, waitFor } from "@/tests/integrations/test-utils";

import LibraryPage from "../page";

const PAGE = { total_items: 0, total_pages: 1, current_page: 1, page_size: 20 };
const FOLDER: LibraryFolder = {
  id: "f-q3",
  user_id: "test-user",
  organization_id: "personal-1",
  team_id: null,
  name: "Q3 reports",
  agent_count: 0,
  subfolder_count: 0,
  color: null,
  icon: null,
  parent_id: null,
  created_at: new Date(),
  updated_at: new Date(),
};

beforeEach(() => {
  vi.stubEnv("NEXT_PUBLIC_FORCE_FLAG_SHOW_ORG_SETTINGS", "true");
  useOrgTeamStore.setState({
    ...useOrgTeamStore.getInitialState(),
    activeOrgID: "personal-1",
    isLoaded: true,
  });
  server.use(
    getGetV2ListLibraryAgentsMockHandler({ agents: [], pagination: PAGE }),
    getGetV2ListFavoriteLibraryAgentsMockHandler({
      agents: [],
      pagination: PAGE,
    }),
    getGetV2ListLibraryFoldersMockHandler({
      ...getGetV2ListLibraryFoldersResponseMock(),
      folders: [FOLDER],
    }),
  );
});

afterEach(() => {
  vi.unstubAllEnvs();
  useOrgTeamStore.setState(useOrgTeamStore.getInitialState());
});

// The Library is rebuilt by a switch. Right after it opened, the router may not
// have caught up with the address yet, so the rebuilt page reads one with no
// sort, whatever it says: the adapter without memory stands in for that.
it("never writes its default sort to the URL, as it opens or as a switch rebuilds it", async () => {
  const onUrlUpdate = vi.fn<(event: UrlUpdateEvent) => void>();
  function Library() {
    const switchCount = useOrgTeamStore((state) => state.switchCount);
    return <LibraryPage key={switchCount} />;
  }
  render(
    <NuqsTestingAdapter onUrlUpdate={onUrlUpdate}>
      <Library />
    </NuqsTestingAdapter>,
  );
  act(() => useOrgTeamStore.getState().setActiveOrg("acme", "/library"));

  await screen.findByTestId("sort-by-dropdown");
  await new Promise((resolve) => setTimeout(resolve, 300));
  expect(onUrlUpdate).not.toHaveBeenCalled();
});

// Any write to the URL cancels a navigation still on its way, so it would
// leave the person on the Library.
it("leaves the URL alone while a switch from an open folder is on its way Home", async () => {
  const onUrlUpdate = vi.fn<(event: UrlUpdateEvent) => void>();
  render(
    <NuqsTestingAdapter
      searchParams="?sort=updatedAt"
      onUrlUpdate={onUrlUpdate}
      hasMemory
    >
      <LibraryPage />
    </NuqsTestingAdapter>,
  );
  await userEvent.click(await screen.findByTestId("library-folder"));
  await waitFor(() => expect(onUrlUpdate).toHaveBeenCalledTimes(1));

  act(() => useOrgTeamStore.getState().setActiveOrg("acme", "/library"));
  await new Promise((resolve) => setTimeout(resolve, 100));
  expect(onUrlUpdate).toHaveBeenCalledTimes(1);

  // Still here with the switch over: the folder isn't in this organization.
  act(() => useOrgTeamStore.getState().arriveAt("/elsewhere"));
  await waitFor(() =>
    expect(onUrlUpdate.mock.calls.at(-1)?.[0].searchParams.has("folder")).toBe(
      false,
    ),
  );
});
