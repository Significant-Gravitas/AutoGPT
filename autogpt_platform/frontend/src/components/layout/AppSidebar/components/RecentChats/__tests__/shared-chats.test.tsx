import { SidebarProvider } from "@/components/molecules/Sidebar/Sidebar";
import { server } from "@/mocks/mock-server";
import { Key, storage } from "@/services/storage/local-storage";
import { render, screen, within } from "@/tests/integrations/test-utils";
import { afterEach, beforeEach, describe, expect, it } from "vitest";

import { RecentChats } from "../RecentChats";
import { type SidebarChat, sidebarBackend } from "./sidebarBackend";

// A shared chat sits with the person's other chats in Otto's group, in time
// order, with the people icon. The names under its title need the session
// list to carry who is in it, which it doesn't yet; until then the row is the
// title and the icon.

const SHARED = "Shared with other people";

function serve(chats: SidebarChat[]) {
  server.use(...sidebarBackend(() => chats));
}

function chatRow(title: string) {
  const link = screen
    .getAllByRole("link")
    .find((candidate) => candidate.textContent?.startsWith(title));
  if (!link) throw new Error(`no row for ${title}`);
  return link;
}

beforeEach(() => {
  storage.clean(Key.RECENT_CHATS_COLLAPSED_GROUPS);
});

afterEach(() => {
  server.resetHandlers();
});

describe("RecentChats — shared chats", () => {
  it("lists a shared chat in Otto's group by time, marked with the people icon alone", async () => {
    serve([
      { id: "c1", title: "Weekly numbers" },
      { id: "c2", title: "Launch plan", is_multiplayer: true },
      { id: "c3", title: "Draft reply" },
    ]);
    render(
      <SidebarProvider>
        <RecentChats />
      </SidebarProvider>,
    );

    await screen.findByText("Launch plan");
    const titles = screen
      .getAllByRole("link")
      .map((link) => link.textContent ?? "")
      .filter((text) =>
        ["Weekly numbers", "Launch plan", "Draft reply"].some((title) =>
          text.startsWith(title),
        ),
      );
    expect(titles).toEqual(["Weekly numbers", "Launch plan", "Draft reply"]);

    const shared = chatRow("Launch plan");
    expect(within(shared).getByRole("img", { name: SHARED })).toBeDefined();
    expect(shared.textContent).toBe("Launch plan");
    for (const title of ["Weekly numbers", "Draft reply"]) {
      expect(
        within(chatRow(title)).queryByRole("img", { name: SHARED }),
      ).toBeNull();
    }
  });
});
