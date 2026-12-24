import { fireEvent, render, screen } from "@/tests/integrations/test-utils";
import { SidebarProvider } from "@/components/molecules/Sidebar/Sidebar";
import { beforeEach, describe, expect, it, vi } from "vitest";

import { RecentChatItem } from "../RecentChatItem";

interface Session {
  id: string;
  title?: string | null;
  source_platform?: string | null;
  is_processing?: boolean | null;
  is_pinned?: boolean | null;
  is_multiplayer?: boolean | null;
  updated_at: string;
}

const baseSession: Session = {
  id: "s1",
  title: "My chat",
  updated_at: "2026-06-30T00:00:00Z",
};

function makeProps(
  overrides: Partial<React.ComponentProps<typeof RecentChatItem>> = {},
) {
  return {
    session: baseSession,
    isActive: false,
    isEditing: false,
    editingTitle: "",
    onEditingTitleChange: vi.fn(),
    onSubmitRename: vi.fn(),
    onCancelRename: vi.fn(),
    isExporting: false,
    isDeleting: false,
    chatPinningEnabled: false,
    onPin: vi.fn(),
    onRename: vi.fn(),
    onExport: vi.fn(),
    onShare: vi.fn(),
    isLearningEnabled: false,
    onExcludeFromLearning: vi.fn(),
    onDelete: vi.fn(),
    ...overrides,
  };
}

function renderItem(props: React.ComponentProps<typeof RecentChatItem>) {
  return render(
    <SidebarProvider>
      <RecentChatItem {...props} />
    </SidebarProvider>,
  );
}

function openActions() {
  fireEvent.pointerDown(screen.getByRole("button", { name: /chat actions/i }), {
    button: 0,
  });
}

describe("RecentChatItem — display", () => {
  it("links to the session and shows its title", () => {
    renderItem(makeProps());
    const link = screen.getByRole("link", { name: /my chat/i });
    expect(link.getAttribute("href")).toBe(
      "/home?sessionId=s1&organizationId=__personal__&teamId=__org_home__",
    );
  });

  it("falls back to 'Untitled chat' when the title is empty", () => {
    renderItem(makeProps({ session: { ...baseSession, title: null } }));
    expect(screen.getByText("Untitled chat")).toBeDefined();
  });

  it("shows a platform logo for external-origin chats", () => {
    renderItem(
      makeProps({
        session: { ...baseSession, source_platform: "discord" },
      }),
    );
    expect(screen.getByAltText("Discord")).toBeDefined();
  });

  it("marks a chat other people are in, and only that one", () => {
    const { unmount } = renderItem(
      makeProps({ session: { ...baseSession, is_multiplayer: true } }),
    );
    expect(
      screen.getByRole("img", { name: "Shared with other people" }),
    ).toBeDefined();
    unmount();

    renderItem(makeProps());
    expect(
      screen.queryByRole("img", { name: "Shared with other people" }),
    ).toBeNull();
  });
});

describe("RecentChatItem — editing mode", () => {
  it("renders an input and submits on Enter", () => {
    const onSubmitRename = vi.fn();
    renderItem(
      makeProps({ isEditing: true, editingTitle: "New title", onSubmitRename }),
    );

    const input = screen.getByLabelText("Rename chat");
    fireEvent.keyDown(input, { key: "Enter" });
    expect(onSubmitRename).toHaveBeenCalledWith("s1");
  });

  it("ignores Enter while an IME is still composing", () => {
    const onSubmitRename = vi.fn();
    renderItem(
      makeProps({ isEditing: true, editingTitle: "新しい", onSubmitRename }),
    );

    fireEvent.keyDown(screen.getByLabelText("Rename chat"), {
      key: "Enter",
      isComposing: true,
    });

    expect(onSubmitRename).not.toHaveBeenCalled();
  });

  it("cancels on Escape", () => {
    const onCancelRename = vi.fn();
    renderItem(makeProps({ isEditing: true, onCancelRename }));

    fireEvent.keyDown(screen.getByLabelText("Rename chat"), { key: "Escape" });
    expect(onCancelRename).toHaveBeenCalled();
  });

  it("submits on blur when no key already resolved the edit", () => {
    const onSubmitRename = vi.fn();
    renderItem(makeProps({ isEditing: true, onSubmitRename }));

    fireEvent.blur(screen.getByLabelText("Rename chat"));
    expect(onSubmitRename).toHaveBeenCalledWith("s1");
  });

  it("forwards typed input via onEditingTitleChange", () => {
    const onEditingTitleChange = vi.fn();
    renderItem(makeProps({ isEditing: true, onEditingTitleChange }));

    fireEvent.change(screen.getByLabelText("Rename chat"), {
      target: { value: "abc" },
    });
    expect(onEditingTitleChange).toHaveBeenCalledWith("abc");
  });
});

describe("RecentChatItem — actions menu", () => {
  beforeEach(() => {
    vi.clearAllMocks();
  });

  it("invokes onRename when Rename is chosen", async () => {
    const onRename = vi.fn();
    renderItem(makeProps({ onRename }));

    openActions();
    fireEvent.click(await screen.findByRole("menuitem", { name: /rename/i }));
    expect(onRename).toHaveBeenCalledWith("s1", "My chat");
  });

  it("invokes onExport when Export chat is chosen", async () => {
    const onExport = vi.fn();
    renderItem(makeProps({ onExport }));

    openActions();
    fireEvent.click(
      await screen.findByRole("menuitem", { name: /export chat/i }),
    );
    expect(onExport).toHaveBeenCalledWith("s1", "My chat");
  });

  it("invokes onDelete when Delete chat is chosen", async () => {
    const onDelete = vi.fn();
    renderItem(makeProps({ onDelete }));

    openActions();
    fireEvent.click(
      await screen.findByRole("menuitem", { name: /delete chat/i }),
    );
    expect(onDelete).toHaveBeenCalledWith(baseSession);
  });

  it("offers chat sharing without a feature flag", async () => {
    const onShare = vi.fn();
    renderItem(makeProps({ onShare }));

    openActions();
    fireEvent.click(
      await screen.findByRole("menuitem", { name: /share chat/i }),
    );
    expect(onShare).toHaveBeenCalledWith(baseSession);
  });

  it("offers Exclude from learning only while skill learning is on", async () => {
    const onExcludeFromLearning = vi.fn();
    renderItem(makeProps({ isLearningEnabled: true, onExcludeFromLearning }));

    openActions();
    fireEvent.click(
      await screen.findByRole("menuitem", { name: /exclude from learning/i }),
    );
    expect(onExcludeFromLearning).toHaveBeenCalledWith("s1");
  });

  it("hides Exclude from learning while skill learning is off", async () => {
    renderItem(makeProps());

    openActions();
    await screen.findByRole("menuitem", { name: /rename/i });
    expect(
      screen.queryByRole("menuitem", { name: /exclude from learning/i }),
    ).toBeNull();
  });

  it("shows an exporting label while an export is in flight", async () => {
    renderItem(makeProps({ isExporting: true }));

    openActions();
    expect(await screen.findByText(/exporting/i)).toBeDefined();
  });
});

describe("RecentChatItem — pinning", () => {
  beforeEach(() => {
    vi.clearAllMocks();
  });

  it("hides the pin action when pinning is disabled", async () => {
    renderItem(makeProps({ chatPinningEnabled: false }));

    openActions();
    await screen.findByRole("menuitem", { name: /rename/i });
    expect(screen.queryByRole("menuitem", { name: /pin chat/i })).toBeNull();
  });

  it("offers Pin chat for an unpinned session and reports it as not yet pinned", async () => {
    const onPin = vi.fn();
    renderItem(makeProps({ chatPinningEnabled: true, onPin }));

    openActions();
    fireEvent.click(await screen.findByRole("menuitem", { name: "Pin chat" }));
    expect(onPin).toHaveBeenCalledWith("s1", false);
  });

  it("offers Unpin chat for a pinned session and reports it as currently pinned", async () => {
    const onPin = vi.fn();
    renderItem(
      makeProps({
        chatPinningEnabled: true,
        onPin,
        session: { ...baseSession, is_pinned: true },
      }),
    );

    openActions();
    fireEvent.click(
      await screen.findByRole("menuitem", { name: "Unpin chat" }),
    );
    expect(onPin).toHaveBeenCalledWith("s1", true);
  });
});

describe("a chat's title in the sidebar", () => {
  it("fades out at the edge instead of ending in an ellipsis", () => {
    renderItem(makeProps());

    const title = screen
      .getByText("My chat")
      .closest("[data-slot=overflow-text]");

    expect(title?.className).toContain("mask-r-from");
    expect(title?.className).not.toContain("text-ellipsis");
  });

  it("shows the full title and the day it was created when the row takes focus", async () => {
    renderItem(
      makeProps({
        session: {
          ...baseSession,
          title: "Plan the launch",
          created_at: "2026-06-30T12:00:00Z",
        },
      }),
    );

    fireEvent.focus(screen.getByRole("link", { name: "Plan the launch" }));

    const card = await screen.findByRole("tooltip");
    expect(card.textContent).toContain("Plan the launch");
    // Formatted as the row formats it, whatever the runner's locale.
    expect(card.textContent).toContain(
      new Date("2026-06-30T12:00:00Z").toLocaleDateString(undefined, {
        month: "short",
        day: "numeric",
      }),
    );
  });
});
