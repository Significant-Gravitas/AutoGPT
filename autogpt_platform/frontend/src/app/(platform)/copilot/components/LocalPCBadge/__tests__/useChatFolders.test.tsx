import { ApiError } from "@/lib/autogpt-server-api/helpers";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { act, renderHook } from "@testing-library/react";
import type { ReactNode } from "react";
import { beforeEach, describe, expect, test, vi } from "vitest";
import { CopilotTenantScopeProvider } from "../../../CopilotTenantScopeContext";
import { useChatFolders } from "../useChatFolders";

const { toast, postAdd } = vi.hoisted(() => ({
  toast: vi.fn(),
  postAdd: vi.fn(),
}));

vi.mock("@/components/molecules/Toast/use-toast", () => ({ toast }));
vi.mock("@/app/api/__generated__/endpoints/chat/chat", () => ({
  getGetV2GetSessionQueryKey: (id: string) => ["session", id],
  deleteV2RemoveLocalFolder: vi.fn(),
  postV2AddLocalFolder: postAdd,
}));
vi.mock("@/app/api/__generated__/endpoints/copilot/copilot", () => ({
  getGetExperimentalListLocalExecutorsQueryKey: () => ["computers"],
  useGetExperimentalListLocalExecutors: () => ({
    data: undefined,
    isLoading: false,
    isError: false,
    isFetching: false,
    refetch: vi.fn(),
  }),
}));

const machine = { machine_id: "m1", connection_id: "c1" } as never;
const directory = { directory_ref: "ref", path: "/work" } as never;

function wrapper({ children }: { children: ReactNode }) {
  return (
    <QueryClientProvider client={new QueryClient()}>
      {children}
    </QueryClientProvider>
  );
}

describe("useChatFolders refusals", () => {
  beforeEach(() => {
    toast.mockClear();
    postAdd.mockReset();
  });

  async function add() {
    const { result } = renderHook(
      () => useChatFolders({ sessionID: "s1", machineID: "m1" }),
      { wrapper },
    );
    await act(async () => {
      await result.current.addFolder(machine, "browse", directory);
    });
  }

  test("shows the server's reason when it refuses the folder", async () => {
    postAdd.mockRejectedValue(
      new ApiError("Another chat is using that folder", 409, {}),
    );

    await add();

    expect(toast).toHaveBeenCalledWith(
      expect.objectContaining({
        description: "Another chat is using that folder",
      }),
    );
  });

  test("says why a folder on another computer is refused, and asks no server", async () => {
    const { result } = renderHook(
      () => useChatFolders({ sessionID: "s1", machineID: "another" }),
      { wrapper },
    );
    act(() => result.current.setPickerOpen(true));
    await act(async () => {
      await result.current.addFolder(machine, "browse", directory);
    });

    expect(postAdd).not.toHaveBeenCalled();
    expect(result.current.isPickerOpen).toBe(false);
    expect(toast).toHaveBeenCalledWith(
      expect.objectContaining({
        title: "Could not add the folder",
        description: expect.stringContaining("on another computer"),
      }),
    );
  });

  test("keeps the connection advice for a transport failure", async () => {
    postAdd.mockRejectedValue(new TypeError("Failed to fetch"));

    await add();

    expect(toast).toHaveBeenCalledWith(
      expect.objectContaining({
        description: "Check that your computer is connected and try again.",
      }),
    );
  });

  test("sends the chat's own tenant scope, not the nav's", async () => {
    postAdd.mockResolvedValue({ status: 200, data: {} });
    const scoped = ({ children }: { children: ReactNode }) =>
      wrapper({
        children: (
          <CopilotTenantScopeProvider organizationId="org-b" teamId="team-b">
            {children}
          </CopilotTenantScopeProvider>
        ),
      });
    const { result } = renderHook(
      () => useChatFolders({ sessionID: "s1", machineID: "m1" }),
      { wrapper: scoped },
    );

    await act(async () => {
      await result.current.addFolder(machine, "browse", directory);
    });

    const init = postAdd.mock.calls[0][2] as {
      headers: Record<string, string>;
    };
    expect(Object.values(init.headers)).toEqual(
      expect.arrayContaining(["org-b", "team-b"]),
    );
  });
});
