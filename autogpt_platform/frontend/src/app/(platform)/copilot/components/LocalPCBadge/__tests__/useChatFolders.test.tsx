import { ApiError } from "@/lib/autogpt-server-api/helpers";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { act, renderHook } from "@testing-library/react";
import type { ReactNode } from "react";
import { beforeEach, describe, expect, test, vi } from "vitest";
import { useChatFolders } from "../useChatFolders";

const { toast, postAdd, deleteV2RemoveLocalFolder } = vi.hoisted(() => ({
  toast: vi.fn(),
  postAdd: vi.fn(),
  deleteV2RemoveLocalFolder: vi.fn(),
}));

vi.mock("@/components/molecules/Toast/use-toast", () => ({ toast }));
vi.mock("@/app/api/__generated__/endpoints/chat/chat", () => ({
  getGetV2GetSessionQueryKey: (id: string) => ["session", id],
  deleteV2RemoveLocalFolder,
  postV2AddLocalFolder: postAdd,
}));
vi.mock("@/app/api/__generated__/endpoints/copilot/copilot", () => ({
  useGetExperimentalListLocalExecutors: () => ({
    data: undefined,
    isLoading: false,
    isError: false,
    isFetching: false,
    refetch: vi.fn(),
  }),
}));
vi.mock("../../../CopilotTenantScopeContext", () => ({
  useCopilotTenantScope: () => ({
    organizationId: "chat-org",
    teamId: "chat-team",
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

  test("keeps the connection advice for a transport failure", async () => {
    postAdd.mockRejectedValue(new TypeError("Failed to fetch"));

    await add();

    expect(toast).toHaveBeenCalledWith(
      expect.objectContaining({
        description: "Check that your computer is connected and try again.",
      }),
    );
  });
});

describe("useChatFolders removal", () => {
  beforeEach(() => {
    toast.mockClear();
    deleteV2RemoveLocalFolder.mockReset();
  });

  function sessionClient(root: string | null) {
    const client = new QueryClient();
    client.setQueryData(
      ["session", "s1", { organizationId: "org-1", teamId: "team-1" }],
      {
        status: 200,
        data: {
          metadata: {
            execution_target: {
              folders:
                root === null ? [] : [{ folder_id: "f1", allowed_root: root }],
            },
          },
        },
      },
    );
    vi.spyOn(client, "refetchQueries").mockResolvedValue();
    return client;
  }

  test("sends the path the person saw and refuses a replaced folder", async () => {
    const client = sessionClient("/work/new");
    const { result } = renderHook(
      () => useChatFolders({ sessionID: "s1", machineID: "m1" }),
      {
        wrapper: ({ children }: { children: ReactNode }) => (
          <QueryClientProvider client={client}>{children}</QueryClientProvider>
        ),
      },
    );

    await act(async () => {
      await result.current.removeFolder("f1", "/work/old");
    });

    expect(deleteV2RemoveLocalFolder).not.toHaveBeenCalled();
    expect(toast).toHaveBeenCalledWith(
      expect.objectContaining({ title: "The folders changed" }),
    );
  });

  test("does not remove when the chat cannot be checked", async () => {
    const client = new QueryClient();
    vi.spyOn(client, "refetchQueries").mockRejectedValue(new Error("offline"));
    const { result } = renderHook(
      () => useChatFolders({ sessionID: "s1", machineID: "m1" }),
      {
        wrapper: ({ children }: { children: ReactNode }) => (
          <QueryClientProvider client={client}>{children}</QueryClientProvider>
        ),
      },
    );

    await act(async () => {
      await result.current.removeFolder("f1", "/work/two");
    });

    expect(deleteV2RemoveLocalFolder).not.toHaveBeenCalled();
    expect(toast).toHaveBeenCalledWith(
      expect.objectContaining({ title: "Could not check the folders" }),
    );
  });

  test("removes the folder whose path still matches", async () => {
    deleteV2RemoveLocalFolder.mockResolvedValue({ status: 200, data: {} });
    const client = sessionClient("/work/two");
    const { result } = renderHook(
      () => useChatFolders({ sessionID: "s1", machineID: "m1" }),
      {
        wrapper: ({ children }: { children: ReactNode }) => (
          <QueryClientProvider client={client}>{children}</QueryClientProvider>
        ),
      },
    );

    await act(async () => {
      await result.current.removeFolder("f1", "/work/two");
    });

    expect(deleteV2RemoveLocalFolder).toHaveBeenCalledWith(
      "s1",
      "f1",
      { expected_root: "/work/two" },
      {
        headers: {
          "X-Org-Id": "chat-org",
          "X-Team-Id": "chat-team",
        },
      },
    );
  });
});

describe("useChatFolders tenant scope", () => {
  beforeEach(() => {
    postAdd.mockReset();
    postAdd.mockResolvedValue({ status: 200, data: {} });
  });

  test("adds a folder with the displayed chat's tenant headers", async () => {
    const { result } = renderHook(
      () => useChatFolders({ sessionID: "s1", machineID: "m1" }),
      { wrapper },
    );

    await act(async () => {
      await result.current.addFolder(machine, "browse", directory);
    });

    expect(postAdd).toHaveBeenCalledWith(
      "s1",
      {
        expected_connection_id: "c1",
        browse_id: "browse",
        directory_ref: "ref",
      },
      {
        headers: {
          "X-Org-Id": "chat-org",
          "X-Team-Id": "chat-team",
        },
      },
    );
  });
});
