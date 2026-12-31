import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { renderHook } from "@testing-library/react";
import type { ReactNode } from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

let mockUser: { id: string } | null = null;
let mockIsUserLoading = false;
vi.mock("@/lib/auth/hooks/useAuth", () => ({
  useAuth: () => ({ user: mockUser, isUserLoading: mockIsUserLoading }),
}));

vi.mock("nuqs", () => ({
  parseAsString: {},
  parseAsInteger: {},
  useQueryStates: vi.fn(() => [
    { flowID: "graph-1", flowVersion: null },
    vi.fn(),
  ]),
}));

let mockGraph:
  | {
      id: string;
      user_id: string | null;
      owner_type?: "USER" | "TEAM" | "ORG";
      organization_id?: string | null;
    }
  | undefined;
let mockIsGraphError = false;
vi.mock("@/app/api/__generated__/endpoints/graphs/graphs", () => ({
  getGetV1GetSpecificGraphQueryKey: vi.fn(() => ["specific-graph"]),
  useGetV1GetSpecificGraph: vi.fn(() => ({
    data: mockGraph,
    isError: mockIsGraphError,
  })),
}));

import { useIsReadOnlyGraph } from "../hooks/useIsReadOnlyGraph";

function wrapper({ children }: { children: ReactNode }) {
  return (
    <QueryClientProvider client={new QueryClient()}>
      {children}
    </QueryClientProvider>
  );
}

describe("useIsReadOnlyGraph", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    mockUser = { id: "user-1" };
    mockIsUserLoading = false;
    mockGraph = { id: "graph-1", user_id: "user-1" };
    mockIsGraphError = false;
  });

  afterEach(() => {
    vi.restoreAllMocks();
  });

  it("is not read-only when the current user owns the graph", () => {
    mockGraph = { id: "graph-1", user_id: "user-1" };

    const { result } = renderHook(() => useIsReadOnlyGraph(), { wrapper });

    expect(result.current.isReadOnly).toBe(false);
  });

  it("is read-only when the graph is owned by a different user", () => {
    mockGraph = { id: "graph-1", user_id: "other-user" };

    const { result } = renderHook(() => useIsReadOnlyGraph(), { wrapper });

    expect(result.current.isReadOnly).toBe(true);
  });

  it("is not read-only while the graph is still loading", () => {
    mockGraph = undefined;

    const { result } = renderHook(() => useIsReadOnlyGraph(), { wrapper });

    expect(result.current.isReadOnly).toBe(false);
  });

  it("is not read-only while auth is still resolving", () => {
    mockUser = null;
    mockIsUserLoading = true;
    mockGraph = { id: "graph-1", user_id: "other-user" };

    const { result } = renderHook(() => useIsReadOnlyGraph(), { wrapper });

    expect(result.current.isReadOnly).toBe(false);
  });

  it("is read-only for a logged-out viewer once auth resolves", () => {
    mockUser = null;
    mockIsUserLoading = false;
    mockGraph = { id: "graph-1", user_id: "other-user" };

    const { result } = renderHook(() => useIsReadOnlyGraph(), { wrapper });

    expect(result.current.isReadOnly).toBe(true);
  });

  it("is read-only when the graph fetch fails for a requested flowID", () => {
    mockGraph = undefined;
    mockIsGraphError = true;

    const { result } = renderHook(() => useIsReadOnlyGraph(), { wrapper });

    expect(result.current.isReadOnly).toBe(true);
  });

  it("stays editable for the owner when fetching a loaded graph again fails", () => {
    mockGraph = { id: "graph-1", user_id: "user-1" };
    mockIsGraphError = true;

    const { result } = renderHook(() => useIsReadOnlyGraph(), { wrapper });

    expect(result.current.isReadOnly).toBe(false);
  });

  it("is not read-only for a member reading their team's workflow whole", () => {
    mockGraph = {
      id: "graph-1",
      user_id: null,
      owner_type: "TEAM",
      organization_id: "org-1",
    };

    const { result } = renderHook(() => useIsReadOnlyGraph(), { wrapper });

    expect(result.current.isReadOnly).toBe(false);
  });

  it("is read-only for a stripped copy of a team's workflow", () => {
    mockGraph = {
      id: "graph-1",
      user_id: "",
      owner_type: "TEAM",
      organization_id: null,
    };

    const { result } = renderHook(() => useIsReadOnlyGraph(), { wrapper });

    expect(result.current.isReadOnly).toBe(true);
  });

  it("stays read-only for another user when fetching the graph again fails", () => {
    mockGraph = { id: "graph-1", user_id: "other-user" };
    mockIsGraphError = true;

    const { result } = renderHook(() => useIsReadOnlyGraph(), { wrapper });

    expect(result.current.isReadOnly).toBe(true);
  });
});
