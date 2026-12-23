import { useAuthStore } from "@/lib/auth/hooks/useAuthStore";
import type { User } from "@/lib/auth/types";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { act, renderHook } from "@testing-library/react";
import type { ReactNode } from "react";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { EMPTY_DRAFT, loadDraft, saveDraft } from "../helpers";
import { useRaiseSubmission } from "../useRaiseSubmission";

const { createExpert, push } = vi.hoisted(() => ({
  createExpert: vi.fn(),
  push: vi.fn(),
}));

vi.mock("@/services/experts/scoped-mutations", async (importOriginal) => ({
  ...(await importOriginal<
    typeof import("@/services/experts/scoped-mutations")
  >()),
  useCreateRaisedExpert: () => ({
    mutateAsync: createExpert,
    isPending: false,
  }),
}));
vi.mock("next/navigation", async (importOriginal) => ({
  ...(await importOriginal<typeof import("next/navigation")>()),
  useRouter: () => ({ push }),
}));

const owner = { id: "owner", role: "user" } as User;
const draft = { ...EMPTY_DRAFT, name: "My draft" };
const kit = { weeklyBudget: null, attachments: [] };

beforeEach(() => {
  vi.resetAllMocks();
  useAuthStore.setState({ user: owner });
  saveDraft(owner.id, draft);
});

afterEach(() => {
  window.sessionStorage.clear();
  useAuthStore.setState(useAuthStore.getInitialState(), true);
});

function renderSubmission() {
  const client = new QueryClient();
  function Wrapper({ children }: { children: ReactNode }) {
    return (
      <QueryClientProvider client={client}>{children}</QueryClientProvider>
    );
  }
  return renderHook(() => useRaiseSubmission(owner.id), { wrapper: Wrapper });
}

it("completes the submission when the same account's role changes", async () => {
  createExpert.mockImplementation(async () => {
    useAuthStore.setState(({ sessionEpoch }) => ({
      sessionEpoch: sessionEpoch + 1,
      user: { ...owner, role: "admin" },
    }));
    return {
      data: {
        expert: {
          id: "new-expert",
          organization_id: "org-1",
          team_id: "team-1",
        },
        failed_attachments: [],
      },
    };
  });
  const { result } = renderSubmission();

  await act(() => result.current.finish(draft, kit));

  expect(push).toHaveBeenCalledWith(
    "/copilot?expertId=new-expert&organizationId=org-1&teamId=team-1&kickoff=1",
  );
  expect(loadDraft(owner.id)).toBe(EMPTY_DRAFT);
});

it("does not apply a result after the browser changes accounts", async () => {
  const next = { ...owner, id: "next" };
  createExpert.mockImplementation(async () => {
    useAuthStore.setState({ user: next });
    saveDraft(next.id, { ...draft, name: "Next account's draft" });
    return {
      data: { expert: { id: "old-account-expert" }, failed_attachments: [] },
    };
  });
  const { result } = renderSubmission();

  await act(() => result.current.finish(draft, kit));

  expect(push).not.toHaveBeenCalled();
  expect(loadDraft(next.id).name).toBe("Next account's draft");
  expect(result.current.isSubmitting).toBe(false);
});

it("clears the submitted draft when creation succeeds after the session expires", async () => {
  createExpert.mockImplementation(async () => {
    useAuthStore.setState({ user: null });
    return {
      data: { expert: { id: "created-expert" }, failed_attachments: [] },
    };
  });
  const { result } = renderSubmission();

  await act(() => result.current.finish(draft, kit));

  expect(loadDraft(owner.id)).toBe(EMPTY_DRAFT);
  expect(push).not.toHaveBeenCalled();
});

it("keeps a newer draft saved before the earlier submission returns", async () => {
  createExpert.mockImplementation(async () => {
    useAuthStore.setState({ user: null });
    useAuthStore.setState({ user: owner });
    saveDraft(owner.id, { ...draft, name: "New draft" });
    return {
      data: { expert: { id: "created-expert" }, failed_attachments: [] },
    };
  });
  const { result } = renderSubmission();

  await act(() => result.current.finish(draft, kit));

  expect(loadDraft(owner.id).name).toBe("New draft");
  expect(push).not.toHaveBeenCalled();
});
