import { act, cleanup, renderHook } from "@testing-library/react";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { readLocalProgress, writeLocalProgress } from "../progress";
import { PAYWALL_LAST_STEPS, useOnboardingWizardStore } from "../store";
import { useWizardProgress } from "../useWizardProgress";
import { makeProgress as makeBaseProgress } from "./progress-fixture";

const { getState, patchState } = vi.hoisted(() => ({
  getState: vi.fn(),
  patchState: vi.fn(),
}));
vi.mock("@/app/api/__generated__/endpoints/onboarding/onboarding", () => ({
  getV1OnboardingState: getState,
  patchV1UpdateOnboardingState: patchState,
}));
let params = new URLSearchParams();
vi.mock("next/navigation", () => ({
  useRouter: () => ({ replace: vi.fn() }),
  useSearchParams: () => params,
}));

function makeProgress(overrides: Parameters<typeof makeBaseProgress>[0] = {}) {
  const draft = makeBaseProgress(overrides);
  return {
    ...draft,
    completedSteps: [
      "team",
      "autopilot",
      ...draft.completedSteps,
    ] as typeof draft.completedSteps,
  };
}
function response(progress = makeProgress(), revision = 4, userID = "u1") {
  return {
    status: 200,
    data: {
      userId: userID,
      completedSteps: [],
      wizardProgress: progress,
      wizardRevision: revision,
    },
  };
}

function mountWizard(userID = "u1") {
  return renderHook(
    ({ userID }) =>
      useWizardProgress({
        userID,
        ready: true,
        steps: PAYWALL_LAST_STEPS,
      }),
    { initialProps: { userID } },
  );
}

async function settle() {
  await act(async () => {
    await vi.advanceTimersByTimeAsync(250);
  });
}

beforeEach(() => {
  vi.useFakeTimers();
  vi.resetAllMocks();
  params = new URLSearchParams();
  localStorage.clear();
  useOnboardingWizardStore.getState().reset();
  getState.mockResolvedValue(response());
  patchState.mockImplementation(({ wizardRevision, wizardUserId }) =>
    Promise.resolve({
      status: 200,
      data: { userId: wizardUserId, wizardRevision: wizardRevision + 1 },
    }),
  );
});
afterEach(() => {
  cleanup();
  vi.useRealTimers();
});

it("restores a server draft without saving or depending on property order", async () => {
  const reordered = Object.fromEntries(
    Object.entries(makeProgress()).reverse(),
  );
  getState.mockResolvedValue({
    ...response(),
    data: { ...response().data, wizardProgress: reordered },
  });
  const { result } = mountWizard();
  await settle();
  expect(result.current.isReady).toBe(true);
  expect(patchState).not.toHaveBeenCalled();
  expect(readLocalProgress("u1")).toEqual({
    progress: makeProgress(),
    revision: 4,
    pending: false,
  });
});

it("does not save an empty wizard until its first edit", async () => {
  getState.mockResolvedValue({
    ...response(),
    data: { ...response().data, wizardProgress: null, wizardRevision: 0 },
  });
  mountWizard();
  await settle();
  expect(patchState).not.toHaveBeenCalled();
  act(() => useOnboardingWizardStore.getState().setRole("Founder"));
  await settle();
  expect(patchState).toHaveBeenCalledExactlyOnceWith(
    expect.objectContaining({
      wizardProgress: expect.objectContaining({ role: "Founder" }),
      wizardRevision: 0,
      wizardUserId: "u1",
    }),
    expect.anything(),
  );
});

it("saves the first edit after a clean restore with the loaded revision", async () => {
  mountWizard();
  await settle();
  act(() => useOnboardingWizardStore.getState().setOtherRole("Founder"));
  await settle();
  expect(patchState).toHaveBeenCalledExactlyOnceWith(
    expect.objectContaining({
      wizardProgress: makeProgress({ otherRole: "Founder" }),
      wizardRevision: 4,
    }),
    expect.anything(),
  );
});

it.each([false, true])(
  "replays pending changes when offline=%s",
  async (offline) => {
    const changed = makeProgress({ role: "Founder" });
    writeLocalProgress("u1", changed, true, 4);
    if (offline) getState.mockRejectedValue(new Error("Offline"));
    mountWizard();
    await settle();
    expect(patchState).toHaveBeenCalledExactlyOnceWith(
      expect.objectContaining({ wizardProgress: changed, wizardRevision: 4 }),
      expect.anything(),
    );
  },
);

it("acknowledges an uncertain save already present on the server without another write", async () => {
  writeLocalProgress("u1", makeProgress(), true, 3);
  mountWizard();
  await settle();
  expect(patchState).not.toHaveBeenCalled();
  expect(readLocalProgress("u1")).toEqual({
    progress: makeProgress(),
    revision: 4,
    pending: false,
  });
});

it("keeps saving after a timed-out save that the server applied", async () => {
  let server = { progress: makeProgress(), revision: 4 };
  getState.mockImplementation(async () =>
    response(server.progress, server.revision),
  );
  patchState.mockImplementation(
    ({ wizardProgress, wizardRevision, wizardUserId }) => {
      if (wizardRevision !== server.revision)
        return Promise.resolve({ status: 409, data: { detail: "Conflict" } });
      const answers = server.revision > 4;
      server = { progress: wizardProgress, revision: server.revision + 1 };
      if (!answers) return new Promise(() => {});
      return Promise.resolve({
        status: 200,
        data: { userId: wizardUserId, wizardRevision: server.revision },
      });
    },
  );
  const { result } = mountWizard();
  await settle();
  act(() => useOnboardingWizardStore.getState().setRole("Founder"));
  await act(async () => {
    await vi.advanceTimersByTimeAsync(10_250);
  });
  expect(result.current.error).toMatch(/couldn't save/i);
  act(() => useOnboardingWizardStore.getState().setOtherRole("Solo"));
  await settle();
  const latest = makeProgress({ role: "Founder", otherRole: "Solo" });
  expect(result.current.conflict).toBe(false);
  expect(result.current.error).toBeNull();
  expect(server).toEqual({ progress: latest, revision: 6 });
  expect(readLocalProgress("u1")).toEqual({
    progress: latest,
    revision: 6,
    pending: false,
  });
});

it("keeps a clean offline cache clean and saves subsequent edits", async () => {
  writeLocalProgress("u1", makeProgress(), false, 4);
  getState.mockRejectedValue(new Error("Offline"));
  const { result } = mountWizard();
  await settle();
  expect(patchState).not.toHaveBeenCalled();
  expect(result.current.error).not.toMatch(/retrying/i);
  act(() => useOnboardingWizardStore.getState().setRole("Founder"));
  await settle();
  expect(patchState).toHaveBeenCalledOnce();
});

it("re-reads the server when retry is pressed on a device-copy restore", async () => {
  writeLocalProgress("u1", makeProgress(), false, 4);
  getState.mockRejectedValueOnce(new Error("Offline"));
  getState.mockResolvedValue(
    response(makeProgress({ role: "Other device" }), 5),
  );
  const { result } = mountWizard();
  await settle();
  expect(result.current.error).toMatch(/available on this device/i);
  act(() => result.current.retry());
  await settle();
  expect(result.current.isReady).toBe(true);
  expect(result.current.error).toBeNull();
  expect(useOnboardingWizardStore.getState().role).toBe("Other device");
  expect(patchState).not.toHaveBeenCalled();
});

it("keeps a busy step mounted when retry is pressed on a device-copy restore", async () => {
  writeLocalProgress("u1", makeProgress(), false, 4);
  getState.mockRejectedValueOnce(new Error("Offline"));
  const { result } = mountWizard();
  await settle();
  act(() => useOnboardingWizardStore.getState().setStepBusy(true));
  act(() => result.current.retry());
  await settle();
  expect(result.current.isReady).toBe(true);
  expect(useOnboardingWizardStore.getState().isStepBusy).toBe(true);
  expect(getState).toHaveBeenCalledOnce();
});

it("persists a requested-step correction", async () => {
  params = new URLSearchParams("step=role");
  getState.mockResolvedValue(
    response(
      makeProgress({
        currentStep: "subscription",
        completedSteps: ["role", "painPoints"],
      }),
    ),
  );
  mountWizard();
  await settle();
  expect(patchState).toHaveBeenCalledExactlyOnceWith(
    expect.objectContaining({
      wizardProgress: makeProgress({
        currentStep: "role",
        completedSteps: ["role", "painPoints"],
      }),
      wizardRevision: 4,
    }),
    expect.anything(),
  );
});

it("does not acknowledge a different outbox written by another tab during restore", async () => {
  writeLocalProgress("u1", makeProgress(), true, 3);
  getState.mockImplementation(async () => {
    writeLocalProgress("u1", makeProgress({ role: "Newer tab" }), true, 4);
    return response();
  });
  mountWizard();
  await settle();
  expect(patchState).not.toHaveBeenCalled();
  expect(readLocalProgress("u1")).toEqual({
    progress: makeProgress({ role: "Newer tab" }),
    revision: 4,
    pending: true,
  });
});

it("retains stale-draft conflict handling and reloads without a redundant write", async () => {
  writeLocalProgress("u1", makeProgress({ role: "Stale" }), true, 3);
  const { result } = mountWizard();
  await settle();
  expect(result.current.conflict).toBe(true);
  expect(patchState).not.toHaveBeenCalled();
  act(() => result.current.retry());
  await settle();
  expect(result.current.isReady).toBe(true);
  expect(patchState).not.toHaveBeenCalled();
  expect(readLocalProgress("u1")?.pending).toBe(false);
});

it("rejects a restored draft belonging to another signed-in account", async () => {
  getState.mockResolvedValue(response(makeProgress(), 4, "u2"));
  const { result } = mountWizard();
  await settle();
  expect(result.current.isReady).toBe(false);
  expect(result.current.error).toMatch(/account changed/i);
  expect(readLocalProgress("u1")).toBeNull();
  expect(patchState).not.toHaveBeenCalled();
});

it("ignores a delayed restore after the account changes", async () => {
  let resolveFirst!: (value: ReturnType<typeof response>) => void;
  getState.mockReturnValueOnce(
    new Promise((resolve) => {
      resolveFirst = resolve;
    }),
  );
  getState.mockResolvedValueOnce(
    response(makeProgress({ role: "Other account" }), 6, "u2"),
  );
  const { rerender } = mountWizard();
  rerender({ userID: "u2" });
  await settle();
  await act(async () => {
    resolveFirst(response());
  });
  expect(useOnboardingWizardStore.getState()).toMatchObject({
    userID: "u2",
    role: "Other account",
  });
  expect(readLocalProgress("u1")).toBeNull();
  expect(patchState).not.toHaveBeenCalled();
});

it("reads progress before the layout is ready and applies it once it is", async () => {
  const { result, rerender } = renderHook(
    ({ ready }) =>
      useWizardProgress({ userID: "u1", ready, steps: PAYWALL_LAST_STEPS }),
    { initialProps: { ready: false } },
  );
  await settle();
  expect(getState).toHaveBeenCalledOnce();
  expect(result.current.isReady).toBe(false);
  rerender({ ready: true });
  await settle();
  expect(result.current.isReady).toBe(true);
  expect(getState).toHaveBeenCalledOnce();
  expect(useOnboardingWizardStore.getState().userID).toBe("u1");
});

it("drops an early read for an account that switched before the layout was ready", async () => {
  getState.mockResolvedValueOnce(response(makeProgress({ role: "First" })));
  getState.mockResolvedValueOnce(
    response(makeProgress({ role: "Second" }), 2, "u2"),
  );
  const { result, rerender } = renderHook(
    ({ userID, ready }) =>
      useWizardProgress({ userID, ready, steps: PAYWALL_LAST_STEPS }),
    { initialProps: { userID: "u1", ready: false } },
  );
  await settle();
  rerender({ userID: "u2", ready: false });
  await settle();
  rerender({ userID: "u2", ready: true });
  await settle();
  expect(result.current.isReady).toBe(true);
  expect(getState).toHaveBeenCalledTimes(2);
  expect(useOnboardingWizardStore.getState()).toMatchObject({
    userID: "u2",
    role: "Second",
  });
});

it("reads again when the layout changes after the early read was used", async () => {
  const { result, rerender } = renderHook(
    ({ steps }) => useWizardProgress({ userID: "u1", ready: true, steps }),
    { initialProps: { steps: PAYWALL_LAST_STEPS } },
  );
  await settle();
  expect(getState).toHaveBeenCalledOnce();
  rerender({ steps: { ...PAYWALL_LAST_STEPS, preparing: 99 } });
  await settle();
  expect(result.current.isReady).toBe(true);
  expect(getState).toHaveBeenCalledTimes(2);
});

it("waits for the session to settle before reading, and keeps an applied read across a revalidation", async () => {
  const { result, rerender } = renderHook(
    ({ isUserSettled, ready }) =>
      useWizardProgress({
        userID: "u1",
        ready,
        isUserSettled,
        steps: PAYWALL_LAST_STEPS,
      }),
    { initialProps: { isUserSettled: false, ready: false } },
  );
  await settle();
  expect(getState).not.toHaveBeenCalled();
  let resolve!: (value: ReturnType<typeof response>) => void;
  getState.mockReturnValueOnce(
    new Promise((r) => {
      resolve = r;
    }),
  );
  rerender({ isUserSettled: true, ready: true });
  rerender({ isUserSettled: false, ready: true });
  await act(async () => {
    resolve(response());
  });
  await settle();
  expect(getState).toHaveBeenCalledOnce();
  expect(result.current.isReady).toBe(true);
  expect(result.current.error).toBeNull();
});
