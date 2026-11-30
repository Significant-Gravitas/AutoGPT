import { fireEvent, render, screen } from "@testing-library/react";
import type { ReactElement } from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

const toast = vi.hoisted(() => vi.fn());
vi.mock("@/components/molecules/Toast/use-toast", () => ({ toast }));

const nativeSessionStorage = Object.getOwnPropertyDescriptor(
  window,
  "sessionStorage",
);

// Each call is a fresh page load: module state resets, sessionStorage stays.
async function loadPageAndHitDeploySkew(reload: () => void) {
  vi.resetModules();
  const { reloadForNewDeployment } = await import("../deployment-reload");
  return reloadForNewDeployment(reload);
}

function blockSessionStorage() {
  Object.defineProperty(window, "sessionStorage", {
    configurable: true,
    get() {
      throw new DOMException("The operation is insecure.", "SecurityError");
    },
  });
}

beforeEach(() => {
  window.sessionStorage.clear();
});

afterEach(() => {
  if (nativeSessionStorage) {
    Object.defineProperty(window, "sessionStorage", nativeSessionStorage);
  }
  vi.useRealTimers();
  vi.clearAllMocks();
});

describe("reloading onto a new deployment", () => {
  it("reloads once, then asks the user to refresh instead of looping", async () => {
    const reload = vi.fn();

    expect(await loadPageAndHitDeploySkew(reload)).toBe(true);
    expect(await loadPageAndHitDeploySkew(reload)).toBe(false);
    expect(await loadPageAndHitDeploySkew(reload)).toBe(false);

    expect(reload).toHaveBeenCalledTimes(1);
    expect(toast).toHaveBeenCalledWith(
      expect.objectContaining({
        title: "A new version of AutoGPT is available",
      }),
    );
  });

  it("asks with a button that refreshes the page", async () => {
    const reload = vi.fn();

    await loadPageAndHitDeploySkew(reload);
    await loadPageAndHitDeploySkew(reload);
    const [{ action }] = toast.mock.calls[0] as [{ action: ReactElement }];
    render(action);
    fireEvent.click(screen.getByRole("button", { name: "Refresh" }));

    expect(reload).toHaveBeenCalledTimes(2);
  });

  it("reloads again for a later deployment", async () => {
    vi.useFakeTimers();
    const reload = vi.fn();

    await loadPageAndHitDeploySkew(reload);
    vi.advanceTimersByTime(61_000);
    await loadPageAndHitDeploySkew(reload);

    expect(reload).toHaveBeenCalledTimes(2);
  });

  it("ignores a second skew on a page that is already reloading, so a later deploy still reloads", async () => {
    vi.useFakeTimers();
    const reload = vi.fn();

    vi.resetModules();
    const { reloadForNewDeployment } = await import("../deployment-reload");
    expect(reloadForNewDeployment(reload)).toBe(true);
    expect(reloadForNewDeployment(reload)).toBe(true);
    expect(reload).toHaveBeenCalledTimes(1);
    expect(toast).not.toHaveBeenCalled();

    vi.advanceTimersByTime(61_000);
    expect(await loadPageAndHitDeploySkew(reload)).toBe(true);
    expect(reload).toHaveBeenCalledTimes(2);
  });

  it("never reloads again once a skew has come back on the reloaded page", async () => {
    vi.useFakeTimers();
    const reload = vi.fn();

    await loadPageAndHitDeploySkew(reload);
    // The reloaded page is rejected too, so reloading can't fix it...
    expect(await loadPageAndHitDeploySkew(reload)).toBe(false);
    // ...and a retry that comes in after the cooldown mustn't try again.
    vi.advanceTimersByTime(61_000);
    expect(await loadPageAndHitDeploySkew(reload)).toBe(false);

    expect(reload).toHaveBeenCalledTimes(1);
    expect(toast).toHaveBeenCalled();
  });

  it("never reloads when sessionStorage is blocked, since the guard can't survive one", async () => {
    blockSessionStorage();
    const reload = vi.fn();

    for (let load = 0; load < 3; load++) {
      expect(await loadPageAndHitDeploySkew(reload)).toBe(false);
    }

    expect(reload).not.toHaveBeenCalled();
    expect(toast).toHaveBeenCalled();
  });
});

describe("a deploy noticed on an open page", () => {
  const nativeReload = Object.getOwnPropertyDescriptor(
    window.location,
    "reload",
  );
  const reload = vi.fn();

  beforeEach(() => {
    Object.defineProperty(window.location, "reload", {
      configurable: true,
      value: reload,
    });
  });

  afterEach(() => {
    if (nativeReload) {
      Object.defineProperty(window.location, "reload", nativeReload);
    }
    vi.restoreAllMocks();
  });

  function staleAction() {
    return Promise.reject(
      Object.assign(new Error("Server Action was not found"), {
        name: "UnrecognizedActionError",
      }),
    );
  }

  async function loadPage() {
    vi.resetModules();
    return await import("../deployment-reload");
  }

  function inView(visibility: DocumentVisibilityState) {
    vi.spyOn(document, "visibilityState", "get").mockReturnValue(visibility);
  }

  describe("calling a server action the server no longer knows", () => {
    it("reloads the page once and leaves the caller waiting for it", async () => {
      const { callServerAction } = await loadPage();
      let settled = false;

      void callServerAction(staleAction).finally(() => {
        settled = true;
      });
      await vi.waitFor(() => expect(reload).toHaveBeenCalledTimes(1));
      await new Promise((resolve) => setTimeout(resolve, 0));

      expect(settled).toBe(false);
      expect(toast).not.toHaveBeenCalled();
    });

    it("hands the error back, and asks for a refresh, when the reload didn't help", async () => {
      const first = await loadPage();
      void first.callServerAction(staleAction);
      await vi.waitFor(() => expect(reload).toHaveBeenCalledTimes(1));

      // The reloaded page meets the same error within the minute.
      const reloaded = await loadPage();
      await expect(
        reloaded.callServerAction(staleAction),
      ).rejects.toMatchObject({
        name: "UnrecognizedActionError",
      });
      expect(reload).toHaveBeenCalledTimes(1);
      expect(toast).toHaveBeenCalledWith(
        expect.objectContaining({
          title: "A new version of AutoGPT is available",
        }),
      );
    });

    it("passes any other answer or error through untouched", async () => {
      const { callServerAction } = await loadPage();
      const failure = new TypeError("Failed to fetch");

      expect(await callServerAction(async () => "answered")).toBe("answered");
      await expect(
        callServerAction(() => Promise.reject(failure)),
      ).rejects.toBe(failure);
      expect(reload).not.toHaveBeenCalled();
    });
  });

  describe("by work the page does on its own", () => {
    it.each([
      { tab: "hidden", reloads: 1, asks: 0 },
      { tab: "visible", reloads: 0, asks: 1 },
    ] as const)(
      "moves a $tab tab once, however many parts of the page notice",
      async ({ tab, reloads, asks }) => {
        inView(tab);
        const { handOffToNewDeployment } = await loadPage();

        // The live-updates connection and a session check meet one deploy.
        expect(handOffToNewDeployment()).toBe(reloads > 0);
        expect(handOffToNewDeployment()).toBe(reloads > 0);

        expect(reload).toHaveBeenCalledTimes(reloads);
        expect(toast).toHaveBeenCalledTimes(asks);
      },
    );

    it("still reloads a tab in view for a server action the user starts after being asked", async () => {
      inView("visible");
      const { callServerAction, handOffToNewDeployment } = await loadPage();

      handOffToNewDeployment();
      void callServerAction(staleAction);

      await vi.waitFor(() => expect(reload).toHaveBeenCalledTimes(1));
      expect(toast).toHaveBeenCalledTimes(1);
    });

    it("keeps a server action waiting in a hidden tab that is already reloading", async () => {
      inView("hidden");
      const { callServerAction, handOffToNewDeployment } = await loadPage();
      let settled = false;

      handOffToNewDeployment();
      void callServerAction(staleAction).finally(() => {
        settled = true;
      });
      await new Promise((resolve) => setTimeout(resolve, 0));

      expect(reload).toHaveBeenCalledTimes(1);
      expect(settled).toBe(false);
      expect(toast).not.toHaveBeenCalled();
    });
  });
});
