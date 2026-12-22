import { http, HttpResponse } from "msw";
import { afterEach, beforeEach, describe, expect, test, vi } from "vitest";
import { useAuthStore } from "@/lib/auth/hooks/useAuthStore";
import { server } from "@/mocks/mock-server";
import { render, waitFor } from "@/tests/integrations/test-utils";
import { WebPresenceReporter } from "../WebPresenceReporter";

interface Report {
  tab_id: string;
  active: boolean;
}

const user = { id: "user-1", email: "a@b.co", user_metadata: {} };
let reports: Report[] = [];
let focused = true;

beforeEach(() => {
  reports = [];
  focused = true;
  vi.spyOn(document, "hasFocus").mockImplementation(() => focused);
  server.use(
    http.post("*/api/push/web-presence", async ({ request }) => {
      reports.push((await request.json()) as Report);
      return new HttpResponse(null, { status: 204 });
    }),
  );
});

afterEach(() => {
  vi.restoreAllMocks();
  useAuthStore.setState(useAuthStore.getInitialState(), true);
});

function signIn() {
  useAuthStore.setState({ user, hasLoadedUser: true, isUserLoading: false });
}

describe("WebPresenceReporter", () => {
  test("says the tab is in use, then that it is not once it loses focus", async () => {
    signIn();
    render(<WebPresenceReporter />);

    await waitFor(() => expect(reports).toHaveLength(1));
    expect(reports[0].active).toBe(true);
    expect(reports[0].tab_id).toMatch(/^[A-Za-z0-9_-]+$/);

    focused = false;
    window.dispatchEvent(new Event("blur"));

    await waitFor(() => expect(reports).toHaveLength(2));
    expect(reports[1]).toEqual({ tab_id: reports[0].tab_id, active: false });
  });

  test("a failed report that the tab was left is sent again", async () => {
    let failNext = false;
    server.use(
      http.post("*/api/push/web-presence", async ({ request }) => {
        reports.push((await request.json()) as Report);
        if (failNext) {
          failNext = false;
          return new HttpResponse(null, { status: 503 });
        }
        return new HttpResponse(null, { status: 204 });
      }),
    );
    signIn();
    render(<WebPresenceReporter />);
    await waitFor(() => expect(reports).toHaveLength(1));

    failNext = true;
    focused = false;
    window.dispatchEvent(new Event("blur"));
    await waitFor(() => expect(reports).toHaveLength(2));

    // Checks again until the failure has landed and the retry goes out; one
    // more check after that sends nothing, as the retry said it all.
    await waitFor(() => {
      document.dispatchEvent(new Event("visibilitychange"));
      expect(reports).toHaveLength(3);
    });
    expect(reports[2]).toEqual({ tab_id: reports[0].tab_id, active: false });
  });

  test("leaving while an in-use report is on its way says so at once, and again after it lands", async () => {
    let land: () => void = () => undefined;
    server.use(
      http.post("*/api/push/web-presence", async ({ request }) => {
        const report = (await request.json()) as Report;
        reports.push(report);
        if (report.active) {
          await new Promise<void>((resolve) => {
            land = resolve;
          });
        }
        return new HttpResponse(null, { status: 204 });
      }),
    );
    signIn();
    render(<WebPresenceReporter />);
    await waitFor(() => expect(reports).toHaveLength(1));

    focused = false;
    window.dispatchEvent(new Event("blur"));
    await waitFor(() => expect(reports).toHaveLength(2));
    expect(reports[1].active).toBe(false);

    land();

    await waitFor(() => expect(reports).toHaveLength(3));
    expect(reports[2]).toEqual({ tab_id: reports[0].tab_id, active: false });
  });

  test("a left report that lands after a newer in-use one is undone", async () => {
    let land: () => void = () => undefined;
    let slowNext = false;
    server.use(
      http.post("*/api/push/web-presence", async ({ request }) => {
        const report = (await request.json()) as Report;
        reports.push(report);
        if (slowNext) {
          slowNext = false;
          await new Promise<void>((resolve) => {
            land = resolve;
          });
        }
        return new HttpResponse(null, { status: 204 });
      }),
    );
    signIn();
    render(<WebPresenceReporter />);
    await waitFor(() => expect(reports).toHaveLength(1));

    slowNext = true;
    focused = false;
    window.dispatchEvent(new Event("blur"));
    await waitFor(() => expect(reports).toHaveLength(2));
    focused = true;
    window.dispatchEvent(new Event("focus"));
    await waitFor(() => expect(reports).toHaveLength(3));
    expect(reports[2].active).toBe(true);

    land();

    await waitFor(() => expect(reports).toHaveLength(4));
    expect(reports[3]).toEqual({ tab_id: reports[0].tab_id, active: true });
  });

  test("a failed repeat of left never turns into an in-use report", async () => {
    // The first two reports wait until the test lets them land.
    const landings: (() => void)[] = [];
    server.use(
      http.post("*/api/push/web-presence", async ({ request }) => {
        const report = (await request.json()) as Report;
        reports.push(report);
        const number = reports.length;
        if (number <= 2) {
          await new Promise<void>((resolve) => {
            landings[number - 1] = resolve;
          });
        }
        if (number === 3) return new HttpResponse(null, { status: 503 });
        return new HttpResponse(null, { status: 204 });
      }),
    );
    signIn();
    render(<WebPresenceReporter />);
    await waitFor(() => expect(reports).toHaveLength(1));
    focused = false;
    window.dispatchEvent(new Event("blur"));
    await waitFor(() => expect(reports).toHaveLength(2));

    // "In use" lands first, so "left" is said again, and that repeat fails.
    landings[0]();
    await waitFor(() => expect(reports).toHaveLength(3));
    // Then the first "left" lands, after the repeat it was overtaken by.
    landings[1]();
    // Give any wrong follow-up the time to go out.
    await new Promise((resolve) => setTimeout(resolve, 50));

    expect(reports.map((report) => report.active)).toEqual([
      true,
      false,
      false,
    ]);
  });

  test("a touch on a tab that was left reports it in use again", async () => {
    focused = false;
    signIn();
    render(<WebPresenceReporter />);

    focused = true;
    window.dispatchEvent(new Event("pointerdown"));

    await waitFor(() => expect(reports).toHaveLength(1));
    expect(reports[0].active).toBe(true);
  });

  test("closing the page says the tab is no longer in use", async () => {
    signIn();
    const { unmount } = render(<WebPresenceReporter />);
    await waitFor(() => expect(reports).toHaveLength(1));

    unmount();

    await waitFor(() => expect(reports).toHaveLength(2));
    expect(reports[1].active).toBe(false);
  });

  test("reports nothing while signed out", async () => {
    render(<WebPresenceReporter />);
    window.dispatchEvent(new Event("pointerdown"));

    // Give a report that should not exist the time to arrive.
    await new Promise((resolve) => setTimeout(resolve, 50));
    expect(reports).toEqual([]);
  });
});
