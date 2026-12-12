import { getRecordTaskEmailOpenedMockHandler204 } from "@/app/api/__generated__/endpoints/tasks/tasks.msw";
import { server } from "@/mocks/mock-server";
import { renderHook, waitFor } from "@/tests/integrations/test-utils";
import { afterEach, beforeEach, describe, expect, test, vi } from "vitest";
import { chatAnswerSurface } from "../taskEmailLanding";
import { useTaskEmailLanding } from "../useTaskEmailLanding";

const flags = vi.hoisted(() => ({ tasks: true }));
vi.mock("@/services/feature-flags/use-get-flag", async (importOriginal) => {
  const actual =
    await importOriginal<
      typeof import("@/services/feature-flags/use-get-flag")
    >();
  return {
    ...actual,
    useGetFlag: (flag: string) =>
      flag === actual.Flag.EXPERT_TASKS ? flags.tasks : false,
  };
});

const EMAIL = "4f9c2b1e-8d3a-4c67-9e21-5b7a0d6f3c18";

function openAt(path: string) {
  window.history.replaceState(null, "", path);
}

function here() {
  return `${window.location.pathname}${window.location.search}${window.location.hash}`;
}

function recordOpens() {
  const bodies: unknown[] = [];
  server.use(
    getRecordTaskEmailOpenedMockHandler204(async ({ request }) => {
      bodies.push(await request.json());
    }),
  );
  return bodies;
}

function settle() {
  return new Promise((resolve) => setTimeout(resolve, 50));
}

beforeEach(() => {
  flags.tasks = true;
  window.sessionStorage.clear();
});

afterEach(() => {
  openAt("/");
});

describe("opening the app from Otto's task email", () => {
  test("a task's link is recorded once, and the chat opens at the task's card", async () => {
    const opens = recordOpens();
    const hashChanges = vi.fn();
    window.addEventListener("hashchange", hashChanges);
    openAt(
      `/copilot?sessionId=chat-1&task=t-1&from=task_email&email=${EMAIL}&link=task`,
    );

    const { rerender } = renderHook(() => useTaskEmailLanding());
    rerender();

    await waitFor(() =>
      expect(opens).toEqual([
        { email_id: EMAIL, task_id: "t-1", link: "task" },
      ]),
    );
    expect(here()).toBe("/copilot?sessionId=chat-1#task-t-1");
    // Browsers send no hashchange for replaceState; the chat's hash reader
    // is told (jsdom sends one of its own as well).
    expect(hashChanges).toHaveBeenCalled();
    window.removeEventListener("hashchange", hashChanges);
    await settle();
    expect(opens).toHaveLength(1);
  });

  test("a link that kept its hash keeps it", async () => {
    const opens = recordOpens();
    openAt(
      `/copilot?sessionId=chat-1&task=t-1&from=task_email&email=${EMAIL}&link=button#task-t-1`,
    );

    renderHook(() => useTaskEmailLanding());

    await waitFor(() => expect(opens).toHaveLength(1));
    expect(here()).toBe("/copilot?sessionId=chat-1#task-t-1");
  });

  test("the button to Home is recorded with no task", async () => {
    const opens = recordOpens();
    openAt(`/copilot?from=task_email&email=${EMAIL}&link=button`);

    renderHook(() => useTaskEmailLanding());

    await waitFor(() =>
      expect(opens).toEqual([{ email_id: EMAIL, link: "button" }]),
    );
    expect(here()).toBe("/copilot");
  });

  test("answers in that chat, in this tab, say they came from the email", async () => {
    recordOpens();
    openAt(
      `/copilot?sessionId=chat-1&task=t-1&from=task_email&email=${EMAIL}&link=task`,
    );
    expect(chatAnswerSurface("chat-1")).toBe("chat");

    renderHook(() => useTaskEmailLanding());

    await waitFor(() => expect(chatAnswerSurface("chat-1")).toBe("email"));
    expect(chatAnswerSurface("chat-2")).toBe("chat");
    expect(chatAnswerSurface(null)).toBe("chat");
  });

  test("a link whose marks are not ours records nothing, and they go", async () => {
    const opens = recordOpens();
    openAt(
      "/copilot?sessionId=chat-1&from=task_email&email=Quarterly%20list&link=task",
    );

    renderHook(() => useTaskEmailLanding());

    await waitFor(() => expect(here()).toBe("/copilot?sessionId=chat-1"));
    await settle();
    expect(opens).toEqual([]);
    expect(chatAnswerSurface("chat-1")).toBe("chat");
  });

  test("a link from anywhere else is left alone", async () => {
    const opens = recordOpens();
    openAt("/copilot?sessionId=chat-1&from=newsletter#task-t-1");

    renderHook(() => useTaskEmailLanding());

    await settle();
    expect(opens).toEqual([]);
    expect(here()).toBe("/copilot?sessionId=chat-1&from=newsletter#task-t-1");
  });

  test("with tasks off nothing is recorded and the address stays as it was", async () => {
    flags.tasks = false;
    const opens = recordOpens();
    const path = `/copilot?sessionId=chat-1&task=t-1&from=task_email&email=${EMAIL}&link=task`;
    openAt(path);

    renderHook(() => useTaskEmailLanding());

    await settle();
    expect(opens).toEqual([]);
    expect(here()).toBe(path);
    expect(chatAnswerSurface("chat-1")).toBe("chat");
  });
});
