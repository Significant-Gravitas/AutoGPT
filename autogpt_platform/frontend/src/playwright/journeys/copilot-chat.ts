import {
  expect,
  type Page,
  type Request as PlaywrightRequest,
} from "@playwright/test";
import type { ExpectedResponse } from "./guard";

// POST queues a follow-up behind the running turn; GET peeks at the queue.
export const FOLLOW_UP_QUEUE_URL =
  /\/api\/chat\/sessions\/[^/]+\/messages\/pending$/;

/** The queue refuses a follow-up that reaches it as the turn ends, and the
 * page sends it again as a turn of its own (#17249). */
export const FOLLOW_UP_REFUSED_AS_TURN_ENDS: ExpectedResponse = {
  status: 409,
  method: "POST",
  url: FOLLOW_UP_QUEUE_URL,
};

/** Opens AutoPilot and sends the first message of a new chat. */
export async function startChat(page: Page, message: string) {
  const [transports] = await Promise.all([
    page.waitForResponse(
      (response) =>
        response.request().method() === "GET" &&
        new URL(response.url()).pathname === "/api/proxy/api/chat/transports",
    ),
    page.goto("/home"),
  ]);
  expect(transports.status()).toBe(200);
  await transports.finished();
  const input = page.getByRole("textbox", { name: "Chat message input" });
  await expect(input).toBeVisible();
  await input.fill(message);
  await input.press("Enter");
}

/** A chat stream's body as recordChatStreams saw it. */
export interface RecordedStream {
  method: string;
  text: string;
  done: boolean;
}

/**
 * Records the body of every chat stream the page reads, as the browser
 * received it, and lets a journey cut the open ones the way a dropped
 * connection would (cutChatStreams). Chromium neither keeps a streamed
 * response's body for Playwright nor fails an open stream when the context
 * goes offline, so the page's fetch hands the app a stream the journey
 * controls. Call before the page loads.
 */
export async function recordChatStreams(page: Page) {
  await page.context().addInitScript(() => {
    const streams: RecordedStream[] = [];
    const openStreams = new Set<() => void>();
    Object.defineProperty(window, "__journeyChatStreams", { value: streams });
    Object.defineProperty(window, "__journeyCutChatStreams", {
      value: () => {
        const cuts = [...openStreams];
        cuts.forEach((cut) => cut());
        return cuts.length;
      },
    });
    const pageFetch = window.fetch.bind(window);
    window.fetch = async (input, init) => {
      const response = await pageFetch(input, init);
      const url = input instanceof Request ? input.url : String(input);
      const method = (
        init?.method ?? (input instanceof Request ? input.method : "GET")
      ).toUpperCase();
      const { pathname } = new URL(url, window.location.href);
      if (!/\/api\/chat\/sessions\/[^/]+\/stream$/.test(pathname)) {
        return response;
      }
      if (!response.body) return response;
      const record: RecordedStream = { method, text: "", done: false };
      streams.push(record);
      const upstream = response.body.getReader();
      const decoder = new TextDecoder();
      let cutOff = false;
      let pageSide: ReadableStreamDefaultController<Uint8Array> | null = null;
      function end() {
        record.done = true;
        openStreams.delete(drop);
      }
      function drop() {
        cutOff = true;
        end();
        void upstream.cancel();
        // What the app's reader sees when the connection drops.
        pageSide?.error(new TypeError("network error"));
      }
      const body = new ReadableStream<Uint8Array>({
        start(controller) {
          pageSide = controller;
          openStreams.add(drop);
        },
        async pull(controller) {
          try {
            const { done, value } = await upstream.read();
            if (cutOff) return;
            if (done) {
              end();
              controller.close();
              return;
            }
            record.text += decoder.decode(value, { stream: true });
            controller.enqueue(value);
          } catch (error) {
            if (cutOff) return;
            end();
            controller.error(error);
          }
        },
        cancel(reason) {
          end();
          return upstream.cancel(reason);
        },
      });
      return new Response(body, {
        status: response.status,
        statusText: response.statusText,
        headers: response.headers,
      });
    };
  });
}

/** Fails every open chat stream as a dropped connection would. */
export async function cutChatStreams(page: Page) {
  const cut = await page.evaluate(() =>
    (
      window as unknown as { __journeyCutChatStreams: () => number }
    ).__journeyCutChatStreams(),
  );
  expect(cut, "a chat stream should be open to cut").toBeGreaterThan(0);
}

/** The body of the first chat stream sent with `method`, once it has ended. */
export async function finishedChatStream(page: Page, method: "GET" | "POST") {
  const [body] = await finishedChatStreams(page, method, 1);
  return body;
}

/** The bodies of the first `count` chat streams sent with `method`, in the
 * order they were opened, once each has ended. */
export async function finishedChatStreams(
  page: Page,
  method: "GET" | "POST",
  count: number,
) {
  const handle = await page.waitForFunction(
    ({ wanted, count }) => {
      const streams = (
        window as unknown as { __journeyChatStreams?: RecordedStream[] }
      ).__journeyChatStreams;
      const sent = (streams ?? []).filter((s) => s.method === wanted);
      if (sent.length < count || !sent.slice(0, count).every((s) => s.done)) {
        return null;
      }
      return sent.slice(0, count).map((s) => s.text);
    },
    { wanted: method, count },
    { timeout: 60_000 },
  );
  return (await handle.jsonValue()) as string[];
}

/** How many chat streams the page has opened with `method` so far. */
export async function chatStreamCount(page: Page, method: "GET" | "POST") {
  return page.evaluate(
    (wanted) =>
      (
        (window as unknown as { __journeyChatStreams?: RecordedStream[] })
          .__journeyChatStreams ?? []
      ).filter((s) => s.method === wanted).length,
    method,
  );
}

/** The start of `text`, to see an answer begin streaming. */
export function firstWords(text: string, count = 5) {
  return text.split(" ").slice(0, count).join(" ");
}

/** The request that sends a message and streams the turn back (POST), or
 * reconnects to a running turn (GET). It goes to the backend directly. */
export function isChatStream(method: "GET" | "POST") {
  return (request: PlaywrightRequest) =>
    request.method() === method &&
    /\/api\/chat\/sessions\/[^/]+\/stream$/.test(
      new URL(request.url()).pathname,
    );
}

export async function currentSessionID(page: Page) {
  await expect
    .poll(() => new URL(page.url()).searchParams.get("sessionId"), {
      message: "the chat should get a session",
    })
    .toBeTruthy();
  return new URL(page.url()).searchParams.get("sessionId") as string;
}

export interface SavedMessage {
  role: string;
  content: string | null;
}

export async function savedMessages(page: Page, sessionID: string) {
  return (await readSession(page, sessionID)).messages;
}

/** Whether the server is still running a turn in the chat. */
export async function hasActiveTurn(page: Page, sessionID: string) {
  return Boolean((await readSession(page, sessionID)).active_stream);
}

/** The id of the turn the server is running in the chat, or null. */
export async function runningTurnID(page: Page, sessionID: string) {
  return (await readSession(page, sessionID)).active_stream?.turn_id ?? null;
}

/** The chat's own title, as the sidebar's list of chats reads it; null
 *  until it lands. */
export async function chatTitle(page: Page, sessionID: string) {
  const response = await page.request.get(
    "/api/proxy/api/chat/sessions?limit=100",
  );
  expect(response.ok(), `GET chat sessions: ${response.status()}`).toBe(true);
  const { sessions } = (await response.json()) as {
    sessions: { id: string; title?: string | null }[];
  };
  return sessions.find((session) => session.id === sessionID)?.title ?? null;
}

async function readSession(page: Page, sessionID: string) {
  const response = await page.request.get(
    `/api/proxy/api/chat/sessions/${sessionID}`,
  );
  expect(response.ok(), `GET chat session: ${response.status()}`).toBe(true);
  return (await response.json()) as {
    messages: SavedMessage[];
    active_stream?: { turn_id?: string } | null;
  };
}

/** The assistant's text, one entry per saved message that has any. */
export async function savedAssistantTexts(page: Page, sessionID: string) {
  return (await savedMessages(page, sessionID))
    .filter((message) => message.role === "assistant" && message.content)
    .map((message) => message.content);
}

/**
 * Waits until nothing is left running in the chat: the session is idle and
 * no turn is streaming. A turn that never lets go keeps the chat "working"
 * and the user can't send. Reads the chat list, which reports the stored
 * status as it is; opening the chat would release a long-stuck one.
 */
export async function expectChatSettled(page: Page, sessionID: string) {
  await expect
    .poll(
      async () => {
        const response = await page.request.get("/api/proxy/api/chat/sessions");
        expect(response.ok(), `GET chat sessions: ${response.status()}`).toBe(
          true,
        );
        const body = (await response.json()) as {
          sessions: {
            id: string;
            chat_status: string;
            is_processing: boolean;
          }[];
        };
        const session = body.sessions.find((s) => s.id === sessionID);
        return session && [session.chat_status, session.is_processing];
      },
      { message: "the chat should settle with no turn left running" },
    )
    .toEqual(["idle", false]);
}
