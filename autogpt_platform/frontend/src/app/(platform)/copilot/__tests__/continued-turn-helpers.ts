import { getGetV2GetSessionResponseMock200 } from "@/app/api/__generated__/endpoints/chat/chat.msw";
import { server } from "@/mocks/mock-server";
import {
  assistantTextChunks,
  createStreamHold,
  streamSseResponse,
} from "@/tests/integrations/copilot-sse";
import { waitFor, within } from "@testing-library/react";
import { http, HttpResponse } from "msw";
import { expect, onTestFinished } from "vitest";

export const ASKED = "I need your approval.";
export const CONTINUED = "Done: the reports are filed.";

interface Args {
  id: string;
  organizationId?: string | null;
  /** Nothing is stored until the first message is sent. */
  isNew?: boolean;
  /** Wraps the session's answer, to refuse a request the server would. */
  answer?: (request: Request, answer: () => Response) => Response;
}

/** A chat that asked for an approval, and whose turn the server goes on with
 *  once the test calls `startTurn`, as an answered card makes it do. */
export function serveChatAwaitingApproval({
  id,
  organizationId = null,
  isNew = false,
  answer = (_request, respond) => respond(),
}: Args) {
  let phase: "waiting" | "running" | "done" = "waiting";
  let isAsked = !isNew;
  const stream = `*/api/chat/sessions/${id}/stream`;

  function row(sequence: number, role: string, content: string) {
    return {
      id: `row-${sequence}`,
      role,
      content,
      sequence,
      created_at: `2026-05-12T00:00:0${sequence}Z`,
    };
  }

  // Stops the reply once its words are out, with the turn still running.
  const { hold, release } = createStreamHold(4);
  onTestFinished(release);

  server.use(
    http.get(`*/api/chat/sessions/${id}`, ({ request }) =>
      answer(request, () =>
        HttpResponse.json(
          getGetV2GetSessionResponseMock200({
            id,
            organization_id: organizationId,
            team_id: null,
            chat_status: "idle",
            has_more_messages: false,
            messages: [
              ...(isAsked
                ? [
                    row(1, "user", "File the Q3 reports"),
                    row(2, "assistant", ASKED),
                  ]
                : []),
              ...(phase === "done" ? [row(3, "assistant", CONTINUED)] : []),
            ],
            active_stream:
              phase === "running"
                ? {
                    turn_id: "turn-2",
                    last_message_id: "row-2",
                    started_at: "2026-05-13T00:00:00Z",
                  }
                : null,
          }),
        ),
      ),
    ),
    http.post(stream, ({ request }) => {
      isAsked = true;
      return streamSseResponse(assistantTextChunks(ASKED), {
        abortSignal: request.signal,
      });
    }),
    http.get(stream, ({ request }) => {
      return streamSseResponse(
        assistantTextChunks(CONTINUED, { messageId: "turn-2" }),
        { abortSignal: request.signal, hold },
      );
    }),
  );
  return {
    /** The turn that asked is over and its check for a next one with it: from
     *  here only an answered card can make the page look for one. */
    async whenSettled() {
      await waitFor(() =>
        expect(
          document.querySelector(`[data-message-id="${id}-seq-2"]`),
        ).not.toBeNull(),
      );
    },
    /** The reply streams in below the answer that asked, which stays. */
    async expectReplyFollows(panel: HTMLElement) {
      try {
        await within(panel).findByText(CONTINUED);
        expect(within(panel).getByText(ASKED)).toBeDefined();
      } finally {
        phase = "done";
        release();
      }
      await waitFor(() =>
        expect(
          document.querySelector(`[data-message-id="${id}-seq-3"]`),
        ).not.toBeNull(),
      );
      expect(within(panel).getByText(ASKED)).toBeDefined();
      expect(within(panel).getByText(CONTINUED)).toBeDefined();
    },
    startTurn() {
      phase = "running";
    },
  };
}
