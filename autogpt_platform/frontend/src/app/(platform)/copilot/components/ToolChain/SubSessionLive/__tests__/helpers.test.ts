import type { SessionDetailResponse } from "@/app/api/__generated__/models/sessionDetailResponse";
import { getExpertsLabels } from "@/services/experts/experts-label";
import { describe, expect, it } from "vitest";
import {
  collectCurrentTurn,
  getLiveNotice,
  liveStatusOf,
  toMiniRow,
} from "../helpers";

function makeSession(
  overrides: Partial<SessionDetailResponse> = {},
): SessionDetailResponse {
  return {
    id: "sub-1",
    created_at: "2026-08-21T00:00:00Z",
    updated_at: "2026-08-21T00:00:00Z",
    user_id: "u-1",
    messages: [],
    ...overrides,
  };
}

describe("SubSessionLive helpers", () => {
  describe("getLiveNotice", () => {
    it("returns the error notice before paused when both are true", () => {
      expect(getLiveNotice({ isError: true, isPaused: true })).toBe(
        "Couldn't load live updates",
      );
    });

    it("returns the paused notice when only paused", () => {
      expect(getLiveNotice({ isError: false, isPaused: true })).toBe(
        "Live updates paused",
      );
    });

    it("returns null when neither error nor paused", () => {
      expect(getLiveNotice({ isError: false, isPaused: false })).toBeNull();
    });
  });

  describe("collectCurrentTurn", () => {
    it("returns empty steps and null text for empty or malformed messages", () => {
      expect(collectCurrentTurn(makeSession())).toEqual({
        steps: [],
        latestText: null,
      });

      const malformed = makeSession({
        messages: null as unknown as SessionDetailResponse["messages"],
      });
      expect(collectCurrentTurn(malformed)).toEqual({
        steps: [],
        latestText: null,
      });
    });

    it("scopes steps and text to messages after the last user message", () => {
      const session = makeSession({
        messages: [
          { role: "user", content: "first turn" },
          {
            role: "assistant",
            content: "old answer",
            tool_calls: [
              { id: "old", function: { name: "web_search", arguments: "{}" } },
            ],
          },
          { role: "user", content: "second turn" },
          {
            role: "assistant",
            content: "   ",
            tool_calls: [
              null,
              { id: "blank", function: { name: "   ", arguments: "{}" } },
              {
                id: "tc-1",
                display_name: "Search docs",
                function: {
                  name: "web_search",
                  arguments: '{"query":"autogpt"}',
                },
              },
              {
                id: "tc-2",
                function: { name: "bad_json_tool", arguments: "{not json" },
              },
              {
                id: "tc-3",
                function: { name: "object_args_tool", arguments: { ok: true } },
              },
              {
                id: "tc-4",
                function: { name: "null_args_tool", arguments: null },
              },
            ],
          },
          { role: "tool", tool_call_id: "tc-1", content: '{"hits":2}' },
          { role: "assistant", content: "  Done searching.  " },
        ],
      });

      expect(collectCurrentTurn(session)).toEqual({
        steps: [
          {
            name: "web_search",
            input: { query: "autogpt" },
            displayName: "Search docs",
            output: '{"hits":2}',
          },
          {
            name: "bad_json_tool",
            input: {},
            displayName: undefined,
            output: undefined,
          },
          {
            name: "object_args_tool",
            input: { ok: true },
            displayName: undefined,
            output: undefined,
          },
          {
            name: "null_args_tool",
            input: {},
            displayName: undefined,
            output: undefined,
          },
        ],
        latestText: "Done searching.",
      });
    });
  });

  describe("toMiniRow", () => {
    const labels = getExpertsLabels(false);

    it("maps running and done steps to ChainRow entries", () => {
      const running = toMiniRow(
        { name: "custom_unlisted_tool", input: { a: 1 } },
        0,
        true,
        labels,
      );
      expect(running).toMatchObject({
        key: "live-custom_unlisted_tool-0",
        state: "running",
        tool: "custom_unlisted_tool",
        input: { a: 1 },
      });
      expect(running.text.length).toBeGreaterThan(0);

      const done = toMiniRow(
        { name: "custom_unlisted_tool", input: {} },
        2,
        false,
        labels,
      );
      expect(done).toMatchObject({
        key: "live-custom_unlisted_tool-2",
        state: "done",
        tool: "custom_unlisted_tool",
        input: {},
      });
    });
  });

  describe("liveStatusOf", () => {
    it("returns running whenever an active stream is present", () => {
      expect(
        liveStatusOf(
          makeSession({
            chat_status: "idle",
            active_stream: { turn_id: "t-1", last_message_id: "m-1" },
          }),
        ),
      ).toBe("running");
    });

    it("preserves running and queued case-insensitively", () => {
      expect(liveStatusOf(makeSession({ chat_status: "RUNNING" }))).toBe(
        "running",
      );
      expect(liveStatusOf(makeSession({ chat_status: "Queued" }))).toBe(
        "queued",
      );
    });

    it("maps idle and missing chat_status to completed", () => {
      expect(liveStatusOf(makeSession({ chat_status: "idle" }))).toBe(
        "completed",
      );
      expect(liveStatusOf(makeSession({ chat_status: undefined }))).toBe(
        "completed",
      );
    });
  });
});
