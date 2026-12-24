import { describe, expect, it, vi } from "vitest";
import {
  answerText,
  appLink,
  asItems,
  asObject,
  dictToOutputItems,
  formatBytes,
  formatWhen,
  humanizeKey,
  inline,
  integrationIconSrc,
  isLegacyScheduleReply,
  isWebhookIngressUrl,
  resultItemKey,
  safeHostname,
  scheduleDetail,
  scheduleFromRunOutput,
  str,
  stripBaseFields,
} from "../resultHelpers";

describe("a run_agent call's schedule", () => {
  const created = {
    type: "schedule_created",
    schedule_id: "sched/1",
    name: "Morning digest",
    graph_name: "Daily Digest",
    library_agent_id: "lib 1",
    next_run_time: "2026-08-21T10:00:00Z",
  };

  it("says when the call found the schedule already there", () => {
    const again = scheduleFromRunOutput(
      { ...created, already_scheduled: true },
      null,
    );
    const fresh = scheduleFromRunOutput(created, null);

    expect(again && scheduleDetail(again)).toBe(
      "Already scheduled · Runs Daily Digest",
    );
    expect(fresh && scheduleDetail(fresh)).toBe("Runs Daily Digest");
  });

  it("encodes the ids in its link", () => {
    expect(scheduleFromRunOutput(created, null)?.href).toBe(
      "/library/agents/lib%201?activeTab=scheduled&activeItem=sched%2F1",
    );
  });

  it.each([
    [
      "/library/agents/lib-1?activeTab=scheduled",
      "/library/agents/lib-1?activeTab=scheduled",
    ],
    ["https://elsewhere.example/x", null],
    ["//elsewhere.example/x", null],
    ["/\\elsewhere.example/x", null],
  ])("links without an id only to a page of the app: %s", (link, href) => {
    const withoutID = { ...created, library_agent_id: undefined };

    expect(
      scheduleFromRunOutput({ ...withoutID, library_agent_link: link }, null)
        ?.href,
    ).toBe(href);
    expect(appLink(link)).toBe(href);
  });

  it.each([
    [{ type: "execution_started", status: "SCHEDULED" }, true],
    [{ type: "execution_started", status: "scheduled" }, true],
    [{ type: "execution_started", status: "RUNNING" }, false],
    [{ type: "schedule_created", status: "SCHEDULED" }, false],
  ])("tells an old schedule reply from a run: %o", (output, legacy) => {
    expect(isLegacyScheduleReply(output)).toBe(legacy);
  });
});

describe("asObject", () => {
  it("accepts records and JSON-encoded records", () => {
    expect(asObject({ ok: true })).toEqual({ ok: true });
    expect(asObject('{"ok":true}')).toEqual({ ok: true });
  });

  it("rejects arrays, including JSON-encoded arrays", () => {
    expect(asObject(["value"])).toBeNull();
    expect(asObject('["value"]')).toBeNull();
  });

  it("rejects malformed JSON and non-object primitives", () => {
    expect(asObject("not json")).toBeNull();
    expect(asObject(null)).toBeNull();
    expect(asObject(42)).toBeNull();
    expect(asObject("42")).toBeNull();
  });
});

describe("str", () => {
  it("returns the first non-empty string across candidate keys", () => {
    expect(str({ a: "", b: "   ", c: "value" }, "a", "b", "c")).toBe("value");
  });

  it("skips non-string values and returns null when nothing matches", () => {
    expect(str({ a: 3, b: true }, "a", "b")).toBeNull();
    expect(str({}, "missing")).toBeNull();
  });
});

describe("asItems", () => {
  it("returns null for non-arrays and empty arrays", () => {
    expect(asItems({ length: 1 })).toBeNull();
    expect(asItems([])).toBeNull();
    expect(asItems("nope")).toBeNull();
  });

  it("wraps primitive entries as value records", () => {
    expect(asItems(["a", { id: "1" }])).toEqual([{ value: "a" }, { id: "1" }]);
  });
});

describe("stripBaseFields", () => {
  it("removes the response envelope fields only", () => {
    expect(
      stripBaseFields({
        type: "done",
        message: "ok",
        session_id: "s1",
        result: 5,
      }),
    ).toEqual({ result: 5 });
  });

  it("drops a name that only echoes the discriminator", () => {
    // no_results repeats its own type in `name`. Left in, it renders as a
    // "Name no_results" row and makes the object two-keyed, so the card that
    // handles a lone string array never runs and the suggestions come out raw.
    expect(
      stripBaseFields({
        type: "no_results",
        message: "Nothing found",
        suggestions: ["Try broader keywords"],
        name: "no_results",
      }),
    ).toEqual({ suggestions: ["Try broader keywords"] });
  });

  it("keeps a name that is real payload", () => {
    // A folder, file, or block is named, and that name is the answer. It is
    // only envelope when it repeats the type.
    expect(
      stripBaseFields({
        type: "folder_created",
        message: "Created",
        name: "Testing",
        id: "f1",
      }),
    ).toEqual({ name: "Testing", id: "f1" });
  });
});

describe("resultItemKey", () => {
  it("prefers the highest-priority identifying field", () => {
    expect(resultItemKey({ name: "n", id: "abc" }, 0)).toBe("id:abc");
    expect(resultItemKey({ url: "https://x", title: "t" }, 0)).toBe(
      "url:https://x",
    );
    expect(resultItemKey({ execution_id: 7 }, 0)).toBe("execution_id:7");
  });

  it("falls back to the index with inline content", () => {
    expect(resultItemKey({ other: true }, 3)).toBe('item:3:{"other":true}');
  });
});

describe("humanizeKey", () => {
  it("replaces underscores and capitalizes the first letter", () => {
    expect(humanizeKey("status_code")).toBe("Status code");
    expect(humanizeKey("ok")).toBe("Ok");
  });
});

describe("safeHostname", () => {
  it("returns a display hostname for valid URLs", () => {
    expect(safeHostname("https://www.example.com/path")).toBe("example.com");
  });

  it("returns null for invalid URLs", () => {
    expect(safeHostname("not a URL")).toBeNull();
  });
});

describe("integrationIconSrc", () => {
  it("normalizes allowed provider characters", () => {
    expect(integrationIconSrc("Google Maps")).toBe(
      "/integrations/google_maps.png",
    );
    expect(integrationIconSrc("../../Google Maps?<script>")).toBe(
      "/integrations/google_mapsscript.png",
    );
  });

  it("rejects providers without safe characters", () => {
    expect(integrationIconSrc("../../")).toBeNull();
  });

  it("maps MCP catalog provider slugs to their service logos", () => {
    expect(integrationIconSrc("mcp_amplitude")).toBe(
      "/integrations/amplitude.png",
    );
    expect(integrationIconSrc("mcp_linear")).toBe("/integrations/linear.png");
    expect(integrationIconSrc("mcp_agentmail")).toBe(
      "/integrations/agent_mail.png",
    );
    expect(integrationIconSrc("constructor")).toBe(
      "/integrations/constructor.png",
    );
    expect(integrationIconSrc("mcp_")).toBeNull();
  });
});

describe("result formatting", () => {
  it("flattens single-value block outputs", () => {
    expect(dictToOutputItems({ result: ["done"], count: [1, 2] })).toEqual([
      { name: "result", value: "done" },
      { name: "count", value: [1, 2] },
    ]);
  });

  it("truncates long inline JSON values", () => {
    expect(inline({ value: "x".repeat(150) })).toHaveLength(121);
    expect(inline({ value: "x".repeat(150) })).toMatch(/…$/);
  });

  it("formats byte units", () => {
    expect(formatBytes(12)).toBe("12 B");
    expect(formatBytes(1536)).toBe("1.5 KB");
    expect(formatBytes(1572864)).toBe("1.5 MB");
  });

  it("returns invalid date values unchanged", () => {
    expect(formatWhen("not-a-date")).toBe("not-a-date");
  });

  it("formats valid dates for display", () => {
    const formatted = formatWhen("2026-08-21T10:00:00Z");
    expect(formatted).not.toBe("2026-08-21T10:00:00Z");
    expect(formatted).toMatch(/\d/);
  });

  it("returns null for empty output dictionaries", () => {
    expect(dictToOutputItems({})).toBeNull();
    expect(dictToOutputItems(["a"])).toBeNull();
    expect(dictToOutputItems("text")).toBeNull();
  });

  it("stringifies inline primitives", () => {
    expect(inline("text")).toBe("text");
    expect(inline(3)).toBe("3");
    expect(inline(false)).toBe("false");
  });
});

describe("isWebhookIngressUrl", () => {
  it("matches backend webhook ingress URLs", () => {
    expect(
      isWebhookIngressUrl(
        "https://backend.agpt.co/api/integrations/generic_webhook/webhooks/wh-1/ingress",
      ),
    ).toBe(true);
  });

  it("ignores ordinary links", () => {
    expect(isWebhookIngressUrl("https://example.com/webhooks/docs")).toBe(
      false,
    );
    expect(
      isWebhookIngressUrl("https://example.com/webhooks/wh-1/ingress-guide"),
    ).toBe(false);
  });
});

describe("answerText", () => {
  // A panel renders again on every update to its chat, and printing a long
  // list each time is wasted work.
  it("prints a list once however often its panel renders", () => {
    const list = Array.from({ length: 3_000 }, (_, i) => i);
    const stringify = vi.spyOn(JSON, "stringify");
    try {
      const first = answerText(list);

      expect(answerText(list)).toBe(first);
      expect(stringify).toHaveBeenCalledTimes(1);
    } finally {
      stringify.mockRestore();
    }
  });
});
