import { getListExpertIdentitiesMockHandler } from "@/app/api/__generated__/endpoints/experts/experts.msw";
import { server } from "@/mocks/mock-server";
import { render, screen } from "@/tests/integrations/test-utils";
import { describe, expect, it } from "vitest";
import type { ChainRow } from "../helpers";
import { ToolResult } from "../ToolResult";

function row(
  tool: string,
  output: unknown,
  state: ChainRow["state"] = "done",
): ChainRow {
  return { key: tool, category: "team", text: tool, state, tool, output };
}

const REVIEWER = {
  id: "exp-ada",
  name: "Ada",
  role: "Chief of Staff",
  avatar_url: null,
  color: "",
};

describe("consult_teammate verdict card", () => {
  it("shows a pass verdict with its reason", () => {
    render(
      <ToolResult
        row={row("consult_teammate", {
          type: "team_consult",
          message: "Ada ruled: PASS.",
          verdict: "pass",
          reason: "Every commitment is covered by the authority given.",
          quotes: [],
          reviewer: REVIEWER,
        })}
      />,
    );

    expect(screen.getByText("Ada")).toBeDefined();
    expect(screen.getByText("Chief of Staff")).toBeDefined();
    expect(screen.getByText("No objection")).toBeDefined();
    expect(
      screen.getByText("Every commitment is covered by the authority given."),
    ).toBeDefined();
  });

  it("shows tag-escaped ruling text as the auditor wrote it", () => {
    render(
      <ToolResult
        row={row("consult_teammate", {
          type: "team_consult",
          message: "Ada ruled: BLOCK.",
          verdict: "block",
          reason: "The draft adds a &lt;script&gt; tag.",
          quotes: ["&lt;script src=x&gt;&lt;/script&gt;"],
          reviewer: REVIEWER,
        })}
      />,
    );

    expect(screen.getByText("The draft adds a <script> tag.")).toBeDefined();
    expect(screen.getByText("<script src=x></script>")).toBeDefined();
  });

  it("keeps literal entity text the auditor wrote", () => {
    render(
      <ToolResult
        row={row("consult_teammate", {
          type: "team_consult",
          message: "Ada ruled: BLOCK.",
          verdict: "block",
          reason: "Writes &amp;lt; where it means &lt; &amp; more.",
          quotes: [],
          reviewer: REVIEWER,
        })}
      />,
    );

    expect(
      screen.getByText("Writes &lt; where it means < & more."),
    ).toBeDefined();
  });

  it("shows a block verdict with the offending lines quoted", () => {
    render(
      <ToolResult
        row={row("consult_teammate", {
          type: "team_consult",
          message: "Ada ruled: BLOCK.",
          verdict: "block",
          reason: "Two commitments are not covered by the authority given.",
          quotes: [
            "The duplicate June charge is refunded.",
            "will be fixed by Friday, 2026-06-13.",
          ],
          reviewer: REVIEWER,
        })}
      />,
    );

    expect(screen.getByText("Blocked")).toBeDefined();
    expect(
      screen.getByText("The duplicate June charge is refunded."),
    ).toBeDefined();
    expect(
      screen.getByText("will be fixed by Friday, 2026-06-13."),
    ).toBeDefined();
  });

  it("shows an insufficient verdict with no quotes rendered", () => {
    render(
      <ToolResult
        row={row("consult_teammate", {
          type: "team_consult",
          message: "Ada could not be reached.",
          verdict: "insufficient",
          reason: "Ada could not be reached for a verdict.",
          quotes: [],
          reviewer: REVIEWER,
        })}
      />,
    );

    expect(screen.getByText("Not checked")).toBeDefined();
    expect(screen.queryByRole("list")).toBeNull();
  });

  it("renders the ruling as text, never as markup", () => {
    const reason = "**bold** <b>tag</b> [link](https://x.test)";
    const quote = '<img src=x onerror="boom()"> the refund line';
    render(
      <ToolResult
        row={row("consult_teammate", {
          type: "team_consult",
          message: "Ada ruled: BLOCK.",
          verdict: "block",
          reason,
          quotes: [quote],
          reviewer: REVIEWER,
        })}
      />,
    );

    // Both strings are model output conditioned on a user-editable Soul, so
    // each must reach the page whole, as characters, creating no elements of
    // its own. A markdown or HTML renderer splits the match and fails here.
    for (const text of [reason, quote]) {
      const element = screen.getByText(text);
      expect(element.textContent).toBe(text);
      expect(element.querySelector("*")).toBeNull();
    }
  });

  it("renders nothing while the tool is still running with no output yet", () => {
    const { container } = render(
      <ToolResult row={row("consult_teammate", undefined, "running")} />,
    );

    expect(container.textContent).toBe("");
  });

  it("renders nothing for an unrecognised verdict", () => {
    const { container } = render(
      <ToolResult
        row={row("consult_teammate", {
          type: "team_consult",
          message: "malformed",
          verdict: "maybe",
          reviewer: REVIEWER,
        })}
      />,
    );

    expect(container.textContent).toBe("");
  });

  it("renders nothing without a reviewer", () => {
    const { container } = render(
      <ToolResult
        row={row("consult_teammate", {
          type: "team_consult",
          message: "malformed",
          verdict: "pass",
        })}
      />,
    );

    expect(container.textContent).toBe("");
  });

  it("names the reviewer by their job title from the roster", async () => {
    server.use(
      getListExpertIdentitiesMockHandler([
        {
          id: "exp-ada",
          name: "Ada",
          avatar_url: null,
          role: "Chief of Staff",
          job_title: "Head of Operations",
          is_archived: false,
        },
      ]),
    );

    render(
      <ToolResult
        row={row("consult_teammate", {
          type: "team_consult",
          message: "Ada ruled: PASS.",
          verdict: "pass",
          reason: "Fine.",
          quotes: [],
          reviewer: REVIEWER,
        })}
      />,
    );

    expect(await screen.findByText("Head of Operations")).toBeDefined();
    expect(screen.queryByText("Chief of Staff")).toBeNull();
  });

  it("shows a known role by its title when there is no job title", () => {
    server.use(getListExpertIdentitiesMockHandler([]));

    render(
      <ToolResult
        row={row("consult_teammate", {
          type: "team_consult",
          message: "Ada ruled: PASS.",
          verdict: "pass",
          reason: "Fine.",
          quotes: [],
          reviewer: { ...REVIEWER, role: "Market & Competitor Intelligence" },
        })}
      />,
    );

    expect(screen.getByText("Market Research Analyst")).toBeDefined();
    expect(screen.queryByText("Market & Competitor Intelligence")).toBeNull();
  });
});
