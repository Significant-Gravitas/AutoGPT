import { HIDDEN_FROM_REPLAY } from "@/lib/replay-privacy";
import { describe, expect, it } from "vitest";
import type { ToolUIPart } from "ai";
import {
  act,
  fireEvent,
  render,
  screen,
} from "@/tests/integrations/test-utils";
import { GenericTool } from "../GenericTool";

function makePart(overrides: Record<string, unknown> = {}): ToolUIPart {
  return {
    type: "tool-bash_exec",
    toolCallId: "call-1",
    state: "input-streaming",
    input: { command: 'echo "hi"' },
    ...overrides,
  } as ToolUIPart;
}

describe("GenericTool", () => {
  it("shows a failed call's status and icon in the error colour", () => {
    const { container } = render(
      <GenericTool
        part={makePart({
          state: "output-error",
          input: {},
          errorText: "Something went wrong",
        })}
      />,
    );

    expect(
      screen.getByText("Command failed").classList.contains("text-error"),
    ).toBe(true);
    expect(container.querySelector("svg.text-error")).not.toBeNull();
  });

  it("shows a subtitle and no accordion while the tool is streaming", () => {
    const { container } = render(
      <GenericTool part={makePart({ state: "input-streaming" })} />,
    );
    expect(screen.queryByRole("button")).toBeNull();
    expect(container.textContent).toContain("Running");
  });

  it("renders exactly one row once output is available (accordion only, no loose status line)", () => {
    render(
      <GenericTool
        part={makePart({
          state: "output-available",
          input: { command: 'echo "starting simulation run 2"' },
          output: { exit_code: 1, stdout: "", stderr: "boom" },
        })}
      />,
    );
    // The accordion trigger is the only interactive element; no separate
    // MorphingTextAnimation status row is rendered alongside it.
    const triggers = screen.getAllByRole("button");
    expect(triggers.length).toBe(1);
    expect(triggers[0].textContent).toContain("Command failed (exit 1)");
  });

  it("shows 'status code N · <first line of stderr>' on non-zero exit", () => {
    render(
      <GenericTool
        part={makePart({
          state: "output-available",
          input: { command: "missing-bin" },
          output: {
            exit_code: 127,
            stdout: "",
            stderr: "bash: missing-bin: command not found\n",
          },
        })}
      />,
    );
    const trigger = screen.getByRole("button", { expanded: false });
    expect(trigger.textContent).toContain("Command failed (exit 127)");
    expect(trigger.textContent).toContain(
      "status code 127 · bash: missing-bin: command not found",
    );
  });

  it("falls back to bare 'status code N' when stderr is empty", () => {
    render(
      <GenericTool
        part={makePart({
          state: "output-available",
          output: { exit_code: 2, stdout: "", stderr: "" },
        })}
      />,
    );
    const trigger = screen.getByRole("button", { expanded: false });
    expect(trigger.textContent).toContain("status code 2");
    expect(trigger.textContent).not.toContain("·");
  });

  it("shows the stderr first line for a timed-out command", () => {
    render(
      <GenericTool
        part={makePart({
          state: "output-available",
          input: { command: "sleep 120" },
          output: {
            exit_code: -1,
            timed_out: true,
            stderr: "Timed out after 120s",
          },
        })}
      />,
    );
    const trigger = screen.getByRole("button", { expanded: false });
    expect(trigger.textContent).toContain("Command timed out");
    expect(trigger.textContent).toContain("Timed out after 120s");
    expect(trigger.textContent).not.toContain("sleep 120");
  });

  it("falls back to the command preview for legacy outputs missing exit_code/timed_out", () => {
    render(
      <GenericTool
        part={makePart({
          state: "output-available",
          input: { command: "echo hello" },
          output: { stdout: "hello\n" },
        })}
      />,
    );
    const trigger = screen.getByRole("button", { expanded: false });
    expect(trigger.textContent).toContain("echo hello");
  });

  it("prefers stdout first line on exit 0, falls back to 'completed'", () => {
    const { rerender } = render(
      <GenericTool
        part={makePart({
          state: "output-available",
          output: {
            exit_code: 0,
            stdout: "Hello, world!\nmore lines below\n",
            stderr: "",
          },
        })}
      />,
    );
    const trigger1 = screen.getByRole("button", { expanded: false });
    expect(trigger1.textContent).toContain("Hello, world!");
    expect(trigger1.textContent).not.toContain("more lines below");

    rerender(
      <GenericTool
        part={makePart({
          state: "output-available",
          output: { exit_code: 0, stdout: "", stderr: "" },
        })}
      />,
    );
    const trigger2 = screen.getByRole("button", { expanded: false });
    expect(trigger2.textContent).toContain("completed");
  });

  describe("web_search results rendering", () => {
    function makeWebSearchPart(
      results: Array<Record<string, unknown>>,
      query = "kimi k2.6",
      answer = "",
    ): ToolUIPart {
      return {
        type: "tool-web_search",
        toolCallId: "call-web-1",
        state: "output-available",
        input: { query },
        output: {
          type: "web_search_response",
          answer,
          results,
          query,
          search_requests: 1,
        },
      } as unknown as ToolUIPart;
    }

    it("renders an 'N search results' title and shows the query in the description", () => {
      render(
        <GenericTool
          part={makeWebSearchPart([
            {
              title: "Kimi K2.6 release notes",
              url: "https://example.com/kimi",
              snippet: "A fast model",
              page_age: "2 days ago",
            },
            {
              title: "Second result",
              url: "https://example.com/two",
              snippet: "Another snippet",
            },
          ])}
        />,
      );
      const trigger = screen.getByRole("button", { expanded: false });
      expect(trigger.textContent).toContain("2 search results");
      expect(trigger.textContent).toContain("kimi k2.6");

      fireEvent.click(trigger);

      const firstLink = screen.getByRole("link", {
        name: "Kimi K2.6 release notes",
      }) as HTMLAnchorElement;
      expect(firstLink.getAttribute("href")).toBe("https://example.com/kimi");
      expect(firstLink.getAttribute("target")).toBe("_blank");
      expect(firstLink.getAttribute("rel")).toBe("noopener noreferrer");
      expect(screen.queryByText("A fast model")).not.toBeNull();
      expect(screen.queryByText("2 days ago")).not.toBeNull();

      const secondLink = screen.getByRole("link", {
        name: "Second result",
      }) as HTMLAnchorElement;
      expect(secondLink.getAttribute("href")).toBe("https://example.com/two");
    });

    it("labels each cited source with its [n] and still renders older results without one", () => {
      render(
        <GenericTool
          part={makeWebSearchPart([
            {
              n: 3,
              title: "Cited source",
              url: "https://example.com/cited",
            },
            {
              title: "Legacy result",
              url: "https://example.com/legacy",
              snippet: "Legacy snippet",
              page_age: "1 week ago",
            },
          ])}
        />,
      );
      fireEvent.click(screen.getByRole("button", { expanded: false }));

      const citedRow = screen.getByRole("link", {
        name: "Cited source",
      }).parentElement as HTMLElement;
      expect(citedRow.textContent).toMatch(/^\[3\]Cited source/);

      const legacyRow = screen.getByRole("link", {
        name: "Legacy result",
      }).parentElement as HTMLElement;
      expect(legacyRow.textContent).not.toMatch(/\[\d+\]/);
      expect(screen.queryByText("Legacy snippet")).not.toBeNull();
      expect(screen.queryByText("1 week ago")).not.toBeNull();
    });

    it("uses singular 'search result' when there is exactly one result", () => {
      render(
        <GenericTool
          part={makeWebSearchPart([
            {
              title: "Only result",
              url: "https://example.com/only",
              snippet: "Lone snippet",
            },
          ])}
        />,
      );
      const trigger = screen.getByRole("button", { expanded: false });
      expect(trigger.textContent).toContain("1 search result");
      expect(trigger.textContent).not.toContain("1 search results");
    });

    it("handles an empty results array (0 search results)", () => {
      render(<GenericTool part={makeWebSearchPart([])} />);
      const trigger = screen.getByRole("button", { expanded: false });
      expect(trigger.textContent).toContain("0 search results");
    });

    it("renders an untitled non-link when a result has no url", () => {
      render(
        <GenericTool
          part={makeWebSearchPart([
            { title: "No URL entry", snippet: "Just text" },
          ])}
        />,
      );
      fireEvent.click(screen.getByRole("button", { expanded: false }));
      expect(screen.queryByRole("link")).toBeNull();
      expect(screen.queryByText("No URL entry")).not.toBeNull();
      expect(screen.queryByText("Just text")).not.toBeNull();
    });

    it("shows subtitle 'Searched \"…\"' once web_search output is available", () => {
      const { container } = render(
        <GenericTool
          part={makeWebSearchPart(
            [
              {
                title: "Kimi K2.6 release notes",
                url: "https://example.com/kimi",
                snippet: "A fast model",
              },
            ],
            "kimi k2.6",
          )}
        />,
      );
      // MorphingTextAnimation splits each character into its own span and
      // substitutes spaces with  , so assert on a normalized textContent
      // rather than the raw substring.
      const normalized = (container.textContent ?? "").replace(/ /g, " ");
      expect(normalized).toContain('Searched "kimi k2.6"');
    });

    it("renders the synthesised answer above the citations when present", () => {
      render(
        <GenericTool
          part={makeWebSearchPart(
            [
              { title: "Citation 1", url: "https://example.com/one" },
              { title: "Citation 2", url: "https://example.com/two" },
            ],
            "kimi k2.6 launch",
            "Kimi K2.6 launched on 2026-04-20 with SWE-Bench parity to Opus.",
          )}
        />,
      );
      fireEvent.click(screen.getByRole("button", { expanded: false }));
      expect(
        screen.getByText(/Kimi K2\.6 launched on 2026-04-20/),
      ).not.toBeNull();
    });

    it("uses '(untitled)' when a search result has no title", () => {
      render(
        <GenericTool
          part={makeWebSearchPart([
            { url: "https://example.com/x", snippet: "No title here" },
          ])}
        />,
      );
      fireEvent.click(screen.getByRole("button", { expanded: false }));
      const link = screen.getByRole("link", {
        name: "(untitled)",
      }) as HTMLAnchorElement;
      expect(link.getAttribute("href")).toBe("https://example.com/x");
    });
  });

  describe("getWebAccordionData non-results fallback", () => {
    function makeWebFetchPart(output: Record<string, unknown>): ToolUIPart {
      return {
        type: "tool-web_fetch",
        toolCallId: "call-fetch-1",
        state: "output-available",
        input: { url: "https://example.com/page" },
        output,
      } as unknown as ToolUIPart;
    }

    it("renders 'Web fetch' title when output has content instead of results", () => {
      render(
        <GenericTool part={makeWebFetchPart({ content: "fetched body" })} />,
      );
      const trigger = screen.getByRole("button", { expanded: false });
      expect(trigger.textContent).toContain("Web fetch");
      fireEvent.click(trigger);
      expect(screen.queryByText("fetched body")).not.toBeNull();
    });

    it("renders 'Response (N)' title when output has a status_code", () => {
      render(
        <GenericTool
          part={makeWebFetchPart({ status_code: 404, message: "not found" })}
        />,
      );
      const trigger = screen.getByRole("button", { expanded: false });
      expect(trigger.textContent).toContain("Response (404)");
    });

    it("falls back to MCP text blocks when direct content is absent", () => {
      render(
        <GenericTool
          part={makeWebFetchPart({
            content: [{ type: "text", text: "mcp body" }],
          })}
        />,
      );
      fireEvent.click(screen.getByRole("button", { expanded: false }));
      expect(screen.queryByText("mcp body")).not.toBeNull();
    });
  });
});

// Every tool category maps to its own Hugeicons glyph in both the status row
// (ToolIcon) and the accordion header (AccordionIcon). The icon is picked by a
// switch on the category, so a mis-mapped or undefined import silently renders
// nothing rather than failing loudly — assert on the glyph geometry.
describe("GenericTool icons", () => {
  const CATEGORY_TOOLS: [string, string][] = [
    ["bash", "bash_exec"],
    ["web", "web_search"],
    ["browser", "browser_navigate"],
    ["file-read", "read_file"],
    ["file-write", "write_file"],
    ["file-delete", "delete_workspace_file"],
    ["file-list", "glob"],
    ["search", "grep"],
    ["edit", "edit_file"],
    ["todo", "TodoWrite"],
    ["agent", "Agent"],
    ["other", "some_unknown_tool"],
  ];

  function iconShapes(root: HTMLElement) {
    return Array.from(root.querySelectorAll("svg")).map((svg) =>
      Array.from(svg.querySelectorAll("path,circle,rect,line,polyline"))
        .map((n) => n.getAttribute("d") ?? n.outerHTML)
        .join("|"),
    );
  }

  function renderCategory(toolName: string) {
    return render(
      <GenericTool
        part={
          {
            type: `tool-${toolName}`,
            toolCallId: "call-icons",
            state: "output-available",
            input: { command: "x", todos: [], path: "a.txt", query: "q" },
            output: { message: "done" },
          } as unknown as ToolUIPart
        }
      />,
    );
  }

  it.each(CATEGORY_TOOLS)(
    "renders a status icon and an accordion icon for the %s category",
    (_category, toolName) => {
      const { container } = renderCategory(toolName);
      const shapes = iconShapes(container).filter(Boolean);
      // One for the status row, one for the accordion header.
      expect(shapes.length).toBeGreaterThanOrEqual(2);
    },
  );

  it("gives each tool category a distinct glyph", () => {
    const seen = new Map<string, string>();
    for (const [category, toolName] of CATEGORY_TOOLS) {
      const { container, unmount } = renderCategory(toolName);
      const shape = iconShapes(container).filter(Boolean)[0];
      expect(shape).toBeTruthy();
      seen.set(category, shape);
      unmount();
    }
    // file-read and file-write intentionally share the "file" glyph; every
    // other category must be visually distinguishable from the rest.
    const shapes = [...seen.entries()]
      .filter(([c]) => c !== "file-write")
      .map(([, s]) => s);
    expect(new Set(shapes).size).toBe(shapes.length);
  });

  it("renders the compaction icon without an accordion", () => {
    const { container } = renderCategory("context_compaction");
    expect(iconShapes(container).filter(Boolean).length).toBe(1);
    expect(screen.queryByRole("button")).toBeNull();
  });

  it("swaps in the alert glyph when the tool errored", () => {
    const { container: ok } = renderCategory("bash_exec");
    const okShape = iconShapes(ok).filter(Boolean)[0];

    const { container: bad } = render(
      <GenericTool
        part={
          {
            type: "tool-bash_exec",
            toolCallId: "call-err",
            state: "output-error",
            input: { command: "x" },
            output: { message: "boom" },
          } as unknown as ToolUIPart
        }
      />,
    );
    const badShape = iconShapes(bad).filter(Boolean)[0];

    expect(badShape).toBeTruthy();
    expect(badShape).not.toBe(okShape);
  });

  it("says an empty file search found nothing instead of printing []", () => {
    render(
      <GenericTool
        part={makePart({
          type: "tool-Glob",
          state: "output-available",
          input: { pattern: "**/*.csv" },
          output: { content: [{ type: "text", text: "[]" }] },
        })}
      />,
    );
    fireEvent.click(screen.getByRole("button"));

    expect(screen.getByText("Nothing found.")).toBeDefined();
    expect(document.body.textContent).not.toContain("[]");
  });

  it("shows a read file's own text even when it is []", () => {
    render(
      <GenericTool
        part={makePart({
          type: "tool-Read",
          state: "output-available",
          input: { file_path: "empty.json" },
          output: { content: "[]" },
        })}
      />,
    );
    fireEvent.click(screen.getByRole("button"));

    expect(screen.queryByText("Nothing found.")).toBeNull();
    expect(document.body.textContent).toContain("[]");
  });

  it("says an unknown tool's empty MCP answer found nothing", () => {
    render(
      <GenericTool
        part={makePart({
          type: "tool-some_mcp_lookup",
          state: "output-available",
          input: {},
          output: { content: [{ type: "text", text: " [] " }] },
        })}
      />,
    );
    fireEvent.click(screen.getByRole("button"));

    expect(screen.getAllByText("Nothing found.").length).toBeGreaterThan(0);
    expect(document.body.textContent).not.toContain("[]");
  });
});

describe("GenericTool full command on hover", () => {
  const LONG =
    "docker compose -f docker-compose.platform.yml up -d --build --force-recreate backend rest_server";

  async function hover(el: HTMLElement) {
    await act(async () => {
      fireEvent.pointerMove(el, { pointerType: "mouse" });
      fireEvent.focus(el);
    });
  }

  it.each([
    ["input-streaming", "Running"],
    ["output-available", "Ran"],
  ])("shows the whole command for a long one while %s", async (state, verb) => {
    render(
      <GenericTool
        part={makePart({
          state,
          input: { command: LONG },
          output: { stdout: "ok", exit_code: 0 },
        })}
      />,
    );
    const text = screen.getByText(new RegExp(`^${verb}: .+\\u2026$`));
    expect(text.textContent).not.toContain("rest_server");
    await hover(text.parentElement as HTMLElement);
    const tip = await screen.findByTestId("tool-full-text");
    expect(tip.textContent).toBe(`${verb}: ${LONG}`);
  });

  it("keeps the hover out of session replays", async () => {
    const url =
      "https://backend.agpt.co/api/integrations/generic_webhook/webhooks/wh-1/ingress";
    render(
      <GenericTool part={makePart({ input: { command: `curl ${url}` } })} />,
    );
    await hover(screen.getByText(/Running:/).parentElement as HTMLElement);
    const tip = await screen.findByTestId("tool-full-text");
    expect(tip.textContent).toContain(url);
    document
      .querySelectorAll(`.${HIDDEN_FROM_REPLAY}`)
      .forEach((hidden) => hidden.remove());
    // What a recording still sees, attributes included.
    expect(document.documentElement.outerHTML).not.toContain(url);
  });

  it("adds no hover for a command that already fits", async () => {
    render(<GenericTool part={makePart()} />);
    await hover(screen.getByText(/Running:/).parentElement as HTMLElement);
    expect(screen.queryByTestId("tool-full-text")).toBeNull();
  });

  it("cuts a very long command in the hover at 2000 characters", async () => {
    const huge = "x".repeat(5000);
    render(<GenericTool part={makePart({ input: { command: huge } })} />);
    await hover(screen.getByText(/Running:/).parentElement as HTMLElement);
    const tip = await screen.findAllByTestId("tool-full-text");
    expect(tip[0].textContent?.length).toBe(2000);
  });
});
