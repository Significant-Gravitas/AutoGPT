import { KnownPicturesOnly } from "@/providers/known-pictures/known-pictures";
import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import type { ChainRow } from "../helpers";
import {
  FileCard,
  KeyValueList,
  OutputList,
  SearchResults,
  Terminal,
  TodoList,
} from "../ToolResultViews";

function row(output: unknown, input?: unknown): ChainRow {
  return {
    key: "tool",
    category: "other",
    text: "Tool",
    state: "done",
    output,
    input,
  };
}

describe("SearchResults", () => {
  afterEach(cleanup);

  it("renders linked results with their domain and an answer", () => {
    render(
      <SearchResults
        items={[{ title: "Wiki page", url: "https://en.wikipedia.org/wiki/X" }]}
        answer="Paris is the capital"
      />,
    );

    expect(screen.getByText("Paris is the capital")).toBeDefined();
    const link = screen.getByRole("link", { name: "Wiki page" });
    expect(link.getAttribute("href")).toBe("https://en.wikipedia.org/wiki/X");
    expect(screen.getByText("en.wikipedia.org")).toBeDefined();
  });

  it("labels each cited source with its [n] number, even when URLs repeat", () => {
    const consoleError = vi.spyOn(console, "error");
    render(
      <SearchResults
        items={[
          { n: 3, title: "First cite", url: "https://example.com/a" },
          { n: 12, title: "Same page again", url: "https://example.com/a" },
          { title: "Stored before numbering", url: "https://example.com/old" },
        ]}
        answer="Claim.[3] Another claim.[12]"
      />,
    );

    expect(screen.getByText("[3]")).toBeDefined();
    expect(screen.getByText("[12]")).toBeDefined();
    expect(screen.getAllByText(/^\[\d+\]$/)).toHaveLength(2);
    expect(
      screen
        .getByRole("link", { name: "Same page again" })
        .getAttribute("href"),
    ).toBe("https://example.com/a");
    expect(consoleError).not.toHaveBeenCalled();
    consoleError.mockRestore();
  });

  it("renders unlinked results as plain text", () => {
    render(<SearchResults items={[{ snippet: "Loose snippet" }]} />);

    expect(screen.getByText("Loose snippet")).toBeDefined();
    expect(screen.queryByRole("link")).toBeNull();
  });

  it("falls back to inline JSON for untitled results", () => {
    render(<SearchResults items={[{ score: 3 }]} />);

    expect(screen.getByText('{"score":3}')).toBeDefined();
  });

  it("swaps the favicon for a globe icon when it fails to load", () => {
    const { container } = render(
      <SearchResults
        items={[{ title: "Wiki page", url: "https://en.wikipedia.org/wiki/X" }]}
      />,
    );

    const favicon = container.querySelector("img");
    expect(favicon).not.toBeNull();

    fireEvent.error(favicon as HTMLImageElement);

    expect(container.querySelector("img")).toBeNull();
  });

  it("asks no other site for its favicon where only known pictures show", () => {
    const { container } = render(
      <KnownPicturesOnly>
        <SearchResults
          items={[
            { title: "Wiki page", url: "https://en.wikipedia.org/wiki/X" },
          ]}
        />
      </KnownPicturesOnly>,
    );

    expect(screen.getByText("Wiki page")).toBeDefined();
    expect(container.querySelector("img")).toBeNull();
  });
});

describe("Terminal", () => {
  afterEach(cleanup);

  it("shows the command, stdout and a non-zero exit code", () => {
    render(
      <Terminal
        row={row({ stdout: "file.txt", exit_code: 2 }, { command: "ls" })}
      />,
    );

    expect(screen.getByText("ls")).toBeDefined();
    expect(screen.getByText("file.txt")).toBeDefined();
    expect(screen.getByText("exit 2")).toBeDefined();
  });

  it("hides the exit line for successful commands", () => {
    render(
      <Terminal
        row={row({ stdout: "ok", exit_code: 0 }, { command: "true" })}
      />,
    );

    expect(screen.getByText("ok")).toBeDefined();
    expect(screen.queryByText("exit 0")).toBeNull();
  });

  it("uses stderr when stdout is missing", () => {
    render(<Terminal row={row({ stderr: "boom" }, { command: "make" })} />);

    expect(screen.getByText("boom")).toBeDefined();
  });
});

describe("TodoList", () => {
  afterEach(cleanup);

  it("renders todos across statuses", () => {
    render(
      <TodoList
        row={row(
          { ok: true },
          {
            todos: [
              { content: "Task A", status: "completed" },
              { content: "Task B", status: "in_progress" },
              { activeForm: "Doing Task C", status: "pending" },
            ],
          },
        )}
      />,
    );

    expect(screen.getByText("Task A")).toBeDefined();
    expect(screen.getByText("Task B")).toBeDefined();
    expect(screen.getByText("Doing Task C")).toBeDefined();
  });

  it("falls back to the raw output when no todos exist", () => {
    render(<TodoList row={row({ note: "no todos" }, {})} />);

    expect(screen.getByText("Note")).toBeDefined();
    expect(screen.getByText("no todos")).toBeDefined();
  });
});

describe("FileCard", () => {
  afterEach(cleanup);

  it("shows the path, size and preview from the row", () => {
    render(
      <FileCard
        row={row(
          {
            size_bytes: 2048,
            mime_type: "image/png",
            preview: "binary preview",
          },
          { file_path: "chart.png" },
        )}
      />,
    );

    expect(screen.getByText("chart.png")).toBeDefined();
    expect(screen.getByText("2.0 KB")).toBeDefined();
    expect(screen.getByText("binary preview")).toBeDefined();
  });

  it("reads the path from the output when the input lacks one", () => {
    render(<FileCard row={row({ path: "out.txt", size: 12 })} />);

    expect(screen.getByText("out.txt")).toBeDefined();
    expect(screen.getByText("12 B")).toBeDefined();
  });

  it("falls back to key/value output without any path", () => {
    render(<FileCard row={row({ status: "deleted" })} />);

    expect(screen.getByText("Status")).toBeDefined();
    expect(screen.getByText("deleted")).toBeDefined();
  });
});

describe("OutputList", () => {
  afterEach(cleanup);

  it("labels items by name and prints values", () => {
    render(
      <OutputList
        items={[
          { name: "summary", value: "All good" },
          { value: "unnamed value" },
        ]}
      />,
    );

    expect(screen.getByText("summary")).toBeDefined();
    expect(screen.getByText("All good")).toBeDefined();
    expect(screen.getByText("Output 2")).toBeDefined();
    expect(screen.getByText("unnamed value")).toBeDefined();
  });
});

describe("KeyValueList", () => {
  afterEach(cleanup);

  it("renders humanized keys with inline values", () => {
    render(<KeyValueList value={{ status_code: 200, ok: true }} />);

    expect(screen.getByText("Status code")).toBeDefined();
    expect(screen.getByText("200")).toBeDefined();
    expect(screen.getByText("Ok")).toBeDefined();
    expect(screen.getByText("true")).toBeDefined();
  });

  it("renders plain strings as preformatted text", () => {
    render(<KeyValueList value="raw output" />);

    expect(screen.getByText("raw output")).toBeDefined();
  });

  // An MCP tool can answer with a number, a flag or a list as well as text.
  it.each([
    [42, "42"],
    [false, "false"],
    [["alpha", 2], '[ "alpha", 2 ]'],
  ])("renders the answer %j", (value, expected) => {
    const { container } = render(<KeyValueList value={value} />);

    expect(container.textContent?.replace(/\s+/g, " ").trim()).toBe(expected);
  });

  // The backend cuts long text short but sends a list whole, and printing it
  // adds a line per value.
  it("shows the start of a long list and says how long it is", () => {
    const value = Array.from({ length: 3_000 }, (_, i) => i);
    const printed = JSON.stringify(value, null, 2);
    const { container } = render(<KeyValueList value={value} />);

    expect(container.querySelector("p")?.textContent).toBe(
      printed.slice(0, 10_000),
    );
    expect(
      screen.getByText(
        `Preview of ${printed.length.toLocaleString()} characters`,
      ),
    ).toBeDefined();
  });

  it("says the rest of output the backend cut short is in the workspace", () => {
    render(
      <KeyValueList
        value={
          "<tool-output-truncated total_chars=90000>\nthe start\n</tool-output-truncated>"
        }
      />,
    );

    expect(screen.getByText("the start")).toBeDefined();
    expect(
      screen.getByText(
        "Preview of 90,000 characters — full output saved to the workspace",
      ),
    ).toBeDefined();
  });

  // The backend can cut an answer that opens with nothing but whitespace.
  it("says how long a cut answer is when its preview is blank", () => {
    const { container } = render(
      <KeyValueList
        value={
          "<tool-output-truncated total_chars=90000>\n \n</tool-output-truncated>"
        }
      />,
    );

    const notice = screen.getByText(
      "Preview of 90,000 characters — full output saved to the workspace",
    );
    expect([...container.querySelectorAll("p")]).toEqual([notice]);
  });

  // An opened result is never a blank panel.
  it.each([["   "], [{}], [[]], [null]])(
    "says nothing was found for a blank %j",
    (value) => {
      render(<KeyValueList value={value} />);

      expect(screen.getByText("Nothing found.")).toBeDefined();
    },
  );

  it("renders nothing while there is no output yet", () => {
    const { container } = render(<KeyValueList value={undefined} />);

    expect(container.firstChild).toBeNull();
  });
});
