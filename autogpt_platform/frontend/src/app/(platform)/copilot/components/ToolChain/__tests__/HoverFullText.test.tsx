import {
  act,
  fireEvent,
  render,
  screen,
} from "@/tests/integrations/test-utils";
import { afterEach, describe, expect, it, vi } from "vitest";
import { ChainRowView } from "../ChainRowView";
import type { ChainRow } from "../helpers";

const LONG =
  "Ran: docker compose -f docker-compose.platform.yml up -d --build --force-recreate backend rest_server";

function row(overrides: Partial<ChainRow>): ChainRow {
  return {
    key: "row-1",
    category: "other",
    text: LONG,
    state: "done",
    ...overrides,
  };
}

async function hover(el: HTMLElement) {
  await act(async () => {
    fireEvent.pointerMove(el, { pointerType: "mouse" });
    fireEvent.focus(el);
  });
}

function widthOfEveryElement(scrollWidth: number, clientWidth: number) {
  vi.spyOn(HTMLElement.prototype, "scrollWidth", "get").mockReturnValue(
    scrollWidth,
  );
  vi.spyOn(HTMLElement.prototype, "clientWidth", "get").mockReturnValue(
    clientWidth,
  );
}

afterEach(() => {
  vi.restoreAllMocks();
});

describe("ChainRowView full line on hover", () => {
  it("shows the whole line when the browser has cut it", async () => {
    widthOfEveryElement(600, 200);
    render(<ChainRowView row={row({})} isLast />);

    await hover(screen.getByText(LONG).parentElement as HTMLElement);

    const tip = await screen.findAllByTestId("tool-full-text");
    expect(tip[0].textContent).toBe(LONG);
    // The row keeps its inline text.
    expect(screen.getAllByText(LONG).length).toBeGreaterThan(0);
  });

  it("adds no hover for a line that fits", async () => {
    widthOfEveryElement(100, 200);
    render(<ChainRowView row={row({ text: "Ran: ls" })} isLast />);

    await hover(screen.getByText("Ran: ls").parentElement as HTMLElement);

    expect(screen.queryByTestId("tool-full-text")).toBeNull();
  });

  it("shows the rest of a line that was cut in code, even if it fits", async () => {
    widthOfEveryElement(100, 200);
    render(
      <ChainRowView
        row={row({
          text: "Ran: docker compose -f docker-compose…",
          fullText: LONG,
        })}
        isLast
      />,
    );

    await hover(
      screen.getByText("Ran: docker compose -f docker-compose…")
        .parentElement as HTMLElement,
    );

    const tip = await screen.findAllByTestId("tool-full-text");
    expect(tip[0].textContent).toBe(LONG);
  });

  it("cuts a very long line in the hover at 2000 characters", async () => {
    widthOfEveryElement(600, 200);
    const huge = "x".repeat(5000);
    render(<ChainRowView row={row({ text: huge })} isLast />);

    await hover(screen.getByText(huge).parentElement as HTMLElement);

    const tip = await screen.findAllByTestId("tool-full-text");
    expect(tip[0].textContent?.length).toBe(2000);
  });

  it("lets a long hover scroll instead of clipping it", async () => {
    widthOfEveryElement(600, 200);
    render(<ChainRowView row={row({})} isLast />);

    await hover(screen.getByText(LONG).parentElement as HTMLElement);

    const tip = (await screen.findAllByTestId("tool-full-text"))[0];
    expect(tip.className).toContain("overflow-y-auto");
    expect(tip.className).toContain("max-h-96");
    expect(tip.className).toContain("pointer-events-auto");
  });

  it("keeps the hover open when the pointer leaves the line for it", async () => {
    widthOfEveryElement(600, 200);
    render(<ChainRowView row={row({})} isLast />);
    const trigger = screen.getByText(LONG).parentElement as HTMLElement;

    await hover(trigger);
    await screen.findAllByTestId("tool-full-text");
    await act(async () => {
      fireEvent.pointerLeave(trigger, { pointerType: "mouse" });
    });

    // Radix closes at once on leaving the trigger unless the content is
    // hoverable, and then the pointer could never reach the scrollbar.
    expect(screen.queryAllByTestId("tool-full-text")).not.toHaveLength(0);
  });
});
