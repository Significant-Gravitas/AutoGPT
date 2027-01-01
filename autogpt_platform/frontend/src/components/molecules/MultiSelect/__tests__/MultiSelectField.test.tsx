import { expectTypingKept } from "@/tests/integrations/typing";
import {
  act,
  fireEvent,
  render,
  screen,
  waitFor,
  within,
} from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { type FormEvent, Fragment, StrictMode, useState } from "react";
import { afterEach, describe, expect, it, onTestFinished, vi } from "vitest";
import {
  MultiSelector,
  MultiSelectorContent,
  MultiSelectorInput,
  MultiSelectorItem,
  MultiSelectorList,
  MultiSelectorTrigger,
} from "../MultiSelect";

const TEAMS = [
  { id: "t-1", name: "Design" },
  { id: "t-2", name: "Platform" },
  // Two teams may share a name.
  { id: "t-3", name: "Design" },
  { id: "t-4", name: "Sales" },
];

interface Props {
  initial?: string[];
  onChange?: (ids: string[]) => void;
  onHire?: () => void;
  alwaysOpen?: boolean;
  dir?: "ltr" | "rtl";
  onKeyDown?: () => void;
  onBlur?: () => void;
}

function HireFor({
  initial = [],
  onChange,
  onHire,
  alwaysOpen,
  ...props
}: Props) {
  const [values, setValues] = useState(initial);
  return (
    <>
      <MultiSelector
        variant="field"
        alwaysOpen={alwaysOpen}
        {...props}
        values={values}
        onValuesChange={(ids) => {
          setValues(ids);
          onChange?.(ids);
        }}
        describeValue={(id) => ({
          label: TEAMS.find((team) => team.id === id)?.name ?? "",
        })}
      >
        <MultiSelectorTrigger>
          <MultiSelectorInput aria-label="Hire for" />
        </MultiSelectorTrigger>
        <MultiSelectorContent>
          <MultiSelectorList
            emptyText={(typed) => `No team of yours matches “${typed}”.`}
          >
            {TEAMS.map(({ id, name }) => (
              <MultiSelectorItem
                key={id}
                value={id}
                searchText={name}
                disabled={name === "Sales"}
              >
                {name}
              </MultiSelectorItem>
            ))}
          </MultiSelectorList>
        </MultiSelectorContent>
      </MultiSelector>
      <button type="button" onClick={onHire}>
        Hire
      </button>
    </>
  );
}

function getField() {
  return screen.getByRole<HTMLInputElement>("combobox");
}

function getRows() {
  return screen.getAllByRole("option").map((row) => row.textContent);
}

function getChips() {
  return screen
    .queryAllByRole("button", { name: /^Remove / })
    .map((button) => button.getAttribute("aria-label"));
}

/** Stands in for the browser's; the function it returns reports every size. */
function stubResizeObserver() {
  const callbacks: (() => void)[] = [];
  vi.stubGlobal(
    "ResizeObserver",
    class {
      targets = new Set<Element>();
      constructor(callback: ResizeObserverCallback) {
        callbacks.push(() =>
          callback(
            [...this.targets].map(
              (target) => ({ target }) as unknown as ResizeObserverEntry,
            ),
            this as unknown as ResizeObserver,
          ),
        );
      }
      observe(target: Element) {
        this.targets.add(target);
      }
      unobserve(target: Element) {
        this.targets.delete(target);
      }
      disconnect() {
        this.targets.clear();
      }
    },
  );
  onTestFinished(() => void vi.unstubAllGlobals());
  return () => callbacks.forEach((notify) => notify());
}

// The test page has no layout: what is in the box wraps as it would there.
const BOX = 200;
const GAP = 6;
function mockChips(layout: { chip: number; count?: number }) {
  const { count = 36 } = layout;
  const getWidth = (element: HTMLElement) =>
    "chip" in element.dataset ? layout.chip : count;
  vi.spyOn(HTMLElement.prototype, "offsetTop", "get").mockImplementation(
    function (this: HTMLElement) {
      let [line, end] = [0, 0];
      for (const item of Array.from(this.parentElement?.children ?? [])) {
        if (!(item instanceof HTMLElement)) continue;
        const width = getWidth(item);
        if (end > 0 && end + GAP + width > BOX) [line, end] = [line + 1, 0];
        end += (end > 0 ? GAP : 0) + width;
        if (item === this) break;
      }
      return line * 38;
    },
  );
  vi.spyOn(HTMLElement.prototype, "offsetWidth", "get").mockImplementation(
    function (this: HTMLElement) {
      return getWidth(this);
    },
  );
  return layout;
}

afterEach(() => vi.restoreAllMocks());

describe("MultiSelector as a field", () => {
  it("stores ids and shows names, so two of one name stay apart", async () => {
    const onChange = vi.fn();
    render(<HireFor initial={["t-1"]} onChange={onChange} />);
    await userEvent.click(getField());

    const [first, , second] = screen.getAllByRole("option");
    expect(first.getAttribute("aria-checked")).toBe("true");
    expect(second.getAttribute("aria-checked")).toBe("false");
    await userEvent.click(second);
    expect(onChange).toHaveBeenLastCalledWith(["t-1", "t-3"]);
    expect(getChips()).toEqual(["Remove Design", "Remove Design"]);

    await userEvent.click(
      screen.getAllByRole("button", { name: "Remove Design" })[0],
    );
    expect(onChange).toHaveBeenLastCalledWith(["t-3"]);
  });

  it("draws a ticked row at full strength, with a tick box", async () => {
    render(<HireFor initial={["t-2"]} />);
    await userEvent.click(getField());

    const row = screen.getByRole("option", { name: "Platform" });
    expect(row.className).not.toMatch(/(^|\s)opacity-50/);
    expect(
      row
        .querySelector('[data-slot="multi-select-tick"]')
        ?.getAttribute("data-state"),
    ).toBe("checked");
  });

  it("can't tick a row that is switched off", async () => {
    const onChange = vi.fn();
    render(<HireFor onChange={onChange} />);
    await userEvent.type(getField(), "sales{Enter}");
    expect(getRows()).toEqual(["Sales"]);
    expect(onChange).not.toHaveBeenCalled();
  });

  it("changes a row once per press inside a form", async () => {
    const onChange = vi.fn();
    const onSubmit = vi.fn((event: FormEvent) => event.preventDefault());
    const { container } = render(
      <form onSubmit={onSubmit}>
        <HireFor onChange={onChange} />
      </form>,
    );
    await userEvent.click(getField());

    await userEvent.click(screen.getByRole("option", { name: "Platform" }));
    expect(onChange.mock.calls).toEqual([[["t-2"]]]);
    await userEvent.click(screen.getByRole("option", { name: "Platform" }));
    expect(onChange.mock.calls).toEqual([[["t-2"]], [[]]]);
    // The first row is the one the keys are on.
    await userEvent.type(getField(), "{Home}{Enter}");
    expect(onChange.mock.calls.slice(2)).toEqual([[["t-1"]]]);

    expect(onSubmit).not.toHaveBeenCalled();
    // The boxes only show the state: the form has no field of theirs.
    expect(container.querySelector('input[type="checkbox"]')).toBeNull();
  });

  it("filters by name in the given order, and says that nothing matches", async () => {
    render(<HireFor />);
    await userEvent.type(getField(), "S");
    expect(getRows()).toEqual(["Design", "Design", "Sales"]);

    // The ids aren't searched.
    await userEvent.clear(getField());
    await userEvent.type(getField(), "t-");
    expect(screen.getByText("No team of yours matches “t-”.")).toBeDefined();
  });

  it("keeps the list until a press on what is under it has landed", async () => {
    const wasOpen = vi.fn();
    render(
      <HireFor
        onHire={() => wasOpen(screen.queryByRole("listbox") !== null)}
      />,
    );
    await userEvent.click(getField());
    await userEvent.click(screen.getByRole("button", { name: "Hire" }));

    expect(wasOpen).toHaveBeenCalledExactlyOnceWith(true);
    await waitFor(() => expect(screen.queryByRole("listbox")).toBeNull());
  });

  it("opens from anywhere in the box, and closes from its arrow or with Tab", async () => {
    const { container } = render(<HireFor />);
    const box = container.querySelector('[data-slot="multi-select-trigger"]');
    const arrow = container.querySelector('[data-slot="multi-select-arrow"]');
    if (!box || !arrow) throw new Error("The field isn't drawn");

    await userEvent.click(box);
    expect(document.activeElement).toBe(getField());
    expect(screen.getByRole("listbox")).toBeDefined();
    await userEvent.click(arrow);
    expect(screen.queryByRole("listbox")).toBeNull();
    await userEvent.click(arrow);
    expect(screen.getByRole("listbox")).toBeDefined();
    await userEvent.tab();
    expect(screen.queryByRole("listbox")).toBeNull();
  });

  it("stays open where the list has a place of its own", async () => {
    render(<HireFor alwaysOpen />);
    expect(getRows()).toHaveLength(4);
    await userEvent.type(getField(), "{Escape}");
    await userEvent.tab();
    expect(getRows()).toHaveLength(4);
  });

  it("loses no letter, also while a chip is marked", async () => {
    render(<HireFor initial={["t-2"]} />);
    await userEvent.type(getField(), "{ArrowLeft}");
    // Without a click first, which would take the mark away.
    await userEvent.keyboard("にほん");
    expect(getField().value).toBe("にほん");
    expect(getField().selectionStart).toBe(3);
    await expectTypingKept(getField(), "ご");
    await expectTypingKept(getField(), "nihon", 2);
    expect(getChips()).toEqual(["Remove Platform"]);
  });

  it("marks the last chip before a second Backspace takes it off", async () => {
    const onChange = vi.fn();
    render(<HireFor initial={["t-1", "t-2"]} onChange={onChange} />);
    await userEvent.type(getField(), "{Backspace}");
    expect(onChange).not.toHaveBeenCalled();
    await userEvent.type(getField(), "{Backspace}", { skipClick: true });
    expect(onChange).toHaveBeenLastCalledWith(["t-1"]);
  });

  it("goes back to typing when a chip is removed with the keyboard", async () => {
    const onChange = vi.fn();
    render(<HireFor initial={["t-2"]} onChange={onChange} />);
    await userEvent.tab();
    expect(document.activeElement).toBe(
      screen.getByRole("button", { name: "Remove Platform" }),
    );
    await userEvent.keyboard("{Enter}");
    expect(onChange).toHaveBeenCalledExactlyOnceWith([]);
    expect(document.activeElement).toBe(getField());
  });

  it("takes the mark off with a chip removed by a press", async () => {
    const onChange = vi.fn();
    render(<HireFor initial={["t-1", "t-2"]} onChange={onChange} />);
    await userEvent.type(getField(), "{ArrowLeft}");
    await userEvent.click(
      screen.getByRole("button", { name: "Remove Platform" }),
    );
    await userEvent.keyboard("{Backspace}{Backspace}");
    expect(onChange.mock.calls).toEqual([[["t-1"]], [[]]]);
  });

  it("keeps all chips until a press on what is under them has landed", async () => {
    mockChips({ chip: 180 });
    const chipsThen = vi.fn();
    render(
      <HireFor
        initial={["t-1", "t-2", "t-3"]}
        onHire={() => chipsThen(getChips().length)}
      />,
    );
    // The list is closed: only the mark keeps the third line.
    await userEvent.type(getField(), "{Escape}{ArrowLeft}");
    await userEvent.click(screen.getByRole("button", { name: "Hire" }));
    expect(chipsThen).toHaveBeenCalledExactlyOnceWith(3);
    await waitFor(() => expect(getChips()).toHaveLength(1));
  });

  it.each([
    ["", Fragment],
    [" in strict mode", StrictMode],
  ])("counts again when a chip changes its size%s", (_, Mode) => {
    const resize = stubResizeObserver();
    const chips = mockChips({ chip: 90 });
    render(
      <Mode>
        <HireFor initial={["t-1", "t-2", "t-3"]} />
      </Mode>,
    );
    expect(getChips()).toHaveLength(3);

    act(resize);
    expect(getChips()).toHaveLength(3);
    chips.chip = 180;
    act(resize);
    expect(getChips()).toHaveLength(1);
  });

  it.each(["ltr", "rtl"] as const)(
    "leaves the count the same room in %s",
    (dir) => {
      mockChips({ chip: 90 });
      render(
        <HireFor initial={["t-1", "t-2", "t-3", "t-4", "t-5"]} dir={dir} />,
      );
      // A fourth would fill the second line.
      expect(getChips()).toHaveLength(3);
    },
  );

  it("lets a press on the count show every chip, until the list closes", async () => {
    mockChips({ chip: 180 });
    render(<HireFor initial={["t-1", "t-2", "t-3"]} />);
    await userEvent.click(screen.getByRole("button", { name: "Show 2 more" }));
    expect(getChips()).toHaveLength(3);
    expect(document.activeElement).toBe(getField());
    await userEvent.tab();
    expect(getChips()).toHaveLength(1);

    // With the keyboard too, and without ticking a row.
    screen.getByRole("button", { name: "Show 2 more" }).focus();
    await userEvent.keyboard("{Enter}");
    expect(getChips()).toHaveLength(3);
  });

  it("tells a screen reader what is ticked, not where the keys are", async () => {
    render(<HireFor initial={["t-2"]} />);
    await userEvent.click(getField());
    expect(
      screen
        .getAllByRole("option")
        .map((row) => row.getAttribute("aria-checked")),
    ).toEqual(["false", "true", "false", "false"]);
    // With it, "selected" would stand for ticked.
    expect(
      screen.getByRole("listbox").hasAttribute("aria-multiselectable"),
    ).toBe(false);
  });

  it("calls the handlers it is given beside its own", async () => {
    const heard = vi.fn();
    render(
      <HireFor
        initial={["t-2"]}
        onKeyDown={() => heard("key")}
        onBlur={() => heard("blur")}
      />,
    );
    await userEvent.type(getField(), "{ArrowLeft}{Backspace}");
    expect(getChips()).toEqual([]);
    await userEvent.tab();
    expect(screen.queryByRole("listbox")).toBeNull();
    expect(heard.mock.calls.flat()).toEqual(["key", "key", "key", "blur"]);
  });

  it("closes when a press is let go outside the window", async () => {
    render(<HireFor />);
    await userEvent.click(getField());
    await userEvent.pointer({
      target: screen.getByRole("button", { name: "Hire" }),
      keys: "[MouseLeft>]",
    });
    expect(screen.getByRole("listbox")).toBeDefined();
    fireEvent.blur(window);
    await waitFor(() => expect(screen.queryByRole("listbox")).toBeNull());
  });

  it("puts the count after a second line that has room for it", () => {
    mockChips({ chip: 110 });
    render(<HireFor initial={["t-1", "t-2", "t-3"]} />);
    expect(getChips()).toHaveLength(2);
    expect(screen.getByRole("button", { name: "Show 1 more" })).toBeDefined();
  });

  it.each([
    // In a box 200px wide, the count needs its 36px on a phone and the gap.
    [158, 2],
    [159, 1],
  ])("beside a chip %ipx wide, shows %i", (width, shown) => {
    mockChips({ chip: width });
    render(<HireFor initial={["t-1", "t-2", "t-3"]} />);
    expect(getChips()).toHaveLength(shown);
  });

  it("shows every chip on the press, before the field can move away", () => {
    mockChips({ chip: 180 });
    render(<HireFor initial={["t-1", "t-2", "t-3"]} />);
    fireEvent.mouseDown(screen.getByRole("button", { name: "Show 2 more" }));
    expect(getChips()).toHaveLength(3);
    expect(screen.getByRole("listbox")).toBeDefined();
  });

  it("doesn't tick a row with Enter while a chip is marked", async () => {
    const onChange = vi.fn();
    render(<HireFor initial={["t-2"]} onChange={onChange} />);
    await userEvent.type(getField(), "{ArrowLeft}{Enter}");
    expect(onChange).not.toHaveBeenCalled();
    await userEvent.keyboard("{Escape}{Enter}");
    expect(onChange).toHaveBeenCalledOnce();
  });

  it("leaves nothing running when it goes right after a press", () => {
    vi.useFakeTimers();
    onTestFinished(() => void vi.useRealTimers());
    const { unmount } = render(<HireFor />);
    act(() => getField().focus());
    fireEvent.mouseUp(document);
    fireEvent.mouseUp(document);
    expect(vi.getTimerCount()).toBe(1);
    unmount();
    expect(vi.getTimerCount()).toBe(0);
  });

  it("counts the chips past two lines, and shows them to the arrow keys", async () => {
    mockChips({ chip: 180 });
    const { container } = render(<HireFor initial={["t-1", "t-2", "t-3"]} />);
    const box = container.querySelector<HTMLElement>(
      '[data-slot="multi-select-trigger"]',
    );
    if (!box) throw new Error("The field isn't drawn");
    expect(getChips()).toEqual(["Remove Design"]);
    expect(within(box).getByText("+2")).toBeDefined();

    await userEvent.type(getField(), "{ArrowLeft}");
    expect(getChips()).toHaveLength(3);
    expect(within(box).queryByText("+2")).toBeNull();
  });
});
