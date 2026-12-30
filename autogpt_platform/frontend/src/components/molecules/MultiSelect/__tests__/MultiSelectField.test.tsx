import { expectTypingKept } from "@/tests/integrations/typing";
import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { useState } from "react";
import { afterEach, describe, expect, it, vi } from "vitest";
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
}

function HireFor({ initial = [], onChange, onHire, alwaysOpen }: Props) {
  const [values, setValues] = useState(initial);
  return (
    <>
      <MultiSelector
        variant="field"
        alwaysOpen={alwaysOpen}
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
      row.querySelector('[data-slot="checkbox"]')?.getAttribute("data-state"),
    ).toBe("checked");
  });

  it("can't tick a row that is switched off", async () => {
    const onChange = vi.fn();
    render(<HireFor onChange={onChange} />);
    await userEvent.type(getField(), "sales{Enter}");
    expect(getRows()).toEqual(["Sales"]);
    expect(onChange).not.toHaveBeenCalled();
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
    await expectTypingKept(getField(), "にほんご");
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

  it("counts the chips past two lines, and shows them to the arrow keys", async () => {
    // One chip to a line.
    vi.spyOn(HTMLElement.prototype, "offsetTop", "get").mockImplementation(
      function (this: HTMLElement) {
        return Array.from(this.parentElement?.children ?? []).indexOf(this);
      },
    );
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
