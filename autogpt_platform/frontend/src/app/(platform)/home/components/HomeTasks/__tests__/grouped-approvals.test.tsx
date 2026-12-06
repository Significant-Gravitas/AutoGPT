import { screen, within } from "@/tests/integrations/test-utils";
import userEvent from "@testing-library/user-event";
import { describe, expect, test } from "vitest";
import { lotsWaiting } from "../__fixtures__/moments";
import { renderHomeTasks } from "./renderHomeTasks";

function emailList() {
  return screen.getByRole("list", { name: "The 10 emails Max wrote" });
}

describe("A group of approvals from one task", () => {
  test("starts with every email ticked and offers to send all 10", () => {
    renderHomeTasks(lotsWaiting);

    const ticks = within(emailList()).getAllByRole("checkbox");
    expect(ticks).toHaveLength(10);
    ticks.forEach((tick) =>
      expect(tick.getAttribute("aria-checked")).toBe("true"),
    );
    expect(screen.getByRole("button", { name: "Send all 10" })).toBeDefined();
    expect(
      screen.getByRole("button", { name: "Don't send any" }),
    ).toBeDefined();
  });

  test("the main button follows the ticks", async () => {
    const user = userEvent.setup();
    renderHomeTasks(lotsWaiting);

    await user.click(
      screen.getByRole("checkbox", { name: "Include Tom Becker" }),
    );
    await user.click(
      screen.getByRole("checkbox", { name: "Include Ben Carter" }),
    );

    expect(screen.getByRole("button", { name: "Send 8 of 10" })).toBeDefined();
    expect(screen.queryByRole("button", { name: "Send all 10" })).toBeNull();

    await user.click(
      screen.getByRole("checkbox", { name: "Include Tom Becker" }),
    );
    expect(screen.getByRole("button", { name: "Send 9 of 10" })).toBeDefined();
  });

  test("sends the ticked ones and declines the unticked ones in one answer", async () => {
    const user = userEvent.setup();
    const { callbacks } = renderHomeTasks(lotsWaiting);

    await user.click(
      screen.getByRole("checkbox", { name: "Include Tom Becker" }),
    );
    await user.click(
      screen.getByRole("checkbox", { name: "Include Ben Carter" }),
    );
    await user.click(screen.getByRole("button", { name: "Send 8 of 10" }));

    expect(callbacks.onAnswerApprovals).toHaveBeenCalledTimes(1);
    const [cardId, approved, declined] =
      callbacks.onAnswerApprovals.mock.calls[0];
    expect(cardId).toBe("b1");
    expect(approved).toHaveLength(8);
    expect(approved).not.toContain("b1-r2");
    expect(declined).toEqual(["b1-r2", "b1-r10"]);
    expect(
      await screen.findByText(/^8 emails approved\. \w+ is on it\.$/),
    ).toBeDefined();
  });

  test("don't send any declines every email", async () => {
    const user = userEvent.setup();
    const { callbacks } = renderHomeTasks(lotsWaiting);

    await user.click(screen.getByRole("button", { name: "Don't send any" }));

    const [, approved, declined] = callbacks.onAnswerApprovals.mock.calls[0];
    expect(approved).toEqual([]);
    expect(declined).toHaveLength(10);
  });

  test("with nothing ticked the button is off and says why", async () => {
    const user = userEvent.setup();
    renderHomeTasks(lotsWaiting);

    for (const tick of within(emailList()).getAllByRole("checkbox")) {
      await user.click(tick);
    }

    const button = screen.getByRole("button", { name: "None ticked" });
    expect(button.hasAttribute("disabled")).toBe(true);
    expect(button.getAttribute("aria-describedby")).toBeTruthy();
    expect(
      screen.getByText(
        'Tick at least one email to send, or pick "Don\'t send any".',
      ),
    ).toBeDefined();
  });

  test("picking a name shows that email", async () => {
    const user = userEvent.setup();
    renderHomeTasks(lotsWaiting);

    expect(screen.getByText("To Priya Nair, Northlight Gallery")).toBeDefined();
    await user.click(
      screen.getByRole("button", { name: "Read the one for Omar Haddad" }),
    );

    expect(screen.getByText("To Omar Haddad, Haddad Architects")).toBeDefined();
    expect(screen.queryByText("To Priya Nair, Northlight Gallery")).toBeNull();
  });

  test("works from the keyboard: space unticks, enter answers", async () => {
    const user = userEvent.setup();
    const { callbacks } = renderHomeTasks(lotsWaiting);

    screen.getByRole("checkbox", { name: "Include Aiko Tanaka" }).focus();
    await user.keyboard(" ");
    expect(screen.getByRole("button", { name: "Send 9 of 10" })).toBeDefined();

    screen.getByRole("button", { name: "Send 9 of 10" }).focus();
    await user.keyboard("{Enter}");
    expect(callbacks.onAnswerApprovals.mock.calls[0][2]).toEqual(["b1-r3"]);
  });
});
