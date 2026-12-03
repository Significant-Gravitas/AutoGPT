import userEvent from "@testing-library/user-event";
import { describe, expect, test, vi } from "vitest";

import { fireEvent, render, screen } from "@/tests/integrations/test-utils";

import { CronExpressionDialog } from "../cron-scheduler-dialog";

describe("CronExpressionDialog", () => {
  test("Cancel closes the dialog without submitting", async () => {
    const setOpen = vi.fn();
    const onSubmit = vi.fn();

    render(<CronExpressionDialog open setOpen={setOpen} onSubmit={onSubmit} />);
    fireEvent.click(await screen.findByRole("button", { name: "Cancel" }));

    expect(setOpen).toHaveBeenCalledWith(false);
    expect(onSubmit).not.toHaveBeenCalled();
  });

  test("a custom interval keeps what is typed, is flagged when out of range, and submits only once it is in range (#15275)", async () => {
    const user = userEvent.setup();
    const onSubmit = vi.fn();
    render(<CronExpressionDialog open setOpen={vi.fn()} onSubmit={onSubmit} />);

    const [repeat] = await screen.findAllByRole("combobox");
    await user.click(repeat);
    await user.click(await screen.findByRole("option", { name: "Custom" }));
    const field = screen.getByRole<HTMLInputElement>("spinbutton");

    await user.clear(field);
    expect(field.value).toBe("");
    expect(screen.queryByText("Enter 1 to 60 minutes")).toBeNull();
    await user.click(screen.getByRole("button", { name: "Done" }));
    expect(field.getAttribute("aria-invalid")).toBe("true");
    expect(field.getAttribute("aria-describedby")).toBe(
      screen.getByText("Enter 1 to 60 minutes").id,
    );
    expect(onSubmit).not.toHaveBeenCalled();

    await user.type(field, "90");
    expect(field.value).toBe("90");
    expect(screen.getByText("Enter 1 to 60 minutes")).toBeDefined();
    await user.click(screen.getByRole("button", { name: "Done" }));
    expect(onSubmit).not.toHaveBeenCalled();

    await user.clear(field);
    await user.type(field, "60");
    await user.click(screen.getByRole("button", { name: "Done" }));
    expect(onSubmit).toHaveBeenCalledExactlyOnceWith("0 * * * *");
  });

  test.each([
    ["@every 45m", "45"],
    ["@every 60m", "60"],
    ["*/45,0 * * * *", "*/45,0 * * * *"],
    ["0-59/45 * * * *", "0-59/45 * * * *"],
    ["*/45 * * * *", "At minutes 00, 45 of every hour"],
  ])("reopening and saving preserves %s", async (expression, label) => {
    const user = userEvent.setup();
    const onSubmit = vi.fn();
    const setOpen = vi.fn();
    const props = { setOpen, onSubmit, defaultCronExpression: expression };
    const { rerender } = render(<CronExpressionDialog {...props} open />);

    if (!expression.startsWith("@every")) {
      await user.click(await screen.findByRole("combobox"));
      await user.click(await screen.findByRole("option", { name: "Custom" }));
    }
    const field = await screen.findByRole<HTMLInputElement>("spinbutton");
    await user.clear(field);
    await user.type(field, "17");
    expect(field.value).toBe("17");
    await user.click(screen.getByRole("button", { name: "Cancel" }));
    expect(setOpen).toHaveBeenCalledWith(false);
    expect(onSubmit).not.toHaveBeenCalled();

    rerender(<CronExpressionDialog {...props} open={false} />);
    expect(screen.queryByRole("dialog")).toBeNull();
    rerender(<CronExpressionDialog {...props} open />);
    if (expression.startsWith("@every")) {
      expect(
        (await screen.findByRole<HTMLInputElement>("spinbutton")).value,
      ).toBe(label);
    } else {
      expect(await screen.findByText(label)).toBeDefined();
    }
    await user.click(screen.getByRole("button", { name: "Done" }));
    expect(onSubmit).toHaveBeenCalledExactlyOnceWith(expression);
  });

  test.each([
    ["30 * * * *", "Every Hour"],
    ["5 8 * * *", "Daily"],
    ["5 8 * * 1,4", "Weekly"],
    ["5 8 2,19 * *", "Monthly"],
    ["5 8 1 3,11 *", "Yearly"],
    ["*/15 * * * *", "Minutes"],
    ["0 */6 * * *", "Hours"],
    ["5 8 */3 * *", "Days"],
  ])(
    "opens %s for editing and saves its original cadence",
    async (expression, label) => {
      const onSubmit = vi.fn();
      render(
        <CronExpressionDialog
          open
          setOpen={vi.fn()}
          onSubmit={onSubmit}
          defaultCronExpression={expression}
        />,
      );

      expect(await screen.findByText(label)).toBeDefined();
      fireEvent.click(screen.getByRole("button", { name: "Done" }));
      expect(onSubmit).toHaveBeenCalledExactlyOnceWith(expression);
    },
  );

  test("replaces a saved calendar rule only after the user chooses a new cadence", async () => {
    const user = userEvent.setup();
    const props = {
      open: true,
      setOpen: vi.fn(),
      onSubmit: vi.fn(),
      defaultCronExpression: "*/45,0 * * * *",
    };
    const { rerender } = render(<CronExpressionDialog {...props} />);
    await user.click(await screen.findByRole("combobox"));
    await user.click(await screen.findByRole("option", { name: "Custom" }));
    const field = screen.getByRole("spinbutton");
    await user.clear(field);
    await user.type(field, "45");
    rerender(<CronExpressionDialog {...props} />);
    await user.click(screen.getByRole("button", { name: "Done" }));
    expect(props.onSubmit).toHaveBeenCalledExactlyOnceWith("@every 45m");
  });

  test("flags a prefilled out-of-range interval when it opens", async () => {
    render(
      <CronExpressionDialog
        open
        setOpen={vi.fn()}
        onSubmit={vi.fn()}
        defaultCronExpression="*/90 * * * *"
      />,
    );

    expect(await screen.findByText("Enter 1 to 60 minutes")).toBeDefined();
    expect(screen.getByRole<HTMLInputElement>("spinbutton").value).toBe("90");
  });
});
