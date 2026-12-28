import userEvent from "@testing-library/user-event";
import { describe, expect, test, vi } from "vitest";

import { fireEvent, render, screen } from "@/tests/integrations/test-utils";

import {
  CronExpressionDialog,
  CronSchedulerDialog,
} from "../cron-scheduler-dialog";

const UNEVEN_MINUTES = "Use a number that divides 60, such as 10, 15, 20 or 30";

describe("CronExpressionDialog", () => {
  test("accepts a saved weekday step longer than the rest of the week", async () => {
    const onSubmit = vi.fn();
    render(
      <CronExpressionDialog
        open
        setOpen={vi.fn()}
        onSubmit={onSubmit}
        defaultCronExpression="0 8 * * 1/8"
      />,
    );
    fireEvent.click(await screen.findByRole("button", { name: "Done" }));
    expect(onSubmit).toHaveBeenCalledExactlyOnceWith("0 8 * * 1/8");
  });

  test.each(["0 8 * * 1-5", "0 8 * * MON-FRI", "15,45 7,19 * * *"])(
    "renaming preserves the saved expression %s",
    async (cron) => {
      const onSubmit = vi.fn();
      render(
        <CronSchedulerDialog
          open
          mode="with-name"
          setOpen={vi.fn()}
          onSubmit={onSubmit}
          defaultCronExpression={cron}
        />,
      );
      fireEvent.change(
        await screen.findByPlaceholderText("Enter a name for this schedule"),
        {
          target: { value: "Reports" },
        },
      );
      fireEvent.click(screen.getByRole("button", { name: "Done" }));
      expect(onSubmit).toHaveBeenCalledExactlyOnceWith(cron, "Reports");
    },
  );

  test("changing the time keeps all weekdays in a saved range", async () => {
    const onSubmit = vi.fn();
    render(
      <CronExpressionDialog
        open
        setOpen={vi.fn()}
        onSubmit={onSubmit}
        defaultCronExpression="0 8 * * 1-5"
      />,
    );
    fireEvent.change(await screen.findByDisplayValue("08:00"), {
      target: { value: "09:15" },
    });
    fireEvent.click(screen.getByRole("button", { name: "Done" }));
    expect(onSubmit).toHaveBeenCalledExactlyOnceWith("15 9 * * 1,2,3,4,5");
  });

  test("retyping a saved uneven step counts as a new interval", async () => {
    const onSubmit = vi.fn();
    render(
      <CronExpressionDialog
        open
        setOpen={vi.fn()}
        onSubmit={onSubmit}
        defaultCronExpression="*/45 * * * *"
      />,
    );
    const field = await screen.findByRole("spinbutton");
    fireEvent.change(field, { target: { value: "15" } });
    fireEvent.change(field, { target: { value: "45" } });
    expect(screen.getByText(UNEVEN_MINUTES)).toBeDefined();
    expect(field.getAttribute("aria-invalid")).toBe("true");
    fireEvent.click(screen.getByRole("button", { name: "Done" }));
    expect(onSubmit).not.toHaveBeenCalled();
  });

  test("says a kept schedule runs every minute when the fields show one minute of the hour", async () => {
    const onSubmit = vi.fn();
    render(
      <CronExpressionDialog
        open
        setOpen={vi.fn()}
        onSubmit={onSubmit}
        defaultCronExpression="0-59 * * * *"
      />,
    );
    expect(
      await screen.findByText("Keeps your current schedule: Every minute"),
    ).toBeDefined();
    fireEvent.click(screen.getByRole("button", { name: "Done" }));
    expect(onSubmit).toHaveBeenCalledExactlyOnceWith("0-59 * * * *");
  });

  test("a new default schedule keeps the name being typed", async () => {
    const props = {
      open: true,
      mode: "with-name" as const,
      setOpen: vi.fn(),
      onSubmit: vi.fn(),
      defaultScheduleName: "Daily run",
    };
    const { rerender } = render(
      <CronSchedulerDialog {...props} defaultCronExpression="0 8 * * *" />,
    );
    const name = await screen.findByPlaceholderText(
      "Enter a name for this schedule",
    );
    fireEvent.change(name, { target: { value: "Reports" } });
    rerender(
      <CronSchedulerDialog {...props} defaultCronExpression="0 9 * * *" />,
    );
    expect(
      screen.getByPlaceholderText<HTMLInputElement>(
        "Enter a name for this schedule",
      ).value,
    ).toBe("Reports");
  });

  test("says a kept daily schedule runs at every saved time", async () => {
    const onSubmit = vi.fn();
    render(
      <CronExpressionDialog
        open
        setOpen={vi.fn()}
        onSubmit={onSubmit}
        defaultCronExpression="0,30 8 * * *"
      />,
    );
    expect(
      await screen.findByText(
        "Keeps your current schedule: Every day at 08:00, 08:30",
      ),
    ).toBeDefined();
    fireEvent.click(screen.getByRole("button", { name: "Done" }));
    expect(onSubmit).toHaveBeenCalledExactlyOnceWith("0,30 8 * * *");
  });

  test("changing a kept daily schedule's time drops the note and saves one time", async () => {
    const onSubmit = vi.fn();
    render(
      <CronExpressionDialog
        open
        setOpen={vi.fn()}
        onSubmit={onSubmit}
        defaultCronExpression="0,30 8 * * *"
      />,
    );
    fireEvent.change(await screen.findByDisplayValue("08:00"), {
      target: { value: "09:15" },
    });
    expect(screen.queryByText(/Keeps your current schedule/)).toBeNull();
    fireEvent.click(screen.getByRole("button", { name: "Done" }));
    expect(onSubmit).toHaveBeenCalledExactlyOnceWith("15 9 * * *");
  });

  test.each(["0 8 * * *", "0 8 * * 1-5"])(
    "a saved schedule the fields show as it is gets no note: %s",
    async (cron) => {
      render(
        <CronExpressionDialog
          open
          setOpen={vi.fn()}
          onSubmit={vi.fn()}
          defaultCronExpression={cron}
        />,
      );
      await screen.findByDisplayValue("08:00");
      expect(screen.queryByText(/Keeps your current schedule/)).toBeNull();
    },
  );

  test.each([
    "0 8 * * 5,1",
    "0 8 * * mon,fri",
    "0 8 * * FRI,MON",
    "0 8 * * 1,1,5",
    "0 8 * * 5-1",
    "0 8 * * 7,1",
    "0 8 * * 1-7/2",
    "0 8 * * */2",
  ])(
    "a saved schedule naming the days another way gets no note: %s",
    async (cron) => {
      const onSubmit = vi.fn();
      render(
        <CronExpressionDialog
          open
          setOpen={vi.fn()}
          onSubmit={onSubmit}
          defaultCronExpression={cron}
        />,
      );
      await screen.findByDisplayValue("08:00");
      expect(screen.queryByText(/Keeps your current schedule/)).toBeNull();
      fireEvent.click(screen.getByRole("button", { name: "Done" }));
      expect(onSubmit).toHaveBeenCalledExactlyOnceWith(cron);
    },
  );

  test.each(["0-6", "1-7", "0-7", "0,1,2,3,4,5,6", "SUN-SAT"])(
    "a saved schedule on all seven days (%s) opens as daily with no note",
    async (days) => {
      const onSubmit = vi.fn();
      const cron = `0 8 * * ${days}`;
      render(
        <CronExpressionDialog
          open
          setOpen={vi.fn()}
          onSubmit={onSubmit}
          defaultCronExpression={cron}
        />,
      );
      const time = await screen.findByDisplayValue("08:00");
      expect(screen.getAllByRole("combobox")[0].textContent).toBe("Daily");
      expect(screen.queryByText(/Keeps your current schedule/)).toBeNull();
      fireEvent.click(screen.getByRole("button", { name: "Done" }));
      expect(onSubmit).toHaveBeenLastCalledWith(cron);

      fireEvent.change(time, { target: { value: "09:15" } });
      fireEvent.click(screen.getByRole("button", { name: "Done" }));
      expect(onSubmit).toHaveBeenLastCalledWith("15 9 * * *");
    },
  );

  test("says a kept schedule it can't put in words is kept as written", async () => {
    const onSubmit = vi.fn();
    render(
      <CronExpressionDialog
        open
        setOpen={vi.fn()}
        onSubmit={onSubmit}
        defaultCronExpression="* 9 * * 1-5"
      />,
    );
    expect(
      await screen.findByText(
        "Keeps your current schedule as written: * 9 * * 1-5",
      ),
    ).toBeDefined();
    fireEvent.click(screen.getByRole("button", { name: "Done" }));
    expect(onSubmit).toHaveBeenCalledExactlyOnceWith("* 9 * * 1-5");
  });

  test.each(["0 9 */30,*/1 * *", "0 9 */10,5 * *"])(
    "a saved day list starting with a step, %s, opens as the days it runs on, not as a custom interval",
    async (cron) => {
      const onSubmit = vi.fn();
      render(
        <CronExpressionDialog
          open
          setOpen={vi.fn()}
          onSubmit={onSubmit}
          defaultCronExpression={cron}
        />,
      );
      const [repeat] = await screen.findAllByRole("combobox");
      expect(repeat.textContent).toBe("Monthly");
      expect(screen.queryByRole("spinbutton")).toBeNull();
      expect(screen.queryByText(/NaN|30 days/)).toBeNull();
      expect(screen.queryByText(/Keeps your current schedule/)).toBeNull();
      fireEvent.click(screen.getByRole("button", { name: "Done" }));
      expect(onSubmit).toHaveBeenCalledExactlyOnceWith(cron);
    },
  );

  test("a saved step the scheduler refuses is replaced by what the fields show", async () => {
    const onSubmit = vi.fn();
    render(
      <CronExpressionDialog
        open
        setOpen={vi.fn()}
        onSubmit={onSubmit}
        defaultCronExpression="0 9 20/15 * *"
      />,
    );
    await screen.findByDisplayValue("09:00");
    expect(screen.queryByText(/Keeps your current schedule/)).toBeNull();
    fireEvent.click(screen.getByRole("button", { name: "Done" }));
    expect(onSubmit).toHaveBeenCalledExactlyOnceWith("0 9 20 * *");
  });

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

  test("keeps an existing uneven cron unchanged when Done is clicked", async () => {
    const user = userEvent.setup();
    const onSubmit = vi.fn();
    const cron = "*/45 * * * *";
    render(
      <CronExpressionDialog
        open
        setOpen={vi.fn()}
        onSubmit={onSubmit}
        defaultCronExpression={cron}
      />,
    );
    const field = await screen.findByRole<HTMLInputElement>("spinbutton");
    expect(field.value).toBe("45");
    expect(field.getAttribute("aria-invalid")).toBeNull();
    expect(
      screen.getByText("At minutes 00 and 45 of every hour"),
    ).toBeDefined();
    await user.click(screen.getByRole("button", { name: "Done" }));
    expect(onSubmit).toHaveBeenCalledExactlyOnceWith(cron);
  });

  test("won't submit an uneven interval or the last valid value (#17731)", async () => {
    const user = userEvent.setup();
    const onSubmit = vi.fn();
    const { rerender } = render(
      <CronExpressionDialog
        open
        setOpen={vi.fn()}
        onSubmit={onSubmit}
        defaultCronExpression="*/15 * * * *"
      />,
    );
    const field = await screen.findByRole<HTMLInputElement>("spinbutton");
    await user.clear(field);
    await user.type(field, "45");
    expect(field.value).toBe("45");
    expect(field.getAttribute("aria-describedby")).toBe(
      screen.getByText(UNEVEN_MINUTES).id,
    );
    rerender(
      <CronExpressionDialog
        open
        setOpen={vi.fn()}
        onSubmit={onSubmit}
        defaultCronExpression="*/15 * * * *"
      />,
    );
    await user.click(screen.getByRole("button", { name: "Done" }));
    expect(onSubmit).not.toHaveBeenCalled();

    await user.clear(field);
    await user.type(field, "20");
    await user.click(screen.getByRole("button", { name: "Done" }));
    expect(onSubmit).toHaveBeenCalledExactlyOnceWith("*/20 * * * *");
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
