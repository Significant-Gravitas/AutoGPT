import { render, screen, waitFor } from "@/tests/integrations/test-utils";
import userEvent from "@testing-library/user-event";
import { useState } from "react";
import { describe, expect, it } from "vitest";
import { TimeAt } from "../TimeAt";

const shown = () =>
  screen.getAllByRole("combobox").map((select) => select.textContent);

describe("TimeAt", () => {
  it.each([
    ["00:00", ["12", "00", "AM"]],
    ["00:30", ["12", "30", "AM"]],
    ["09:05", ["9", "05", "AM"]],
    ["12:00", ["12", "00", "PM"]],
    ["23:55", ["11", "55", "PM"]],
    ["", ["9", "00", "AM"]],
    // No hour that can be read.
    ["soon:30", ["9", "30", "AM"]],
  ])("shows %s as %s", (value, parts) => {
    render(<TimeAt value={value} onChange={() => {}} />);
    expect(shown()).toEqual(parts);
  });

  it("stays at midnight while its minutes are picked", async () => {
    const picked: string[] = [];
    function Field() {
      const [time, setTime] = useState("09:00");
      return (
        <TimeAt
          value={time}
          onChange={(next) => {
            picked.push(next);
            setTime(next);
          }}
        />
      );
    }
    render(<Field />);
    const [hour, minute] = screen.getAllByRole("combobox");
    await userEvent.click(hour);
    await userEvent.click(await screen.findByRole("option", { name: "12" }));
    await waitFor(() => expect(shown()).toEqual(["12", "00", "AM"]));
    await userEvent.click(minute);
    await userEvent.click(await screen.findByRole("option", { name: "30" }));
    await waitFor(() => expect(shown()).toEqual(["12", "30", "AM"]));
    expect(picked).toEqual(["00:00", "00:30"]);
  });
});
