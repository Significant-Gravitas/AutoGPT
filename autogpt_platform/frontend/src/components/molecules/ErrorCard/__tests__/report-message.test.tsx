import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";

import { ErrorCard } from "../ErrorCard";

const captureException = vi.hoisted(() => vi.fn());
const setContext = vi.hoisted(() => vi.fn());

vi.mock("@sentry/nextjs", () => ({
  captureException,
  withScope: (send: (scope: unknown) => void) =>
    send({ setTag: vi.fn(), setContext, setLevel: vi.fn() }),
}));

describe("ErrorCard's report", () => {
  it("sends the report message in place of the one shown", async () => {
    render(
      <ErrorCard
        context="settings"
        responseError={{ message: "We couldn't load Acme's settings." }}
        reportMessage="Failed to load organization"
      />,
    );
    expect(screen.getByText("We couldn't load Acme's settings.")).toBeDefined();
    fireEvent.click(screen.getByRole("button", { name: "Report Error" }));

    await waitFor(() => expect(captureException).toHaveBeenCalled());
    expect(captureException.mock.calls[0][0].message).toBe(
      "ErrorCard: settings Response Error - Failed to load organization",
    );
  });

  it("keeps a failed request's own message out of the report too", async () => {
    setContext.mockClear();
    render(
      <ErrorCard
        context="settings"
        httpError={{ status: 500, message: "Acme isn't there" }}
        reportMessage="Failed to load organization"
      />,
    );
    fireEvent.click(screen.getByRole("button", { name: "Report Error" }));

    await waitFor(() =>
      expect(setContext).toHaveBeenCalledWith(
        "errorDetails",
        expect.objectContaining({
          httpError: { status: 500, message: "Failed to load organization" },
        }),
      ),
    );
  });
});
