import { getUpdateExpertBudgetMockHandler } from "@/app/api/__generated__/endpoints/experts/experts.msw";
import { Expert } from "@/app/api/__generated__/models/expert";
import { server } from "@/mocks/mock-server";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { act, renderHook, waitFor } from "@testing-library/react";
import { FormEvent, ReactNode } from "react";
import { describe, expect, test } from "vitest";
import { useEditBudgetDialog } from "../useEditBudgetDialog";

function wrapper({ children }: { children: ReactNode }) {
  const client = new QueryClient();
  return <QueryClientProvider client={client}>{children}</QueryClientProvider>;
}

function expertWith(overrides: Partial<Expert>) {
  return {
    id: "expert-1",
    weekly_budget: 2500,
    daily_budget: 1000,
    five_hour_budget: null,
    ...overrides,
  } as Expert;
}

type Props = { expert: Expert; open: boolean };

function renderDialog(initial: Props) {
  return renderHook(
    ({ expert, open }: Props) =>
      useEditBudgetDialog({ expert, open, onClose: () => {} }),
    { wrapper, initialProps: initial },
  );
}

const submit = { preventDefault() {} } as FormEvent;

describe("useEditBudgetDialog drafts", () => {
  test("copies the saved limits in when the dialog opens", () => {
    const { result, rerender } = renderDialog({
      expert: expertWith({}),
      open: false,
    });

    rerender({ expert: expertWith({ daily_budget: 2000 }), open: true });

    expect(result.current.dailyValue).toBe("20");
    expect(result.current.value).toBe("25");
  });

  test("a refetch while the dialog is open keeps what the owner typed", () => {
    const { result, rerender } = renderDialog({
      expert: expertWith({}),
      open: true,
    });
    act(() => result.current.setDailyValue("7"));

    rerender({ expert: expertWith({ daily_budget: 3000 }), open: true });

    expect(result.current.dailyValue).toBe("7");
  });

  test("reopening starts from the saved limits again", () => {
    const { result, rerender } = renderDialog({
      expert: expertWith({}),
      open: true,
    });
    act(() => result.current.setDailyValue("7"));

    rerender({ expert: expertWith({}), open: false });
    rerender({ expert: expertWith({}), open: true });

    expect(result.current.dailyValue).toBe("10");
  });

  test("saving leaves alone a limit another session set while it was open", async () => {
    const bodies: unknown[] = [];
    server.use(
      getUpdateExpertBudgetMockHandler(async ({ request }) => {
        bodies.push(await request.clone().json());
        return expertWith({});
      }),
    );
    const { result, rerender } = renderDialog({
      expert: expertWith({ daily_budget: null }),
      open: true,
    });
    // Another tab sets a daily limit, and a refetch brings it into the
    // dialog, whose daily box is still empty and untouched.
    rerender({ expert: expertWith({ daily_budget: 3000 }), open: true });
    act(() => result.current.setFiveHourValue("5"));

    act(() => result.current.save(submit));

    await waitFor(() => expect(bodies).toEqual([{ five_hour_budget: 500 }]));
  });
});
