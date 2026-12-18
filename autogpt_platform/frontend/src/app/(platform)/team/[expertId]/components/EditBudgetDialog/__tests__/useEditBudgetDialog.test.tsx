import { Expert } from "@/app/api/__generated__/models/expert";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { act, renderHook } from "@testing-library/react";
import { ReactNode } from "react";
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
});
