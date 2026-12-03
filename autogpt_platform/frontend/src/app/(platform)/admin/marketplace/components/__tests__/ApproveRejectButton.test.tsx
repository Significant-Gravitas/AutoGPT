import type { StoreSubmissionAdminView } from "@/app/api/__generated__/models/storeSubmissionAdminView";
import { TooltipProvider } from "@/components/atoms/Tooltip/BaseTooltip";
import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, expect, it, vi } from "vitest";
import { ApproveRejectButtons } from "../ApproveRejectButton";

const { approve, reject, refresh, toast } = vi.hoisted(() => ({
  approve: vi.fn(),
  reject: vi.fn(),
  refresh: vi.fn(),
  toast: vi.fn(),
}));

vi.mock("@/app/(platform)/admin/marketplace/actions", () => ({
  approveAgent: approve,
  rejectAgent: reject,
}));

vi.mock("next/navigation", async (importOriginal) => ({
  ...(await importOriginal<typeof import("next/navigation")>()),
  useRouter: () => ({ refresh }),
}));

vi.mock("@/components/molecules/Toast/use-toast", async (importOriginal) => ({
  ...(await importOriginal<
    typeof import("@/components/molecules/Toast/use-toast")
  >()),
  toast,
}));

beforeEach(() => {
  vi.resetAllMocks();
});

it.each(["Approve", "Reject"] as const)(
  "shows the conflict and refreshes the submission after %s",
  async (action) => {
    const review = action === "Approve" ? approve : reject;
    review.mockResolvedValue({ conflict: true });
    const user = userEvent.setup();
    render(
      <ApproveRejectButtons
        version={
          {
            listing_version_id: "version-1",
            status: "PENDING",
          } as StoreSubmissionAdminView
        }
      />,
      { wrapper: TooltipProvider },
    );

    await user.click(screen.getByRole("button", { name: action, exact: true }));
    const dialog = within(await screen.findByRole("dialog"));
    if (action === "Reject") {
      await user.type(
        dialog.getByLabelText("Comments for Creator"),
        "Please revise",
      );
    }
    await user.click(dialog.getByRole("button", { name: action, exact: true }));

    await waitFor(() =>
      expect(toast).toHaveBeenCalledWith(
        expect.objectContaining({
          title: "The submission changed during review",
        }),
      ),
    );
    await waitFor(() => expect(refresh).toHaveBeenCalledOnce());
  },
);
