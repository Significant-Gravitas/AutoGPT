import { ApiError } from "@/lib/autogpt-server-api/helpers";
import { beforeEach, expect, it, vi } from "vitest";
import { approveAgent, rejectAgent } from "../actions";

const { review, revalidate } = vi.hoisted(() => ({
  review: vi.fn(),
  revalidate: vi.fn(),
}));

vi.mock("@/app/api/__generated__/endpoints/admin/admin", () => ({
  postV2ReviewStoreSubmission: review,
}));
vi.mock("next/cache", () => ({ revalidatePath: revalidate }));

function submissionForm() {
  const form = new FormData();
  form.set("id", "version-1");
  form.set("comments", "My feedback");
  return form;
}

beforeEach(() => {
  vi.resetAllMocks();
});

it("approves the selected version and invalidates the listing", async () => {
  await expect(approveAgent(submissionForm())).resolves.toEqual({
    conflict: false,
  });

  expect(review).toHaveBeenCalledWith("version-1", {
    store_listing_version_id: "version-1",
    is_approved: true,
    comments: "My feedback",
    internal_comments: undefined,
  });
  expect(revalidate).toHaveBeenCalledWith("/admin/marketplace");
});

it("returns a conflict for an edited rejection and invalidates the listing", async () => {
  review.mockRejectedValue(new ApiError("Submission changed", 409, null));
  const form = submissionForm();
  form.set("internal_comments", "Internal feedback");

  await expect(rejectAgent(form)).resolves.toEqual({ conflict: true });

  expect(review).toHaveBeenCalledWith("version-1", {
    store_listing_version_id: "version-1",
    is_approved: false,
    comments: "My feedback",
    internal_comments: "Internal feedback",
  });
  expect(revalidate).toHaveBeenCalledWith("/admin/marketplace");
});

it.each([new ApiError("Unavailable", 503, null), new Error("Unavailable")])(
  "propagates non-conflict review errors",
  async (error) => {
    review.mockRejectedValue(error);

    await expect(approveAgent(submissionForm())).rejects.toBe(error);
    expect(revalidate).not.toHaveBeenCalled();
  },
);
