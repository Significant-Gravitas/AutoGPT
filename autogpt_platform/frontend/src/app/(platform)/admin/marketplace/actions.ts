"use server";

import { revalidatePath } from "next/cache";
import {
  getV2GetAdminListingsHistory,
  postV2ReviewStoreSubmission,
  getV2AdminDownloadAgentFile,
  getV2AdminPreviewSubmissionListing,
  postV2AdminAddPendingAgentToLibrary,
} from "@/app/api/__generated__/endpoints/admin/admin";
import { okData } from "@/app/api/helpers";
import { SubmissionStatus } from "@/app/api/__generated__/models/submissionStatus";
import { ApiError } from "@/lib/autogpt-server-api/helpers";

export async function approveAgent(formData: FormData) {
  return submitReview(formData, true);
}

export async function rejectAgent(formData: FormData) {
  return submitReview(formData, false);
}

async function submitReview(formData: FormData, isApproved: boolean) {
  const storeListingVersionId = formData.get("id") as string;
  const comments = formData.get("comments") as string;
  const internal_comments =
    (formData.get("internal_comments") as string) || undefined;

  try {
    await postV2ReviewStoreSubmission(storeListingVersionId, {
      store_listing_version_id: storeListingVersionId,
      is_approved: isApproved,
      comments,
      internal_comments,
    });
  } catch (error) {
    if (error instanceof ApiError && error.status === 409) {
      revalidatePath("/admin/marketplace");
      return { conflict: true };
    }
    throw error;
  }

  revalidatePath("/admin/marketplace");
  return { conflict: false };
}

export async function getAdminListingsWithVersions(
  status?: SubmissionStatus,
  search?: string,
  page: number = 1,
  pageSize: number = 20,
) {
  const response = await getV2GetAdminListingsHistory({
    status,
    search,
    page,
    page_size: pageSize,
  });

  return okData(response);
}

export async function downloadAsAdmin(storeListingVersion: string) {
  const response = await getV2AdminDownloadAgentFile(storeListingVersion);
  return okData(response);
}

export async function previewAsAdmin(storeListingVersionId: string) {
  const response = await getV2AdminPreviewSubmissionListing(
    storeListingVersionId,
  );
  return okData(response);
}

export async function addToLibraryAsAdmin(storeListingVersionId: string) {
  const response = await postV2AdminAddPendingAgentToLibrary(
    storeListingVersionId,
  );
  return okData(response);
}
