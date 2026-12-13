import { SubmissionStatus } from "@/app/api/__generated__/models/submissionStatus";

/**
 * Validate the raw `?page=` / `?status=` query values before they reach
 * `GET /api/store/admin/listings`. The backend rejects a non-integer or
 * sub-1 page and any status outside the `SubmissionStatus` enum with a
 * 422, and an unhandled `ApiError` in the Server Component takes the
 * whole admin page down to the error boundary. Bad values therefore
 * fall back to the defaults: page 1 and all statuses.
 */
export function parseAdminMarketplaceSearchParams(searchParams: {
  page?: string;
  status?: string;
}): { page: number; status: SubmissionStatus | undefined } {
  const parsedPage = searchParams.page
    ? Number.parseInt(searchParams.page, 10)
    : 1;
  const page =
    Number.isSafeInteger(parsedPage) && parsedPage >= 1 ? parsedPage : 1;

  const status = Object.values(SubmissionStatus).includes(
    searchParams.status as SubmissionStatus,
  )
    ? (searchParams.status as SubmissionStatus)
    : undefined;

  return { page, status };
}
