import type { SubmissionStatus } from "@/app/api/__generated__/models/submissionStatus";

/**
 * Validate the raw `?page=` / `?status=` query values before they reach
 * `GET /api/store/admin/listings`. The backend rejects a non-integer or
 * sub-1 page and any status outside the `SubmissionStatus` enum with a
 * 422, and an unhandled `ApiError` in the Server Component takes the
 * whole admin page down to the error boundary. Bad values therefore
 * fall back to the defaults: page 1 and all statuses.
 *
 * The page must be a plain run of digits: `Number.parseInt` would
 * silently accept `2abc` as page 2 and `1.5` as page 1, hiding a
 * malformed URL instead of falling back. The status lookup is typed
 * as a complete `Record<SubmissionStatus, true>`, so adding a status
 * to the backend enum fails type-checking here until it is handled,
 * and the type-only import keeps the generated models out of the
 * runtime bundle.
 */
const VALID_STATUSES: Record<SubmissionStatus, true> = {
  DRAFT: true,
  PENDING: true,
  APPROVED: true,
  REJECTED: true,
};

export function parseAdminMarketplaceSearchParams(searchParams: {
  page?: string;
  status?: string;
}): { page: number; status: SubmissionStatus | undefined } {
  const parsedPage =
    searchParams.page && /^\d+$/.test(searchParams.page)
      ? Number(searchParams.page)
      : 1;
  const page =
    Number.isSafeInteger(parsedPage) && parsedPage >= 1 ? parsedPage : 1;

  const status =
    searchParams.status && Object.hasOwn(VALID_STATUSES, searchParams.status)
      ? (searchParams.status as SubmissionStatus)
      : undefined;

  return { page, status };
}
