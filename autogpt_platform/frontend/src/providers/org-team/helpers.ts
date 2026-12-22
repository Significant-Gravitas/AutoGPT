import {
  handleRefusedAccount,
  isAccountBannedResponse,
} from "@/lib/auth/account-banned";
import { isAccountClosedResponse } from "@/lib/auth/closed-account";
import { handleRefusedScope } from "@/services/org-team/lost-organization";

// A refused workspace request gets the handling every other request gets:
// the account-closed screen, or signing a banned account out, and the
// personal organization in place of one the caller can no longer act in, or
// the organization's home in place of a team they can't (`orgID` and
// `teamID`, the ones the request named). Answers whether the API refused the
// account itself, which has no workspace to load.
export async function handleRefusedLookup(
  response: Response,
  orgID: string | undefined,
  teamID: string | undefined,
) {
  const body: unknown = await response.json().catch(() => null);
  handleRefusedAccount(response.status, body);
  handleRefusedScope(response.status, body, orgID, teamID);
  return (
    isAccountClosedResponse(response.status, body) ||
    isAccountBannedResponse(response.status, body)
  );
}
