import {
  handleRefusedAccount,
  isAccountBannedResponse,
} from "@/lib/auth/account-banned";
import { isAccountClosedResponse } from "@/lib/auth/closed-account";

// A refused workspace request gets the handling every other request gets:
// the account-closed screen, or signing a banned account out. Answers whether
// the API refused the account itself, which has no workspace to load.
export async function handleIfAccountRefused(response: Response) {
  const body: unknown = await response.json().catch(() => null);
  handleRefusedAccount(response.status, body);
  return (
    isAccountClosedResponse(response.status, body) ||
    isAccountBannedResponse(response.status, body)
  );
}
