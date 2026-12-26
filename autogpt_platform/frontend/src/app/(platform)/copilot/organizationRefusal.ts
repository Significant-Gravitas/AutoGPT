import { ApiError } from "@/lib/autogpt-server-api/helpers";

const OFF = [
  "local_pc_off_in_organization",
  "local_pc_screens_off_in_organization",
];
const UNCHECKED = "local_pc_organization_unchecked";

// What the server says when the chat's organization is why it won't use the
// person's computer, or its screen: the organization doesn't allow it, or
// whether it does could not be checked just now. Null for any other failure.
export function organizationRefusal(error: unknown) {
  if (!(error instanceof ApiError)) return null;
  const code = error.response?.detail?.code;
  const isOff = OFF.includes(code);
  if (!isOff && code !== UNCHECKED) return null;
  return { message: error.message, isOff };
}
