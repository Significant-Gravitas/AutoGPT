import { parseAsString, useQueryState } from "nuqs";

import { INVITATION_PARAM } from "./helpers";

/**
 * The sheet is open. Joining may change what the page under it shows, which
 * waits until the person is done with the sheet.
 */
export function useIsAnsweringInvitation() {
  const [param] = useQueryState(INVITATION_PARAM, parseAsString);
  return param !== null;
}
