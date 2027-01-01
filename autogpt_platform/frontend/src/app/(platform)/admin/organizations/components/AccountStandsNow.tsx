import { Link } from "@/components/atoms/Link/Link";
import { getAdminUsersHref } from "../../users/helpers";

/** How long a message with this link stays: long enough to read and press. */
export const LINK_MESSAGE_MS = 10_000;

interface Props {
  userID: string;
}

/** In a message, after a change to an account that somebody else changed too.
 * By the account's id, as every link to it: its address stays out of the
 * page's own. */
export function AccountStandsNow({ userID }: Props) {
  return (
    <>
      <Link
        href={getAdminUsersHref(userID)}
        variant="secondary"
        size="small"
        tone="on-color"
        // An open record or dialog turns presses off for all that is outside it,
        // and a message is.
        className="pointer-events-auto whitespace-nowrap"
      >
        {"Admin > Users"}
      </Link>
      {" shows how it is now."}
    </>
  );
}
