import { teamInSentence } from "../../../../helpers";
import { CONNECTIONS_ID } from "../helpers";

interface Props {
  teamName: string;
  canChat: boolean;
  isListLong: boolean;
}

/** The line under the experts' heading. On a phone it leads to the
 *  connections when the experts push them out of sight. */
export function WhoUsesThem({ teamName, canChat, isListLong }: Props) {
  const team = teamInSentence(teamName, "the team");
  const connections = isListLong ? (
    <>
      <a
        href={`#${CONNECTIONS_ID}`}
        className="rounded-sm font-medium text-foreground-base underline underline-offset-2 focus-visible:ring-2 focus-visible:ring-focus focus-visible:outline-none lg:hidden"
      >
        {team}&apos;s connections
      </a>
      <span className="max-lg:hidden">{team}&apos;s connections</span>
    </>
  ) : (
    `${team}'s connections`
  );
  return canChat ? (
    <>
      Everyone in {team} can use these, with {connections}
    </>
  ) : (
    <>
      Everyone in {team} sees these. They work with {connections}.
      <span className="sm:hidden">
        {" "}
        Chat with a team&apos;s expert is not ready yet.
      </span>
    </>
  );
}
