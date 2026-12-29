import {
  Clock01Icon,
  UserCheck01Icon,
  ViewOffSlashIcon,
} from "@hugeicons/core-free-icons";

import {
  Alert,
  AlertDescription,
} from "@/components/molecules/Alert/Alert";

import type { SentInvitation } from "../invitationLink";
import { Facts } from "./Facts";
import { LinkBox } from "./LinkBox";

interface Props {
  sent: SentInvitation;
}

// The invitation was made, but its email didn't go: the link is all there is.
export function NotEmailed({ sent }: Props) {
  return (
    <>
      <Alert variant="warning">
        <AlertDescription>
          The invitation to {sent.email} is ready and holds a seat, but no email
          went out. Send them this link yourself.
        </AlertDescription>
      </Alert>
      <LinkBox link={sent.link} />
      <Facts
        facts={[
          { icon: UserCheck01Icon, text: `Only ${sent.email} can use it` },
          { icon: Clock01Icon, text: `It works until ${sent.until}` },
          { icon: ViewOffSlashIcon, text: "This is the only time it is shown" },
        ]}
      />
    </>
  );
}
