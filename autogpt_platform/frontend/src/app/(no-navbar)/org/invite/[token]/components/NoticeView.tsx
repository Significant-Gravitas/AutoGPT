import { Button } from "@/components/atoms/Button/Button";
import { HOME_PATH } from "@/services/org-team/useOrganizationNavigation";

import { InviteCard, InviteHeading } from "./InviteCard";

interface Props {
  title: string;
  message: string;
  isSignedIn: boolean;
  onRetry?: () => void;
}

export function NoticeView({ title, message, isSignedIn, onRetry }: Props) {
  return (
    <InviteCard>
      <InviteHeading title={title}>{message}</InviteHeading>
      <div>
        {onRetry ? (
          <Button onClick={onRetry}>Try again</Button>
        ) : (
          <Button
            as="NextLink"
            href={isSignedIn ? HOME_PATH : "/login"}
            variant="secondary"
          >
            {isSignedIn ? "Go to AutoGPT" : "Sign in to AutoGPT"}
          </Button>
        )}
      </div>
    </InviteCard>
  );
}
