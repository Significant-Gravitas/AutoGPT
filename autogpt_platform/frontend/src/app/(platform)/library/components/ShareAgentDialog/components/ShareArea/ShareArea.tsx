import { Skeleton } from "@/components/atoms/Skeleton/Skeleton";
import { Text } from "@/components/atoms/Text/Text";
import type { ComponentProps } from "react";

import { cannotShareCopy, type ShareView } from "../../helpers";
import { JoinTeamToShare } from "../JoinTeamToShare/JoinTeamToShare";
import { ShareForm } from "../ShareForm/ShareForm";

interface Props {
  view: ShareView;
  orgId: string | null;
  form: ComponentProps<typeof ShareForm>;
  onJoined: () => Promise<void>;
}

export function ShareArea({ view, orgId, form, onJoined }: Props) {
  switch (view.kind) {
    case "loading":
      return (
        <Skeleton className="h-40 w-full" data-testid="share-form-loading" />
      );
    case "error":
    case "not-allowed":
      // Nothing to share from: the list below shows the error, and a refused
      // list has its own view.
      return null;
    case "join":
      return (
        <JoinTeamToShare orgId={orgId} team={view.team} onJoined={onJoined} />
      );
    case "cannot":
      return (
        <Text variant="small" tone="muted" data-testid="share-cannot-share">
          {cannotShareCopy({
            reason: view.reason,
            ownerType: form.agent.owner_type,
            hasShares: view.hasShares,
          })}
        </Text>
      );
    case "form":
      return <ShareForm {...form} />;
    default: {
      const exhaustiveCheck: never = view;
      return exhaustiveCheck;
    }
  }
}
