import type { ReactNode } from "react";

import { Skeleton } from "@/components/atoms/Skeleton/Skeleton";

import type { useOrgBilling } from "../useOrgBilling";
import { SpendFrame } from "./SpendCard/components/SpendFrame";

interface Props {
  spend: ReturnType<typeof useOrgBilling>["spend"];
  // Of the card that would be first here.
  title: "Where the credits went" | "What your work used";
  children: ReactNode;
}

export function SpendPart({ spend, title, children }: Props) {
  if (spend.state === "none") return null;
  if (spend.state === "loading")
    return <Skeleton className="h-72 w-full rounded-2xl" />;
  if (spend.state === "failed")
    return (
      <SpendFrame
        title={title}
        errorContext={title.charAt(0).toLowerCase() + title.slice(1)}
        line={null}
        daysButton={null}
        isError
        onRetry={spend.retry}
      >
        {null}
      </SpendFrame>
    );
  return children;
}
