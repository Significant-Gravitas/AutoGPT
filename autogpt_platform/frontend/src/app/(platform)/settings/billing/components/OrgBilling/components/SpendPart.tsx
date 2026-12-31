import type { ReactNode } from "react";

import { Skeleton } from "@/components/atoms/Skeleton/Skeleton";

import type { useOrgBilling } from "../useOrgBilling";
import { SpendFrame } from "./SpendCard/components/SpendFrame";

const ERROR_CONTEXT = {
  "Where the credits went": "where the credits went",
  "What your work used": "what your work used",
};

interface Props {
  spend: ReturnType<typeof useOrgBilling>["spend"];
  // Of the card that would be first here.
  title: keyof typeof ERROR_CONTEXT;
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
        errorContext={ERROR_CONTEXT[title]}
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
