import { useState } from "react";

import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";
import { cn } from "@/lib/utils";

interface Props {
  text: string;
}

/** On a phone two lines of it, and the rest when asked for. */
export function Instructions({ text }: Props) {
  const [isWhole, setIsWhole] = useState(false);
  return (
    <div className="flex flex-col items-start gap-1">
      <Text
        variant="body"
        tone="secondary"
        className={cn(
          "break-words whitespace-pre-wrap",
          !isWhole && "max-sm:line-clamp-2",
        )}
      >
        {text}
      </Text>
      {isWhole ? null : (
        <span className="sm:hidden">
          <Button
            variant="link"
            size="inline-xs"
            onClick={() => setIsWhole(true)}
          >
            Show all
          </Button>
        </span>
      )}
    </div>
  );
}
