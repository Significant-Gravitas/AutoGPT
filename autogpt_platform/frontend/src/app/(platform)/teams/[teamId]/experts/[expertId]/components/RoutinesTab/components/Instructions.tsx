import { useLayoutEffect, useRef, useState } from "react";

import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";
import { cn } from "@/lib/utils";

interface Props {
  text: string;
}

/** On a phone two lines of it, and the rest when asked for. */
export function Instructions({ text }: Props) {
  const ref = useRef<HTMLDivElement>(null);
  const [isWhole, setIsWhole] = useState(false);
  const [isCut, setIsCut] = useState(false);

  useLayoutEffect(() => {
    const words = ref.current?.firstElementChild;
    if (!words) return;
    const measure = () => setIsCut(words.scrollHeight > words.clientHeight + 1);
    measure();
    // The window may get narrower, which cuts them.
    const observer = new ResizeObserver(measure);
    observer.observe(words);
    return () => observer.disconnect();
  }, [text, isWhole]);

  return (
    <div ref={ref} className="flex flex-col items-start gap-1">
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
      {isCut ? (
        <Button
          variant="link"
          size="inline-xs"
          onClick={() => setIsWhole(true)}
        >
          Show all
        </Button>
      ) : null}
    </div>
  );
}
