import { Text } from "@/components/atoms/Text/Text";
import { splitNotice } from "@/services/experts/routine-notice";

interface Props {
  notice: string;
}

/** "What you take on" with a routine: the server's sentences, each on its own. */
export function RoutineNotice({ notice }: Props) {
  return (
    <ul
      data-slot="routine-notice"
      className="flex list-disc flex-col gap-1.5 pl-5 marker:text-foreground-subtle"
    >
      {splitNotice(notice).map((sentence, index) => (
        <Text
          as="li"
          key={index}
          variant="body"
          tone="secondary"
          className="break-words"
        >
          {sentence}
        </Text>
      ))}
    </ul>
  );
}
