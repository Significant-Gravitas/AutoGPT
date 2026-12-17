import { Text } from "@/components/atoms/Text/Text";

interface Props {
  points: string[];
}

/** Up to three short points on what was found, as a plain list with grey
 *  bullets, the same on Home's result card and on the chat's task card. */
export function ResultPoints({ points }: Props) {
  return (
    <ul aria-label="What I found" className="flex flex-col gap-1">
      {points.map((point, index) => (
        <li key={`${index}-${point}`} className="flex gap-2.5">
          <span
            aria-hidden="true"
            className="mt-2 size-1.5 shrink-0 rounded-full bg-fill-subtle"
          />
          <Text
            as="span"
            variant="body"
            tone="body"
            className="min-w-0 text-pretty break-words"
          >
            {point}
          </Text>
        </li>
      ))}
    </ul>
  );
}
