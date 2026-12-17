import { Text } from "@/components/atoms/Text/Text";

interface Props {
  children: string;
}

/** A small grey tag at the end of a card's top row: "Start here", "Skipped". */
export function CardTag({ children }: Props) {
  return (
    <span className="shrink-0 rounded-pill bg-surface-hover px-3 py-1.5">
      <Text as="span" variant="small" weight="medium" tone="secondary">
        {children}
      </Text>
    </span>
  );
}
