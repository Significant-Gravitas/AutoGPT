import { Text } from "@/components/atoms/Text/Text";

interface Props {
  title: string;
  items: string[];
  tone?: "body" | "secondary";
}

export function CheckList({ title, items, tone = "body" }: Props) {
  return (
    <div className="flex flex-col gap-1">
      <Text variant="body" weight="medium" tone={tone}>
        {title}
      </Text>
      <ul aria-label={title} className="list-disc pl-5">
        {items.map((item) => (
          <li key={item}>
            <Text as="span" variant="body" tone={tone}>
              {item}
            </Text>
          </li>
        ))}
      </ul>
    </div>
  );
}
