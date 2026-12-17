import { Text } from "@/components/atoms/Text/Text";

interface Props {
  /** The finished task's email can reach them, as the server says;
   *  otherwise the result waits on Home. */
  emailOn: boolean;
}

/** Telling the customer they can go, and where the result will be: one
 *  plain grey line at the card's foot. The email comes from Otto, so it is
 *  not the Expert's promise. */
export function LeaveLine({ emailOn }: Props) {
  return (
    <Text variant="body-sm" tone="secondary">
      {emailOn
        ? "You can leave. You'll get an email when it's ready."
        : "You can leave. It'll be on Home when I need you or when it's done."}
    </Text>
  );
}
