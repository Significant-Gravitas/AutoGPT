import { Text } from "@/components/atoms/Text/Text";

interface Props {
  message: string | null;
}

/** Why an answer did not land, said where the buttons are, so it is read
 *  where the answer was given. The card stays for another try. */
export function CardError({ message }: Props) {
  return (
    <div role="alert" className="empty:hidden">
      {message ? (
        <Text variant="body-sm" tone="error" align="center">
          {message}
        </Text>
      ) : null}
    </div>
  );
}
