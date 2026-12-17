import { Text } from "@/components/atoms/Text/Text";
import { cn } from "@/lib/utils";

interface Props {
  message: string | null;
  className?: string;
}

/** Why an answer did not land, said where the buttons are, so it is read
 *  where the answer was given. The card stays for another try. */
export function CardError({ message, className }: Props) {
  return (
    <div role="alert" className={cn("empty:hidden", className)}>
      {message ? (
        <Text variant="body-sm" tone="error" align="center">
          {message}
        </Text>
      ) : null}
    </div>
  );
}
