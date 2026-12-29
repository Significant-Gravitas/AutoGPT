import { Text } from "@/components/atoms/Text/Text";
import type { ApiKeyWording } from "../../helpers";

type Props = {
  wording: ApiKeyWording;
  className?: string;
};

/** Points at where the provider hands out the secret, when it has a page. */
export function ApiKeyHelpLink({ wording, className }: Props) {
  if (!wording.helpUrl) return null;
  return (
    <Text
      variant="body"
      leading="5"
      as="p"
      tone="secondary"
      className={className}
    >
      Create a {wording.lower} in your{" "}
      <a
        href={wording.helpUrl}
        target="_blank"
        rel="noopener noreferrer"
        className="underline"
      >
        account settings
      </a>
      .
    </Text>
  );
}
