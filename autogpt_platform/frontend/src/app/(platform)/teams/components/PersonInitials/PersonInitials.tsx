import { Text } from "@/components/atoms/Text/Text";
import { getTeamTileTone } from "@/components/atoms/TeamTile/helpers";
import { cn } from "@/lib/utils";

import { initialsOf } from "../../people";

const SIZES = {
  small: { box: "size-6", text: "tiny" },
  compact: { box: "size-7", text: "tiny" },
  medium: { box: "size-9", text: "small" },
  large: { box: "size-12", text: "body" },
} as const;

interface Props {
  person: { user_id: string; name?: string | null; email: string };
  size?: keyof typeof SIZES;
}

/** A person's initials on a tinted circle, always beside their name or a
 *  count that says who is meant. */
export function PersonInitials({ person, size = "medium" }: Props) {
  return (
    <span
      aria-hidden
      className={cn(
        "inline-flex shrink-0 items-center justify-center rounded-full",
        SIZES[size].box,
        getTeamTileTone(person.user_id, false),
      )}
    >
      <Text as="span" variant={SIZES[size].text} weight="medium" tone="inherit">
        {initialsOf(person)}
      </Text>
    </span>
  );
}
