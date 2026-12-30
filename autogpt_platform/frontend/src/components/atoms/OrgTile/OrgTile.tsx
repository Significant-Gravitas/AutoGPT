import {
  Avatar,
  AvatarFallback,
  AvatarImage,
} from "@/components/atoms/Avatar/Avatar";
import { getTeamInitial } from "@/components/atoms/TeamTile/helpers";
import { Text } from "@/components/atoms/Text/Text";
import { cn } from "@/lib/utils";
import { isProtectedOrgAvatarUrl } from "@/services/org-team/avatar";

const SIZES = {
  small: { box: "size-6 rounded-md", text: "small" },
  medium: { box: "size-8 rounded-lg", text: "body" },
  large: { box: "size-10 rounded-lg", text: "large" },
  xlarge: { box: "size-11 rounded-xl", text: "large" },
} as const;

interface Props {
  name: string;
  /** Its logo, as the organization store holds it. */
  avatarUrl?: string | null;
  /** Letters other than the name's first: `getOrgLetters`. */
  letters?: string;
  size?: keyof typeof SIZES;
}

/** An organization's logo, or its letters on a dark square. */
export function OrgTile({
  name,
  avatarUrl = null,
  letters = getTeamInitial(name),
  size = "small",
}: Props) {
  const { box, text } = SIZES[size];
  return (
    <span
      aria-hidden
      data-slot="org-tile"
      className={cn("inline-flex shrink-0 overflow-hidden", box)}
    >
      <Avatar className="size-full rounded-none">
        <AvatarImage
          src={avatarUrl ?? ""}
          alt=""
          unoptimized={isProtectedOrgAvatarUrl(avatarUrl)}
        />
        <AvatarFallback square>
          <span className="flex size-full items-center justify-center bg-surface-inverse">
            <Text
              as="span"
              variant={letters.length > 1 && size === "small" ? "tiny" : text}
              weight="semibold"
              tone="inverse"
            >
              {letters}
            </Text>
          </span>
        </AvatarFallback>
      </Avatar>
    </span>
  );
}
