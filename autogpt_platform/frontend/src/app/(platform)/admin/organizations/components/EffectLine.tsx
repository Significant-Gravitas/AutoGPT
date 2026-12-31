import { Icon } from "@/components/atoms/Icon/Icon";
import { Text } from "@/components/atoms/Text/Text";
import { Cancel01Icon, Tick02Icon } from "@hugeicons/core-free-icons";

interface Props {
  /** For something that isn't done. */
  isNot?: boolean;
  children: string;
}

/** One thing that happens, in a list of them. */
export function EffectLine({ isNot = false, children }: Props) {
  return (
    <li className="flex items-start gap-2.5">
      <Icon
        icon={isNot ? Cancel01Icon : Tick02Icon}
        size={16}
        tone={isNot ? "error" : "success"}
        aria-hidden
        className="mt-0.5 shrink-0"
      />
      <Text variant="body" as="span" className="min-w-0 break-words">
        {children}
      </Text>
    </li>
  );
}
