import { Icon } from "@/components/atoms/Icon/Icon";
import { Text } from "@/components/atoms/Text/Text";
import { Tick02Icon } from "@hugeicons/core-free-icons";

/** One thing that happens, in a list of them. */
export function EffectLine({ children }: { children: string }) {
  return (
    <li className="flex items-start gap-2.5">
      <Icon
        icon={Tick02Icon}
        size={16}
        tone="success"
        aria-hidden
        className="mt-0.5 shrink-0"
      />
      <Text variant="body" as="span" className="min-w-0 break-words">
        {children}
      </Text>
    </li>
  );
}
