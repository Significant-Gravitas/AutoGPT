import {
  Alert02Icon,
  Cancel01Icon,
  SquareLock02Icon,
  Mail01Icon,
  Tick02Icon,
  UserCheck01Icon,
} from "@hugeicons/core-free-icons";
import type { IconSvgElement } from "@hugeicons/react";

import { Button } from "@/components/atoms/Button/Button";
import { Icon } from "@/components/atoms/Icon/Icon";
import { Text } from "@/components/atoms/Text/Text";
import type { Tone } from "@/components/styles/tones";

import type { Address, AddressKind } from "../helpers";

interface Look {
  icon: IconSvgElement;
  iconTone: Tone;
  answerTone: Tone;
  // The answer is a sentence and stands under the address.
  isLong?: boolean;
}

const LOOKS: Record<AddressKind, Look> = {
  new: { icon: Tick02Icon, iconTone: "success", answerTone: "secondary" },
  again: {
    icon: Tick02Icon,
    iconTone: "success",
    answerTone: "secondary",
    isLong: true,
  },
  replaces: {
    icon: Tick02Icon,
    iconTone: "success",
    answerTone: "secondary",
    isLong: true,
  },
  "no-seat": {
    icon: Alert02Icon,
    iconTone: "warning",
    answerTone: "warning",
  },
  member: { icon: UserCheck01Icon, iconTone: "muted", answerTone: "muted" },
  invited: { icon: Mail01Icon, iconTone: "muted", answerTone: "muted" },
  "owner-only": {
    icon: SquareLock02Icon,
    iconTone: "muted",
    answerTone: "muted",
    isLong: true,
  },
  invalid: {
    icon: Alert02Icon,
    iconTone: "danger",
    answerTone: "error-strong",
  },
};

interface Props {
  address: Address;
  onRemove?: () => void;
}

export function AddressRow({ address, onRemove }: Props) {
  const { email, kind, answer } = address;
  const { icon, iconTone, answerTone, isLong } = LOOKS[kind];
  const isQuiet = !address.isSent && kind !== "no-seat" && kind !== "invalid";

  return (
    <li className="flex min-h-10 items-center gap-2.5 px-3 py-1.5">
      <Icon icon={icon} size={16} tone={iconTone} className="shrink-0" />
      <span className="flex min-w-0 flex-1 flex-col">
        <Text
          as="span"
          variant="body"
          tone={isQuiet ? "muted" : "base"}
          className="truncate"
        >
          {email}
        </Text>
        {isLong ? (
          <Text as="span" variant="small" tone={answerTone}>
            {answer}
          </Text>
        ) : null}
      </span>
      {isLong ? null : (
        <Text as="span" variant="small" tone={answerTone} className="shrink-0">
          {answer}
        </Text>
      )}
      {onRemove ? (
        <Button
          variant="ghost"
          size="icon-2xs"
          tone="quiet"
          leadingIcon={Cancel01Icon}
          aria-label={`Take ${email} off the list`}
          withTooltip={false}
          onClick={onRemove}
        />
      ) : null}
    </li>
  );
}
