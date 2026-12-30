import {
  Alert02Icon,
  Mail01Icon,
  Tick02Icon,
  UserCheck01Icon,
} from "@hugeicons/core-free-icons";

import { Button } from "@/components/atoms/Button/Button";
import { Icon } from "@/components/atoms/Icon/Icon";
import { Input } from "@/components/atoms/Input/Input";
import { Text } from "@/components/atoms/Text/Text";

import type { AddressAnswer } from "../helpers";
import type { useInviteField } from "./useInviteField";

const LOOKS = {
  member: { icon: UserCheck01Icon, tone: "muted", weight: "normal" },
  invited: { icon: Mail01Icon, tone: "muted", weight: "normal" },
  "invited-before": { icon: Tick02Icon, tone: "secondary", weight: "normal" },
  "no-seat": { icon: Alert02Icon, tone: "warning", weight: "medium" },
  invalid: { icon: Alert02Icon, tone: "error", weight: "medium" },
} as const;

const ANSWER_ID = "owner-card-address-answer";

interface Props {
  field: ReturnType<typeof useInviteField>;
  placeholder: string;
}

export function InviteField({ field, placeholder }: Props) {
  const { answer } = field;
  return (
    <form
      noValidate
      onSubmit={field.handleSubmit}
      className="flex flex-col gap-2"
    >
      <div className="flex items-start gap-2">
        <div className="relative min-w-0 flex-1">
          <Input
            id="owner-card-email"
            label="Email address to invite"
            hideLabel
            type="email"
            autoComplete="off"
            size="small"
            wrapperClassName="!mb-0"
            placeholder={placeholder}
            aria-describedby={answer ? ANSWER_ID : undefined}
            aria-invalid={answer?.kind === "invalid" || undefined}
            value={field.email}
            onChange={(event) => field.handleChange(event.target.value)}
            onBlur={field.handleBlur}
          />
          {answer ? (
            <span className="pointer-events-none absolute inset-y-1 right-3 flex items-center bg-surface pl-2 max-md:hidden">
              <Answer answer={answer} />
            </span>
          ) : null}
        </div>
        <Button
          type="submit"
          size="small"
          loading={field.isSending}
          disabled={field.isBlocked}
        >
          Invite
        </Button>
      </div>
      <span
        id={ANSWER_ID}
        role="status"
        className="px-1 empty:hidden md:sr-only"
      >
        {answer ? <Answer answer={answer} /> : null}
      </span>
    </form>
  );
}

function Answer({ answer }: { answer: AddressAnswer }) {
  const { icon, tone, weight } = LOOKS[answer.kind];
  return (
    <Text
      as="span"
      variant="small"
      tone={tone}
      weight={weight}
      className="flex items-center gap-1.5"
    >
      <Icon icon={icon} size={16} className="shrink-0" />
      {answer.words}
    </Text>
  );
}
