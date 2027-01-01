import { SquareLock01Icon, Tick02Icon } from "@hugeicons/core-free-icons";
import { useId } from "react";

import { Icon } from "@/components/atoms/Icon/Icon";
import { Text } from "@/components/atoms/Text/Text";
import { cn } from "@/lib/utils";

export type JoinPolicy = "OPEN" | "PRIVATE";

interface Props {
  orgName: string;
  value: JoinPolicy;
  onChange: (value: JoinPolicy) => void;
}

/** Who can join a team: anyone in the organization, or only people added. */
export function JoinPolicyChoice({ orgName, value, onChange }: Props) {
  const id = useId();
  const choices = [
    {
      value: "OPEN" as const,
      title: `Anyone at ${orgName}`,
      detail: `Everyone at ${orgName} can see it and join.`,
    },
    {
      value: "PRIVATE" as const,
      title: "Only people who are added",
      detail: "Private. People join only when they are added.",
    },
  ];

  return (
    <div role="radiogroup" aria-labelledby={id} className="flex flex-col gap-2">
      <Text variant="large" weight="medium" id={id}>
        Who can join
      </Text>
      {choices.map((choice) => {
        const isOn = choice.value === value;
        return (
          <label
            key={choice.value}
            className={cn(
              "flex cursor-pointer items-start gap-3 rounded-lg border p-3 has-focus-visible:ring-1 has-focus-visible:ring-focus",
              isOn ? "border-border-strong" : "border-separator",
            )}
          >
            <input
              type="radio"
              name={id}
              checked={isOn}
              onChange={() => onChange(choice.value)}
              aria-labelledby={`${id}-${choice.value}`}
              aria-describedby={`${id}-${choice.value}-detail`}
              className="sr-only"
            />
            <RadioMark isOn={isOn} />
            <span className="flex min-w-0 flex-1 flex-col">
              <Text
                as="span"
                variant="body"
                weight="medium"
                id={`${id}-${choice.value}`}
              >
                {choice.title}
              </Text>
              <Text
                as="span"
                variant="small"
                tone="secondary"
                id={`${id}-${choice.value}-detail`}
              >
                {choice.detail}
              </Text>
            </span>
            {choice.value === "PRIVATE" ? (
              <Icon
                icon={SquareLock01Icon}
                size={16}
                tone="secondary"
                className="mt-0.5 shrink-0"
              />
            ) : null}
          </label>
        );
      })}
    </div>
  );
}

/** The mark of a choice drawn as a card; the radio itself is hidden. */
export function RadioMark({ isOn }: { isOn: boolean }) {
  return (
    <span
      aria-hidden
      className={cn(
        "mt-0.5 flex size-5 shrink-0 items-center justify-center rounded-full border",
        isOn
          ? "border-action bg-action text-action-foreground"
          : "border-border-strong",
      )}
    >
      {isOn ? <Icon icon={Tick02Icon} size={12} /> : null}
    </span>
  );
}
