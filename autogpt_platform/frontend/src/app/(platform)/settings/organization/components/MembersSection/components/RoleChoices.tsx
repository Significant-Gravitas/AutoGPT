import { Tick02Icon } from "@hugeicons/core-free-icons";
import { useId } from "react";

import { Icon } from "@/components/atoms/Icon/Icon";
import { Text } from "@/components/atoms/Text/Text";
import { cn } from "@/lib/utils";

import { ORG_ROLES, type OrgRole } from "../../OrgRoleSelect/roleAccess";

interface Props {
  value: OrgRole;
  onChange: (role: OrgRole) => void;
  disabled: boolean;
}

export function RoleChoices({ value, onChange, disabled }: Props) {
  const id = useId();
  return (
    <div
      role="radiogroup"
      aria-label="Role"
      className="flex flex-col divide-y divide-separator"
    >
      {ORG_ROLES.map((role) => {
        const isChosen = role.value === value;
        return (
          <label
            key={role.value}
            className="flex cursor-pointer items-start gap-3 py-3 first:pt-0"
          >
            <input
              type="radio"
              name={id}
              aria-labelledby={`${id}-${role.value}-name`}
              aria-describedby={`${id}-${role.value}-description`}
              className="peer sr-only"
              checked={isChosen}
              disabled={disabled}
              onChange={() => onChange(role.value)}
            />
            <span
              aria-hidden
              className={cn(
                "mt-0.5 flex size-5 shrink-0 items-center justify-center rounded-full border peer-focus-visible:ring-2 peer-focus-visible:ring-focus peer-focus-visible:ring-offset-2",
                isChosen
                  ? "border-action bg-action text-action-foreground"
                  : "border-border-strong",
              )}
            >
              {isChosen ? <Icon icon={Tick02Icon} size={12} /> : null}
            </span>
            <span className="flex min-w-0 flex-col">
              <Text
                id={`${id}-${role.value}-name`}
                as="span"
                variant="body"
                weight="medium"
              >
                {role.label}
              </Text>
              <Text
                id={`${id}-${role.value}-description`}
                as="span"
                variant="small"
                tone="secondary"
              >
                {role.description}
              </Text>
            </span>
          </label>
        );
      })}
    </div>
  );
}
