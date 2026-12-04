"use client";
import type { APIKeyPermission } from "@/app/api/__generated__/models/aPIKeyPermission";
import { Icon } from "@/components/atoms/Icon/Icon";
import { Text } from "@/components/atoms/Text/Text";
import type { PermissionGroup } from "@/lib/api-key-scopes";
import { CheckmarkSquare02Icon, SquareIcon } from "@hugeicons/core-free-icons";
import type { ReactNode } from "react";

interface Props {
  label: string;
  description?: ReactNode;
  idPrefix: string;
  groups: PermissionGroup[];
  value: APIKeyPermission[];
  onChange: (next: APIKeyPermission[]) => void;
  "aria-describedby"?: string;
}

export function PermissionsCheckboxGroup({
  label,
  description,
  idPrefix,
  groups,
  value,
  onChange,
  "aria-describedby": describedBy,
}: Props) {
  const labelID = `${idPrefix}-permissions-label`;
  const descriptionID = `${idPrefix}-permissions-description`;
  const groupDescribedBy =
    [description ? descriptionID : undefined, describedBy]
      .filter(Boolean)
      .join(" ") || undefined;

  function toggle(permission: APIKeyPermission) {
    if (value.includes(permission)) {
      onChange(value.filter((p) => p !== permission));
    } else {
      onChange([...value, permission]);
    }
  }

  return (
    <div data-slot="permissions-checkbox-group" className="flex flex-col gap-2">
      <div className="flex flex-col gap-0.5">
        <Text id={labelID} variant="large" weight="medium" as="span">
          {label}
        </Text>
        {description && (
          <Text id={descriptionID} variant="small" tone="secondary">
            {description}
          </Text>
        )}
      </div>
      <div
        role="group"
        aria-labelledby={labelID}
        aria-describedby={groupDescribedBy}
        className="flex max-h-[min(320px,30vh)] flex-col gap-5 overflow-y-auto overscroll-contain pr-1"
      >
        {groups.map((group) => (
          <PermissionGroupOptions
            key={group.version}
            idPrefix={idPrefix}
            group={group}
            value={value}
            onToggle={toggle}
          />
        ))}
      </div>
    </div>
  );
}

interface GroupProps {
  idPrefix: string;
  group: PermissionGroup;
  value: APIKeyPermission[];
  onToggle: (permission: APIKeyPermission) => void;
}

function PermissionGroupOptions({
  idPrefix,
  group,
  value,
  onToggle,
}: GroupProps) {
  const headingID = `${idPrefix}-scopes-${group.version}`;

  return (
    <div
      data-slot="permissions-checkbox-group-section"
      role="group"
      aria-labelledby={headingID}
      className="flex flex-col gap-1"
    >
      <Text
        id={headingID}
        variant="small"
        weight="medium"
        as="span"
        tone="secondary"
      >
        {group.label}
      </Text>
      {group.options.map((option) => {
        const checked = value.includes(option.value);
        const optionID = `${idPrefix}-scope-${option.value}`;
        return (
          <button
            key={option.value}
            type="button"
            data-slot="permissions-checkbox-group-option"
            role="checkbox"
            aria-checked={checked}
            aria-labelledby={optionID}
            aria-describedby={`${optionID}-description`}
            onClick={() => onToggle(option.value)}
            className="-mx-1 flex items-start gap-2 rounded-md px-1 py-1 text-left hover:bg-surface-hover focus:outline-none focus-visible:ring-2 focus-visible:ring-action"
          >
            <Icon
              icon={checked ? CheckmarkSquare02Icon : SquareIcon}
              size={18}
              className="mt-0.5 shrink-0"
              aria-hidden="true"
            />
            <span className="flex min-w-0 flex-col">
              <Text id={optionID} variant="body" as="span" tone="body">
                {option.label}
              </Text>
              <Text
                id={`${optionID}-description`}
                variant="small"
                as="span"
                tone="secondary"
              >
                {option.description}
              </Text>
            </span>
          </button>
        );
      })}
    </div>
  );
}
