"use client";

import {
  ArrowLeft02Icon,
  ArrowUpDownIcon,
  Search01Icon,
} from "@hugeicons/core-free-icons";
import type { IconSvgElement } from "@hugeicons/react";
import type { ReactNode } from "react";
import { useState } from "react";
import { Button } from "@/components/atoms/Button/Button";
import { Icon } from "@/components/atoms/Icon/Icon";
import { Input } from "@/components/atoms/Input/Input";
import { Text } from "@/components/atoms/Text/Text";
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuRadioGroup,
  DropdownMenuRadioItem,
  DropdownMenuTrigger,
} from "@/components/molecules/DropdownMenu/DropdownMenu";
import { ProfileRow } from "./ProfileSection";

export interface ProfileListItem {
  id: string;
  title: string;
  detail?: string | null;
  href: string;
  action?: ReactNode;
}

type SortOrder = "name-asc" | "name-desc";

const SORT_LABELS: Record<SortOrder, string> = {
  "name-asc": "Name, A to Z",
  "name-desc": "Name, Z to A",
};

interface Props {
  /** "Schedules" or "Workflows". */
  title: string;
  icon: IconSvgElement;
  items: ProfileListItem[];
  onBack: () => void;
}

/** Every schedule or workflow of the expert, opened from a section's "See
 *  all": searchable, sortable, and one step back to the profile. */
export function ProfileListView({ title, icon, items, onBack }: Props) {
  const [query, setQuery] = useState("");
  const [sort, setSort] = useState<SortOrder>("name-asc");

  const needle = query.trim().toLowerCase();
  const direction = sort === "name-asc" ? 1 : -1;
  const matches = items.filter(
    (item) =>
      !needle ||
      item.title.toLowerCase().includes(needle) ||
      (item.detail ?? "").toLowerCase().includes(needle),
  );
  const shown = [...matches].sort(
    (a, b) => direction * a.title.localeCompare(b.title),
  );

  return (
    <div className="flex flex-col gap-3 pt-2">
      {/* The right end stays clear for the panel's own corner buttons. */}
      <div className="flex h-7 items-center gap-1.5 pr-16">
        <Button
          variant="ghost"
          size="icon-bar"
          shape="soft"
          leadingIcon={ArrowLeft02Icon}
          onClick={onBack}
          aria-label="Back to profile"
        />
        <Text as="h2" variant="large" weight="medium" tone="primary">
          {title}
        </Text>
        <Text as="span" variant="body" tone="muted">
          {items.length}
        </Text>
      </div>

      <div className="flex items-center gap-2">
        <div className="relative min-w-0 flex-1">
          <Icon
            icon={Search01Icon}
            size={16}
            tone="muted"
            className="pointer-events-none absolute top-1/2 left-3 z-raised -translate-y-1/2"
          />
          <Input
            id="profile-list-search"
            label={`Search ${title.toLowerCase()}`}
            hideLabel
            size="small"
            value={query}
            onChange={(event) => setQuery(event.target.value)}
            wrapperClassName="!mb-0"
            className="pl-9 focus:border-brand/25 focus:ring-brand/25"
          />
        </div>
        <DropdownMenu>
          <DropdownMenuTrigger asChild>
            <Button
              variant="outline"
              size="icon-sm"
              shape="soft"
              withTooltip={false}
              leadingIcon={ArrowUpDownIcon}
              aria-label={`Sort: ${SORT_LABELS[sort]}`}
            />
          </DropdownMenuTrigger>
          <DropdownMenuContent align="end">
            <DropdownMenuRadioGroup
              value={sort}
              onValueChange={(value) => setSort(value as SortOrder)}
            >
              {(Object.keys(SORT_LABELS) as SortOrder[]).map((order) => (
                <DropdownMenuRadioItem key={order} value={order}>
                  {SORT_LABELS[order]}
                </DropdownMenuRadioItem>
              ))}
            </DropdownMenuRadioGroup>
          </DropdownMenuContent>
        </DropdownMenu>
      </div>

      {shown.length === 0 ? (
        <Text variant="body" tone="muted" className="px-1 py-6 text-center">
          Nothing matches &quot;{query.trim()}&quot;.
        </Text>
      ) : (
        <div className="overflow-hidden rounded-2xl border border-border-base bg-surface p-1.5">
          {shown.map((item) => (
            <ProfileRow
              key={item.id}
              icon={icon}
              title={item.title}
              detail={item.detail}
              href={item.href}
              action={item.action}
            />
          ))}
        </div>
      )}
    </div>
  );
}
