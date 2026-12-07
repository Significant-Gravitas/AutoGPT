"use client";

import { ArrowUpDownIcon } from "@hugeicons/core-free-icons";
import type { IconSvgElement } from "@hugeicons/react";
import { useState } from "react";
import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuRadioGroup,
  DropdownMenuRadioItem,
  DropdownMenuTrigger,
} from "@/components/molecules/DropdownMenu/DropdownMenu";
import { SearchInput } from "@/components/molecules/SearchInput/SearchInput";
import { PanelError } from "../PanelError";
import { PanelViewHeader } from "../PanelStack/PanelViewHeader";
import { ProfileRow } from "./ProfileRow";

export interface ProfileListItem {
  id: string;
  title: string;
  detail?: string | null;
  onSelect?: () => void;
}

type SortOrder = "name-asc" | "name-desc";

const SORT_LABELS: Record<SortOrder, string> = {
  "name-asc": "Name, A to Z",
  "name-desc": "Name, Z to A",
};

interface Props {
  /** "Schedules", "Workflows" or "Skills". */
  title: string;
  icon: IconSvgElement;
  items: ProfileListItem[];
  onBack: () => void;
  /** Set when the list failed to load: reads it again. */
  onRetry?: () => unknown;
}

/** Every schedule, workflow or skill of whoever the profile is about:
 *  searchable, sortable, and one step back to the profile. */
export function ProfileListView({
  title,
  icon,
  items,
  onBack,
  onRetry,
}: Props) {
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
  const count = needle ? `${matches.length} of ${items.length}` : items.length;

  if (onRetry) {
    return (
      <div className="flex flex-col gap-3 pt-2">
        <PanelViewHeader title={title} onBack={onBack} />
        <PanelError
          message={`Couldn't load ${title.toLowerCase()}.`}
          onRetry={onRetry}
        />
      </div>
    );
  }

  return (
    <div className="flex flex-col gap-3 pt-2">
      <PanelViewHeader title={title} count={count} onBack={onBack} />

      {items.length > 0 && (
        <div className="flex items-center gap-2">
          <SearchInput
            value={query}
            onChange={setQuery}
            placeholder={`Search ${title.toLowerCase()}`}
            size="small"
            className="min-w-0 flex-1"
          />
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
      )}

      {items.length === 0 ? (
        <Text variant="body" tone="muted" className="px-1 py-6 text-center">
          Nothing here yet.
        </Text>
      ) : shown.length === 0 ? (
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
              onSelect={item.onSelect}
            />
          ))}
        </div>
      )}
    </div>
  );
}
