"use client";

import { Delete02Icon, MoreVerticalIcon } from "@hugeicons/core-free-icons";
import { useState } from "react";

import type { SharedCredentialMeta } from "@/app/api/__generated__/models/sharedCredentialMeta";
import { Button } from "@/components/atoms/Button/Button";
import { Icon } from "@/components/atoms/Icon/Icon";
import { Text } from "@/components/atoms/Text/Text";
import { serviceName } from "@/components/contextual/IntegrationsPanel/helpers";
import { ConnectionRow } from "@/components/contextual/SharedConnections/ConnectionRow";
import {
  accountLine,
  connectionName,
} from "@/components/contextual/SharedConnections/helpers";
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuTrigger,
} from "@/components/molecules/DropdownMenu/DropdownMenu";
import { SearchInput } from "@/components/molecules/SearchInput/SearchInput";

const FIRST_SHOWN = 8;

interface Props {
  connections: SharedCredentialMeta[];
  // Whose they are, as a sentence says it.
  teamName: string;
  detailOf: (connection: SharedCredentialMeta) => string;
  // Null for somebody who may not remove them.
  removeLabel: string | null;
  onRemove: (connection: SharedCredentialMeta) => void;
}

export function ConnectionList({
  connections,
  teamName,
  detailOf,
  removeLabel,
  onRemove,
}: Props) {
  const [search, setSearch] = useState("");
  const [isExpanded, setIsExpanded] = useState(false);
  const wanted = search.trim().toLowerCase();
  const found = connections.filter((connection) =>
    `${serviceName(connection)} ${accountLine(connection)}`
      .toLowerCase()
      .includes(wanted),
  );
  const shown =
    isExpanded || wanted !== "" ? found : found.slice(0, FIRST_SHOWN);

  return (
    <>
      {connections.length > FIRST_SHOWN || search !== "" ? (
        <SearchInput
          size="small"
          value={search}
          onChange={setSearch}
          placeholder={`Search ${connections.length} connections`}
        />
      ) : null}
      {shown.length === 0 ? (
        <Text variant="body" tone="secondary">
          Nothing in {teamName} matches “{search.trim()}”.
        </Text>
      ) : (
        <div className="rounded-2xl bg-surface smooth-shadow-ring-sm">
          <ul className="divide-y divide-separator">
            {shown.map((connection) => (
              <ConnectionRow
                key={connection.id}
                connection={connection}
                detail={detailOf(connection)}
              >
                {removeLabel ? (
                  <DropdownMenu>
                    <DropdownMenuTrigger asChild>
                      <Button
                        variant="ghost"
                        size="icon-sm"
                        leadingIcon={MoreVerticalIcon}
                        aria-label={`More for ${connectionName(connection)}`}
                        withTooltip={false}
                      />
                    </DropdownMenuTrigger>
                    <DropdownMenuContent align="end">
                      <DropdownMenuItem
                        tone="error-strong"
                        onSelect={() => onRemove(connection)}
                      >
                        <span className="flex items-center gap-2">
                          <Icon icon={Delete02Icon} size={14} />
                          {removeLabel}
                        </span>
                      </DropdownMenuItem>
                    </DropdownMenuContent>
                  </DropdownMenu>
                ) : null}
              </ConnectionRow>
            ))}
          </ul>
          {shown.length < found.length ? (
            <div className="border-t border-separator px-4 py-3">
              <Button
                variant="link-quiet"
                size="inline"
                tone="secondary"
                onClick={() => setIsExpanded(true)}
              >
                Show all {found.length}
              </Button>
            </div>
          ) : null}
        </div>
      )}
    </>
  );
}
