"use client";

import { useState } from "react";
import Link from "next/link";
import {
  ArrowDown01Icon,
  ArrowLeft02Icon,
} from "@hugeicons/core-free-icons";
import type { IconSvgElement } from "@hugeicons/react";
import { Icon as UIIcon } from "@/components/atoms/Icon/Icon";
import {
  Popover,
  PopoverContent,
  PopoverTrigger,
} from "@/components/molecules/Popover/Popover";
import { Text } from "@/components/atoms/Text/Text";
import { cn } from "@/lib/utils";
import { SectionNavOwner, type SectionNavGroup } from "./SectionNavItem";

interface Props {
  groups: SectionNavGroup[];
  /** The button names the owner of these pages too: "Acme / Members". */
  namedOwnerID?: string;
  /** What the button says on a page the list leaves out. */
  sectionName: string;
  sectionIcon: IconSvgElement;
  showBackLink?: boolean;
}

export function SectionMobileNav({
  groups,
  namedOwnerID,
  sectionName,
  sectionIcon,
  showBackLink,
}: Props) {
  const [open, setOpen] = useState(false);
  // None on a page the list leaves out for this person.
  const currentGroup = groups.find(({ items }) =>
    items.some((item) => item.isActive),
  );
  const current = currentGroup?.items.find((item) => item.isActive);
  const owner =
    currentGroup?.owner?.id === namedOwnerID ? currentGroup?.owner : undefined;

  return (
    <div
      className={cn(
        "bg-surface-muted px-4 py-3 md:hidden",
        showBackLink && "flex items-center gap-2",
      )}
    >
      {showBackLink ? (
        <Link
          href="/copilot"
          aria-label="Back to home"
          className="flex items-center gap-1 rounded-lg py-1 pr-2 text-foreground-body transition-colors hover:text-foreground-base"
        >
          <UIIcon icon={ArrowLeft02Icon} size={16} />
        </Link>
      ) : null}
      <Popover open={open} onOpenChange={setOpen}>
        <PopoverTrigger asChild>
          <button
            type="button"
            className="flex max-w-full items-center gap-2 rounded-pill border border-border-base bg-surface px-3 py-2 outline-none focus-visible:ring-2 focus-visible:ring-action"
            aria-label={
              current
                ? `${sectionName} navigation, current: ${owner ? `${owner.name} / ` : ""}${current.label}`
                : `${sectionName} navigation`
            }
          >
            {owner ? (
              <>
                {owner.picture}
                <Text
                  variant="body"
                  as="span"
                  weight="medium"
                  className="min-w-0 truncate"
                >
                  {owner.name}
                </Text>
                <Text variant="body" as="span" tone="muted">
                  /
                </Text>
              </>
            ) : (
              <UIIcon
                icon={current?.Icon ?? sectionIcon}
                size={16}
                tone="base"
              />
            )}
            <Text
              variant="body"
              as="span"
              weight="medium"
              className="whitespace-nowrap"
            >
              {current?.label ?? sectionName}
            </Text>
            <UIIcon
              icon={ArrowDown01Icon}
              size={16}
              tone="body"
              motion="transform"
              className={cn("shrink-0", open && "rotate-180")}
            />
          </button>
        </PopoverTrigger>
        <PopoverContent
          align="start"
          sideOffset={8}
          className="w-[calc(100vw-32px)] max-w-sm p-2"
        >
          <nav className="flex flex-col gap-3">
            {groups.map((group) => (
              <div
                key={group.owner?.id ?? ""}
                role={group.owner ? "group" : undefined}
                aria-label={group.owner?.name}
                className="flex flex-col gap-1"
              >
                <SectionNavOwner owner={group.owner} />
                {group.items.map(({ label, href, Icon, answer, isActive }) => (
                  <Link
                    key={href}
                    href={href}
                    aria-current={isActive ? "page" : undefined}
                    onClick={() => setOpen(false)}
                    className={cn(
                      "flex h-[38px] items-center gap-2 rounded-lg px-3",
                      isActive ? "bg-surface-hover" : "hover:bg-surface-muted",
                    )}
                  >
                    <UIIcon icon={Icon} size={16} tone="base" />
                    <Text
                      variant="body"
                      as="span"
                      tone={isActive ? "base" : "body"}
                      weight={isActive ? "medium" : "normal"}
                      className="flex-1"
                    >
                      {label}
                    </Text>
                    {answer ? (
                      <Text variant="small" as="span" tone="muted">
                        {answer}
                      </Text>
                    ) : null}
                  </Link>
                ))}
              </div>
            ))}
          </nav>
        </PopoverContent>
      </Popover>
    </div>
  );
}
