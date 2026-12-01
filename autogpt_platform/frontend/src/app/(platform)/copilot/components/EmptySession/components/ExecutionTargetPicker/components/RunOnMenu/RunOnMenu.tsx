"use client";

import type { ExecutorMachine } from "@/app/api/__generated__/models/executorMachine";
import { Button } from "@/components/atoms/Button/Button";
import { Icon } from "@/components/atoms/Icon/Icon";
import { Text } from "@/components/atoms/Text/Text";
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuLabel,
  DropdownMenuRadioGroup,
  DropdownMenuRadioItem,
  DropdownMenuSeparator,
  DropdownMenuTrigger,
} from "@/components/molecules/DropdownMenu/DropdownMenu";
import {
  ArrowDown01Icon,
  CloudIcon,
  ComputerIcon,
  PlusSignIcon,
} from "@hugeicons/core-free-icons";
import type { IconSvgElement } from "@hugeicons/react";
import { computerMenu } from "../../helpers";

const CLOUD = "cloud";

interface Chosen {
  machineID: string;
  label: string;
}

interface Props {
  isOpen: boolean;
  onOpenChange: (open: boolean) => void;
  machines: ExecutorMachine[];
  chosen: Chosen | null;
  isLoading: boolean;
  isError: boolean;
  onSelectCloud: () => void;
  onSelectMachine: (machineID: string) => void;
  onConnect: () => void;
}

export function RunOnMenu({
  isOpen,
  onOpenChange,
  machines,
  chosen,
  isLoading,
  isError,
  onSelectCloud,
  onSelectMachine,
  onConnect,
}: Props) {
  const { options, hasSharedNames } = computerMenu(machines);
  const chosenOption = options.find(
    (option) => option.value === chosen?.machineID,
  );
  const isChosenOffline = !!chosen && !chosenOption && !isLoading;
  const triggerIcon: IconSvgElement = chosen
    ? (chosenOption?.icon ?? ComputerIcon)
    : CloudIcon;
  const triggerLabel = chosen ? (chosenOption?.name ?? chosen.label) : "Cloud";

  function handleValueChange(value: string) {
    if (value === CLOUD) onSelectCloud();
    else onSelectMachine(value);
  }

  return (
    <DropdownMenu open={isOpen} onOpenChange={onOpenChange}>
      <DropdownMenuTrigger asChild>
        <Button
          type="button"
          variant="ghost"
          size="row"
          tone="quiet"
          aria-label={`Run on: ${triggerLabel}${isChosenOffline ? " (offline)" : ""}`}
          leadingIcon={triggerIcon}
          rightIcon={<Icon icon={ArrowDown01Icon} size={14} aria-hidden />}
          className="min-w-0 shrink-0"
        >
          <span className="max-w-40 min-w-0 truncate">{triggerLabel}</span>
        </Button>
      </DropdownMenuTrigger>
      <DropdownMenuContent
        align="start"
        className="max-h-[var(--radix-dropdown-menu-content-available-height)] w-72 max-w-[calc(100vw-2rem)] overflow-y-auto"
      >
        <DropdownMenuLabel>
          <Text variant="small" weight="medium" tone="muted" as="span">
            Run on
          </Text>
        </DropdownMenuLabel>
        <DropdownMenuRadioGroup
          value={chosen?.machineID ?? CLOUD}
          onValueChange={handleValueChange}
        >
          <DropdownMenuRadioItem value={CLOUD}>
            <ItemRow icon={CloudIcon} name="Cloud" />
          </DropdownMenuRadioItem>
          {options.map((option) => (
            <DropdownMenuRadioItem
              key={option.value}
              value={option.value}
              textValue={option.name}
              aria-label={`${option.name}, ${option.platform}`}
            >
              <ItemRow
                icon={option.icon}
                name={option.name}
                detail={option.platform}
              />
            </DropdownMenuRadioItem>
          ))}
          {chosen && isChosenOffline ? (
            <DropdownMenuRadioItem
              value={chosen.machineID}
              disabled
              aria-label={`${chosen.label}, offline`}
            >
              <ItemRow
                icon={ComputerIcon}
                name={chosen.label}
                detail="Offline"
              />
            </DropdownMenuRadioItem>
          ) : null}
        </DropdownMenuRadioGroup>
        <MenuNote
          isLoading={isLoading}
          isError={isError}
          hasSharedNames={hasSharedNames}
        />
        <DropdownMenuSeparator />
        <DropdownMenuItem inset onSelect={onConnect}>
          <ItemRow
            icon={PlusSignIcon}
            name={
              machines.length > 0
                ? "Connect another computer"
                : "Connect a computer"
            }
          />
        </DropdownMenuItem>
      </DropdownMenuContent>
    </DropdownMenu>
  );
}

interface MenuNoteProps {
  isLoading: boolean;
  isError: boolean;
  hasSharedNames: boolean;
}

function MenuNote({ isLoading, isError, hasSharedNames }: MenuNoteProps) {
  const note = isLoading
    ? "Looking for your computers…"
    : isError
      ? "Could not check your computers. Trying again…"
      : hasSharedNames
        ? "Some of your computers have the same name. To tell them apart, set display_name in each one's config.toml and start it again. The steps under Connect another computer list where that file is."
        : null;
  if (!note) return null;
  return (
    <div className="py-1.5 pr-2 pl-8">
      <Text role="status" variant="small" tone="muted" className="break-words">
        {note}
      </Text>
    </div>
  );
}

interface ItemRowProps {
  icon: IconSvgElement;
  name: string;
  detail?: string;
}

function ItemRow({ icon, name, detail }: ItemRowProps) {
  return (
    <span className="flex min-w-0 flex-1 items-center gap-2.5">
      <Icon icon={icon} size={16} aria-hidden />
      <span className="min-w-0 flex-1 truncate">{name}</span>
      {detail ? (
        <Text variant="small" tone="muted" as="span">
          {detail}
        </Text>
      ) : null}
    </span>
  );
}
