"use client";
import {
  Tooltip,
  TooltipContent,
  TooltipProvider,
  TooltipTrigger,
} from "@/components/atoms/Tooltip/BaseTooltip";

import {
  formatMaskedValue,
  typeBadgeLabel,
  type CredentialView,
} from "../../helpers";
import {
  ArrowRight02Icon,
  CheckmarkSquare02Icon,
  Delete02Icon,
  Loading03Icon,
  MoreVerticalIcon,
  SquareLock02Icon,
  SquareIcon,
} from "@hugeicons/core-free-icons";
import { OffMenuItem } from "@/app/(platform)/components/PlanLine/OffMenuItem";
import { Button } from "@/components/atoms/Button/Button";
import { Icon } from "@/components/atoms/Icon/Icon";
import { Text } from "@/components/atoms/Text/Text";
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuSeparator,
  DropdownMenuTrigger,
} from "@/components/molecules/DropdownMenu/DropdownMenu";

interface Props {
  credential: CredentialView;
  selected: boolean;
  onToggleSelected: () => void;
  onDelete: () => void;
  /** Where a connection can be given away: the dots in place of the bin. */
  onGive?: () => void;
  /** Why it can't be given; null when it can. */
  whyItStays?: string | null;
  /** The grey line, in place of the kind and the masked value. */
  line?: string;
  /** Why nothing can be given now. */
  giveOffReason?: string | null;
  isDeleting?: boolean;
}

export function CredentialRow({
  credential,
  selected,
  onToggleSelected,
  onDelete,
  onGive,
  whyItStays = null,
  line,
  giveOffReason = null,
  isDeleting = false,
}: Props) {
  return (
    <div
      data-selected={selected}
      className="flex w-full items-center justify-between py-3 pr-5 pl-3 transition-colors data-[selected=true]:bg-surface-hover"
    >
      <div className="flex items-center gap-3">
        {credential.isManaged ? (
          <div className="size-5 shrink-0" aria-hidden="true" />
        ) : (
          <button
            type="button"
            role="checkbox"
            aria-checked={selected}
            aria-label={`Select ${credential.title}`}
            onClick={onToggleSelected}
            className={`shrink-0 transition-colors focus:outline-none focus-visible:ring-2 focus-visible:ring-action ${
              selected
                ? "text-foreground-emphasis hover:text-foreground-strong"
                : "text-foreground-tertiary hover:text-foreground-body"
            }`}
          >
            {selected ? (
              <Icon icon={CheckmarkSquare02Icon} size={20} />
            ) : (
              <Icon icon={SquareIcon} size={20} />
            )}
          </button>
        )}

        <div className="flex flex-col gap-1">
          <div className="flex items-center gap-3">
            <span className="text-body leading-5.5 font-medium text-foreground-base">
              {credential.title}
            </span>
            {line ? null : (
              <span className="inline-flex items-center justify-center rounded-lg bg-surface-hover px-2 py-0.5 text-caption leading-5 font-medium text-foreground-body">
                {credential.isSignIn
                  ? "For chats"
                  : typeBadgeLabel(credential.type)}
              </span>
            )}
          </div>
          {line ? (
            <Text as="span" variant="small" tone="secondary">
              {line}
            </Text>
          ) : (
            <div className="flex items-center gap-3 leading-5">
              <span className="text-caption-sm leading-inherit font-medium tracking-eyebrow text-foreground-body uppercase">
                {credential.blocksNote ?? formatMaskedValue(credential)}
              </span>
            </div>
          )}
          {onGive && whyItStays ? (
            <span className="flex items-center gap-1.5">
              <Icon icon={SquareLock02Icon} size={14} tone="secondary" />
              <Text as="span" variant="small" tone="secondary">
                {whyItStays}
              </Text>
            </span>
          ) : null}
        </div>
      </div>

      {credential.isManaged ? (
        onGive ? null : (
          <TooltipProvider>
            <Tooltip>
              <TooltipTrigger asChild>
                <span
                  tabIndex={0}
                  className="text-caption-sm leading-inherit font-medium tracking-eyebrow text-foreground-body uppercase focus:outline-none focus-visible:ring-2 focus-visible:ring-action"
                >
                  Managed
                </span>
              </TooltipTrigger>
              <TooltipContent side="top">
                Managed by AutoGPT — cannot be removed
              </TooltipContent>
            </Tooltip>
          </TooltipProvider>
        )
      ) : onGive ? (
        <DropdownMenu>
          <DropdownMenuTrigger asChild>
            <Button
              variant="ghost"
              size="icon-sm"
              leadingIcon={MoreVerticalIcon}
              loading={isDeleting}
              aria-label={`More for ${credential.title}`}
              withTooltip={false}
            />
          </DropdownMenuTrigger>
          <DropdownMenuContent align="end">
            {giveOffReason ? (
              <OffMenuItem
                label="Give to a team…"
                reason={giveOffReason}
                icon={ArrowRight02Icon}
              />
            ) : (
              <DropdownMenuItem
                disabled={whyItStays !== null}
                onSelect={onGive}
              >
                <span className="flex items-center gap-2">
                  <Icon icon={ArrowRight02Icon} size={14} />
                  Give to a team…
                </span>
              </DropdownMenuItem>
            )}
            <DropdownMenuSeparator />
            <DropdownMenuItem tone="error-strong" onSelect={onDelete}>
              <span className="flex items-center gap-2">
                <Icon icon={Delete02Icon} size={14} />
                Remove
              </span>
            </DropdownMenuItem>
          </DropdownMenuContent>
        </DropdownMenu>
      ) : (
        <button
          type="button"
          onClick={onDelete}
          disabled={isDeleting}
          aria-busy={isDeleting}
          aria-label={`Delete ${credential.title}`}
          className="inline-flex size-5 items-center justify-center text-foreground-base transition-colors hover:text-error focus-visible:ring-1 focus-visible:ring-brand focus-visible:outline-none disabled:cursor-not-allowed disabled:opacity-50 disabled:hover:text-foreground-base"
        >
          {isDeleting ? (
            <Icon icon={Loading03Icon} size={20} spin />
          ) : (
            <Icon icon={Delete02Icon} size={20} />
          )}
        </button>
      )}
    </div>
  );
}
