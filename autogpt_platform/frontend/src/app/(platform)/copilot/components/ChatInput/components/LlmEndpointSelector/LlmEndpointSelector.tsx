"use client";

import { Icon } from "@/components/atoms/Icon/Icon";
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuLabel,
  DropdownMenuRadioGroup,
  DropdownMenuRadioItem,
  DropdownMenuSeparator,
  DropdownMenuTrigger,
} from "@/components/molecules/DropdownMenu/DropdownMenu";
import { cn } from "@/lib/utils";
import { ServerStackIcon } from "@hugeicons/core-free-icons";
import { DEFAULT_ENDPOINT_VALUE, toEndpointValue } from "./helpers";
import { useLlmEndpointSelector } from "./useLlmEndpointSelector";

interface Props {
  sessionId: string | null;
  disabled?: boolean;
}

export function LlmEndpointSelector({ sessionId, disabled = false }: Props) {
  const { endpoints, isVisible, value, label, isDefault, selectValue } =
    useLlmEndpointSelector(sessionId);

  if (!isVisible) return null;

  return (
    <DropdownMenu>
      <DropdownMenuTrigger asChild disabled={disabled}>
        <button
          type="button"
          aria-label={`Model source: ${label}. Change model source`}
          title={`Model source: ${label}`}
          className={cn(
            "inline-flex h-8 items-center justify-center gap-1 rounded-pill text-caption font-medium transition-colors focus-visible:ring-2 focus-visible:ring-foreground-subtle focus-visible:outline-none",
            isDefault
              ? "w-8 text-foreground-tertiary hover:bg-surface-hover hover:text-foreground-body"
              : "max-w-48 bg-surface-hover px-2.5 text-foreground-body hover:bg-surface-active",
            disabled && "opacity-40",
          )}
        >
          <Icon icon={ServerStackIcon} size={16} aria-hidden="true" />
          {!isDefault && <span className="truncate">{label}</span>}
        </button>
      </DropdownMenuTrigger>
      <DropdownMenuContent align="end" className="w-72">
        <DropdownMenuLabel className="text-caption font-medium text-foreground-tertiary">
          Model for this chat
        </DropdownMenuLabel>
        <DropdownMenuRadioGroup value={value} onValueChange={selectValue}>
          <DropdownMenuRadioItem value={DEFAULT_ENDPOINT_VALUE}>
            <span className="font-medium text-foreground-strong">Default</span>
          </DropdownMenuRadioItem>
          {endpoints.map((endpoint) => (
            <div key={endpoint.id}>
              <DropdownMenuSeparator />
              <DropdownMenuLabel className="text-caption font-medium text-foreground-tertiary">
                {endpoint.name}
              </DropdownMenuLabel>
              {endpoint.models.map((model) => (
                <DropdownMenuRadioItem
                  key={model}
                  value={toEndpointValue(endpoint.id, model)}
                >
                  <span className="font-medium text-foreground-strong">
                    {model}
                  </span>
                </DropdownMenuRadioItem>
              ))}
            </div>
          ))}
        </DropdownMenuRadioGroup>
      </DropdownMenuContent>
    </DropdownMenu>
  );
}
