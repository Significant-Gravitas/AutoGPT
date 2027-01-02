"use client";

import { useId } from "react";

import { Text, type TextProps } from "@/components/atoms/Text/Text";
import type { Variant } from "@/components/atoms/Text/helpers";
import type { MCPAuthScheme } from "@/lib/mcp-auth";

interface Props {
  value: MCPAuthScheme;
  onChange: (scheme: MCPAuthScheme) => void;
  disabled?: boolean;
  /** Disambiguates the accessible name when several connectors render at once. */
  nameSuffix?: string;
  className?: string;
  labelVariant: Variant;
  /** The parent's colour by default. */
  labelTone?: TextProps["tone"];
  labelWeight?: TextProps["weight"];
  labelLeading?: TextProps["leading"];
  selectClassName?: string;
}

/** Bearer/Basic selector shared by every surface that takes a manual MCP credential. */
export function MCPAuthSchemeField({
  value,
  onChange,
  disabled,
  nameSuffix,
  className,
  labelVariant,
  labelTone = "inherit",
  labelWeight,
  labelLeading,
  selectClassName,
}: Props) {
  const id = useId();
  const accessibleName = nameSuffix
    ? `Authentication type for ${nameSuffix}`
    : undefined;

  return (
    <div className={className}>
      <Text
        variant={labelVariant}
        weight={labelWeight}
        leading={labelLeading}
        as="label"
        tone={labelTone}
        htmlFor={id}
      >
        Authentication type
      </Text>
      <select
        id={id}
        aria-label={accessibleName}
        value={value}
        onChange={(e) => onChange(e.target.value as MCPAuthScheme)}
        disabled={disabled}
        className={selectClassName}
      >
        <option value="bearer">API token (Bearer)</option>
        <option value="basic">Basic authentication</option>
      </select>
    </div>
  );
}
