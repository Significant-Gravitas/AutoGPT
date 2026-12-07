import { OverflowText } from "@/components/atoms/OverflowText/OverflowText";
import { Text } from "@/components/atoms/Text/Text";
import { getExpertRoleLabel } from "@/services/experts/expert-role-label";
import { cn } from "@/lib/utils";
import type { ReactNode } from "react";

interface Props {
  name: string;
  isOtto?: boolean;
  role?: string | null;
  jobTitle?: string | null;
  size?: "compact" | "card" | "page";
  nameAccessory?: ReactNode;
  /** Badges and icons ride the middle of the name; a second line of type
   *  sits on its baseline. */
  nameAlign?: "center" | "baseline";
  areaClassName?: string;
  /** Category colour for the title on the name line: a gradient fill with
   *  a soft glow in that colour (card and page sizes only). */
  areaColor?: string;
}

export function ExpertIdentityDetails({
  name,
  isOtto = false,
  role,
  jobTitle,
  size = "card",
  nameAccessory,
  nameAlign = "center",
  areaClassName,
  areaColor,
}: Props) {
  const compact = size === "compact";
  const Container = compact ? "span" : "div";
  const area = jobTitle || (role ? getExpertRoleLabel(role) : null);
  // What someone does says more than "AI Expert" does, so on a card or a page
  // it rides the name line and takes that line's place. Compact sizes have no
  // room for it and keep it on the line below. The category pill belongs to
  // the card, not here, so the two never say the same thing twice.
  const titleOnNameLine = compact ? null : area;

  return (
    <Container
      data-slot="expert-identity"
      className={cn(
        "flex min-w-0 flex-col text-left",
        compact ? "gap-0" : "gap-1",
      )}
    >
      <Container
        data-slot="expert-identity-name-line"
        className={cn(
          "flex min-w-0 gap-2",
          size === "page" && "flex-wrap gap-y-0",
          nameAlign === "baseline" ? "items-baseline" : "items-center",
        )}
      >
        {compact ? (
          // A compact identity sits in a narrow row (the sidebar, a chip):
          // a long name fades out and shows in full on hover.
          <OverflowText
            value={name}
            variant="body"
            tone="primary"
            weight="medium"
            leading="4.5"
            overflow="fade"
            data-slot="expert-identity-name"
          />
        ) : (
          <Text
            as={size === "page" ? "h1" : "span"}
            variant={size === "page" ? "heading-md" : "lead"}
            tone="primary"
            weight="semibold"
            data-slot="expert-identity-name"
            className={cn(
              "min-w-0",
              size === "page" ? "max-w-full break-words" : "truncate",
            )}
          >
            {name}
          </Text>
        )}
        {titleOnNameLine ? (
          <Text
            as="span"
            variant={size === "card" ? "body-sm" : "body"}
            tone="secondary"
            weight={size === "card" ? "normal" : undefined}
            leading={size === "card" ? "inherit" : undefined}
            data-slot="expert-identity-title"
            className={cn(
              "min-w-0",
              size === "page" ? "max-w-full break-words" : "truncate",
              // oxlint-disable-next-line design-system/require-static-classes -- forwards the caller's areaClassName
              areaClassName,
            )}
            title={titleOnNameLine}
          >
            {areaColor ? (
              <>
                {"• "}
                <span
                  data-slot="expert-identity-title-text"
                  className={cn(
                    "bg-clip-text font-medium text-transparent",
                    size === "card" && "text-body-md leading-inherit",
                    size === "page" && "text-lead",
                  )}
                  style={{
                    // oxlint-disable-next-line design-system/no-inline-styles -- gradient mixes the runtime category colour with the emphasis text colour
                    backgroundImage: `linear-gradient(90deg, color-mix(in srgb, ${areaColor} 60%, rgb(var(--color-foreground-emphasis))), color-mix(in srgb, ${areaColor} 85%, rgb(var(--color-foreground-emphasis))))`,
                    // oxlint-disable-next-line design-system/no-inline-styles -- glow in the runtime category colour
                    filter: `drop-shadow(0 0 6px color-mix(in srgb, ${areaColor} 45%, transparent))`,
                  }}
                >
                  {titleOnNameLine}
                </span>
              </>
            ) : (
              <>
                {"•"} {titleOnNameLine}
              </>
            )}
          </Text>
        ) : null}
        {nameAccessory}
      </Container>
      {!area ? (
        <Text
          as="span"
          variant="small"
          tone="muted"
          data-slot="expert-identity-subtitle"
        >
          {isOtto ? "Your personal Head of AI" : "AI Expert"}
        </Text>
      ) : null}
      {compact && area ? (
        <OverflowText
          value={area}
          variant="small"
          leading="4"
          tone="secondary"
          overflow="fade"
          data-slot="expert-identity-area"
          // oxlint-disable-next-line design-system/require-static-classes -- forwards the caller's areaClassName
          className={areaClassName}
        />
      ) : null}
    </Container>
  );
}
