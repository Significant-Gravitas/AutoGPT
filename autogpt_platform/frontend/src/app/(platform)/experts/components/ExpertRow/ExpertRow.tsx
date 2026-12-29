import { Text } from "@/components/atoms/Text/Text";
import { expertPastel } from "@/components/molecules/ExpertAvatar/colors";
import Link from "next/link";
import type { ReactNode } from "react";

interface Props {
  href: string;
  name: string;
  detail: string | null;
  /** The expert's face, 40px wide. */
  face: ReactNode;
  color: string | undefined;
  /** Beside the name, such as "Needs you". */
  mark?: { label: string; tone: "warning" | "success" | "secondary" } | null;
  /** What can be pressed at the end of the row. */
  actions?: ReactNode;
  /** Under the row, such as a setup that failed. */
  children?: ReactNode;
}

/** One expert on a phone, where the computer has a card. */
export function ExpertRow({
  href,
  name,
  detail,
  face,
  color,
  mark,
  actions,
  children,
}: Props) {
  return (
    <li className="flex flex-col" aria-label={name}>
      <div className="flex items-center gap-2 p-3">
        <Link
          href={href}
          aria-label={`View ${name}`}
          className="flex min-w-0 flex-1 items-center gap-3"
        >
          <span
            className="flex size-12 shrink-0 items-center justify-center rounded-xl bg-surface-hover"
            // oxlint-disable-next-line design-system/no-inline-styles -- the wash is per-expert data (a pastel of the expert's hex)
            style={color ? { backgroundColor: expertPastel(color) } : undefined}
          >
            {face}
          </span>
          <span className="flex min-w-0 flex-col">
            <span className="flex min-w-0 items-baseline gap-2">
              <Text
                as="span"
                variant="body"
                weight="medium"
                tone="primary"
                className="truncate"
              >
                {name}
              </Text>
              {mark ? (
                <Text
                  as="span"
                  variant="small"
                  weight="medium"
                  tone={mark.tone}
                  className="shrink-0"
                >
                  {mark.label}
                </Text>
              ) : null}
            </span>
            {detail ? (
              <Text
                as="span"
                variant="small"
                tone="secondary"
                className="truncate"
              >
                {detail}
              </Text>
            ) : null}
          </span>
        </Link>
        {actions}
      </div>
      {children}
    </li>
  );
}
