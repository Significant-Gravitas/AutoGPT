import { type ReactNode, useId } from "react";
import { Text } from "@/components/atoms/Text/Text";
import { cn } from "@/lib/utils";

interface Props {
  title: string;
  /** Beside the title, in grey: "1", "2 new", "3 tasks". */
  count?: string;
  /** At the far end of the title's row: the Needs you stepper. */
  end?: ReactNode;
  className?: string;
  children: ReactNode;
}

/** One of Home's sections under the heading: its title and count, then
 *  what it holds. A section with nothing in it is not drawn at all. */
export function HomeSection({ title, count, end, className, children }: Props) {
  const headingId = useId();
  return (
    <section aria-labelledby={headingId} className={cn("mt-8", className)}>
      <div className="mb-3 flex flex-wrap items-center justify-between gap-x-3.5 gap-y-2 px-0.5">
        <div className="flex min-w-0 flex-wrap items-baseline gap-x-2.5">
          <Text
            id={headingId}
            as="h3"
            variant="h5"
            tone="primary"
            className="shrink-0 whitespace-nowrap"
          >
            {title}
          </Text>
          {count ? (
            <Text as="span" variant="body-sm" tone="secondary" tabular>
              {count}
            </Text>
          ) : null}
        </div>
        {end}
      </div>
      {children}
    </section>
  );
}
