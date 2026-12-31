"use client";

import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";
import { cn } from "@/lib/utils";

import { useCompanyAbout } from "./useCompanyAbout";

interface Props {
  orgName: string;
  about: string | null | undefined;
}

/** What an organization says about itself: two lines, the rest on request.
 *  Nothing where nothing is written. */
export function CompanyAbout({ orgName, about }: Props) {
  if (!about) return null;
  return (
    <section aria-label={`About ${orgName}`}>
      <TwoLines key={about} text={about} />
    </section>
  );
}

function TwoLines({ text }: { text: string }) {
  const { textRef, isOpen, isCut, toggle } = useCompanyAbout();
  return (
    <div
      ref={textRef}
      className={cn(
        "text-body",
        isOpen ? "flex flex-col-reverse items-start gap-1" : "line-clamp-2",
      )}
    >
      {/* Two floats: the first takes up line one, so that the button stands
          at the end of line two and the text ends before it. */}
      {isCut && !isOpen ? (
        <span aria-hidden className="float-right h-[1lh]" />
      ) : null}
      {isCut ? (
        <Button
          variant="link"
          size="inline"
          aria-expanded={isOpen}
          className={cn(!isOpen && "float-right clear-right ml-2")}
          onClick={toggle}
        >
          {isOpen ? "Show less" : "Show more"}
        </Button>
      ) : null}
      <Text
        as="span"
        variant="body"
        className={cn(
          "[overflow-wrap:anywhere]",
          isOpen && "whitespace-pre-wrap",
        )}
      >
        {text}
      </Text>
    </div>
  );
}
