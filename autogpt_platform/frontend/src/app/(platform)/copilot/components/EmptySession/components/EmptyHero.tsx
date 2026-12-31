"use client";

import type { ReactNode, Ref } from "react";
import { Text } from "@/components/atoms/Text/Text";
import { TextGenerateEffect } from "./TextGenerateEffect/TextGenerateEffect";
import { getExpertIntroSuffix, getGreetingTemplate } from "../helpers";
import { EditNameDialog } from "./EditNameDialog/EditNameDialog";
import { SlottedText } from "@/components/atoms/SlottedText/SlottedText";

const ENDING = " and it will find what to automate.";

interface Props {
  name: string | null;
  /** Null holds the line back (recipient still resolving) without moving
   * the composer below it. */
  intro: string | null;
  recipientPicker?: ReactNode;
  /** Where the chat starts. Absent when there is nothing to pick. */
  teamChip?: ReactNode;
  teamChipRef?: Ref<HTMLSpanElement>;
  /** An organization's sentence keeps only its first half below lg, where the whole
   *  of it would take three lines. */
  isInOrganization?: boolean;
  isExpert?: boolean;
  expertRole?: string | null;
}

// The regular empty-session hero. While a greeting is being written
// GreetingLoader renders in its place instead, and its orb travels into
// the intro card's heading under a shared layout id.
export function EmptyHero({
  name,
  intro,
  recipientPicker,
  teamChip,
  teamChipRef,
  isInOrganization = false,
  isExpert,
  expertRole,
}: Props) {
  const recipient = (
    <span className="mr-1 inline-block align-middle [&_button]:ml-0 [&_button]:text-lead">
      {recipientPicker}
    </span>
  );

  return (
    <>
      <div className="mb-1 flex items-center justify-center gap-3 pt-8 md:pt-0">
        <Text variant="h4" tone="primary">
          Hey
          {name ? (
            <>
              , <span className="text-foreground-strong">{name}</span>
            </>
          ) : (
            " there"
          )}
          <EditNameDialog currentName={name ?? ""} />
        </Text>
      </div>
      {intro === null ? (
        <div aria-hidden className="mb-8 text-heading-sm leading-normal">
          &nbsp;
        </div>
      ) : recipientPicker ? (
        <div className="mb-8 text-heading-sm leading-relaxed tracking-normal text-foreground-strong lg:text-balance xl:-mx-16">
          {isExpert ? (
            <>
              I&apos;m {recipient}
              {getExpertIntroSuffix(expertRole ?? null)}
            </>
          ) : (
            <SlottedText
              template={getGreetingTemplate(Boolean(teamChip))}
              slots={{
                recipient,
                // One unbreakable run, so no line starts with the comma.
                place: (
                  <span className="whitespace-nowrap">
                    <span
                      ref={teamChipRef}
                      className="inline-block max-w-full align-middle [&_button]:ml-0 [&_button]:text-lead"
                    >
                      {teamChip}
                    </span>
                    <span className="max-lg:hidden">,</span>
                  </span>
                ),
                ending: (
                  <span className={isInOrganization ? "max-lg:hidden" : ""}>
                    {teamChip ? ENDING : `,${ENDING}`}
                  </span>
                ),
              }}
            />
          )}
        </div>
      ) : (
        // Keyed on the text so switching recipient re-types the line.
        <TextGenerateEffect
          key={intro}
          className="mb-8 !font-normal [&_div]:!text-heading-sm [&_div]:!leading-normal [&_div]:!tracking-normal [&>div]:!mt-0"
          duration={0.6}
          words={intro}
        />
      )}
    </>
  );
}
