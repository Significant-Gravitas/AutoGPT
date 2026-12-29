"use client";

import { ArrowDown01Icon, Cancel01Icon } from "@hugeicons/core-free-icons";
import { useState } from "react";

import { Button } from "@/components/atoms/Button/Button";
import { Icon } from "@/components/atoms/Icon/Icon";
import { Link } from "@/components/atoms/Link/Link";
import { OrgTile } from "@/components/atoms/OrgTile/OrgTile";
import { Text } from "@/components/atoms/Text/Text";
import { useAuth } from "@/lib/auth/hooks/useAuth";
import { cn } from "@/lib/utils";

import { useIsMobile } from "../../useIsMobile";
import { useInvitationBar } from "../HomeNotices/useInvitationBar";
import { InviteField } from "./components/InviteField";
import { SeatFaces } from "./components/SeatFaces";
import { SentLine } from "./components/SentLine";
import { useInviteField } from "./components/useInviteField";
import {
  describePlan,
  exampleAddress,
  isStillOpen,
  moreSeatsHref,
  seatsFree,
} from "./helpers";
import { type OwnerCardData, useOwnerCard } from "./useOwnerCard";

interface Props {
  className?: string;
}

/** A new organization's owner is told it is theirs, and invites from Home. */
export function OwnerCard({ className }: Props) {
  const { card, handleHide } = useOwnerCard();
  if (!card) return null;
  return <OpenCard {...card} className={className} onHide={handleHide} />;
}

interface OpenCardProps extends OwnerCardData {
  className?: string;
  onHide: () => void;
}

function OpenCard({ className, onHide, ...card }: OpenCardProps) {
  const { org, plan, invitations, hasOtherTeams } = card;
  const { user } = useAuth();
  const field = useInviteField(card);
  const isPhone = useIsMobile();
  const { isVisible: isBarShown } = useInvitationBar();
  const [isUnfolded, setIsUnfolded] = useState(false);

  const members = card.members.toSorted(
    (a, b) => Number(b.is_owner) - Number(a.is_owner),
  );
  const waiting = invitations.filter(isStillOpen);
  const free = seatsFree(plan);
  const isFull = free === 0 && field.email === "";
  const question =
    members.length + waiting.length > 1 ? "Who else?" : "Who's joining you?";
  const seatsLine =
    free === null ? null : `${free} of ${plan.seats} seats free`;
  const planLine = describePlan(plan);
  const frame = cn(
    "flex w-full flex-col rounded-3xl border border-border-base bg-surface text-left shadow-sm",
    className,
  );

  if (isPhone && isBarShown && !isUnfolded) {
    return (
      <button
        type="button"
        aria-expanded={false}
        onClick={() => setIsUnfolded(true)}
        className={cn(
          frame,
          "p-4 outline-none focus-visible:ring-1 focus-visible:ring-focus",
        )}
      >
        <span className="flex w-full items-center gap-3">
          <OrgTile name={org.name} avatarUrl={org.avatarUrl} size="large" />
          <span className="flex min-w-0 flex-1 flex-col">
            <Text as="span" variant="large" weight="medium">
              {org.name} is yours
            </Text>
            <Text as="span" variant="small" tone="secondary">
              {[question, seatsLine].filter(Boolean).join(" ")}
            </Text>
          </span>
          <Icon icon={ArrowDown01Icon} size={16} tone="secondary" />
        </span>
      </button>
    );
  }

  return (
    <section
      aria-label={`${org.name} is yours`}
      className={cn(frame, "p-4 md:p-5")}
    >
      <div
        className={cn("flex gap-3", planLine ? "items-start" : "items-center")}
      >
        <OrgTile name={org.name} avatarUrl={org.avatarUrl} size="large" />
        <div className="flex min-w-0 flex-1 flex-col">
          <Text
            variant="large"
            weight="medium"
            as="h2"
            className="line-clamp-2"
          >
            {org.name} is yours
          </Text>
          {planLine ? (
            <Text variant="small" tone="secondary">
              {planLine}
            </Text>
          ) : null}
        </div>
        <Button
          variant="ghost"
          size="icon-xs"
          tone="quiet"
          aria-label="Hide"
          onClick={onHide}
        >
          <Icon icon={Cancel01Icon} size={14} />
        </Button>
      </div>
      <div className="mt-4 flex flex-col gap-3 rounded-xl bg-surface-muted p-3">
        <div className="flex items-baseline justify-between gap-2">
          <Text variant="small" weight="medium">
            {isFull ? `All ${plan.seats} seats are taken` : question}
          </Text>
          {seatsLine && !isFull ? (
            <Text variant="small" tone="muted">
              {seatsLine}
            </Text>
          ) : null}
        </div>
        <SeatFaces
          members={members}
          invitations={waiting}
          hasFreeSeat={free !== 0}
        />
        {field.sent ? <SentLine invitation={field.sent} /> : null}
        {isFull ? null : (
          <InviteField
            field={field}
            placeholder={exampleAddress(user?.email)}
          />
        )}
        {free === 0 ? (
          <Text variant="small" tone="secondary">
            <Link
              variant="secondary"
              href={moreSeatsHref({
                orgName: org.name,
                ownerName: user?.user_metadata.name ?? user?.email ?? "",
                plan,
              })}
            >
              Ask for more seats
            </Link>
          </Text>
        ) : null}
      </div>
      <div className="mt-3 flex flex-wrap items-center gap-x-4 gap-y-1 px-1 empty:hidden">
        {org.avatarUrl ? null : (
          <Button
            as="NextLink"
            href="/settings/organization?edit=1"
            variant="link-quiet"
            size="inline"
            tone="secondary"
          >
            Add a logo
          </Button>
        )}
        {hasOtherTeams ? null : (
          <Button
            as="NextLink"
            href="/settings/organization?tab=teams"
            variant="link-quiet"
            size="inline"
            tone="secondary"
          >
            Make a first team
          </Button>
        )}
      </div>
    </section>
  );
}
