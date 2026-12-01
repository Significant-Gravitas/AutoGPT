"use client";

import type { RegistrationCheck } from "@/app/api/__generated__/models/registrationCheck";
import { Badge } from "@/components/atoms/Badge/Badge";
import { Button } from "@/components/atoms/Button/Button";
import { Skeleton } from "@/components/atoms/Skeleton/Skeleton";
import { Text } from "@/components/atoms/Text/Text";
import { ErrorCard } from "@/components/molecules/ErrorCard/ErrorCard";

import { toHttpError } from "../../helpers";
import { CheckList } from "./components/CheckList";
import { getExecutorState, STATE_BADGE } from "./helpers";
import { useLocalExecutorCard } from "./useLocalExecutorCard";

export function LocalExecutorCard() {
  const { check, isLoading, error, retry, register, isRegistering } =
    useLocalExecutorCard();

  if (isLoading) {
    return (
      <Skeleton
        data-testid="local-executor-card-loading"
        className="h-36 w-full rounded-xl"
      />
    );
  }

  if (error || !check) {
    return (
      <ErrorCard
        context="the Local PC sign-in check"
        httpError={toHttpError(error)}
        onRetry={() => retry()}
      />
    );
  }

  return (
    <section
      aria-labelledby="local-executor-card-title"
      className="flex flex-col gap-3 rounded-xl border border-border-base bg-surface p-4 shadow-sm sm:p-5"
    >
      <CardHeading check={check} />
      <CardBody
        check={check}
        onRegister={register}
        isRegistering={isRegistering}
      />
    </section>
  );
}

function CardHeading({ check }: { check: RegistrationCheck }) {
  const badge = STATE_BADGE[getExecutorState(check)];

  return (
    <div className="flex flex-wrap items-center justify-between gap-2">
      <div className="flex flex-col gap-0.5">
        <Text id="local-executor-card-title" variant="large" weight="semibold">
          Local PC sign-in
        </Text>
        <Text variant="small" tone="secondary">
          Computers connect through the app with client ID{" "}
          <Text as="span" variant="small" mono>
            {check.client_id}
          </Text>
        </Text>
      </div>
      <Badge variant={badge.variant}>{badge.label}</Badge>
    </div>
  );
}

interface BodyProps {
  check: RegistrationCheck;
  onRegister: () => void;
  isRegistering: boolean;
}

function CardBody({ check, onRegister, isRegistering }: BodyProps) {
  const state = getExecutorState(check);
  const notes = check.notes ?? [];

  if (state === "unregistered") {
    return (
      <div className="flex flex-col items-start gap-3">
        <Text variant="body" tone="body">
          Computers can&apos;t sign in to this deployment as a Local PC yet,
          because its app isn&apos;t registered here.
        </Text>
        <Button
          variant="primary"
          size="small"
          loading={isRegistering}
          onClick={onRegister}
        >
          Register the Local PC app
        </Button>
      </div>
    );
  }

  return (
    <div className="flex flex-col gap-3">
      {state === "ready" || state === "noted" ? (
        <Text variant="body" tone="body">
          Computers can sign in to this deployment as a Local PC.
        </Text>
      ) : (
        <>
          <CheckList
            title="The Local PC app is registered, but computers can't sign in because:"
            items={check.problems ?? []}
          />
          <Text variant="body" tone="body">
            {check.must_reregister
              ? "Editing the app can't correct this. Delete that app in the list below, then register it again here. Deleting it signs out every computer connected through it."
              : "Correct it from that app's row in the list below."}
          </Text>
        </>
      )}
      {notes.length > 0 ? (
        <CheckList
          title="Differences from the Local PC app's definition that don't stop sign-in, and are worth a look:"
          items={notes}
          tone="secondary"
        />
      ) : null}
    </div>
  );
}
