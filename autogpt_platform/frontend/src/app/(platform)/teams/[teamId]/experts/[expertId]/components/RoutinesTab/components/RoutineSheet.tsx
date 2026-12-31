import { type ReactNode, useRef, useState } from "react";

import { IntegrationIcons } from "@/app/(platform)/experts/components/ExpertTeamCard/components/IntegrationIcons";
import { Button } from "@/components/atoms/Button/Button";
import { Skeleton } from "@/components/atoms/Skeleton/Skeleton";
import { Text } from "@/components/atoms/Text/Text";
import { Dialog } from "@/components/molecules/Dialog/Dialog";
import {
  Sheet,
  SheetContent,
  SheetTitle,
} from "@/components/molecules/Sheet/Sheet";
import { isLargeScreen, useBreakpoint } from "@/lib/hooks/useBreakpoint";

import { listServices, nameService } from "../services";
import type { ShownRoutine } from "../useRoutinesTab";

interface Props {
  /** Null while none is open. */
  shown: ShownRoutine | null;
  expertName: string;
  /** Only once the connections couldn't be read. */
  onRetryConnections?: () => void;
  onClose: () => void;
}

/** A routine, opened: from the side on a computer, from the bottom on a phone. */
export function RoutineSheet({
  shown,
  expertName,
  onRetryConnections,
  onClose,
}: Props) {
  // The row that opened it, which has the keyboard again afterwards.
  const opener = useRef<HTMLElement | null>(null);
  const isLarge = isLargeScreen(useBreakpoint());
  // What was open stays drawn while it slides away.
  const [last, setLast] = useState(shown);
  if (shown && shown !== last && shown.routine.id !== last?.routine.id) {
    setLast(shown);
  }
  const drawn = shown ?? last;
  if (!drawn) return null;

  const title = drawn.routine.title;
  const content = (
    <RoutineDetails
      shown={drawn}
      expertName={expertName}
      onRetryConnections={onRetryConnections}
    />
  );
  const isOpen = shown !== null;
  const setIsOpen = (next: boolean) => {
    if (!next) onClose();
  };

  if (!isLarge) {
    return (
      <Dialog title={title} controlled={{ isOpen, set: setIsOpen }}>
        <Dialog.Content>{content}</Dialog.Content>
      </Dialog>
    );
  }
  return (
    <Sheet open={isOpen} onOpenChange={setIsOpen}>
      <SheetContent
        aria-describedby={undefined}
        onOpenAutoFocus={() => {
          const { activeElement } = document;
          opener.current =
            activeElement instanceof HTMLElement ? activeElement : null;
        }}
        onCloseAutoFocus={(event) => {
          event.preventDefault();
          opener.current?.focus();
        }}
        className="w-full overflow-y-auto sm:max-w-[30rem]"
      >
        <SheetTitle asChild>
          <Text as="h2" variant="h5" className="mr-8 mb-3 break-words">
            {title}
          </Text>
        </SheetTitle>
        {content}
      </SheetContent>
    </Sheet>
  );
}

interface DetailsProps {
  shown: ShownRoutine;
  expertName: string;
  onRetryConnections?: () => void;
}

function RoutineDetails({
  shown,
  expertName,
  onRetryConnections,
}: DetailsProps) {
  const { routine, words, uses } = shown;
  return (
    <div className="flex flex-col gap-6">
      <div className="flex flex-col gap-1">
        <Text variant="body" tone="secondary">
          <Text as="span" variant="body" weight="medium" tone="primary">
            {words.state}
          </Text>
          {` · ${words.times}`}
        </Text>
        {words.responsibility ? (
          <Text
            variant="small"
            tone={words.isStopped ? "warning" : "secondary"}
          >
            {words.responsibility}
          </Text>
        ) : null}
        {routine.from_roster ? (
          <Text variant="small" tone="secondary">
            Came with {expertName}
          </Text>
        ) : null}
      </div>
      <Part title="What it does">
        <Text variant="body" tone="secondary" className="whitespace-pre-line">
          {routine.prompt}
        </Text>
      </Part>
      <Part title="What it may use">
        {uses === null && onRetryConnections ? (
          <div role="alert" className="flex flex-wrap items-center gap-3">
            <Text variant="body" tone="secondary">
              Couldn&apos;t load {expertName}&apos;s connections.
            </Text>
            <Button
              variant="secondary"
              size="small"
              onClick={onRetryConnections}
            >
              Try again
            </Button>
          </div>
        ) : uses === null ? (
          <Skeleton className="h-6 w-40 rounded-md" />
        ) : uses.length === 0 ? (
          <Text variant="body" tone="secondary">
            No connection
          </Text>
        ) : (
          <ul className="flex flex-col gap-2">
            {uses.map((connection) => (
              <li key={connection.id} className="flex items-center gap-2">
                <IntegrationIcons
                  expertName={expertName}
                  providers={listServices([connection])}
                  isTeams
                />
                <Text as="span" variant="body" weight="medium" tone="primary">
                  {nameService(connection)}
                </Text>
                <Text
                  as="span"
                  variant="small"
                  tone="secondary"
                  className="min-w-0 truncate"
                >
                  {connection.title}
                </Text>
              </li>
            ))}
          </ul>
        )}
      </Part>
      {routine.asks.length > 0 ? (
        <Part title="Before it can be switched on">
          <ul className="flex list-disc flex-col gap-1 pl-5">
            {routine.asks.map((question) => (
              <Text as="li" key={question} variant="body" tone="secondary">
                {question}
              </Text>
            ))}
          </ul>
        </Part>
      ) : null}
    </div>
  );
}

function Part({ title, children }: { title: string; children: ReactNode }) {
  return (
    <section className="flex flex-col gap-1.5">
      <Text as="h3" variant="body" weight="medium" tone="primary">
        {title}
      </Text>
      {children}
    </section>
  );
}
