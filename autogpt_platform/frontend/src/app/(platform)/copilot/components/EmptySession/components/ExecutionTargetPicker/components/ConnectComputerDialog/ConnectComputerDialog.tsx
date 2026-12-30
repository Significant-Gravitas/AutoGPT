"use client";

import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";
import { Dialog } from "@/components/molecules/Dialog/Dialog";
import type { useAnotherComputer } from "../../useAnotherComputer";
import { LocalExecutorSetup } from "../LocalExecutorSetup/LocalExecutorSetup";

interface Props {
  isOpen: boolean;
  onOpenChange: (open: boolean) => void;
  hasComputers: boolean;
  /** What the organization says when it doesn't allow its members' own
   *  computers. */
  refusal: string | null;
  isRefreshing: boolean;
  onRefresh: () => void;
  anotherComputer: ReturnType<typeof useAnotherComputer>;
  onUseComputer: (machineID: string) => void;
}

export function ConnectComputerDialog({
  isOpen,
  onOpenChange,
  hasComputers,
  refusal,
  isRefreshing,
  onRefresh,
  anotherComputer,
  onUseComputer,
}: Props) {
  const { newcomers, connectedNotice } = anotherComputer;
  const onlyNewcomer = newcomers.length === 1 ? newcomers[0] : null;

  return (
    <Dialog
      title={
        hasComputers ? "Connect Another Computer" : "Run Chats on a Computer"
      }
      styling={{ maxWidth: "40rem", minWidth: "auto" }}
      controlled={{ isOpen, set: onOpenChange }}
    >
      <Dialog.Content>
        <div className="flex flex-col">
          <Text
            role="status"
            aria-live="polite"
            variant="body"
            weight="medium"
            tone="success-strong"
            className="mb-3 empty:mb-0"
          >
            {connectedNotice}
          </Text>
          {refusal ? (
            <Text role="status" variant="body" tone="secondary">
              {refusal}
            </Text>
          ) : (
            <LocalExecutorSetup
              isRefreshing={isRefreshing}
              onRefresh={onRefresh}
            />
          )}
        </div>
        <Dialog.Footer className="flex-wrap justify-end">
          <Button
            type="button"
            variant="secondary"
            size="small"
            onClick={() => onOpenChange(false)}
          >
            {connectedNotice ? "Done" : "Close"}
          </Button>
          {onlyNewcomer ? (
            <Button
              type="button"
              variant="primary"
              size="small"
              onClick={() => onUseComputer(onlyNewcomer.value)}
            >
              Use {onlyNewcomer.name}
            </Button>
          ) : null}
        </Dialog.Footer>
      </Dialog.Content>
    </Dialog>
  );
}
