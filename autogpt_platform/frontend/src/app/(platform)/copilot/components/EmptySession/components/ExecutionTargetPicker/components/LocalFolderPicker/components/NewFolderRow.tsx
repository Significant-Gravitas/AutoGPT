"use client";

import { Button } from "@/components/atoms/Button/Button";
import { Icon } from "@/components/atoms/Icon/Icon";
import { Input } from "@/components/atoms/Input/Input";
import { Text } from "@/components/atoms/Text/Text";
import { isKey } from "@/lib/keyboard";
import { Folder01Icon } from "@hugeicons/core-free-icons";
import { useId } from "react";

interface Props {
  name: string;
  // The computer's sentence for a name or a place it did not take.
  refusal: string | null;
  isMaking: boolean;
  onNameChange: (name: string) => void;
  onMake: () => void;
  onCancel: () => void;
}

export function NewFolderRow({
  name,
  refusal,
  isMaking,
  onNameChange,
  onMake,
  onCancel,
}: Props) {
  const nameID = useId();
  const refusalID = useId();

  function handleKeyDown(event: React.KeyboardEvent) {
    if (!isKey(event, "Enter") || event.repeat) return;
    event.preventDefault();
    onMake();
  }

  return (
    <div className="flex flex-col gap-1 p-2 pb-0">
      <div className="flex flex-wrap items-center gap-2 rounded-xl bg-surface-muted px-3 py-2">
        <span className="flex shrink-0 text-brand">
          <Icon icon={Folder01Icon} size={20} aria-hidden="true" />
        </span>
        <Input
          id={nameID}
          label="Name of the new folder"
          hideLabel
          size="small"
          wrapperClassName="mb-0 min-w-40 flex-1"
          value={name}
          maxLength={1024}
          autoFocus
          autoComplete="off"
          spellCheck={false}
          aria-invalid={refusal ? true : undefined}
          aria-describedby={refusal ? refusalID : undefined}
          onFocus={(event) => event.currentTarget.select()}
          onChange={(event) => onNameChange(event.target.value)}
          onKeyDown={handleKeyDown}
        />
        <div className="ml-auto flex items-center gap-2">
          <Button
            type="button"
            variant="secondary"
            size="small"
            aria-label="Cancel new folder"
            disabled={isMaking}
            onClick={onCancel}
          >
            Cancel
          </Button>
          <Button
            type="button"
            variant="primary"
            size="small"
            loading={isMaking}
            onClick={onMake}
          >
            Create
          </Button>
        </div>
      </div>
      {refusal ? (
        <Text
          id={refusalID}
          role="alert"
          variant="small"
          tone="error"
          className="mx-3"
        >
          {refusal}
        </Text>
      ) : null}
    </div>
  );
}
