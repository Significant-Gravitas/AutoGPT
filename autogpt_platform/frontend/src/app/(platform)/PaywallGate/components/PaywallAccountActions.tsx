import { Logout03Icon, UserRemove01Icon } from "@hugeicons/core-free-icons";
import type { MouseEvent } from "react";

import { Button } from "@/components/atoms/Button/Button";
import { Icon } from "@/components/atoms/Icon/Icon";

interface Props {
  onLogOut: () => void;
  /** Missing where the account can't be deleted. */
  onDelete?: (event: MouseEvent<HTMLButtonElement>) => void;
}

export function PaywallAccountActions({ onLogOut, onDelete }: Props) {
  return (
    <>
      <Button
        variant="ghost"
        tone="quiet"
        size="small"
        onClick={onLogOut}
        leftIcon={<Icon icon={Logout03Icon} size={16} />}
      >
        Log out
      </Button>
      {onDelete ? (
        <Button
          variant="ghost"
          tone="quiet"
          size="small"
          onClick={onDelete}
          leftIcon={<Icon icon={UserRemove01Icon} size={16} />}
        >
          Delete account
        </Button>
      ) : null}
    </>
  );
}
