import { Logout03Icon } from "@hugeicons/core-free-icons";

import { Button } from "@/components/atoms/Button/Button";
import { Icon } from "@/components/atoms/Icon/Icon";
import { useCanDeleteAccount } from "@/components/organisms/DeleteAccountFlow/useCanDeleteAccount";

import { DeleteAccountButton } from "./DeleteAccountButton/DeleteAccountButton";

interface Props {
  onLogOut: () => void;
}

export function PaywallAccountActions({ onLogOut }: Props) {
  const canDeleteAccount = useCanDeleteAccount();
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
      {canDeleteAccount ? <DeleteAccountButton /> : null}
    </>
  );
}
