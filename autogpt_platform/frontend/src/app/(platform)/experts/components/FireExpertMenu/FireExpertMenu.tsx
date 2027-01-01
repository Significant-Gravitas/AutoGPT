import { Button } from "@/components/atoms/Button/Button";
import { Icon } from "@/components/atoms/Icon/Icon";
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuSeparator,
  DropdownMenuTrigger,
} from "@/components/molecules/DropdownMenu/DropdownMenu";
import {
  Logout03Icon,
  MoreVerticalIcon,
  Plug01Icon,
  Wallet01Icon,
} from "@hugeicons/core-free-icons";
import Link from "next/link";

interface Props {
  expertName: string;
  onFire: () => void;
  /** Adds an "Edit budget" item above Fire when given. */
  onEditBudget?: () => void;
  /** Adds "Connections" on top, and a line above Fire. */
  connectionsHref?: string;
  /** Without a box around the dots, for a row. */
  isQuiet?: boolean;
  testId: string;
}

export function FireExpertMenu({
  expertName,
  onFire,
  onEditBudget,
  connectionsHref,
  isQuiet = false,
  testId,
}: Props) {
  return (
    <DropdownMenu>
      <DropdownMenuTrigger asChild>
        <Button
          type="button"
          variant={isQuiet ? "ghost" : "secondary"}
          size="icon-sm"
          shape="soft"
          leadingIcon={MoreVerticalIcon}
          aria-label={`${expertName} actions`}
          withTooltip={false}
          data-testid={testId}
          onClick={(event) => event.stopPropagation()}
        />
      </DropdownMenuTrigger>
      <DropdownMenuContent align="end" sideOffset={6}>
        {connectionsHref ? (
          <DropdownMenuItem asChild>
            <Link href={connectionsHref} className="flex items-center gap-2">
              <Icon icon={Plug01Icon} size={14} />
              Connections
            </Link>
          </DropdownMenuItem>
        ) : null}
        {onEditBudget ? (
          <DropdownMenuItem onSelect={onEditBudget}>
            <span className="flex items-center gap-2">
              <Icon icon={Wallet01Icon} size={14} />
              Edit budget
            </span>
          </DropdownMenuItem>
        ) : null}
        {connectionsHref ? <DropdownMenuSeparator /> : null}
        <DropdownMenuItem onSelect={onFire} tone="error-strong">
          <span className="flex items-center gap-2">
            <Icon icon={Logout03Icon} size={14} />
            Fire {expertName}
          </span>
        </DropdownMenuItem>
      </DropdownMenuContent>
    </DropdownMenu>
  );
}
