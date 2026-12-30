import { Skeleton } from "@/components/atoms/Skeleton/Skeleton";
import { Text } from "@/components/atoms/Text/Text";
import { InitialAvatar } from "./InitialAvatar";

interface Props {
  userName?: string;
  userHandle?: string;
  userEmail?: string;
  avatarSrc?: string;
  isLoading?: boolean;
  /** Says that this is where the person is, when nothing else on a phone does. */
  isInOwnPlace: boolean;
}

export function AccountMenuHeader({
  userName,
  userHandle,
  userEmail,
  avatarSrc,
  isLoading = false,
  isInOwnPlace,
}: Props) {
  return (
    <div className="flex w-full items-center gap-3 px-3 py-3 text-left">
      <InitialAvatar
        src={avatarSrc}
        name={userName}
        username={userHandle}
        className="h-8 w-8"
      />
      <div className="flex min-w-0 flex-1 flex-col gap-0.5">
        {isLoading || !userName || !userEmail ? (
          <>
            <Skeleton className="h-3.5 w-24" />
            <Skeleton className="h-3 w-32" />
          </>
        ) : (
          <>
            <span className="flex items-baseline gap-2">
              <span className="min-w-0 flex-1 truncate text-body leading-tight font-semibold text-foreground-strong">
                {userName}
              </span>
              {isInOwnPlace ? (
                <Text
                  as="span"
                  variant="small"
                  leading="tight"
                  tone="subtle"
                  className="shrink-0"
                >
                  Personal
                </Text>
              ) : null}
            </span>
            <span
              data-testid="account-menu-user-email"
              className="truncate text-body leading-tight text-foreground-body"
            >
              {userEmail}
            </span>
          </>
        )}
      </div>
    </div>
  );
}
