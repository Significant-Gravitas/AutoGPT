import { Copy01Icon, Mail01Icon } from "@hugeicons/core-free-icons";

import type { OrgMemberResponse } from "@/app/api/__generated__/models/orgMemberResponse";
import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";
import { toast } from "@/components/molecules/Toast/use-toast";

import { nameOnButton } from "../../../helpers";
import { mailAddressHref } from "../../../mail";
import { whatTheyDo } from "../helpers";

interface Props {
  orgName: string;
  member: OrgMemberResponse;
  viewer: OrgMemberResponse;
}

export function ContactPerson({ orgName, member, viewer }: Props) {
  async function handleCopy() {
    try {
      await navigator.clipboard.writeText(member.email);
      toast({ title: "Email copied", variant: "success" });
    } catch {
      toast({ title: "Couldn't copy the email", variant: "destructive" });
    }
  }

  return (
    <>
      <Text variant="body" tone="secondary">
        {whatTheyDo(member, viewer, orgName)}
      </Text>
      <div className="flex flex-col gap-2">
        <Button
          as="NextLink"
          href={mailAddressHref(member.email)}
          leadingIcon={Mail01Icon}
          className="w-full"
        >
          Email {nameOnButton(member)}
        </Button>
        <Button
          variant="secondary"
          leadingIcon={Copy01Icon}
          onClick={handleCopy}
          className="w-full"
        >
          Copy email
        </Button>
      </div>
    </>
  );
}
