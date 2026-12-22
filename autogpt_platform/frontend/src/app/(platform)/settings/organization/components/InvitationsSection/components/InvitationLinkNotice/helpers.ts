import { toast } from "@/components/molecules/Toast/use-toast";

export async function copyInvitationLink(link: string) {
  try {
    await navigator.clipboard.writeText(link);
    toast({ title: "Invitation link copied", variant: "success" });
  } catch {
    toast({
      title: "Couldn't copy the link",
      description: "Select the link and copy it by hand.",
      variant: "destructive",
    });
  }
}
