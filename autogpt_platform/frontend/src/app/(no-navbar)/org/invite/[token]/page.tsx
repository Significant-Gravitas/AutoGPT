"use client";

import { CookieSettingsLink } from "@/components/molecules/CookieSettingsLink/CookieSettingsLink";
import { invitationRefusal } from "@/services/org-team/invitation-refusal";

import { LoadingView } from "./components/LoadingView";
import { MemberView } from "./components/MemberView";
import { NoticeView } from "./components/NoticeView";
import { ReadyView } from "./components/ReadyView";
import { SignedOutView } from "./components/SignedOutView";
import { WrongAccountView } from "./components/WrongAccountView";
import { noticeFor } from "./copy";
import { useOrgInvitePage } from "./useOrgInvitePage";

export default function OrgInvitePage() {
  const page = useOrgInvitePage();

  return (
    <div className="flex h-full min-h-[85vh] flex-col items-center justify-center px-4 py-10">
      <InviteView page={page} />
      <CookieSettingsLink className="mt-8" />
    </div>
  );
}

interface Props {
  page: ReturnType<typeof useOrgInvitePage>;
}

function InviteView({ page }: Props) {
  const { view, details } = page;
  if (view === "loading") return <LoadingView />;
  if (view === "signed-out") {
    return (
      <SignedOutView
        loginRedirect={page.loginRedirect}
        signupRedirect={page.signupRedirect}
      />
    );
  }
  if (view === "ready" && details) {
    return (
      <ReadyView
        details={details}
        userEmail={page.userEmail}
        invitePath={page.invitePath}
        refusal={page.refusal}
        isAccepting={page.isAccepting}
        isDeclining={page.isDeclining}
        onAccept={page.handleAccept}
        onDecline={page.handleDecline}
        onSwitchAccount={page.handleSwitchAccount}
      />
    );
  }
  if (view === "wrong-account" && details) {
    return (
      <WrongAccountView
        details={details}
        userEmail={page.userEmail}
        onSwitchAccount={page.handleSwitchAccount}
      />
    );
  }
  if (view === "member" && details) {
    return (
      <MemberView
        details={details}
        onOpenOrganization={page.handleOpenOrganization}
      />
    );
  }
  // Those three always come with details (resolveView); this narrows them out.
  if (view === "ready" || view === "wrong-account" || view === "member") {
    return <LoadingView />;
  }
  const notice = noticeFor(
    view,
    details,
    view === "closed" ? invitationRefusal(page.detailsError) : null,
  );
  return <NoticeView {...notice} isSignedIn={Boolean(page.userEmail)} />;
}
