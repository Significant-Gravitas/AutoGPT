"use client";

import { invitationRefusal } from "@/services/org-team/invitation-refusal";

import { EndedView } from "./components/EndedView";
import { InviteCard } from "./components/InviteCard";
import { LoadingView } from "./components/LoadingView";
import { MemberView } from "./components/MemberView";
import { NotFoundView } from "./components/NotFoundView";
import { NoticeView } from "./components/NoticeView";
import { QuestionView } from "./components/QuestionView";
import { SignedOutView } from "./components/SignedOutView";
import { StepFirstView } from "./components/StepFirstView";
import { WrongAccountView } from "./components/WrongAccountView";
import { InvitationWelcome } from "@/components/contextual/InvitationSheet/components/InvitationWelcome";
import { noticeFor } from "./copy";
import { useOrgInvitePage } from "./useOrgInvitePage";

export default function OrgInvitePage() {
  const page = useOrgInvitePage();
  const { view, details, userEmail } = page;

  if (view === "signed-out") {
    return (
      <SignedOutView
        invitePath={page.invitePath}
        loginRedirect={page.loginRedirect}
        onSignedUp={page.handleSignedUp}
      />
    );
  }
  if (view === "not-found") {
    return (
      <NotFoundView
        userEmail={userEmail}
        isNewAccount={page.isNewAccount}
        onSwitchAccount={page.handleSwitchAccount}
        onDone={page.handleGoHome}
      />
    );
  }
  if (
    view === "invalid" ||
    view === "closed" ||
    view === "error" ||
    view === "revoked" ||
    view === "used" ||
    view === "declined"
  ) {
    const notice = noticeFor(
      view,
      details,
      view === "closed" ? invitationRefusal(page.detailsError) : null,
    );
    return (
      <NoticeView
        {...notice}
        isSignedIn={Boolean(userEmail)}
        onRetry={view === "error" ? page.handleRetry : undefined}
      />
    );
  }
  // Only a page still opening has no details here.
  if (view === "loading" || !details) return <LoadingView />;

  switch (view) {
    case "ready":
      return <QuestionView page={page} details={details} />;
    case "step-first":
      return (
        <StepFirstView
          details={details}
          userEmail={userEmail}
          invitePath={page.invitePath}
          isChecking={page.isCheckingAddress}
          onCheck={page.handleCheckAddress}
          onNotNow={page.handleGoHome}
          onSwitchAccount={page.handleSwitchAccount}
        />
      );
    case "joined":
      return (
        <InviteCard>
          <InvitationWelcome
            orgId={details.org_id ?? ""}
            orgName={details.org_name}
            role={details}
            invitedBy={details.invited_by}
            isNewAccount={page.isNewAccount}
            isEntering={page.isEntering}
            onEnter={page.handleEnter}
          />
        </InviteCard>
      );
    case "wrong-account":
      return (
        <WrongAccountView
          details={details}
          userEmail={userEmail}
          onSwitchAccount={page.handleSwitchAccount}
        />
      );
    case "member":
      return (
        <MemberView
          orgName={details.org_name}
          isEntering={page.isEntering}
          onEnter={() => page.handleEnter()}
        />
      );
    case "expired":
      return (
        <EndedView
          details={details}
          userEmail={userEmail}
          onSwitchAccount={page.handleSwitchAccount}
        />
      );
  }
}
