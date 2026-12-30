-- The cleanup deletes a self-registered client only once it holds no token,
-- and deleting a client cascades to its tokens. Both find tokens by
-- applicationId, which the (userId, applicationId) indexes don't lead with.
-- Plain index builds block writes while they run; both tables were empty in
-- production on 2026-12-03, so that is instant.
CREATE INDEX "OAuthAccessToken_applicationId_idx"
ON "OAuthAccessToken"("applicationId");

CREATE INDEX "OAuthRefreshToken_applicationId_idx"
ON "OAuthRefreshToken"("applicationId");
