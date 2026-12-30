module.exports = async ({ github, context, core }) => {
  const { owner, repo } = context.repo;
  const label = process.env.INVITED_LABEL;
  const maxInvites = Number(process.env.MAX_INVITES_PER_RUN);
  const cutoff = Date.now() - Number(process.env.LOOKBACK_HOURS) * 60 * 60 * 1000;
  const team = ['OWNER', 'MEMBER', 'COLLABORATOR'];

  // Only master writes: a scheduled run there, or a hand-started one that turns dry_run off.
  const onMaster = context.ref === 'refs/heads/master';
  const dryRun = !onMaster
    || (context.eventName === 'workflow_dispatch' && process.env.DRY_RUN_INPUT !== 'false');

  // Newest PRs first, back to the cutoff. Keep each outside author's oldest PR opened
  // in the window that is still open or was merged.
  const pageSize = 50;
  const prByAuthor = new Map();
  let reachedCutoff = false;
  for (let page = 1; !reachedCutoff; page++) {
    const { data: prs } = await github.rest.pulls.list({
      owner, repo, state: 'all', sort: 'created', direction: 'desc', per_page: pageSize, page,
    });
    for (const pr of prs) {
      if (Date.parse(pr.created_at) < cutoff) {
        reachedCutoff = true;
        break;
      }
      if (pr.user.type === 'Bot' || team.includes(pr.author_association)) continue;
      if (pr.state === 'closed' && !pr.merged_at) continue;
      prByAuthor.set(pr.user.id, pr);
    }
    if (prs.length < pageSize) break;
  }
  const candidates = [...prByAuthor.values()]
    .sort((a, b) => Date.parse(a.created_at) - Date.parse(b.created_at));

  // author_association can show a team member whose org membership is private as
  // CONTRIBUTOR, so check their permission on the repository too.
  const hasWriteAccess = async (login) => {
    try {
      const { data } = await github.rest.repos.getCollaboratorPermissionLevel({
        owner, repo, username: login,
      });
      return ['admin', 'write'].includes(data.permission);
    } catch (error) {
      if (error.status === 404) return false;
      throw error;
    }
  };

  let invited = 0;
  let labelReady = false;
  for (const pr of candidates) {
    if (invited >= maxInvites) {
      core.info(`Reached ${maxInvites} invites; the rest wait for the next run.`);
      break;
    }
    const login = pr.user.login;
    if (pr.labels.some((existing) => existing.name === label)) continue;
    const { data: invitedBefore } = await github.rest.issues.listForRepo({
      owner, repo, creator: login, labels: label, state: 'all', per_page: 1,
    });
    if (invitedBefore.length > 0) {
      core.info(`${login} was already invited on #${invitedBefore[0].number}`);
      continue;
    }
    if (await hasWriteAccess(login)) continue;
    invited++;
    if (dryRun) {
      core.info(`Dry run: would invite ${login} on #${pr.number}`);
      continue;
    }

    const body = [
      `Thanks for your PR to AutoGPT, @${login}!`,
      `Come join us on Discord: ${process.env.DISCORD_INVITE}`,
      "Once you're in, mention `@Maintainer` in `#dev` with a link to this PR for a priority review.",
    ].join('\n');

    // Label before commenting: if the comment fails, the run goes red and the author is
    // never invited twice. To retry, remove the label while the PR is inside LOOKBACK_HOURS.
    if (!labelReady) {
      await github.rest.issues.createLabel({
        owner, repo, name: label, color: '5865F2',
        description: 'The author was invited to the AutoGPT Discord',
      }).catch((error) => {
        if (error.status !== 422) throw error;
      });
      labelReady = true;
    }
    await github.rest.issues.addLabels({ owner, repo, issue_number: pr.number, labels: [label] });
    await github.rest.issues.createComment({ owner, repo, issue_number: pr.number, body });
    core.info(`Invited ${login} on #${pr.number}`);
  }
  core.info(`${dryRun ? 'Dry run: ' : ''}${invited} invited in this run.`);
};
