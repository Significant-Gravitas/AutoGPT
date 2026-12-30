module.exports = async ({ github, context, core }) => {
  const { owner, repo } = context.repo;
  const threshold = Number(process.env.THRESHOLD);
  const label = process.env.TOLD_LABEL;
  const maxComments = Number(process.env.MAX_COMMENTS_PER_RUN);
  const cutoff = Date.now() - Number(process.env.LOOKBACK_HOURS) * 60 * 60 * 1000;
  const team = ['OWNER', 'MEMBER', 'COLLABORATOR'];

  // Only master writes, with the switch on: a scheduled run, or a hand-started one
  // that turns dry_run off.
  const onMaster = context.ref === 'refs/heads/master';
  const dryRun = !onMaster
    || process.env.SWITCH !== 'on'
    || (context.eventName === 'workflow_dispatch' && process.env.DRY_RUN_INPUT !== 'false');

  // PRs merged inside the window from people outside the team: each author's newest.
  // Every closed PR updated inside the window is read, since a merge inside it was
  // updated inside it too. The page limit only stops a runaway, and says so.
  const pageSize = 50;
  const maxPages = 20;
  const prByAuthor = new Map();
  let pastWindow = false;
  let page = 1;
  for (; page <= maxPages && !pastWindow; page++) {
    const { data: prs } = await github.rest.pulls.list({
      owner, repo, state: 'closed', sort: 'updated', direction: 'desc', per_page: pageSize, page,
    });
    for (const pr of prs) {
      if (Date.parse(pr.updated_at) < cutoff) {
        pastWindow = true;
        break;
      }
      if (!pr.merged_at || Date.parse(pr.merged_at) < cutoff) continue;
      if (pr.user.type === 'Bot' || team.includes(pr.author_association)) continue;
      const seen = prByAuthor.get(pr.user.id);
      if (!seen || Date.parse(pr.merged_at) > Date.parse(seen.merged_at)) prByAuthor.set(pr.user.id, pr);
    }
    if (prs.length < pageSize) pastWindow = true;
  }
  if (!pastWindow) {
    core.warning(`Read ${maxPages * pageSize} closed PRs without reaching the end of the window; older merges in it were not checked.`);
  }
  const candidates = [...prByAuthor.values()]
    .sort((a, b) => Date.parse(a.merged_at) - Date.parse(b.merged_at));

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

  // Every merged PR by the author, all time. The list can lag a merge by a moment,
  // so the PR that just merged always counts.
  const countMerged = async (login, prNumber) => {
    let merged = 0;
    let sawThisPr = false;
    for (let page = 1; page <= 20; page++) {
      const { data: items } = await github.rest.issues.listForRepo({
        owner, repo, creator: login, state: 'closed', per_page: 100, page,
      });
      for (const item of items) {
        if (!item.pull_request?.merged_at) continue;
        merged++;
        if (item.number === prNumber) sawThisPr = true;
      }
      if (items.length < 100) break;
    }
    return sawThisPr ? merged : merged + 1;
  };

  // True or false from the roles service; null when it isn't set up, doesn't answer
  // in time, or answers anything else. The answer only picks which fixed text to post.
  const askLinked = async (githubId) => {
    if (!process.env.LINK_STATE_TOKEN) return null;
    try {
      const response = await fetch(process.env.LINK_STATE_URL, {
        method: 'POST',
        headers: {
          Authorization: `Bearer ${process.env.LINK_STATE_TOKEN}`,
          'Content-Type': 'application/json',
        },
        body: JSON.stringify({ github_id: githubId }),
        signal: AbortSignal.timeout(5000),
      });
      if (response.status !== 200) {
        core.warning(`The roles service answered HTTP ${response.status}; using the text for both cases.`);
        return null;
      }
      const answer = JSON.parse(await response.text());
      if (typeof answer?.linked === 'boolean') return answer.linked;
      core.warning('The roles service gave an answer it does not recognise; using the text for both cases.');
      return null;
    } catch (error) {
      core.warning(`The roles service didn't answer (${error.name}); using the text for both cases.`);
      return null;
    }
  };

  const commentFor = (login, merged, linked) => {
    const head = `Congratulations, @${login}! That's ${merged} merged PRs in AutoGPT, which earns you the Contributor role in our Discord.`;
    const arrives = 'The role will be on your Discord account within about five minutes.';
    const join = 'That gives you the role, and adds you to the server if you aren\'t in it.';
    const privacy = `Linking stores your two account ids and your PR counts. Details and unlinking: ${process.env.PRIVACY_URL}`;
    if (linked === true) {
      return [
        head,
        '',
        `Your GitHub and Discord accounts are already linked, so there's nothing to do. ${arrives} If it doesn't show up, sign in again at ${process.env.LINK_URL}`,
      ].join('\n');
    }
    if (linked === false) {
      return [head, '', `To get it, sign in with Discord and GitHub at ${process.env.LINK_URL}. ${join}`, '', privacy].join('\n');
    }
    return [
      head,
      '',
      `- **Already linked your GitHub and Discord accounts?** ${arrives}`,
      `- **Not linked yet?** Sign in with Discord and GitHub at ${process.env.LINK_URL}. ${join}`,
      '',
      privacy,
    ].join('\n');
  };

  let told = 0;
  let labelReady = false;
  for (const pr of candidates) {
    // A dry run lists everyone, so a preview shows the whole backlog.
    if (!dryRun && told >= maxComments) {
      core.info(`Reached ${maxComments} comments; the rest wait for the next run.`);
      break;
    }
    const login = pr.user.login;
    if (pr.labels.some((existing) => existing.name === label)) continue;
    const { data: toldBefore } = await github.rest.issues.listForRepo({
      owner, repo, creator: login, labels: label, state: 'all', per_page: 1,
    });
    if (toldBefore.length > 0) continue;
    if (await hasWriteAccess(login)) continue;
    const merged = await countMerged(login, pr.number);
    if (merged < threshold) continue;
    told++;
    if (dryRun) {
      core.info(`Dry run: would tell ${login} on #${pr.number}, with ${merged} merged PRs`);
      continue;
    }

    const linked = await askLinked(pr.user.id);
    // Label before commenting: if the comment fails, the run goes red and the author is
    // never told twice. To retry, remove the label while the merge is inside LOOKBACK_HOURS.
    if (!labelReady) {
      await github.rest.issues.createLabel({
        owner, repo, name: label, color: '5865F2',
        description: 'The author was told about the Discord Contributor role',
      }).catch((error) => {
        if (error.status !== 422) throw error;
      });
      labelReady = true;
    }
    await github.rest.issues.addLabels({ owner, repo, issue_number: pr.number, labels: [label] });
    await github.rest.issues.createComment({
      owner, repo, issue_number: pr.number, body: commentFor(login, merged, linked),
    });
    core.info(`Told ${login} on #${pr.number}`);
  }
  core.info(`${dryRun ? 'Dry run: ' : ''}${told} told in this run.`);
};
