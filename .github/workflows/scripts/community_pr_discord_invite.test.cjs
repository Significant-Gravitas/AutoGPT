// Runs community_pr_discord_invite.cjs against fake GitHub data. test_community_pr_comments.py
// runs this file with the workflow step's env in WORKFLOW_STEP_ENV.
const { test, beforeEach, afterEach } = require('node:test');
const assert = require('node:assert/strict');
const path = require('node:path');

assert.ok(process.env.WORKFLOW_STEP_ENV, 'run this file through test_community_pr_comments.py');
const spec = { env: JSON.parse(process.env.WORKFLOW_STEP_ENV) };
const script = require(process.env.COMMUNITY_SCRIPT_PATH || path.join(__dirname, 'community_pr_discord_invite.cjs'));
const HOUR = 60 * 60 * 1000;
const repo = { owner: 'Significant-Gravitas', repo: 'AutoGPT' };

function setEnv(dryRunInput) {
  for (const [key, value] of Object.entries(spec.env)) process.env[key] = String(value);
  process.env.DRY_RUN_INPUT = dryRunInput ?? '';
}

// What each scenario changes, put back after it.
const realFetch = globalThis.fetch;
const envKeys = [...new Set([...Object.keys(spec.env), 'DRY_RUN_INPUT'])];
const realEnv = Object.fromEntries(envKeys.map((key) => [key, process.env[key]]));
function restoreGlobals() {
  globalThis.fetch = realFetch;
  for (const key of envKeys) {
    if (realEnv[key] === undefined) delete process.env[key];
    else process.env[key] = realEnv[key];
  }
}

let nextNumber = 1000;
function pr({ login, hoursAgo, association = 'FIRST_TIME_CONTRIBUTOR', type = 'User', state = 'open', merged = false, id }) {
  return {
    number: nextNumber++,
    created_at: new Date(Date.now() - hoursAgo * HOUR).toISOString(),
    user: { login, id: id ?? login, type },
    author_association: association,
    state,
    merged_at: merged ? new Date().toISOString() : null,
    labels: [],
  };
}

function world(prs, { labelled = [], failCommentOn = null, writers = [], labelExists = false } = {}) {
  const labelledAuthors = new Set(labelled);
  const lookups = [];
  const writes = [];
  const pages = [];
  const github = {
    rest: {
      pulls: {
        list: async ({ per_page, page, sort, direction, state }) => {
          assert.equal(sort, 'created'); assert.equal(direction, 'desc'); assert.equal(state, 'all');
          pages.push(page);
          const sorted = [...prs].sort((a, b) => Date.parse(b.created_at) - Date.parse(a.created_at));
          return { data: sorted.slice((page - 1) * per_page, page * per_page) };
        },
      },
      issues: {
        listForRepo: async ({ creator }) => { lookups.push(creator); return { data: labelledAuthors.has(creator) ? [{ number: 1 }] : [] }; },
        createLabel: async ({ name }) => {
          if (labelExists) {
            writes.push(['createLabel exists', name]);
            throw Object.assign(new Error('label already exists'), { status: 422 });
          }
          writes.push(['createLabel', name]);
        },
        addLabels: async ({ issue_number }) => {
          writes.push(['addLabels', issue_number]);
          const target = prs.find((p) => p.number === issue_number);
          target.labels.push({ name: 'discord-invited' });
          labelledAuthors.add(target.user.login);
        },
        createComment: async ({ issue_number, body }) => {
          if (issue_number === failCommentOn) {
            writes.push(['createComment failed', issue_number]);
            throw Object.assign(new Error('comment refused'), { status: 500 });
          }
          writes.push(['createComment', issue_number, body]);
        },
      },
    },
  };
  github.rest.repos = {
    getCollaboratorPermissionLevel: async ({ username }) => ({ data: { permission: writers.includes(username) ? 'write' : 'read' } }),
  };
  return { github, writes, pages, labelledAuthors, lookups };
}

// No scenario reaches the network: until one installs a stand-in, a request fails it.
let strayRequest = null;
beforeEach(() => {
  strayRequest = null;
  globalThis.fetch = async (url) => {
    strayRequest = String(url);
    throw new Error(`no stand-in for a request to ${url}`);
  };
});
afterEach(() => {
  restoreGlobals();
  assert.equal(strayRequest, null, 'a request went out with no stand-in installed');
});

async function runOnce(w, { ref = 'refs/heads/master', eventName = 'schedule', dryRunInput } = {}) {
  setEnv(dryRunInput);
  const logs = [];
  await script({ github: w.github, context: { repo, ref, eventName }, core: { info: (m) => logs.push(m) } });
  return logs;
}

const comments = (w) => w.writes.filter(([kind]) => kind === 'createComment');

test('1. an outside PR gets the label, then one comment', async () => {
  const w = world([pr({ login: 'alice', hoursAgo: 1 })]);
  await runOnce(w);
  assert.deepEqual(w.writes.map(([k]) => k), ['createLabel', 'addLabels', 'createComment']);
  assert.match(comments(w)[0][2], /^Thanks for your PR to AutoGPT, @alice!/);
});
test('2. a second PR from that account gets nothing', async () => {
  const prs = [pr({ login: 'alice', hoursAgo: 3 })];
  const w = world(prs);
  await runOnce(w);
  assert.equal(comments(w).length, 1);
  w.writes.length = 0;
  prs.push(pr({ login: 'alice', hoursAgo: 0.1 }));
  await runOnce(w);
  assert.equal(w.writes.length, 0);
});
test('3. team members and bots get nothing', async () => {
  const w = world([
    pr({ login: 'owner', hoursAgo: 1, association: 'OWNER' }),
    pr({ login: 'member', hoursAgo: 1, association: 'MEMBER' }),
    pr({ login: 'collab', hoursAgo: 1, association: 'COLLABORATOR' }),
    pr({ login: 'renovate[bot]', hoursAgo: 1, type: 'Bot', association: 'NONE' }),
  ]);
  await runOnce(w);
  assert.equal(w.writes.length, 0);
});
test('4. closed without merging gets nothing; merged still counts', async () => {
  const w = world([
    pr({ login: 'closer', hoursAgo: 2, state: 'closed' }),
    pr({ login: 'merger', hoursAgo: 2, state: 'closed', merged: true, association: 'CONTRIBUTOR' }),
  ]);
  await runOnce(w);
  assert.equal(comments(w).length, 1);
  assert.match(comments(w)[0][2], /^Thanks for your PR to AutoGPT, @merger!/);
});
test('5. two PRs from one account: one comment, on the older', async () => {
  const older = pr({ login: 'bob', hoursAgo: 5 });
  const newer = pr({ login: 'bob', hoursAgo: 1 });
  const w = world([newer, older]);
  await runOnce(w);
  assert.equal(comments(w).length, 1);
  assert.equal(comments(w)[0][1], older.number);
});
test('6. a PR opened 25 hours ago gets nothing', async () => {
  const w = world([pr({ login: 'late', hoursAgo: 25 })]);
  await runOnce(w);
  assert.equal(w.writes.length, 0);
});
test('7. twelve authors: 10 this run, 2 the next, oldest first', async () => {
  const prs = Array.from({ length: 12 }, (_, i) => pr({ login: `user${i}`, hoursAgo: 12 - i }));
  const w = world(prs);
  await runOnce(w);
  assert.equal(comments(w).length, 10);
  assert.deepEqual(comments(w).map(([, n]) => n), prs.slice(0, 10).map((p) => p.number));
  w.writes.length = 0;
  await runOnce(w);
  assert.equal(comments(w).length, 2);
});
test('8. a failed comment leaves the label on, fails the run, and the next run does not comment', async () => {
  const target = pr({ login: 'carol', hoursAgo: 1 });
  const w = world([target], { failCommentOn: target.number });
  await assert.rejects(runOnce(w), /comment refused/);
  assert.ok(w.labelledAuthors.has('carol'));
  w.writes.length = 0;
  await runOnce(w);
  assert.equal(w.writes.length, 0);
});
test('9. a hand-started run is dry by default: names who, writes nothing', async () => {
  const w = world([pr({ login: 'dana', hoursAgo: 1 })]);
  const logs = await runOnce(w, { eventName: 'workflow_dispatch', dryRunInput: 'true' });
  assert.equal(w.writes.length, 0);
  assert.ok(logs.some((m) => m.startsWith('Dry run: would invite dana')));
});
test('10. a run on any branch but master writes nothing, even with dry_run off', async () => {
  const w = world([pr({ login: 'erin', hoursAgo: 1 })]);
  await runOnce(w, { ref: 'refs/heads/dev', eventName: 'workflow_dispatch', dryRunInput: 'false' });
  await runOnce(w, { ref: 'refs/heads/dev', eventName: 'schedule' });
  assert.equal(w.writes.length, 0);
});
test('11. a hand-started run on master with dry_run off writes', async () => {
  const w = world([pr({ login: 'finn', hoursAgo: 1 })]);
  await runOnce(w, { eventName: 'workflow_dispatch', dryRunInput: 'false' });
  assert.equal(comments(w).length, 1);
});
test('12. more than one page of PRs in the window: reads on, creates the label once', async () => {
  const prs = Array.from({ length: 60 }, (_, i) => pr({ login: i < 55 ? `team${i}` : `out${i}`, hoursAgo: 20 - i * 0.3, association: i < 55 ? 'MEMBER' : 'NONE' }));
  const w = world(prs);
  await runOnce(w);
  assert.deepEqual(w.pages, [1, 2]);
  assert.equal(comments(w).length, 5);
  assert.equal(w.writes.filter(([k]) => k === 'createLabel').length, 1);
});
test('13. the comment has exactly one @, the author\'s; @Maintainer stays in backticks', async () => {
  const w = world([pr({ login: 'gail', hoursAgo: 1 })]);
  await runOnce(w);
  const body = comments(w)[0][2];
  assert.equal(body.replace(/`[^`]*`/g, '').match(/@/g).length, 1);
  assert.ok(body.includes('`@Maintainer`'));
});

test('14. a team member whose org membership is private gets nothing', async () => {
  const w = world([pr({ login: 'quietstaff', hoursAgo: 1, association: 'CONTRIBUTOR' })], { writers: ['quietstaff'] });
  await runOnce(w);
  assert.equal(w.writes.length, 0);
});
test('15. a PR that already carries the label is skipped without a lookup', async () => {
  const labelledPr = pr({ login: 'helen', hoursAgo: 2 });
  labelledPr.labels.push({ name: 'discord-invited' });
  const w = world([labelledPr]);
  await runOnce(w);
  assert.equal(w.writes.length, 0);
  assert.deepEqual(w.lookups, []);
});
test('16. over 500 PRs in the window: reads on to the cutoff, and the oldest author is invited', async () => {
  const prs = Array.from({ length: 600 }, (_, i) => pr({ login: `team${i}`, hoursAgo: 0.5 + i * 0.03, association: 'MEMBER' }));
  prs.push(pr({ login: 'patient', hoursAgo: 23.9 }));
  prs.push(pr({ login: 'outside-window', hoursAgo: 24.5 }));
  const w = world(prs);
  await runOnce(w);
  assert.deepEqual(comments(w).map(([, n]) => n), [prs[600].number]);
  assert.equal(w.pages.at(-1), 13);
});
test('17. one wording for every author, whatever GitHub calls them', async () => {
  const w = world([
    pr({ login: 'firsttimer', hoursAgo: 2, association: 'FIRST_TIMER' }),
    pr({ login: 'returning', hoursAgo: 1, association: 'FIRST_TIME_CONTRIBUTOR' }),
  ]);
  await runOnce(w);
  assert.deepEqual(comments(w).map(([, , body]) => body.split('\n')[0]), [
    'Thanks for your PR to AutoGPT, @firsttimer!',
    'Thanks for your PR to AutoGPT, @returning!',
  ]);
});
test('18. the label already exists: the PR is still labelled, then gets one comment', async () => {
  const w = world([pr({ login: 'ivy', hoursAgo: 1 })], { labelExists: true });
  await runOnce(w);
  assert.deepEqual(w.writes.map(([k]) => k), ['createLabel exists', 'addLabels', 'createComment']);
});
test('19. an author invited on a PR from before the window gets nothing', async () => {
  const w = world([pr({ login: 'jack', hoursAgo: 1 })], { labelled: ['jack'] });
  await runOnce(w);
  assert.equal(w.writes.length, 0);
  assert.deepEqual(w.lookups, ['jack']);
});
