"use strict";

const { execFileSync } = require("node:child_process");

/**
 * Resolve a SemVer tag from main HEAD and idempotently create the git tag + GitHub Release.
 */
async function tagMainRelease({ github, core, context }) {
  const { owner, repo } = context.repo;
  const releaseTag = execFileSync(
    "uv",
    ["run", "python", "-m", "financial_inference_pipeline.governance.cli", "resolve-release-tag", "--commit-ref", "HEAD"],
    { encoding: "utf8" },
  ).trim();

  if (!releaseTag) {
    core.info("No release version found on main HEAD; skipping tag creation.");
    return;
  }

  try {
    await github.rest.git.createRef({
      owner,
      repo,
      ref: `refs/tags/${releaseTag}`,
      sha: context.sha,
    });
    core.info(`Created release tag ${releaseTag} at ${context.sha}.`);
  } catch (err) {
    if (err.status !== 422) {
      throw err;
    }
    core.info(`Release tag ${releaseTag} already exists.`);
  }

  try {
    await github.rest.repos.createRelease({
      owner,
      repo,
      tag_name: releaseTag,
      name: `Release ${releaseTag}`,
      generate_release_notes: true,
    });
    core.info(`Created GitHub Release ${releaseTag}.`);
  } catch (err) {
    if (err.status !== 422) {
      throw err;
    }
    core.info(`GitHub Release ${releaseTag} already exists.`);
  }
}

module.exports = { tagMainRelease };
