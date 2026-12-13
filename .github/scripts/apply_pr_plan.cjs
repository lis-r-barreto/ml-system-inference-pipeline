"use strict";

/**
 * Apply a GitFlow promotion plan produced by `financial_inference_pipeline.governance.cli plan-promotion`.
 * Auto-merge is never enabled; every PR requires manual human review and merge.
 */
async function applyPrPlan({ github, core, owner, repo, plan, noopMessage }) {
  if (plan.action === "noop") {
    core.info(plan.body || noopMessage || `No PR action needed for ${plan.head} -> ${plan.base}.`);
    return;
  }

  if (plan.action === "create") {
    await github.rest.pulls.create({
      owner,
      repo,
      title: plan.title,
      body: plan.body,
      head: plan.head,
      base: plan.base,
    });
    return;
  }

  if (plan.action === "update") {
    await github.rest.pulls.update({
      owner,
      repo,
      pull_number: plan.existing_pr_number,
      title: plan.title,
      body: plan.body,
    });
    return;
  }

  core.info(noopMessage || `No PR update needed for ${plan.head} -> ${plan.base}.`);
}

module.exports = { applyPrPlan };
