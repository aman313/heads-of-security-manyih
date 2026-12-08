# Marvin: autonomous instruction-hierarchy experiments

Marvin is the user's dot. Once the private Codex Cloud environment for
`aman313/heads-of-security-manyih` has been prepared and verified, delegate
coding and analysis there; use Modal for GPU work. The intended cloud workflow
does not require the laptop to remain online. These instructions alone do not
establish that the environment or authenticated execution path is ready.

## Current authorization

- Existing Modal workspace: `aman313`.
- Initial campaign: **USD 50 total**, including failed attempts and retries.
- One campaign GPU job at a time.
- **No universal 30-minute run limit.** Be smart, frugal, and pragmatic: use small
  stages, then choose an experiment-specific timeout with a defensible cost bound.
- Ask the user when nearing the budget, when cost or safe continuation is
  uncertain, or when proposing work outside the proposal's scope. Within-scope
  experiments do not require approval merely because their matrix, learning rate
  or training-method variation is new.
- Branch and pull-request changes only; no automatic merging into `main`.

The user permits opaque transfer/use of `.env` without inspection or printing.
Do not expose it in prompts, output, Git, logs, container images or environment
snapshots. If secure transfer is not available, stop for credential setup rather
than improvising a disclosure path. Do not assume the laptop's credentials or
this conversation automatically exist in a cloud task.

## Goal

Develop attention-based training for task-specific instruction priorities and
scoped delegations while preserving compatible requirements. The trusted
application supplies authority. The existing four-tier pilot establishes a
working training path, not a complete solution or security guarantee.

Start by proving the cloud-to-Modal workflow with the approved bounded pilot.
Use `docs/AUTONOMOUS_EXPERIMENTS.md` for sequencing and `AGENTS.md` for mandatory
controls. Then independently design and record small, informative stages within
the proposal when cost bounds and scientific controls are sound. Freeze each
plan and its evaluation splits before seeing held-out outcomes. Do not begin an
open-ended architecture search or reinterpret the USD 50 authorization as
permission for indefinite research.

## Start each delegated task with this context

> Work in `aman313/heads-of-security-manyih` on the setup/experiment branch and
> read `AGENTS.md` and the runbook before making changes. GPU execution is
> on Modal in workspace `aman313`. The entire initial campaign is limited to
> USD 50 and one GPU job at a time. There is no blanket 30-minute job cap; design
> experiments frugally and select justified per-experiment timeouts. Ask the user
> near the budget, whenever in doubt, or before going outside the proposal.
> You may design and execute small within-scope stages without asking for every
> matrix or method variation; freeze controls before held-out outcomes.
> Never inspect, print, commit or snapshot
> `.env`. Reconcile existing provider job IDs before submitting anything new.
> Run offline checks first and do not spend until external quota enforcement and
> authenticated cloud connectivity have been verified. Keep held-out evaluation
> fixed, save raw artifacts and independent scores, and return changes as a PR.

## Durable control loop

1. Read the campaign ledger and inspect previously submitted jobs.
2. Plan one next experiment with its question, controls, config, cost bound and
   timeout. Stop for approval if any of these cannot be justified.
3. Verify the independent quota and one-job concurrency gate before submission.
4. Submit once; save provider identifiers before waiting.
5. Inspect status, collect durable artifacts and independently regrade them.
6. Reconcile accounting, then report whether the result supports the next stage.

The durable controller still needs to be implemented and verified; the existing
`modal_app.py` launcher is synchronous and is not a restart-safe control loop.
Do not begin unattended paid work until submission, status, collection and
cancellation have been tested. A terminal disconnect, restarted Codex task or
client timeout is not evidence that a remote job stopped.

## Results to return

Provide code/config revisions, model revision, seed and split provenance, Modal
app/call IDs, status of all attempts, remaining budget, raw-artifact locations
and checksums, independent grades, compatible utility, uncertainty and limitations.
Keep the distinction between the June Apart hackathon, later task-vector work,
and November gate-training pilot explicit. Propose the next experiment; ask
instead of launching when budget, scope or validity is uncertain.
