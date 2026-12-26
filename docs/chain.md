# Reproduce the arithmetic comparison

Follow the [project installation and WSL setup](../README.md) with the locked uv environment and ignored local paths. Keep the pinned Qwen revisions from [the revision manifest](../manifests/revisions.json). The [protocol](../reports/amendment-005-chain-sum.md) explains why this benchmark is separate. The [configuration](../configs/chain.json) overlays the original model and optimizer settings. The training-only judge waiver remains in force. No semantic evaluation is performed.

Use the project root in WSL. For CPU-only reproduction of the published arithmetic scores from committed traces, run the following command at a clean, pushed branch tip.

~~~sh
.venv/bin/python -m occam_rl.chain report
~~~

On the original laptop the Windows checkout remains the source root. The external disk was slow for small file access, so the active benchmark environment, model cache and runs use the same project name under WSL. For this host set the following process variables before invoking the commands, use the Python interpreter in that environment, and retain the existing ignored .env file for the frozen data paths. The locked packages and the two Transformers import backports match the existing [patch manifest](../manifests/runtime-patch.json).

~~~sh
project="$HOME/projects/occams-razor-reinforcement-learning-llm-as-a-judge"
export OCCAM_RUNS="$project/runs" HF_HUB_CACHE="$project/hf/hub"
export HF_HUB_DISABLE_XET=1
chain() { "$project/.venv/bin/python" -m occam_rl.chain "$@"; }
~~~

The report verifies the frozen expressions, exact answers, required equations, model identities and paired IDs. Results live in the [raw records directory](../results/chain). Event timestamps are UTC. Full token streams and the original initialization accompany the [Hub artifacts](https://huggingface.co/datasets/BurnyCoder/occam-rl-artifacts). The [explorer](https://burnycoder.github.io/occams-razor-reinforcement-learning-llm-as-a-judge/#chain) shows each question across all completed policies. Start the dashboard locally with the following command and open [live monitoring](http://127.0.0.1:8765/?live=1#chain).

~~~sh
.venv/bin/python -m occam_rl.cli dashboard
~~~

For a new experiment keep the run directory separate from prior runs. Set up your own publication destinations if reproducing outside the study account. Use the same clean Git branch check before each phase. Commit, push, verify and run the source publisher after every change, including generated manifests, results and receipts. The publisher records the exact source SHA. The following are individual commands, interleaved with these publication steps.

~~~sh
chain() { .venv/bin/python -m occam_rl.chain "$@"; }
chain prepare
chain report
.venv/bin/python -m occam_rl.cli publish --source
chain profile
chain train pilot
chain collect pilot
chain budget
chain publish pilot
chain train occam
chain collect occam
chain publish occam
chain evaluate occam
chain collect occam
chain publish occam
~~~

Repeat evaluate, collect and publish for prompt_ordinary, prompt_concise and prompt_occam. The ordinary evaluation also freezes the calibration medians. Repeat train, collect, publish, evaluate, collect and publish for accuracy, token, formal and shuffled. Resume a stopped training phase with the same arguments and --resume. Existing evaluation batches are validated at collection. Never reuse an interrupted run with changed settings. The GPU profile uses synthetic inputs and a full combined sequence boundary. Only an emitted end token is a normal stop. An answer that reaches the boundary without a stop token is counted as a failure even if its arithmetic looks correct.

Each four-sample group shares an expression. Rewards are centered within the group. Strict correctness earns one unit. Eligible judged bonuses add at most one fifth of a unit. A question with identical rewards has no centered task signal. The loss still includes the KL term measuring departure from the frozen policy. This is why the analysis checks the gradient and parameter changes as well as reward variation. [TRL reference](https://huggingface.co/docs/trl/grpo_trainer) · [Task generator](https://github.com/open-thought/reasoning-gym/blob/main/reasoning_gym/arithmetic/chain_sum.py).
