# Reproduce the arithmetic comparison

The training commands below describe the [archived version](https://github.com/BurnyCoder/occams-razor-reinforcement-learning-llm-as-a-judge/tree/37d02d07fcf18324d25af6e0bc065b815b39598a). The current version requires whole equation lines in future runs and checks the initial reference before optimization. See the [January comparison and handoff](../reports/reviews/2027-01-01.md). The reporting command also needs the cached policy tokenizer and original split files for the historical appendices, as described in [CPU setup](usage.md#cpu-only-scientific-reporting).

**Interpretation.** The [independent review](../reports/reviews/2026-12-29-review.md) compares identical arithmetic with different whitespace, checks initial gradients and tests the equation matcher on whole lines. It also reports an alternative exact notation for correct reductions. These are retrospective diagnostics. Preserve the registered grade when reproducing the run. A changed reward requires a fresh experiment.

**Model work is paused.** The [checkpoint record](../reports/resume.md#chain-sum) describes the saved working state. The training commands below document the protocol. No restart is scheduled.

Follow the [project installation and WSL setup](../README.md) with the locked uv environment and ignored local paths. Keep the pinned Qwen revisions from [the revision manifest](../manifests/revisions.json). The [protocol](../reports/amendment-005-chain-sum.md) explains why this benchmark is separate. The [configuration](../configs/chain.json) overlays the original model and optimizer settings. The training-only judge waiver remains in force. No semantic evaluation is performed.

Use the project root in WSL. For CPU-only reproduction of the published arithmetic scores from committed traces, run the following command at a clean, pushed branch tip.

~~~sh
CUDA_VISIBLE_DEVICES=-1 .venv/bin/python -m occam_rl.chain report
~~~

The published [status](../reports/progress.md#generated-results) is a dated snapshot. Each completed phase updates it during collection. For a long phase, a separate clean checkout at a published commit can also run `.venv/bin/python -m occam_rl.chain progress sample prompt_ordinary` or `.venv/bin/python -m occam_rl.chain progress train long_occam` with the same runs directory. This [progress command](../src/occam_rl/chain/progress.py) reads only saved batches or logged optimizer steps for the count. It never scores partial panels. A training milestone records completed updates and does not guarantee a checkpoint at exactly that step. A collected result supersedes its earlier milestones automatically. The [local view](http://127.0.0.1:8765/?live=1#chain) streams provisional results while the dashboard is running.

For a second, CPU-only audit of the published records, run `.venv/bin/python -m pytest -q -s tests/test_chain_records.py`. This [test](../tests/test_chain_records.py) imports no project code. It sums signed prefixes, checks for reordered duplicate operands with their signs attached, matches the reference equations literally, parses the answer tag and reconciles every published score count it checks. See [the scope of the audit](../reports/reviews/2026-12-26-chain-results.md#independent-arithmetic-check).

On the original laptop the Windows checkout remains the source root. The external disk was slow for small file access, so the active benchmark environment, model cache and runs use the same project name under WSL. For this host set the following process variables before invoking the commands, use the Python interpreter in that environment, and retain the existing ignored .env file for the frozen data paths. The locked packages and the two Transformers import backports match the existing [patch manifest](../manifests/runtime-patch.json).

~~~sh
project="$HOME/projects/occams-razor-reinforcement-learning-llm-as-a-judge"
export OCCAM_RUNS="$project/runs" HF_HUB_CACHE="$project/hf/hub"
export HF_HUB_DISABLE_XET=1
chain() { "$project/.venv/bin/python" -m occam_rl.chain "$@"; }
~~~

The [report](../src/occam_rl/chain/report.py) checks the frozen expressions, answers, required equations, recorded model identifiers and paired task IDs. It regenerates the [results](../results/chain) and [publication files](../src/occam_rl/chain/render.py). It does not reload the model weights. Event timestamps are UTC. The [publisher](../src/occam_rl/chain/publish.py) sends full token streams to the [Hub dataset](https://huggingface.co/datasets/BurnyCoder/occam-rl-artifacts) and the original initialization to each adapter's model repository. Use the per-run [receipts](../manifests/chain) for the corresponding revisions.

The [explorer](https://burnycoder.github.io/occams-razor-reinforcement-learning-llm-as-a-judge/#chain) shows the archived answers for policies with completed panels. Start the dashboard locally with the following command and open [live monitoring](http://127.0.0.1:8765/?live=1#chain).

~~~sh
.venv/bin/python -m occam_rl.cli dashboard
~~~

For a new experiment keep the run directory separate from prior runs. Set up your own publication destinations if reproducing outside the study account. Use the same clean Git branch check before each phase. Commit, push, verify and run the source publisher after every change, including generated manifests, results and receipts. The publisher records the exact source SHA. The following are individual commands, interleaved with these publication steps.

~~~sh
python_bin="${project:-.}/.venv/bin/python"
chain() { "$python_bin" -m occam_rl.chain "$@"; }
chain prepare
chain report
"$python_bin" -m occam_rl.cli publish --source
chain profile
chain train pilot
chain budget
chain collect pilot
chain publish pilot
chain train occam
chain collect occam
chain publish occam
chain evaluate occam
chain collect occam
chain publish occam
~~~

Repeat evaluate, collect and publish for prompt_ordinary, prompt_concise and prompt_occam. The ordinary evaluation also freezes the calibration medians. Repeat train, collect, publish, evaluate, collect and publish for accuracy, token, formal and shuffled. Resume a stopped training phase with the same arguments and --resume. Existing evaluation batches are validated at collection. Never reuse an interrupted run with changed settings. The GPU profile uses synthetic inputs and a full combined sequence boundary. Only an emitted end token is a normal stop. An answer that reaches the boundary without a stop token is counted as a failure even if its arithmetic looks correct.

## What contributes to an update?

Each group contains four responses to one expression. Strict correctness earns one unit. Occam can add at most one fifth of a unit for a correct response with all required equations and a valid, adequate judgment. The [reward hook](../src/occam_rl/chain/study.py) reuses the same judgment for identical eligible responses within a group. An invalid judgment therefore can withhold the bonus from several samples. The [task generator](https://github.com/open-thought/reasoning-gym/blob/main/reasoning_gym/arithmetic/chain_sum.py) supplies expressions. The [local task definition](../src/occam_rl/chain/data.py) supplies the worked prompt and scoring rules.

The [trainer](../src/occam_rl/training.py) subtracts each group's mean reward. A common bonus cancels. Equal rewards leave no signal from that term, but the loss also includes a sampled Kullback–Leibler (KL) penalty for departure from the initial reference policy. A positive gradient norm alone cannot show that the judge changed the update. The [training check](../reports/reviews/2026-12-27-training.md) explains how the logged gradients, loss and KL statistic relate. To reproduce its [diagnostics](../results/audit/training.json) from Git alone, run the following command from the project root.

~~~sh
uv run --no-project --python 3.12 scripts/check_chain_training.py
~~~

The [decoding code](../src/occam_rl/chain/runtime.py) gives each response the combined window minus the longest prompt length in its batch. Left padding consumes part of that budget for shorter prompts. It keeps the first declared stop token and discards later batch padding. The model samples during training and the [one-draw comparison](../reports/amendment-007-sampled-accuracy.md). The [main evaluation](../reports/amendment-005-chain-sum.md#locked-readout) uses greedy decoding. See [Transformers generation options](https://huggingface.co/docs/transformers/main_classes/text_generation).

## Separate step and seed checks

After the original comparison, use the same train, collect, publish, evaluate, collect and publish sequence for each label in [amendment 006](../reports/amendment-006-step-control.md), in the order below. Use the same intermediate Git and Hub publication steps as for the original Occam run.

| Label | Extra reward after a correct final answer | Training seed |
|---|---|---:|
| `steps` | Full bonus for all verified equations | 17 |
| `occam_29` | Judged simplicity conditional on verified equations and adequacy | 29 |
| `accuracy_29` | None | 29 |
| `steps_29` | Full bonus for all verified equations | 29 |
| `occam_43` | As for Occam above | 43 |
| `accuracy_43` | None | 43 |
| `steps_43` | Full bonus for all verified equations | 43 |

For example, `chain train steps_29` writes to `$OCCAM_RUNS/chain/chain-steps-seed29`. Its publication receipt lives in `manifests/chain/steps_29/published.json`. The [identity mapping](../src/occam_rl/chain/design.py) keeps these runs separate. Changing the seed can change both the initial adapter and the sampled training expressions. Compare only matched starts and prompt orders within each seed. The exact step bonus pays once per complete response and uses no model judge. The held-out questions and the unchanged-model comparison are shared. Do not treat repeated evaluations of those questions as independent new data.

## One-draw comparison

The [sampling protocol](../reports/amendment-007-sampled-accuracy.md) adds inference on a fresh panel. Use `chain prepare-sampling` to recreate [the manifest](../manifests/chain/sampling.json). Commit and publish the data independently of the original frozen splits. After the seed comparisons, use `chain sample occam`, then collect and publish as usual. Repeat for `prompt_ordinary`, `accuracy` and `steps`. No adapter is trained in this phase. The separate `sampling.jsonl` file and `eval-sampled/` directory allow a batch to resume without touching greedy batches. The [seed rule and paired uncertainty calculation](../src/occam_rl/chain/sampling.py) are independent of the primary endpoint. Both individual and paired approximate intervals use the standard error of equal-size batch means.

## Eight-term comparison

Follow [amendment 008](../reports/amendment-008-longer-chains.md) after the sampling study. Use `chain prepare-long` to recreate both eight-term pools. The [specification](../src/occam_rl/chain/longer.py) fixes the generator seeds, sample sizes and comparison order. Publish the separate `longer.json`, `long_train.jsonl` and `long_test.jsonl` files in `manifests/chain` before training. The data checks include all previous panels, including the sampled one.

Use `chain train long_occam`, collect, publish and then `chain long long_occam`. Collect and publish again. Repeat just the `long` evaluation, collection and publication for each existing policy in order, first `prompt_ordinary`, `prompt_concise`, `prompt_occam`, then `occam`, `accuracy` and `steps`. Finally repeat the training and evaluation sequence with `long_accuracy` and then `long_steps`. Each command consumes only published upstream evidence. Existing adapters use their original checkpoints. The new adapters start from the same untrained initialization and have separate directories. The eight-term panel has its own `long.jsonl` log and `eval-long_test/` batch directory.

The [scorer](../src/occam_rl/chain/data.py) checks seven signed additions or subtractions in the specified order. Each answer must end with an emitted stop token. Equation accuracy ignores a missing answer tag or a wrong final integer reported after correct equations. Strict final accuracy ignores incorrect working. Joint accuracy requires both. An alternate mathematically valid solution can fail the prescribed equation format. The [paired analysis](../src/occam_rl/chain/longer.py) uses complete equation sequences for this follow-up only.

## What is reproducible from the archived text?

The [validation functions](../src/occam_rl/chain/validation.py) compare recorded messages and token batches with the expected tasks, check the first declared stop and the padded context boundary, and recompute arithmetic verdicts and training rewards. The [report](../src/occam_rl/chain/report.py) also checks the deterministic shuffle, calibration scales, group averages and whether sampled rewards differ. These checks cannot establish that the judge's reasoning is reliable.

Collection also runs a [full offline replay](../src/occam_rl/chain/evidence.py) and saves a per-run `replay.json`. To repeat this additional check run `chain verify occam` or substitute another run label. Keep the two pinned tokenizers in the local Hub cache and the complete logs and evaluation batches in the run directory. If restoring from the Hub, use `runs/chain/<run name>/` from the dataset revision named by `log_commit`. For trained policies also copy `training-state/initial.safetensors` and `training-state/status.json` into that directory, and the published `adapter_model.safetensors` into its `adapter/` subdirectory. The receipt under `manifests/chain/<label>/published.json` identifies both revisions. This check compares original and final [SafeTensors](https://github.com/safetensors/safetensors) arrays, decodes IDs against the [non-thinking template](https://huggingface.co/Qwen/Qwen3.5-0.8B/blob/main/chat_template.jinja), and associates every distinct eligible candidate with its raw judge request and response. The regular `chain report` uses the committed answer records and the appendix inputs listed above.

The distinction between eligibility and rating variation is an exploratory diagnostic introduced after seeing the first group. For example, a correct answer that repeats an equality can fail the step rule. Two correct samples can then receive different rewards even when the judge gives the same rating to every eligible response. Separately count groups with different paid scores among eligible responses. For the shuffle, count how often the assigned numerical score actually changes. These diagnostics do not enter the preregistered tests or checkpoint choice.

On the greedy panels choose **Occam training seed**, then a baseline and an outcome in **Where did the answers change?** The first two cards show that pair, except when a filter labeled **any policy** brings all matching errors forward. The top table stays on the original seed. Selecting a different seed gives the same unchanged baseline and only controls trained at that seed. The matching rules come from [amendment 006](../reports/amendment-006-step-control.md). Its extra pairs have no hypothesis test. See [the error counts](../reports/experiments/chain/experiment.md#four-terms--held-out-questions) for missing submissions, wrong integers and correct last integers in failed responses.

The [post hoc checks](../src/occam_rl/chain/errors.py) distinguish a false equality on the requested operations from correct arithmetic on an expression with one term omitted or one sign reversed. Inspect [the definitions and all remaining errors](../reports/experiments/chain/experiment.md#which-operations-did-the-model-write). Filters describe the displayed trace. The model never sees an edited input.

Public [operation logs](../src/occam_rl/publishing.py) preserve failure times and exception types. Detailed exception messages and tracebacks remain local because an HTTP error can contain a [temporary signed URL](https://docs.aws.amazon.com/AmazonS3/latest/userguide/using-presigned-url.html). This rule applies to the operations directory. It leaves prompts, policy outputs, judge outputs, metrics and the original local files intact.

The [matched comparison](../site/figures/chain-matched.png) gives raw counts and percentage-point gaps on the same questions within each row. Subtract each baseline score from Occam's score. The [renderer](../src/occam_rl/chain/graphics.py) uses a [diverging color scale](https://matplotlib.org/stable/users/explain/colors/colormaps.html) centered on zero, with the largest absolute observed gap setting both ends. The unchanged model is shared across training seeds. The one-draw row uses sampled answers on fresh four-term questions. The eight-term row measures equation accuracy after training on longer chains. Read the rows separately, with the paired intervals in the report.

The [paired figures](../src/occam_rl/chain/plots.py) show the four-term and six-term differences on one centered scale. The examples follow the frozen four-term question order. Show the first strict win and loss against the unchanged model if present, or just the observed direction if only one occurs. Show the first item if every strict verdict agrees. Long output excerpts are labeled. The explorer and raw records keep the full text. The error filters distinguish a wrong submitted integer from a missing valid submission. Neither diagnosis certifies that the reasoning was sound.

The [local dashboard](http://127.0.0.1:8765/?live=1#chain) refreshes the active request from timestamped JSON lines. Per-token text can be provisional when a character spans tokens. After generation the interface uses the complete decoded text. The run log shows actual milestones such as the first policy prompt. During training, the fraction correct and mean reward are separate points for each group. Gradient norms and loss use the completed update number. Loss values are multiplied by a thousand for display. Evaluation shows cumulative strict accuracy for the current split, replacing repeated task IDs when a batch is retried. Only the collected records count for analysis. On [the published site](https://burnycoder.github.io/occams-razor-reinforcement-learning-llm-as-a-judge/#chain), expand **Training signal and optimizer measurements** and select any completed training run to inspect its history. Local GPU measurements include other applications, and CPU time and process RAM omit child processes. See the [runtime review](../reports/reviews/2026-12-26-chain-runtime.md).

## Reading the summary and poster

The [explorer](https://burnycoder.github.io/occams-razor-reinforcement-learning-llm-as-a-judge/#chain) includes a response-length table for every completed panel. EOS counts responses ending with a declared stop token. The length percentiles include context failures and use the inverse empirical distribution, equivalent to [NumPy's inverted_cdf method](https://numpy.org/doc/stable/reference/generated/numpy.quantile.html). The share of generated tokens in context failures is the sum of their lengths divided by the sum of all response lengths. It does not measure elapsed time because shorter responses in the same batch can finish early. This post hoc diagnostic and the context filter leave all registered scores unchanged.

The [wide summary](../site/figures/chain-summary.png) and [conference poster](../site/figures/chain-poster.png) are regenerated by `chain report` using [the same data](../src/occam_rl/chain/graphics.py) as the numeric tables. On the summary, each square represents a question group in chronological order, read left to right and then down. A bonus that cancels has no effect after subtracting the mean. Rescaling changes the size of the contrast between correct and incorrect answers. Breaking a tie means at least two correct samples received different rewards. That can happen through the equation requirement, even if the judge always returns the same rating. See the [decomposition](../reports/reviews/2026-12-26-chain-signal.md).

## Device measurements and report timestamps

On WSL the memory guard uses a single [NVIDIA query loop](https://docs.nvidia.com/deploy/nvidia-smi/index.html) when GNU `stdbuf` is available. The [runtime review](../reports/reviews/2026-12-26-chain-runtime.md) documents both monitoring revisions and their timing implications. This guard is separate from the utilization CSV. [WSL has limited NVML support](https://docs.nvidia.com/cuda/wsl-user-guide/). The utilization percentages are the raw driver reports, with no independent calibration against GPU execution time.

The [published totals](../reports/progress.md#generated-results) count one phase per trained adapter including the pilot, one per initial evaluation covering both lengths, one per stochastic evaluation, and one per eight-term evaluation. The [schedule](../src/occam_rl/chain/report.py) omits training for unchanged prompt variants. The percentage measures the fraction of these phases completed. It cannot predict time remaining because training and evaluation costs differ. Check the [panel and phase rows](../reports/experiments/chain/experiment.md#run-progress-and-resources) for a breakdown.

The [cumulative cost calculation](../src/occam_rl/chain/resources.py) adds process CPU seconds and elapsed seconds separately over successful attempts. Their ratio estimates average CPU cores occupied. Uploads, idle intervals and interrupted attempts are excluded. The latter have separate rows. Device utilization is the mean over numeric readings inside the successful intervals. The phase count shows how many completed phases have device observations. The utilization count shows how many of those readings returned a number. The literal `[Unknown Error]` from the WSL driver contributes no utilization value. VRAM, temperature and power in the same row still count if valid. Missing observations and long gaps can bias these means. The independent free-memory guard during generation still requires a successful reading.

During an ongoing study the [CSV](../results/chain/device.csv) may contain only an earlier prefix of complete lines. Later reports replace it with a longer prefix or the final file. This does not change policy scores.

For a future authorized evaluation retry, use the same command, model, settings and manifest. The [evaluation loop](../src/occam_rl/chain/study.py) saves each batch after a memory check. The next invocation reuses saved batch files and regenerates an unfinished batch. The [replay check](../src/occam_rl/chain/evidence.py) validates each retained answer against its raw generation. Both attempts remain in the event stream. [Resource accounting](../src/occam_rl/chain/resources.py) gives each invocation its own UTC window and counts reissued answers with changed token IDs. [Monotonic duration](https://docs.python.org/3/library/time.html#time.monotonic) and [process measurements](https://docs.python.org/3/library/resource.html#resource.getrusage) come from the successful process. Interrupted attempts show the span of their logged UTC timestamps, which can reflect clock adjustments.

The arithmetic study records device observations from a separate terminal with the command below. After the last phase, stop the sampler and save the complete file at `results/chain/device.csv`. The report uses only UTC samples inside the recorded training and evaluation intervals. The hardware log is optional when replaying earlier releases. [NVIDIA's utilization definition](https://docs.nvidia.com/deploy/nvidia-smi/index.html) concerns the short interval preceding each reading. Observations every few seconds can miss peaks. Averages cover all processes on the device. Phase runtimes use a monotonic clock and can differ slightly from subtraction of synchronized UTC timestamps.

~~~sh
TZ=UTC nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used,memory.free,power.draw,temperature.gpu --format=csv,nounits -l 5 -f logs/chain-gpu.csv
~~~

For stopped training, `chain progress train long_occam --paused` records a dated pause. It checks the latest logged step and budget against the Trainer state and hashes the local files. It does not change the checkpoint, start a model or include interim outcomes. A later update or completed phase supersedes the pause in generated views.

The report date and default PDF metadata use the recorded pause when applicable and otherwise the most recent completed phase. [SOURCE_DATE_EPOCH](https://reproducible-builds.org/specs/source-date-epoch/) is preserved if already set. This lets a second rebuild of the same snapshot use the same PDF creation timestamp.
