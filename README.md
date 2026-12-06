# Single-agent evidence-guided visual allocation

This pilot uses seven V*Bench questions and two extra development images. The
images and CLIP weights are pinned by the manifest or checkpoint revision. The
runtime records the digest of the Qwen3-VL 2B Instruct model served by Ollama.

## Run

Use Python 3.12 or 3.13, a local Ollama installation, and the dependencies in
`requirements.txt`. To keep model files in this workspace, start Ollama in a
separate terminal from this directory.

```sh
OLLAMA_HOST=127.0.0.1:11445 OLLAMA_MODELS="$PWD/.cache/ollama" ollama serve
```

In the experiment terminal, activate the Python environment and run these commands.

```sh
python -m pip install -r requirements.txt
OLLAMA_HOST=127.0.0.1:11445 ollama pull qwen3-vl:2b-instruct
python single_agent.py --stage geometry --grids 4 6 8 --fetch --output results/geometry.json
python single_agent.py --stage smoke --split dev --grids 4 6 8 --fetch --output results/dev_smoke.json
python single_agent.py --grids 6 --fetch --output results/experiment_6.json
```

The [notebook](single_agent_pilot.ipynb) calls this same runner and displays its
results. Use `--clip-dir` when the pinned CLIP checkpoint is available locally.
The selected images are downloaded and verified by `--fetch`. Policies see the
question manifest, while the oracle and evaluation use the separate label file.

## Crop observations and score updates

- Give Qwen each tile's ID, zero-based row and column, half-open pixel bounds and
  full-image dimensions. Qwen reports a target's center on a tile-local 0–1000
  scale. Convert that result to original-image coordinates. The horizontal
  comparison uses an interval around each point and abstains when the intervals
  overlap. If a point is unavailable, the crop bounds form a wider interval.
- One crop maximizes mean remaining CLIP relevance plus any bounded feedback
  bonus, minus a per-call cost. The PDF's four-connected neighbor bonus is
  applied only after the model reports the other item in a spatial question.
  The 4×4 cost is 0.015 and is scaled by candidate count on finer grids. With
  one inspection slot, maximizing this potential is marginal-gain greedy.
- The point-based ablation computes proximity from the detected reference's
  full-image coordinates. Its bonus decreases linearly with distance to a
  candidate rectangle, becomes zero beyond a quarter of a normalized frame
  unit, and is scaled by candidate count. It requires a localized reference.
- The verification ablation keeps spatial sightings provisional when the tile's
  CLIP evidence score is below half of that item's maximum. An overlapping
  extra crop can corroborate a provisional sighting by detecting it in the
  same location. This gate affects both stopping and feedback.
- The paid zoom ablation rechecks both supporting spatial sightings before
  returning an answer. The same model classifies what is at the claimed point
  without receiving the expected object or color. Each second look uses one
  call from the crop budget. A failed check invalidates the claim; the agent
  can search again when budget remains.
- The distinct-point ablation marks both sightings uncertain when the model
  gives two distinct spatial targets the exact same location in a crop. This
  check costs no additional calls and applies to fixed-score EGVA.
- The disambiguation ablation retains one of those sightings when its CLIP
  score relative to its own peak is more than twice the other target's
  relative score. This is an exploratory threshold chosen after trace review.
- Visited tiles are ineligible in the budgeted policy. Fixed and bounded EGVA
  preserve their CLIP priors. The soft-miss ablation multiplies an overlapping
  tile's score by `1 − 0.5 × fraction covered by the missed tile` for an explicit
  absence, with a cumulative floor of 0.35 of its original score. An uncertain
  or invalid observation leaves the score unchanged. These are routing weights.
- The checklist policy chooses the next tile from a low-resolution overview
  and previous observations. Each planning call counts toward its model-call
  total. The center and static CLIP baselines use the same crop inspector and
  evidence-based stopping rule as EGVA.

The oracle inspects its entire minimum annotated box cover within the budget,
even when an earlier crop produces a plausible answer. The runner exports raw
model responses, full-image observation coordinates, selected tiles, utilities,
crop coverage, and answer correctness for budgets of 1, 3, and 6. Grounded
correctness requires a correct answer and localized evidence matching the
annotated targets. The exploratory runs shared one Ollama worker, so their
recorded wall times can include queueing. Use charged calls to compare this
run's inspection cost. The 2B Ollama checkpoint is quantized. These seven
examples are a demonstration set.

## Parallel-round pilot

Start a local server with three model slots and use the same model files.

```sh
OLLAMA_HOST=127.0.0.1:11446 OLLAMA_MODELS="$PWD/.cache/ollama" OLLAMA_NUM_PARALLEL=3 ollama serve
python multi_agent.py --clip-dir .cache/clip --output results/multi_agent.json
python multi_agent.py --clip-dir .cache/clip --ids 23 120 123 188 --benchmark 4 --output results/multi_agent_latency.json
python multi_agent.py --clip-dir .cache/clip --layouts 2x3 3x4 --policies central_greedy_corroborated egva_shared_corroborated --output results/multi_agent_corroboration.json
```

The default layouts are one agent for six rounds, three for two, two for
three, three for four, and one for twelve. The reservation pass is sequential
and the committed crop calls run concurrently. Qwen results merge at the end
of each batch. All policies use the same duplicate-location validator and
stop on a supported answer, idle allocation, or round limit.

The shared-score game uses each agent's marginal contribution to the PDF's
coverage objective. The private-score game freezes each agent's own matrix
and computes one common potential from the score vectors attached to the
reservations. The private one-pass policy evaluates earlier claims using its
own matrix. Both private variants observe only their own detailed histories
for routing and use the public unresolved-evidence mask. Centralized and
private feedback both use the PDF's bounded neighbor bonus.

The corroboration variants repeat the greedy versus game comparison with a
stricter fusion rule for horizontal questions. If two crops disagree about an
object's location, the controller accepts the best-supported location only
after another crop reports it nearby. This changes evidence fusion for both
allocators.

Accuracy runs reuse identical saved model observations when available. The
separate timing run sends fresh requests, resets the model between arms, and
warms it on a different crop before measuring the same three crops serially
and in parallel. Run it after the accuracy comparison so the server serves
only the measured requests.

## Conditional reservations and end-to-end timing

```sh
python adaptive_parallel.py --clip-dir .cache/clip --output results/adaptive_parallel_replay.json
python adaptive_parallel.py --clip-dir .cache/clip --fresh --methods sequential fixed_batch conditional_batch --output results/adaptive_parallel_fresh.json
```

The first slot chooses the current sequential EGVA action. The optional
second slot chooses the crop most likely to become the next EGVA action
across hypothetical evidence outcomes from the first crop. The forecast
uses 0.9 times each target's CLIP score relative to its peak, and a backup
launches when its predicted use reaches 0.25. These values are routing
heuristics. The controller commits a buffered observation only when the
updated sequential rule requests that crop. Every launched crop uses one
call from the budget, including crops left in the buffer.

The fresh comparison disables the client cache, resets the model between
arms, and warms it on a separate development photo. Each arm pays the same
measured CLIP routing cost for its image. Timed work includes crop choice,
image preparation, model requests, evidence validation, and the final
answer. Model loading and the warm-up request are outside the timed window.
The run reports both wall time and processed token counts.

## Screened validation set

The `holdout` split contains 24 additional V*Bench images, with 12 color
questions and 12 horizontal questions. The full frames and detail crops
were inspected before inference. They cover same-crop, adjacent-crop, and
far-apart evidence on the existing 6×6 grid. The screening manifest in
`results/holdout_screening.json` records the image IDs, box sizes, and
verified order of the spatial annotations.

```sh
python adaptive_parallel.py --split holdout --clip-dir .cache/clip --fetch --output results/adaptive_parallel_holdout.json
```

The four policies share cached Qwen responses when they inspect identical
crops. Each policy pays for every crop it launches. This run compares
accuracy and crop work at the existing six-crop cap.

## CLIP-screened comparison

The `clip_screened` split contains 32 additional images with no overlap
with the development, pilot, or holdout splits. For each evidence item, a
crop containing the full annotated box ranked in CLIP's top four. The six
crops with the highest summed scores also covered every required item.
Full frames, ranked crops, and enlarged regions were reviewed before
running Qwen.

```sh
python adaptive_parallel.py --split clip_screened --clip-dir .cache/clip --fetch --output results/adaptive_parallel_clip_screened.json
```

The screening manifest records each target's rank, CLIP relevance score,
and box coverage. This experiment measures the policies under a stronger
routing condition. Its 26 color questions and six left/right questions
should be reported separately when comparing with the unscreened split.

## Three to five conditional workers

```sh
python adaptive_parallel.py --split clip_screened --clip-dir .cache/clip --methods conditional_batch --workers 3 4 5 --output results/conditional_width_conservative.json
python adaptive_parallel.py --split clip_screened --clip-dir .cache/clip --methods conditional_batch --workers 3 4 5 --minimum-use 0 --output results/conditional_width_eager.json
python adaptive_parallel.py --split clip_screened --clip-dir .cache/clip --methods conditional_batch --workers 2 --prefix-planning --minimum-use 0 --output results/conditional_width_two_eager.json
```

A primary worker takes the current sequential EGVA choice. Additional
workers reserve crops that extend the usable prefix of a forecast search
path, taking previous reservations and buffered results into account.
The controller uses each result only when the sequential rule requests
its crop. The default threshold is 0.25 expected additional usable crops.
The eager control accepts any strictly positive gain. All calls are
charged, including speculative inspections whose observations go unused.
Compare dispatch counts under full overlap and track each actual batch
width alongside the configured maximum.
The spatial cross-check uses the 12 left/right questions from the
unscreened holdout, under the same six-crop cap.

### Decentralized conditional reservations

The optional `decentralized_br` and `decentralized_blll` policies share the
conditional forecast with the existing planner. The sequential primary,
CLIP scores, call budget, and result buffer use the existing dispatch loop.
The default methods are unchanged.

```sh
python adaptive_parallel.py --split clip_screened --workers 5 --minimum-use .25 \
  --methods conditional_batch conditional_individual conditional_exhaustive \
            conditional_blll decentralized_br decentralized_blll \
  --coordination-audit --output results/peer_pilot.json
```

A backup owns its reservation. During its token turn, it uses the shared
forecast and its local occupancy view to compare actions. Only the token
holder can change a reservation. Crop leases are sharded across peers and
enforced separately from an agent's cached view. The controller dispatches
the reported batch and commits results in the ordinary sequential order.
Messages are delivered reliably between actors in one process. The code
does not model transport delays or peer failures.

The default dependency mode computes a candidate's marginal gain only on
paths containing that candidate. It subscribes to occupancy changes only for
crops that it needs to look up. The token carries a bit per shard indicating
whether that shard has any occupied crop. An empty shard needs no lookup.
Unsubscribed crops in nonempty shards are read from their owner when needed.
Use `--peer-communication broadcast` to deliver reservation changes to all
peers under the same token and lease protocol.

Best response starts from idle and switches only on a strict improvement.
BLLL uses a greedy warm start selected by the peers, 256 proposals at inverse
temperature 12 by default, and the best assignment visited. At an improvement,
the token asks each peer to save its own reservation for dispatch. The proposal
pool is frozen. A sampled duplicate is rejected to preserve symmetry. The
peer variants make no request to an exhaustive optimizer. The optional
`--coordination-audit` scores the exact optimum after the plan is selected.

### Offline coordination evaluation

The replay input contains the saved CLIP scores and decoded Qwen replies for
the matched 68-question comparison. It includes the five authored ordering
questions and runs with no model, image files, or network access.

```sh
python -m unittest -v test_decentralized_reservations.py
python evaluate_decentralized.py --output results/decentralized_coordination.json
```

The evaluation compares greedy, centralized individual responses, exhaustive
allocation, centralized BLLL, and both peer policies under dependency and
broadcast communication. It includes the controlled complementarity examples
and synthetic runs from 2 to 32 workers with paths of length 1, 3, and 6.
The scaling cases hold 12 candidate crops fixed to keep exact comparison
tractable. They do not use the six-call replay cap. Grounding on the 63
standard questions uses the original annotated boxes. The five authored
ordering questions use a separate center-based proxy.

Message counts include token transfers, lease requests and acknowledgements,
occupancy requests and replies, reservation announcements, and BLLL
checkpoints. Direct operations on the actor's own shard are local. Changes
from idle count as action revisions. CPU coordination time includes setting
up the reservation game and deciding a batch. Planning time also includes
forecasting. Both exclude model calls, dispatch, communication delay, and the
optional post-hoc exhaustive audit.
