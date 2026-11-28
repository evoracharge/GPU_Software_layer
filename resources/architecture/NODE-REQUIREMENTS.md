# Node Agent: High-Level Requirements

Requirements for the software that runs on a household machine and makes its
GPU available to the router. This document says what the node must do and why,
not how. Design choices are left to the implementing team except where a
requirement rules one out.

MUST is required. SHOULD is required unless the design document records a
reason not to. MAY is optional.

Each requirement has a *Why* line. Read it before designing against the rule:
it names the failure the rule exists to prevent, and if your design prevents
that failure some other way, raise it rather than following the letter.

## Priority for the prototype

Every requirement is tagged for the current prototype: five JVMs on one
machine, loopback only, simulated jobs.

| Tag | Meaning |
|---|---|
| **[P0]** | Needed to demonstrate the pull model, shared queue, lease and routing on the prototype. Build now. |
| **[P1]** | Needed for real household nodes. Design for it, do not build it yet. |

P0 count: 24 requirements. P1 count: 36.

## 1. Scope

The node agent is one process on one household machine with one GPU. It
accepts jobs from a central router, runs them on the GPU, and reports results.
It is one of three components; the router and the client are specified
separately.

The node is **not**: a server anyone connects to, a participant in multi-node
training, a store of anything a job needs after the job completes, or a
decision-maker about where work goes.

*Why the negatives matter:* each one is a tempting shortcut that breaks the
system. A node that listens cannot be reached through a home router. A node
that keeps state after a job makes that job unrecoverable when the node dies.
A node that picks its own work defeats the router's balancing.

## 2. Terms

| Term | Meaning |
|---|---|
| **Router** | The single operator-side service every node talks to |
| **Poll** | The node's periodic outbound request to the router; carries status, returns zero or more jobs |
| **Job** | One unit of work: an inference request or a fine-tuning run |
| **Base model** | A set of pretrained weights, identified by an exact content hash |
| **Adapter** | A small set of trained weights (LoRA) applied on top of one specific base model |
| **Model** | A base model alone, or a base model plus one adapter; the thing a job runs on |
| **Usable memory** | GPU memory the node is willing to give to new jobs right now, after reserves |
| **Watermark** | The reserve of GPU memory the node never allocates to jobs |
| **Lease** | The time the router allows a node to hold a job before assuming the node is gone |
| **Artifact store** | External object storage (S3-compatible) holding datasets, checkpoints and adapters |
| **Resident** | The person who owns the machine |

## 3. Context

```
                 poll (status) ->
   Node  ─────────────────────────────  Router
         <- jobs, instructions

   Node  ──── result ──────────────>  Router

   Node  <─── datasets, base models, adapters ───  Artifact store
   Node  ──── checkpoints, adapters ───────────>  Artifact store
```

Every arrow the node is on starts at the node. The household network is
assumed to block all inbound connections, so no design that depends on the
router reaching the node is acceptable.

*Why:* a home router performs NAT and drops unsolicited inbound packets. The
router cannot connect to a laptop in someone's house. The only connections
that work are the ones the laptop opens, so the node must be the one that
calls out, every time, for everything.

## 4. Functional requirements

### N1. Connectivity

- **N1.1 [P0]** The node MUST open no listening socket. All communication is
  outbound from the node.

  *Why:* a listening socket is only useful if something can connect to it,
  and nothing can (section 3). Opening one also makes the resident's machine
  reachable from the internet, which they did not sign up for.

- **N1.2 [P0]** The node MUST poll the router on a configurable interval, default
  2 seconds, and MUST continue polling while idle.

  *Why:* the poll is the only moment the router can hand the node work. An
  idle node that stops polling is invisible and gets nothing. The interval is
  a latency knob: a job waits up to one interval before any node sees it.

- **N1.3 [P0]** A poll MUST carry the node's current status (see N2) and MUST accept
  zero or more jobs and zero or more instructions in the response.

  *Why:* one round trip does three things: tells the router the node is alive,
  tells it what the node can take, and carries the answer back. Splitting
  these into separate calls doubles the traffic and lets them disagree.

- **N1.4 [P1]** If the router is unreachable, the node MUST retry with bounded
  exponential backoff and MUST continue running any job it already holds.

  *Why:* when the router goes down, every node notices at once. If they all
  retry every second, the router comes back up into a flood and falls over
  again. Backoff spreads the retries out. A job already running does not
  depend on the router until it is done, so it keeps going.

- **N1.5 [P1]** The node MUST authenticate to the router with a per-node credential
  issued at enrolment. Credential format is a router-side decision.

  *Why:* without this, anyone can write a program that polls the router,
  claims to have a 24 GB GPU, takes jobs, and returns garbage or nothing.
  A per-node credential also lets the router ban one bad node without
  touching the others.

### N2. Status reporting

Every poll MUST carry the fields below. Together they are everything the
router knows about this node; it never asks for more.

- **N2.1 [P0]** `nodeId`, stable across restarts.

  *Why:* the router keeps history per node (reliability, what it has run).
  If the id changed on every restart, a flaky node would look like a stream
  of new, trustworthy ones.

- **N2.2 [P0]** `usableBytes`: GPU memory available for new jobs, after the
  watermark and after memory held by loaded models and in-flight jobs.

  *Why:* this is the number the router routes on. It must mean "room for new
  work" and nothing else, so the router never has to know about watermarks or
  loaded models. If the node reported raw free memory, the router would send
  jobs that the node then refuses, as the current prototype does.

- **N2.3 [P0]** `totalBytes`: the card's total GPU memory.

  *Why:* lets the router compare nodes of different sizes as a fraction, and
  tells it the ceiling a job could ever fit under on this node.

- **N2.4 [P0]** `gpuClass`: an identifier the router can filter on (architecture
  and tier), and `throughputScore`: a scalar from a benchmark run at
  enrolment, in the unit the router uses for job cost. In the prototype both
  are startup configuration.

  *Why:* some jobs need a minimum GPU generation to run at all; that is the
  class, a hard filter. Among nodes that can run a job, the router wants the
  one that finishes soonest; that is the score, and it has to be in the same
  unit as a job's cost estimate or the division is meaningless.

- **N2.5 [P0]** `loadedModels`: the exact identities (base hash, adapter hash or
  none) currently resident in GPU memory. In the prototype this is a fixed
  list of model names from startup configuration (`--models sdxl,whisper`);
  no weights exist, nothing is fetched or evicted, and the list never
  changes while the process runs.

  *Why:* loading a model takes tens of seconds; running a job on a model that
  is already loaded takes milliseconds. The router needs to know which nodes
  already hold a job's model so it can prefer them. Hashes, not names, because
  two files called `llama-8b` can differ, and an adapter trained against one
  will produce nonsense on the other.

- **N2.6 [P0]** `busy`: one of `IDLE`, `INFER`, `TRAIN`, with the job ids in flight
  and their accumulated compute so the router can estimate backlog.

  *Why:* memory is not the only thing that runs out. A node with plenty of
  free memory but a slow GPU can hold six jobs it will take a minute each to
  finish. The router needs the backlog to avoid piling more on, and the job
  ids to reconcile what it thinks the node holds against what the node says.

- **N2.7 [P0]** `accepting`: false when the resident has reclaimed the machine
  (see N9) or usable memory is below the smallest job the node could take.

  *Why:* a single flag that says "do not bother". Without it the router finds
  out a node is unavailable by sending a job and getting a refusal, one job
  at a time.

- **N2.8 [P0]** Uptime since process start, so the router can detect restarts.

  *Why:* a restart means anything the node held is gone. If uptime drops, the
  router knows to requeue that node's leased jobs immediately instead of
  waiting for the leases to expire.

### N3. Memory

- **N3.1 [P0]** The node MUST maintain a watermark, configurable, default 15% of
  total GPU memory, and MUST never allocate job memory into it.

  *Why:* a process at 100% memory does not stay there; the next small
  allocation that is not a job (a buffer, a parse, the runtime itself) fails
  and the process dies. The watermark is the working room that keeps the
  node alive after it stops accepting. Refusing is recoverable; dying is not.

- **N3.2 [P0]** The node MUST compute `usableBytes` from the GPU's actual free
  memory, not from its own bookkeeping alone, so leaks are visible.

  *Why:* if the node adds up what it thinks it allocated, a leak (memory held
  that the bookkeeping forgot) is invisible, and the node reports room it
  does not have until it crashes. Reading the real number catches that.

- **N3.3 [P0]** The node MUST release all memory held by a job when the job
  completes, fails, or is cancelled. Loaded models are released only by
  eviction (N5.4), not by job completion.

  *Why:* this is the lifecycle. Without it, every job's memory stays held
  forever and the node fills up and stops in minutes. Models are the one
  exception because loading them is expensive and the next job probably
  wants the same one.

- **N3.4 [P0]** The node MUST NOT accept a job whose declared memory requirement
  exceeds `usableBytes` at the moment of acceptance, even if the router sent
  it. The node answers with a refusal, not a crash.

  *Why:* the router decided from information that was already a few seconds
  old. The node is the only thing that knows its memory right now. This
  check is the floor under every routing mistake: a wrong decision upstream
  costs one refused job, never a dead node.

### N4. Job acceptance and execution

- **N4.1 [P0]** A job carries, at minimum: `jobId`, `kind` (`INFER` or `TRAIN`),
  required `model`, `minVramBytes`, `estCompute`, `leaseSeconds`, and the
  work payload. The node MUST reject a job missing any of these. In the
  prototype `kind` is always `INFER`; `model` is a name from the node's
  declared list (N2.5) or null for "any node".

  *Why:* every field is read by someone. `jobId` for dedup, `kind` to pick the
  code path, `model` and `minVramBytes` for the fit check, `estCompute` for
  the self-timeout and reporting, `leaseSeconds` so the node knows when the
  router will give up on it. A job missing one of these cannot be run
  safely, so reject it early rather than fail halfway.

- **N4.2 [P0]** On receiving a job the node MUST, in order: verify fit (N3.4),
  ensure the model is loaded (N5), run the job, report the result (N8),
  release job memory (N3.3).

  *Why:* the order matters. Fit before load, so a job that cannot fit does not
  trigger a 30-second model load. Report before release, so if reporting
  fails the output is still in memory to retry. Release last, always, even
  when a step failed.

- **N4.3 [P0]** The node MUST treat every job as idempotent from the router's point
  of view: receiving the same `jobId` twice MUST produce the same result
  again, and MUST NOT fail because the id was seen before.

  *Why:* when a node goes silent, the router cannot tell "dead" from "slow",
  so after the lease it gives the job to someone else. Sometimes the first
  node was only slow and finishes too. The system is correct only if running
  a job twice is harmless, and the node must not keep a memory of past ids
  that could grow forever or break on restart.

- **N4.4 [P1]** The node MUST execute a job's payload inside a sandbox that
  prevents it from reading the resident's files, other jobs' data, or the
  node's credential. Container-based isolation is the expected approach;
  the specific mechanism is a design decision.

  *Why:* a job is code from a stranger running on the resident's personal
  laptop. Without a wall between them, one malicious job reads their
  documents, steals the node credential, or tampers with another customer's
  job. Salad runs every job in a Linux VM for exactly this reason.

- **N4.5 [P1]** The node MUST enforce the job's `leaseSeconds` as a hard timeout
  on itself: a job still running at lease expiry is killed and reported as
  failed with reason `LEASE_EXPIRED`.

  *Why:* once the lease passes, the router has already given the job to
  another node. Letting the first copy run on wastes the GPU and may deliver
  a second result nobody wants. Killing it at the lease frees the node for
  work that counts.

- **N4.6 [P1]** The node MUST honour a `CANCEL jobId` instruction received in a
  poll response by stopping the job and releasing its memory within one
  poll interval. The prototype needs only a `CLEAR` instruction that drops
  every held job, for the portal's reset.

  *Why:* clients cancel, residents reclaim, operators stop bad jobs. The
  poll response is the only channel the router has to the node, so
  instructions ride in it. One interval is the bound because that is how
  long the node can take to see the instruction.

- **Open decision O1 [P0]**: whether a node runs one job at a time or several
  concurrently. The design document MUST state the choice and the memory
  accounting that follows from it.

  *Why it is open:* one at a time makes backlog exact and memory accounting
  trivial, and is enough to see every routing effect. Several at once matches
  how a real GPU batches requests but makes `usableBytes` a moving target
  with jobs starting and finishing underneath it. Either is defensible; the
  design has to pick and live with the consequences.

### N5. Model management

- **N5.1 [P1]** The node MUST fetch base models and adapters from the artifact
  store by exact identity, verify the hash after download, and refuse to use
  a mismatch.

  *Why:* a corrupted or substituted model file produces wrong answers that
  look like right ones. The hash check is the only way to know the bytes are
  the bytes the job was written for.

- **N5.2 [P1]** The node MUST cache fetched base models on local disk across
  restarts, within a configurable disk budget.

  *Why:* a base model is 4 to 20 GB over a residential connection. Fetching
  it on every restart would make the node useless for the first ten minutes
  of every session. The budget exists because the resident's disk is not the
  operator's.

- **N5.3 [P1]** The node MUST load a base model into GPU memory only when a job
  requires it or when instructed by the router (`PRELOAD model`), and MUST
  report the load in `loadedModels` on the next poll.

  *Why:* GPU memory is the scarce resource. Loading models nobody asked for
  wastes it. The router can preload when it knows demand is coming; the node
  does not guess. Reporting the load closes the loop so the router's view
  matches reality.

- **N5.4 [P1]** The node MUST evict a loaded model when instructed (`EVICT model`)
  or when it needs the memory for a job requiring a different base and no
  other option exists. Eviction policy among several loaded models is a
  design decision (least recently used is acceptable).

  *Why:* without eviction a node ends up holding every model it ever ran and
  has no room for jobs. Router-directed eviction lets the operator shape
  which nodes hold which models; local eviction is the fallback when a job
  arrives that would otherwise not fit.

- **N5.5 [P1]** The node MUST apply an adapter only to the base model whose
  identity the adapter declares. Applying to any other base is an error, not
  a best effort.

  *Why:* an adapter is a set of deltas trained against one exact base. On a
  different base, even a close variant, the output is confident garbage with
  no error message. This is the single easiest way to ship wrong answers at
  scale, so it is a hard refusal.

- **N5.6 [P1]** Switching between adapters on the same loaded base SHOULD not
  require reloading the base.

  *Why:* adapters are tens of MB; bases are tens of GB. If swapping an adapter
  cost a base reload, one node could serve one fine-tune at a time. Keeping
  the base resident and swapping adapters is what lets one node serve many
  customers' fine-tunes.

### N6. Inference jobs

- **N6.1 [P0]** An `INFER` job carries an input and model-specific parameters. The
  node runs it once through the required model and produces one output. In
  the prototype the run is simulated: hold `minVramBytes` for
  `estCompute / throughputScore` seconds, then release.

  *Why:* this is the unit of work the whole system is built to move. The
  simulation keeps the two things that matter for routing, memory held and
  time taken, and drops everything else, so the prototype exercises the
  scheduler without a GPU.

- **N6.2 [P1]** Output MUST be returned in the result if under a configured size
  (default 10 MB); otherwise the node MUST upload it to the artifact store
  and return a reference.

  *Why:* the router is one process handling every result. Large bodies
  through it make it the bottleneck and a single point of memory pressure.
  Big outputs go to storage built for that, and the router only ever sees a
  pointer.

- **N6.3 [P0]** The node MUST record wall-clock duration and report it with the
  result, so the router can calibrate `estCompute` against this node's
  `throughputScore`.

  *Why:* the job's cost estimate and the node's throughput score are both
  guesses. The actual duration is the truth that lets the router correct
  both over time. Without it the scoring never gets better.

### N7. Training jobs

- **N7.1 [P1]** A `TRAIN` job carries a base model identity, a dataset reference
  in the artifact store, hyperparameters, an optional input checkpoint
  reference, an output location, and a checkpoint interval.

  *Why:* training is a different shape of work: long, stateful, producing an
  artifact rather than an answer. Every field here exists because
  interruption is normal (N7.3, N7.4) and the output has to end up somewhere
  other nodes can reach (N7.5).

- **N7.2 [P1]** The node MUST perform parameter-efficient fine-tuning (LoRA or
  equivalent) that trains an adapter and leaves the base model unchanged.
  Full-parameter fine-tuning is out of scope.

  *Why:* full fine-tuning of a 7B model needs roughly 100 GB for weights,
  gradients and optimizer state. No consumer card has that. LoRA trains
  under 1% of the parameters and fits a 7B to 13B fine-tune in 10 to 16 GB.
  It is the only kind of training the hardware allows.

- **N7.3 [P1]** The node MUST write a checkpoint (adapter weights plus optimizer
  state) to the artifact store every configured interval, and on receiving
  `CANCEL`, so that at most one interval of work is lost on interruption.

  *Why:* per-node reliability on a household network is 90 to 95%. Over a
  two-hour job, losing the node is likely, not rare. The checkpoint is what
  turns "start over" into "lose five minutes".

- **N7.4 [P1]** If an input checkpoint is given, the node MUST resume from it
  rather than starting over.

  *Why:* the other half of N7.3. A checkpoint nobody resumes from is wasted
  upload bandwidth.

- **N7.5 [P1]** On completion the node MUST upload the final adapter to the output
  location and report its identity (hash) and the base it was trained
  against in the result. The router, not the node, registers the new model
  name.

  *Why:* the trained adapter must be usable by any node, not just the one
  that made it, otherwise every query for that model depends on one laptop
  staying on. Uploading makes it an artifact; reporting the base hash is
  what N5.5 will check against later. Names are the router's business so the
  node stays stateless.

- **N7.6 [P1]** While a `TRAIN` job runs, the node SHOULD report `busy: TRAIN` and
  the router is expected to send it no other work; the node MUST still
  refuse any job that does not fit (N3.4) if one arrives.

  *Why:* training saturates the card. Anything else sent to it will crawl.
  The flag tells the router; the fit check is the floor if the router sends
  something anyway.

- **N7.7 [P1]** Training data MUST be deleted from local disk when the job ends,
  whether by completion, failure or cancellation.

  *Why:* the dataset is a customer's data sitting on a stranger's disk. It is
  there only as long as the job needs it. Leaving it behind is a privacy
  failure and a disk leak.

### N8. Results

- **N8.1 [P0]** The node MUST report every accepted job's outcome to the router:
  `SUCCEEDED` with output or reference, or `FAILED` with a reason code from
  a fixed list (`REFUSED_NO_FIT`, `MODEL_UNAVAILABLE`, `LEASE_EXPIRED`,
  `CANCELLED`, `JOB_ERROR`, `NODE_ERROR`). The prototype needs `SUCCEEDED`,
  `REFUSED_NO_FIT` and `CANCELLED`.

  *Why:* the router decides what to do next from the reason. `REFUSED_NO_FIT`
  means try another node now. `JOB_ERROR` means the job itself is bad and
  retrying is pointless. `NODE_ERROR` means this node is suspect. A free-text
  error cannot drive those decisions; a fixed list can.

- **N8.2 [P1]** A result report MUST be retried until the router acknowledges it
  or the lease has expired, whichever is first. After lease expiry the node
  MAY drop the result; the router will have requeued the job.

  *Why:* a result lost on the wire looks to the router like a node that
  never finished, so the job gets run again for nothing. Retrying until
  acknowledged prevents that. Stopping at lease expiry prevents the
  opposite waste: delivering a result the router has already replaced.

- **N8.3 [P0]** The node MUST NOT report success for a job whose output it could
  not deliver or upload.

  *Why:* a success with no output is worse than a failure. The router marks
  the job done, the client waits forever for an answer that does not exist,
  and nobody retries.

### N9. Resident controls

These exist because the machine belongs to the resident, not the operator.
A node that ignores its owner gets uninstalled.

- **N9.1 [P1]** The resident MUST be able to stop the node taking new work with one
  action, and MUST be able to reclaim the GPU immediately, which cancels
  running jobs (reported as `CANCELLED`).

  *Why:* the resident wants to game, render, or just have their machine back.
  If that takes more than one click, or waits for a job to finish, they will
  kill the process instead, and then the router learns nothing until the
  lease expires.

- **N9.2 [P1]** The resident MUST be able to set a schedule or an idle-detection
  rule for when the node offers capacity. The node reports `accepting: false`
  outside it.

  *Why:* most people want "share when I am not using it" without thinking
  about it daily. Salad reports its owners share about 22 hours a day on
  this basis.

- **N9.3 [P1]** The resident MUST be able to cap the node's GPU memory, disk
  budget and network bandwidth. Caps reduce what the node reports as
  available; they are not a reason to fail accepted jobs.

  *Why:* a household connection is shared with the household. A node that
  saturates the uplink during a video call gets uninstalled. Caps are
  applied by reporting less, so the router never sends what the cap would
  block.

- **N9.4 [P1]** The resident MUST be able to see, locally, what is running, what
  has run, and what was earned, without contacting the router.

  *Why:* trust. Someone letting strangers' code run on their machine will
  want to see what it did, and they should not need the operator's website
  to be up to find out.

### N10. Security

- **N10.1 [P1]** Job payloads, datasets and outputs MUST be encrypted in transit
  and at rest on the node's disk.

  *Why:* in transit, because residential networks are not trusted. At rest,
  because a customer's data on a stranger's disk must be unreadable if the
  disk is lost, sold, or browsed.

- **N10.2 [P1]** Job code MUST run in the sandbox of N4.4 with no access to the
  host filesystem outside its working directory, no access to other jobs,
  and no privileged operations.

  *Why:* this is N4.4 stated from the security side. The job is the untrusted
  party. Everything it can reach is attack surface.

- **N10.3 [P1]** The node credential (N1.5) MUST not be readable by job code.

  *Why:* a job that steals the credential can impersonate the node forever:
  take jobs, return garbage, and get the real node banned.

- **N10.4 [P1]** The node MUST accept jobs only from the router it was enrolled
  with, verified by the router's certificate.

  *Why:* the node is the one connecting out, so a DNS hijack or a malicious
  WiFi network could point it at a fake router that hands it malicious jobs.
  Certificate pinning stops that.

- **N10.5 [P1]** The node MUST NOT accept a job whose declared data sensitivity
  exceeds what the node is enrolled for. The sensitivity levels are a
  router-side definition.

  *Why:* some data is legally not allowed on an unvetted machine. The node
  enforces the floor so a router bug cannot leak regulated data to a laptop
  in someone's kitchen.

### N11. Observability

- **N11.1 [P0]** The node MUST log, locally and with timestamps: every poll
  outcome, job acceptance, refusal, start, completion, failure, model load,
  eviction, checkpoint, and resident action.

  *Why:* when a job goes wrong on a machine you do not own and cannot log
  into, the local log is the only evidence. Timestamps let it be lined up
  against the router's log.

- **N11.2 [P1]** The node MUST report in each poll a small set of counters since
  the last poll: jobs accepted, refused, succeeded, failed, bytes uploaded
  and downloaded.

  *Why:* the operator needs fleet-wide health without reading ten thousand
  local logs. Counters in the poll cost a few bytes and give the router a
  live picture.

- **N11.3 [P0]** Logs MUST NOT contain job inputs, outputs, or dataset contents.

  *Why:* logs are kept, copied, and shared for debugging. Customer data in
  them becomes customer data everywhere the logs go.

## 5. Non-functional requirements

- **P1 [P1]** Poll overhead MUST stay under 1% of the node's upstream bandwidth at
  the default interval.

  *Why:* the poll runs forever, including when the node is doing nothing.
  Its cost must be invisible to the household.

- **P2 [P1]** From a poll response containing an `INFER` job for an already
  loaded model, the node SHOULD begin execution within 100 ms.

  *Why:* the poll interval already adds up to 2 seconds of latency. The node
  must not add more on top for a job it is ready for.

- **P3 [P1]** Loading a base model already on local disk SHOULD complete within
  60 s for models up to 20 GB.

  *Why:* a bound the router can plan around. If loads are unbounded, the
  router cannot decide whether to wait for this node or send the job
  elsewhere.

- **P4 [P1]** The node MUST survive loss of the router for at least one hour
  without losing a running job or its checkpoints.

  *Why:* the router will go down. An hour is long enough to cover a bad
  deploy and a rollback. Jobs in flight should not become casualties of the
  operator's outage.

- **P5 [P1]** The node MUST run on Windows (via a Linux environment such as WSL2)
  and Linux. macOS is out of scope for v1.

  *Why:* gaming PCs run Windows, and gaming PCs are where the GPUs are. The
  Linux environment is for the sandbox and the ML tooling. Apple GPUs are a
  different programming model and a small share of the market.

- **P6 [P1]** Idle CPU and memory footprint of the agent itself SHOULD be small
  enough that the resident does not notice it; a target is under 2% CPU and
  under 500 MB RAM while polling with no job.

  *Why:* an agent the resident notices is an agent the resident uninstalls.

## 6. Out of scope for v1

- Multi-node or distributed training of any kind. *Residential uplinks
  cannot carry gradient exchange between houses.*
- Jobs needing more GPU memory than one card. *Every job lives on one card
  in one house.*
- Full-parameter fine-tuning. *Does not fit on consumer hardware (N7.2).*
- The node deciding which job to take. *Selection is the router's; a node
  that picks defeats balancing.*
- Payment calculation. *The node reports what it did; pricing is a ledger
  problem.*
- Verification that a node computed honestly. *Redundant execution and
  result comparison are a router-side policy for later.*

## 7. Open decisions for the design document

| Id | Priority | Decision | Options | What hangs on it |
|---|---|---|---|---|
| O1 | P0 | Concurrency per node | one job at a time; several with per-job memory accounting | how `usableBytes` and `busy` are computed |
| O2 | P1 | Model eviction policy | LRU; router-directed only; largest-first | how often a job waits for a model load |
| O3 | P1 | Sandbox technology | Docker in WSL2; Podman; a VM per job | startup time per job, strength of isolation |
| O4 | P1 | Where benchmark `throughputScore` comes from | fixed suite at enrolment; periodic re-run | how accurate the router's finish-time estimate is |

## 8. Acceptance scenarios

The design is done when a test can show each of these on real hardware. The
prototype must pass the P0 ones on loopback. Each scenario exercises one
failure path; together they cover the rules above.

1. **[P0]** Node starts, polls, receives an `INFER` job for a model in its
   declared list, runs it, reports the result, releases job memory, and
   `usableBytes` on the next poll is back to the pre-job value. A job naming
   a model the node did not declare is never handed to it. (Model fetch is
   P1.) *Proves N1, N2, N3.3, N4.2, N6, N8.1.*
2. **[P0]** Router sends a job larger than `usableBytes`; node refuses with
   `REFUSED_NO_FIT` and nothing else changes. *Proves N3.4.*
3. **[P0]** Node is killed mid `INFER` job; on restart it polls fresh; router
   requeues the job elsewhere after the lease expires. *Proves N2.8, N4.3,
   and the router's lease.*
4. **[P1]** `TRAIN` job runs past two checkpoint intervals, node is killed, a
   second node receives the job with the checkpoint reference and completes
   it; the final adapter hash is reported. *Proves N7.3, N7.4, N7.5.*
5. **[P1]** Resident reclaims the GPU during a `TRAIN` job: a checkpoint is
   written, the job is reported `CANCELLED`, the next poll says
   `accepting: false`. *Proves N9.1, N7.3, N2.7.*
6. **[P1]** Router is unreachable for 30 minutes during an `INFER` job: the job
   completes, the result is delivered on reconnect if the lease has not
   expired. *Proves N1.4, N8.2, P4.*
7. **[P1]** An adapter whose declared base does not match the loaded base is
   rejected with `MODEL_UNAVAILABLE`, never applied. *Proves N5.5.*
8. **[P1]** Job code attempts to read outside its working directory and is
   blocked; the attempt appears in the local log. *Proves N4.4, N10.2,
   N11.1.*
