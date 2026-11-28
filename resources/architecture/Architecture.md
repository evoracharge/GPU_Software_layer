# Distributed GPU Balancing

High-level design of the target system, and the prototype that stands in for it.

## 1. Problem

GPU capacity today sits in a small number of data centres. A household GPU
spends most of its life idle. The idea is to put a GPU in the household,
powered and owned by the resident, let the resident use it when they want,
and sell the idle share to an operator who runs inference jobs on it.

Three facts shape everything below:

- The operator does not control the hardware. A node can slow down, drop
  out, or come back at any time, and nobody can be asked to restart it.
- The scarce resource on a GPU is memory, not compute. A job fits on a card
  or it does not, so routing is a memory-placement problem first.
- The home uplink is slow and asymmetric. Moving a large model or a training
  shard to a house is expensive; moving a small inference request is cheap.

The third fact rules out distributed training as the first workload. The
design targets inference and batch jobs that can run on one card.

## 2. Terms

| Term | Meaning in this document |
|---|---|
| **Node** | One household machine with one GPU, running the operator's agent |
| **Operator** | The company that submits jobs and pays for idle capacity |
| **Client** | Any caller that submits a job; in practice the operator's own services |
| **Load balancer** | The operator-side service that picks a node for each job |
| **Free memory** | GPU memory not held by any job, measured against the card's total |
| **Watermark** | A fraction of total memory a node keeps free; below it, the node refuses new jobs |
| **Heartbeat** | A periodic message from a node to the load balancer carrying its current free memory and availability |
| **Job** | One unit of work with a known memory footprint and a bounded lifetime |

## 3. Target architecture

### 3.1 Components

```mermaid
flowchart LR
    classDef op fill:#ece7fd,stroke:#6b4ee6,color:#2a1d5e
    classDef home fill:#e4f3ea,stroke:#1a7f44,color:#0f3d22

    subgraph Operator["Operator side (data centre)"]
        C1[Client A]:::op
        C2[Client B]:::op
        LB[Load balancer]:::op
        REG[(Node registry)]:::op
        Q[Overflow queue]:::op
    end

    subgraph Homes["Household side"]
        N1[Node agent<br/>house 1]:::home
        N2[Node agent<br/>house 2]:::home
        N3[Node agent<br/>house N]:::home
    end

    C1 --> LB
    C2 --> LB
    LB <--> REG
    LB --> Q
    N1 -.heartbeat.-> LB
    N2 -.heartbeat.-> LB
    N3 -.heartbeat.-> LB
    LB -->|job| N1
    LB -->|job| N2
    LB -->|job| N3
```

**Client.** Submits a job to the load balancer and waits for a result or a
rejection. Knows nothing about nodes. Retries on rejection with backoff.

**Load balancer.** The only operator component that talks to nodes. Three
responsibilities, kept in three parts:

- *Node registry.* The current view of every node: last heartbeat time,
  reported free memory, declared capacity, and whether the resident has
  marked the GPU as in use. A node whose heartbeat is older than a bounded
  age is removed from the eligible set without waiting on it.
- *In-flight accounting.* Jobs dispatched but not yet acknowledged, per
  node, with their declared memory footprint. The balancer subtracts this
  from each node's last reported free memory before choosing. This is what
  stops stale heartbeats from herding every job onto the node that happened
  to report the most free memory.
- *Routing policy.* Given the adjusted free memory per node, picks one.
  Policies are swappable behind one interface so they can be compared on
  the same offered load. Candidates: greedy most-free, least-outstanding,
  power-of-two-choices, random as a control.

**Overflow queue.** Where a job waits when every node is below its watermark.
Bounded; a job that cannot be placed within its deadline is rejected back to
the client. Household capacity cannot be scaled up on demand, so this is a
real state and not an error.

**Node agent.** Runs on the household machine. Holds job payloads in GPU
memory, executes them, releases memory when they complete. Sends a heartbeat
every few seconds. Refuses any job that would push free memory below the
watermark. Exposes a local control the resident can use to reclaim the card.

### 3.2 Push or pull

The diagram above is push: the balancer chooses and sends. The alternative is
pull: nodes ask the balancer for work when they have room.

Pull is the better fit for the real system. Only the node knows its own free
memory at this instant, and a household router does not accept inbound
connections without the resident configuring it. With pull, the node makes
one outbound connection and the balancer never needs to reach into a home
network.

Push is kept for the prototype because it is simpler to build and the
routing problem is the same: the balancer still has to choose from stale
information. The pull variant changes who opens the connection, not how the
choice is made.

### 3.3 The information the balancer routes on

Every routing decision uses free memory that is already old. A heartbeat is
sent every T seconds; a decision taken just before the next heartbeat uses
information up to T seconds stale. During that window the balancer has
dispatched other jobs to the same node that the heartbeat does not know
about.

Three mechanisms keep this from going wrong, in increasing order of cost:

1. **Watermark on the node.** The node refuses when it is actually full,
   regardless of what the balancer believed. This is the floor: a wrong
   decision costs one rejected request, not a crashed node.
2. **In-flight subtraction on the balancer.** Expected free = last reported
   free minus the footprint of everything dispatched since. Cheap, and
   corrects most of the staleness.
3. **Power-of-two-choices.** Pick two nodes at random, send to the one with
   more adjusted free memory. Removes the herding that greedy policies
   produce when many balancer instances share the same stale view.

### 3.4 Lifecycle of memory

A job holds memory from acceptance until completion. The node releases it
when the job finishes or when the job's lifetime expires, whichever comes
first. Without the expiry, a client that crashes mid-job would leak that
memory on the node forever.

The balancer learns of the release through the next heartbeat. Its in-flight
accounting also drops the job on acknowledgement.

### 3.5 What is out of scope for the first version

- **Trust.** The operator cannot verify that a node ran the job honestly.
  Redundant execution and result comparison belong to a later version.
- **Payment.** Metering what a node contributed is a ledger problem,
  separate from placement.
- **Training.** Needs gradient exchange across nodes; the household uplink
  makes it impractical. Inference and single-card batch jobs only.
- **Multiple balancer instances.** One balancer is a single point of
  failure. The registry would need to be shared or replicated before a
  second balancer can run; power-of-two-choices is chosen partly because it
  degrades well under that split.

## 4. Prototype

Five JVM processes on one machine, communicating over loopback HTTP. Each
process is one component from section 3, scaled down so the routing behaviour
can be observed on a laptop.

### 4.1 Mapping to the target

| Target component | Prototype process | Heap | Port | What it does today |
|---|---|---|---|---|
| Client | `client-1`, `client-2` | 32 MB | 8081, 8082 | Up, no traffic yet; browser portal stands in |
| Load balancer | `lb-1` | 64 MB | 8083 | Routes `/submit` to the node with most free heap; serves the portal |
| Node agent | `node-1`, `node-2` | 128 MB | 8084, 8085 | Stores payloads in a map; refuses below the watermark |

**GPU memory becomes JVM heap.** Each node runs with `-Xms128m -Xmx128m` so
the heap never resizes, and `-XX:+UseSerialGC` so the free-memory reading is
predictable. Free memory is measured as

```
maxMemory() - (totalMemory() - freeMemory())
```

which is headroom against the ceiling rather than free space in the committed
heap. Measured ceiling on a 128 MB node is 123.75 MB (the collector reserves a
survivor space), and baseline live set is about 9 MB.

**Jobs become byte arrays.** A job has a size and nothing else. Storing it
means holding the array in a `ConcurrentHashMap`. The watermark is 15 percent
of max heap.

**Heartbeats are not built yet.** The balancer reads each node's `/health`
live on every submit. This means it always routes on current information, so
herding does not occur. It is the deliberate baseline: when the heartbeat
registry and in-flight accounting from section 3.3 land, the same portal will
show the difference without any change to the nodes.

### 4.2 Processes and routes

One build, one `Main`, `--role` selects the part. Every listener binds
`127.0.0.1` only.

```mermaid
flowchart LR
    classDef op fill:#ece7fd,stroke:#6b4ee6,color:#2a1d5e
    classDef home fill:#e4f3ea,stroke:#1a7f44,color:#0f3d22
    classDef ui fill:#fef3c7,stroke:#d97706,color:#78350f

    B[Browser<br/>/ui]:::ui
    C1[client-1 :8081]:::op
    C2[client-2 :8082]:::op
    LB[lb-1 :8083]:::op
    N1[node-1 :8084]:::home
    N2[node-2 :8085]:::home

    B -->|POST /submit| LB
    B -->|GET /cluster, 1/s| LB
    C1 -.not wired.-> LB
    C2 -.not wired.-> LB
    LB -->|GET /health| N1
    LB -->|GET /health| N2
    LB -->|POST /store| N1
    LB -->|POST /store| N2
```

Routes every process serves:

| Route | Returns |
|---|---|
| `GET /` | Identity and the list of routes this process registered |
| `GET /ping` | `pong from <id>` |
| `GET /health` | JSON: id, role, port, pid, uptime, heap max/used/free |

Routes only the load balancer serves:

| Route | Does |
|---|---|
| `GET /ui` | The browser portal |
| `GET /cluster` | `/health` of every peer, as one JSON array |
| `POST /submit?bytes=N` | Picks a node, POSTs N random bytes to its `/store`, relays the result |
| `POST /reset` | `DELETE /store` on every node |

Routes only a node serves:

| Route | Does |
|---|---|
| `POST /store` | Stores the body under `X-Job-Id`; 200 accepted, 503 below watermark |
| `GET /store` | Store occupancy and heap reading |
| `DELETE /store` | Clears the store and requests a collection so the heap reading drops |

### 4.3 Request path

```mermaid
sequenceDiagram
    participant Br as Browser
    participant LB as lb-1
    participant N1 as node-1
    participant N2 as node-2

    Br->>LB: POST /submit?bytes=4194304
    LB->>N1: GET /health
    N1-->>LB: heapFreeBytes=92 MB
    LB->>N2: GET /health
    N2-->>LB: heapFreeBytes=97 MB
    Note over LB: node-2 has more free heap
    LB->>N2: POST /store (4 MB body, X-Job-Id)
    alt free - 4 MB >= 15% of max
        N2-->>LB: 200 accepted
    else would cross the watermark
        N2-->>LB: 503 refused
    end
    LB-->>Br: same status, {routedTo, node: {...}}
```

### 4.4 Code layout

Nineteen classes, about 1,500 lines, in `src/com/dgb/`.

| Group | Classes | Role |
|---|---|---|
| Process | `Main`, `ServerOptions`, `Role`, `Peer` | Parse the command line, bind the listener, register routes by role |
| Node | `NodeEndpoints`, `PayloadStore`, `InMemoryPayloadStore`, `StoreStat` | The `/store` routes and the store behind them |
| Balancer | `LoadBalancerEndpoints`, `PortalPage` | Routing, cluster view, the portal HTML |
| Memory | `HeapGauge`, `RuntimeHeapGauge`, `HeapSnapshot` | The free-memory reading and its seam for tests |
| Plumbing | `Http`, `JsonObject`, `FlatJson` | Response writing, dependency-free JSON out and in |
| Errors | `InvalidOptionsException`, `UnknownRoleException`, `PeerUnreachableException` | Typed, coded failures |

Two seams are deliberate. `PayloadStore` is an interface so the placeholder
map can be replaced by a real store without touching the node's routes.
`HeapGauge` is an interface so a test can supply a fake reading instead of
driving a real heap to the watermark.

### 4.5 Operating it

```
./build.sh       compile to out/
./start-all.sh   start all five, wait until each answers /health
./status.sh      one line per process with live health
./stop-all.sh    SIGTERM each, SIGKILL anything that will not exit
```

Topology lives in `cluster.sh` as one array; `start-all.sh` derives the
`--peers` list from it so there is one source of truth. Logs are per process
in `logs/`, pid files in `run/`.

The portal is at `http://127.0.0.1:8083/ui` on the machine running the
cluster. Each Send button fires a real `POST /submit`; the dot on the diagram
follows the route the balancer actually chose and the node flashes with the
status it actually returned.

### 4.6 Gap between prototype and target

| Target | Prototype today | Owner |
|---|---|---|
| Heartbeat registry with staleness expiry | Live `/health` read per request | Ankur |
| In-flight accounting | None | Ankur |
| Swappable routing policies | Greedy most-free only | Ankur |
| Overflow queue and retry on 503 | 503 returned to caller as is | Ankur |
| Client traffic generator | Browser portal stands in | Friend |
| Payload store with release or TTL | Map that grows until the watermark | Friend |
| Measurement: p50/p99, rejections, imbalance per policy | Portal log and bars only | Ankur |
| Pull-based dispatch | Push | Later |
| Trust, payment, multi-balancer | Not started | Later |

The split follows the seam in the code: the friend's work is the two
interfaces (`PayloadStore` on the node, a `JobGenerator` on the client) with
no sockets involved; everything that opens a connection or makes a routing
decision stays on the balancer side.
