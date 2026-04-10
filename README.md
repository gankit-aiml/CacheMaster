---
title: CacheMaster-Env
emoji: 💻
colorFrom: blue
colorTo: purple
sdk: docker
app_port: 7860
pinned: false
tags:
  - openenv
  - reinforcement-learning
  - cache
---

# CacheMaster-Env (OpenEnv)

### High-Performance Multicore CPU Cache Orchestration Benchmark

## Overview

**CacheMaster-Env** is a high-fidelity simulator designed to evaluate the capability of AI agents to manage low-level hardware resources. Specifically, it models the **Cache Replacement Policy** in a 16-core processor using the **MESI Coherence Protocol**.

In modern high-performance computing (HPC), standard heuristics like LRU (Least Recently Used) fail to account for data sharing between cores. CacheMaster-Env challenges Reinforcement Learning agents to minimize cache misses and coherence stalls by making "Hardware-Aware" eviction decisions.

## The Reinforcement Learning Challenge

Cache management is a classic **Temporal Credit Assignment** problem:

- **Action:** Choosing a cache block to evict to make room for new data.
- **Penalty (Delayed):** A "Cache Miss" only occurs dozens or hundreds of cycles later when that evicted data is requested again.
- **Complexity:** In multicore systems, evicting a "Shared" block causes a global coherence spike, stalling all 16 cores.

Agents must learn to balance **Recency** vs. **Sharing Set Density** to maximize Instructions Per Cycle (IPC) and minimize energy consumption.

## Environment Mechanics

- **Architecture:** 16-Core L2 Cache, 8-way set-associative.
- **Coherence Model:** Full MESI (Modified, Exclusive, Shared, Invalid) state machine.
- **Action Space:** "Next-Attempt" logic. The environment suggests the two most likely candidates from a baseline heuristic; the agent must select the final victim.
- **State Telemetry:** Granular block-level metadata including `sharer_count`, `mesi_state`, and `recency_rank`.

## Benchmark Task Tiers

| Task | Scenario | RL Difficulty |
| :--- | :--- | :--- |
| **Task_1_Easy** | Predictable Stencil Trace | Baseline tool-calling validation. High spatial locality. |
| **Task_2_Medium** | Shared Matrix Operations | Requires managing high-sharing "Pivot" blocks vs. private data. |
| **Task_3_Hard** | Irregular Bucket Sort | High-entropy, bursty access patterns that punish greedy agents. |

## Baseline Performance (LLM Validation)

Evaluated using the mandatory `inference.py` script (Regex-compliant) with a 32B parameter frontier model:

- **Task_1_Easy:** 0.780 (Survives basic capacity pressure)
- **Task_2_Medium:** 0.300 (Fails to protect shared coherence states)
- **Task_3_Hard:** 0.120 (Overwhelmed by irregular memory reuse distance)

**Result:** The significant performance gap between Easy and Hard tasks confirms that this environment is a rigorous testbed for Deep Reinforcement Learning optimization beyond the capabilities of zero-shot LLMs.

## Installation & Usage

1. `pip install -r requirements.txt`
2. `openenv validate .`
3. `python inference.py`
