# server/my_env_environment.py
import math
from uuid import uuid4
from collections import deque
from openenv.core.env_server.interfaces import Environment
from openenv.core.env_server.types import State

try:
    from ..models import CacheAction, CacheObservation, MESIState, CacheBlock
except (ImportError, ModuleNotFoundError):
    from models import CacheAction, CacheObservation, MESIState, CacheBlock

# --- CONSTANTS ---
MAX_STEPS = 50
CACHE_WAYS = 8
HISTORY_SIZE = 16 # Paper says: 2 * Associativity (K)

# --- WORKLOAD GENERATORS (The 3 Tasks) ---
# We generate 100 memory accesses based on the CAP Benchmarks from the paper.

def generate_fast_trace():
    """Task 1 (Easy): Stencil Pattern. High spatial locality, very low thrashing."""
    trace = []
    # 1. Warm up the cache with 6 repeating, predictable addresses (No evictions needed yet)
    for i in range(MAX_STEPS - 10):
        trace.append({"tag": f"0x{i%6:04X}", "core_req": 0, "is_write": False})
        
    # 2. Introduce a few new addresses at the very end to trigger easy evictions
    for i in range(10):
        trace.append({"tag": f"0x10{i:02X}", "core_req": 0, "is_write": False})
        
    return trace
def generate_lu_trace():
    """Task 2 (Medium): Matrix Decomposition. High sharing, moderate reuse."""
    # A mix of private data and heavily shared pivot rows.
    trace = []
    for i in range(MAX_STEPS):
        tag = f"0x{i%15:04X}" if i % 3 != 0 else "0xPIVOT" # The shared block
        trace.append({"tag": tag, "core_req": i%16, "is_write": i%4 == 0})
    return trace

def generate_is_trace():
    """Task 3 (Hard): Bucket Sort. Irregular, bursty, massive coherence traffic."""
    # The paper notes this is the hardest. Random jumps, frequent writes to shared buckets.
    import random
    rng = random.Random(42) # Deterministic seed
    return [{"tag": f"0x{rng.randint(0, 20):04X}", "core_req": rng.randint(0, 15), "is_write": rng.random() > 0.7} for _ in range(MAX_STEPS)]

TASKS = {
    "Task_1_Easy": generate_fast_trace(),
    "Task_2_Medium": generate_lu_trace(),
    "Task_3_Hard": generate_is_trace()
}

# --- THE GRADER (Strict 0.01 to 0.99 clamp) ---
def grade_task(history, task_name) -> float:
    if not history or len(history) <= 1: return 0.01
    
    actual_steps = len(history) - 1
    final_obs = history[-1]
    
    # Calculate Cache Hit Rate
    total_misses = final_obs.total_misses
    hit_rate = max(0.0, 1.0 - (total_misses / MAX_STEPS))
    
    # Calculate Coherence Penalty
    stalls = final_obs.coherence_stalls
    stall_penalty = stalls / (MAX_STEPS * 2.0) # Normalize
    
    raw_score = 0.0
    if task_name == "Task_1_Easy":
        # We want to heavily reward the high hit rate we engineered
        raw_score = hit_rate + 0.1 # Small bump for the Easy task
        # No harsh coherence penalty for Task 1
    elif task_name == "Task_2_Medium":
        raw_score = hit_rate - (stall_penalty * 0.5) # Balance hits and traffic
    else: # Task_3_Hard
        raw_score = hit_rate - stall_penalty # Heavy penalty for coherence stalls

    return round(float(max(0.01, min(0.99, raw_score))), 3)

# --- THE ENVIRONMENT ---
class MyEnvironment(Environment):
    SUPPORTS_CONCURRENT_SESSIONS = False

    def __init__(self):
        self._state = State(episode_id=str(uuid4()), step_count=0)
        self.history = []
        self.current_task = "Task_1_Easy"
        self.trace = []
        self.cache_set = [] # List of CacheBlock dicts
        self.eviction_history = deque(maxlen=HISTORY_SIZE) # The RL Table from the paper
        self.stats = {"misses": 0, "stalls": 0}
        
        # We process the trace until we hit a Cache Miss that requires an eviction.
        # This stores the "pending" request that the agent must make room for.
        self.pending_request = None 
        self.candidate_victims = []

    def _create_block(self, tag: str, state: str, sharers: int) -> dict:
        return {"tag": tag, "state": state, "sharer_count": sharers, "recency_rank": 0, "is_dirty": state == MESIState.MODIFIED}

    def _update_recency(self, accessed_tag: str):
        """LRU Stack Update"""
        for block in self.cache_set:
            if block["tag"] == accessed_tag:
                block["recency_rank"] = 0
            else:
                block["recency_rank"] += 1
        self.cache_set.sort(key=lambda x: x["recency_rank"])

    def _simulate_to_next_miss(self) -> str:
        """Processes hits automatically. Stops and returns when an eviction is needed."""
        info = "Nominal"
        while self._state.step_count < MAX_STEPS:
            req = self.trace[self._state.step_count]
            tag = req["tag"]
            is_write = req["is_write"]
            
            # Check for Cache Hit
            hit_block = next((b for b in self.cache_set if b["tag"] == tag), None)
            
            if hit_block:
                self._update_recency(tag)
                # MESI State Transitions on Hit
                if is_write:
                    if hit_block["state"] == MESIState.SHARED:
                        self.stats["stalls"] += hit_block["sharer_count"] # Invalidate others!
                        info = f"Write Hit on Shared {tag}. Invalidation spike!"
                    hit_block["state"] = MESIState.MODIFIED
                    hit_block["is_dirty"] = True
                self._state.step_count += 1
            else:
                # CACHE MISS! 
                self.stats["misses"] += 1
                
                # Check RL Eviction History for Penalty (The Core RL Mechanic)
                if tag in self.eviction_history:
                    info = f"Premature Eviction Penalty! {tag} was needed again."
                    
                # If cache is not full, just insert it (Compulsory Miss)
                if len(self.cache_set) < CACHE_WAYS:
                    new_state = MESIState.MODIFIED if is_write else MESIState.EXCLUSIVE
                    self.cache_set.append(self._create_block(tag, new_state, req["core_req"]))
                    self._update_recency(tag)
                    self._state.step_count += 1
                else:
                    # CACHE IS FULL. We must ask the Agent for an eviction.
                    self.pending_request = req
                    # Propose the 2 Least Recently Used blocks as candidates
                    self.candidate_victims = self.cache_set[-2:] 
                    return info # Pause simulation, wait for Agent action
                    
        return "Episode Complete"

    def reset(self, task_name="Task_1_Easy") -> CacheObservation:
        self._state = State(episode_id=str(uuid4()), step_count=0)
        self.current_task = task_name if task_name in TASKS else "Task_1_Easy"
        self.trace = TASKS[self.current_task]
        
        self.history = []
        self.cache_set = []
        self.eviction_history.clear()
        self.stats = {"misses": 0, "stalls": 0}
        self.pending_request = None
        
        info = self._simulate_to_next_miss()
        
        obs = self._build_obs(info, reward=0.0, done=(self._state.step_count >= MAX_STEPS))
        self.history.append(obs)
        return obs

    def _build_obs(self, info: str, reward: float, done: bool) -> CacheObservation:
        req_tag = self.pending_request["tag"] if self.pending_request else ""
        return CacheObservation(
            time_step=self._state.step_count,
            incoming_tag=req_tag,
            cache_set=[CacheBlock(**b) for b in self.cache_set],
            candidate_victims=[CacheBlock(**b) for b in self.candidate_victims],
            last_action_status=info,
            total_misses=self.stats["misses"],
            coherence_stalls=self.stats["stalls"],
            reward=reward, done=done, metadata={"info": info}
        )

    def step(self, action: CacheAction) -> CacheObservation:
        reward_val = 0.0
        done = False
        info = action.reasoning
        
        if self.pending_request and len(self.cache_set) == CACHE_WAYS:
            # 1. Execute the Agent's Eviction Choice
            victim_idx = action.victim_choice
            # Map the 0/1 choice back to the actual block in the cache_set
            victim_block = self.candidate_victims[victim_idx]
            
            # Penalties for evicting bad blocks (The Coherence Rule)
            if victim_block["state"] == MESIState.MODIFIED:
                self.stats["stalls"] += 2 # Write-back stall
                reward_val -= 0.5
            elif victim_block["state"] == MESIState.SHARED and victim_block["sharer_count"] > 8:
                # Evicting a highly shared block is terrible!
                self.stats["stalls"] += victim_block["sharer_count"]
                reward_val -= 1.0
            else:
                reward_val += 0.5 # Good, safe eviction
                
            # Add to Eviction History Table (The RL Memory)
            self.eviction_history.append(victim_block["tag"])
            
            # Remove victim and Insert new block
            self.cache_set.remove(victim_block)
            req = self.pending_request
            new_state = MESIState.MODIFIED if req["is_write"] else MESIState.EXCLUSIVE
            self.cache_set.append(self._create_block(req["tag"], new_state, req["core_req"]))
            self._update_recency(req["tag"])
            
            self.pending_request = None
            self._state.step_count += 1
            
        # 2. Fast-forward the physics to the next required decision
        sim_info = self._simulate_to_next_miss()
        if "Premature Eviction" in sim_info:
            reward_val -= 1.0 # Heavy RL penalty for bad past decision!
            
        if self._state.step_count >= MAX_STEPS:
            done = True
            
        obs = self._build_obs(sim_info, reward_val, done)
        self.history.append(obs)
        return obs

    @property
    def state(self) -> State:
        return self._state