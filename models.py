# models.py
from openenv.core.env_server.types import Action, Observation
from pydantic import Field
from typing import List, Optional
from enum import Enum

class MESIState(str, Enum):
    MODIFIED = "M"    # Data is dirty and only in this cache
    EXCLUSIVE = "E"   # Data is clean and only in this cache
    SHARED = "S"      # Data is clean and exists in other core caches
    INVALID = "I"     # Data is not valid

class CacheBlock(Action): # Inheriting to allow granular metadata if needed
    tag: str = Field(..., description="The memory address identifier.")
    state: MESIState = Field(..., description="The MESI coherence state.")
    sharer_count: int = Field(..., description="Number of other CPU cores currently sharing this block.")
    recency_rank: int = Field(..., description="Recency position: 0 (Most Recently Used) to 7 (Least Recently Used).")
    is_dirty: bool = Field(..., description="True if the block has been modified and needs a write-back.")

class CacheAction(Action):
    """The agent acts as the Cache Controller using a 'Next-Attempt' logic."""
    # Instead of picking 1 of 8 blocks, the environment suggests the 2 most likely 
    # candidates from a standard LRU policy. The agent picks the final victim.
    victim_choice: int = Field(
        ..., 
        description="Pick index 0 or 1 from the candidate_victims list to evict.",
        ge=0, le=1
    )
    reasoning: str = Field(..., description="Brief technical justification for the eviction.")

class CacheObservation(Observation):
    """The telemetry provided to the agent at every cache miss."""
    time_step: int = Field(default=0, description="Current CPU clock cycle/step.")
    incoming_tag: str = Field(default="", description="The memory tag requesting entry to the cache.")
    
    # The current state of the 8-way associative set
    cache_set: List[CacheBlock] = Field(
        default_factory=list, 
        description="The 8 blocks currently occupying the cache ways."
    )
    
    # Heuristic suggestions (Next-Attempt Approach from paper)
    candidate_victims: List[CacheBlock] = Field(
        default_factory=list, 
        description="The two blocks suggested for eviction by the baseline LRU/LFU policy."
    )
    
    # System Telemetry
    last_action_status: str = Field(default="Nominal", description="Result of previous eviction (e.g., 'Hit' or 'Write-back Spike').")
    total_misses: int = Field(default=0, description="Cumulative cache misses in this episode.")
    coherence_stalls: int = Field(default=0, description="Cumulative CPU cycles lost to coherence invalidations.")