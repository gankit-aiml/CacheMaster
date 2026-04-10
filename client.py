# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""CacheMaster Environment Client."""

from typing import Dict, List

from openenv.core import EnvClient
from openenv.core.client_types import StepResult
from openenv.core.env_server.types import State

from .models import CacheAction, CacheObservation, CacheBlock, MESIState


class MyEnv(
    EnvClient[CacheAction, CacheObservation, State]
):
    """
    Client for the CacheMaster Environment.

    This client maintains a persistent WebSocket connection to the environment server,
    enabling efficient multi-step interactions with lower latency.
    Each client instance has its own dedicated environment session on the server.

    Example:
        >>> # Connect to a running server
        >>> with MyEnv(base_url="http://localhost:7860") as client:
        ...     result = client.reset()
        ...     print(result.observation.total_misses)
        ...
        ...     action = CacheAction(victim_choice=0, reasoning="Evict LRU block")
        ...     result = client.step(action)
        ...     print(result.observation.last_action_status)

    Example with Docker:
        >>> # Automatically start container and connect
        >>> client = MyEnv.from_docker_image("test-build:latest")
        >>> try:
        ...     result = client.reset()
        ...     action = CacheAction(victim_choice=1, reasoning="Evict dirty shared block")
        ...     result = client.step(action)
        ... finally:
        ...     client.close()
    """

    def _step_payload(self, action: CacheAction) -> Dict:
        """
        Convert CacheAction to JSON payload for step message.

        Args:
            action: CacheAction instance with victim_choice and reasoning

        Returns:
            Dictionary representation suitable for JSON encoding
        """
        return {
            "victim_choice": action.victim_choice,
            "reasoning": action.reasoning,
        }

    def _parse_result(self, payload: Dict) -> StepResult[CacheObservation]:
        """
        Parse server response into StepResult[CacheObservation].

        Args:
            payload: JSON response data from server

        Returns:
            StepResult with CacheObservation
        """
        obs_data = payload.get("observation", {})

        def parse_block(b: Dict) -> CacheBlock:
            return CacheBlock(
                tag=b.get("tag", ""),
                state=MESIState(b.get("state", "I")),
                sharer_count=b.get("sharer_count", 0),
                recency_rank=b.get("recency_rank", 0),
                is_dirty=b.get("is_dirty", False),
            )

        observation = CacheObservation(
            time_step=obs_data.get("time_step", 0),
            incoming_tag=obs_data.get("incoming_tag", ""),
            cache_set=[parse_block(b) for b in obs_data.get("cache_set", [])],
            candidate_victims=[parse_block(b) for b in obs_data.get("candidate_victims", [])],
            last_action_status=obs_data.get("last_action_status", "Nominal"),
            total_misses=obs_data.get("total_misses", 0),
            coherence_stalls=obs_data.get("coherence_stalls", 0),
        )

        return StepResult(
            observation=observation,
            reward=payload.get("reward"),
            done=payload.get("done", False),
        )

    def _parse_state(self, payload: Dict) -> State:
        """
        Parse server response into State object.

        Args:
            payload: JSON response from state request

        Returns:
            State object with episode_id and step_count
        """
        return State(
            episode_id=payload.get("episode_id"),
            step_count=payload.get("step_count", 0),
        )
