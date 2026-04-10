# inference.py
import os
import sys
import subprocess

# --- SELF-HEALING: Install openai if missing ---
try:
    from openai import OpenAI
except ImportError:
    print("[DEBUG] Installing openai...", file=sys.stderr)
    subprocess.check_call([sys.executable, "-m", "pip", "install", "openai", "--quiet"])
    from openai import OpenAI

# --- PATH FIX: Ensure local imports work ---
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import json
from typing import List, Optional
from models import CacheAction as Action, CacheObservation
from server.my_env_environment import MyEnvironment, TASKS, grade_task

# ==========================================
# MANDATORY VARIABLES
# ==========================================
API_BASE_URL = os.getenv("API_BASE_URL", "https://api.groq.com/openai/v1")
MODEL_NAME = os.getenv("MODEL_NAME", "llama-3.1-8b-instant") # Groq supported model
HF_TOKEN = os.getenv("HF_TOKEN")

BENCHMARK = "CacheMaster-Env"
MAX_STEPS = 50
TEMPERATURE = 0.2
SUCCESS_SCORE_THRESHOLD = 0.1

# ==========================================
# MANDATORY LOGGING FUNCTIONS
# ==========================================
def log_start(task: str, env: str, model: str) -> None:
    print(f"[START] task={task} env={env} model={model}", flush=True)

def log_step(step: int, action: str, reward: float, done: bool, error: Optional[str]) -> None:
    error_val = error if error else "null"
    done_val = str(done).lower()
    print(f"[STEP] step={step} action={action} reward={reward:.2f} done={done_val} error={error_val}", flush=True)

def log_end(success: bool, steps: int, score: float, rewards: List[float]) -> None:
    rewards_str = ",".join(f"{r:.2f}" for r in rewards)
    print(f"[END] success={str(success).lower()} steps={steps} score={score:.3f} rewards={rewards_str}", flush=True)

# ==========================================
# AGENT LOGIC
# ==========================================
def heuristic_fallback(obs_dict: dict) -> Action:
    """A smart baseline cache controller."""
    candidates = obs_dict.get("candidate_victims", [])
    if not candidates or len(candidates) < 2:
        return Action(victim_choice=0, reasoning="Fallback: Evicting default LRU victim.")
    
    # Heuristic Rule: Never evict highly shared blocks if possible!
    # If candidate 0 has more sharers than candidate 1, evict candidate 1.
    c0_sharers = candidates[0].get("sharer_count", 0)
    c1_sharers = candidates[1].get("sharer_count", 0)
    
    if c0_sharers > c1_sharers:
        return Action(victim_choice=1, reasoning="Fallback: Protecting shared block.")
    
    return Action(victim_choice=0, reasoning="Fallback: Evicting oldest block.")

def get_action_from_llm(client: OpenAI, obs_dict: dict) -> Action:
    prompt = (
        f"Cache State: {json.dumps(obs_dict)}. "
        "Goal: Choose the best cache block to evict from 'candidate_victims'. "
        "Rule 1: Avoid evicting blocks with high 'sharer_count' (state S) to prevent coherence stalls. "
        "Rule 2: Prefer evicting blocks in state E (Exclusive) or I (Invalid). "
        "Respond ONLY by calling the execute_action tool with victim_choice (0 or 1)."
    )
    
    tools = [{"type": "function", "function": {"name": "execute_action", "parameters": Action.model_json_schema()}}]

    try:
        if not HF_TOKEN:
            raise ValueError("No API token provided.")
            
        response = client.chat.completions.create(
            model=MODEL_NAME, 
            messages=[{"role": "user", "content": prompt}],
            tools=tools, 
            tool_choice="auto", 
            temperature=TEMPERATURE
        )
        if response.choices and response.choices[0].message.tool_calls:
            args = json.loads(response.choices[0].message.tool_calls[0].function.arguments)
            return Action(**args)
            
    except Exception as exc:
        print(f"[DEBUG API ERROR] {exc}", file=sys.stderr, flush=True)
        
    return heuristic_fallback(obs_dict)

def action_to_str(action: Action) -> str:
    """Formats the action for the mandatory [STEP] log."""
    # Ensure no newlines in the reasoning string to avoid breaking the regex bot
    clean_reason = action.reasoning.replace('\n', ' ').replace('\r', '')
    return f"evict(index={action.victim_choice}, reason='{clean_reason}')"

# ==========================================
# EPISODE EXECUTION
# ==========================================
def run_task(client: OpenAI, env: MyEnvironment, task_name: str):
    rewards: List[float] = []
    steps_taken = 0
    score = 0.0
    success = False

    log_start(task=task_name, env=BENCHMARK, model=MODEL_NAME)

    try:
        state = env.reset(task_name)
        
        # We only loop until the simulation says it is done.
        # Remember: the environment "fast-forwards" through hits, so we only 
        # take an action when there is an actual capacity miss!
        while not state.done:
            steps_taken += 1
            
            action = get_action_from_llm(client, state.model_dump())
            action_string = action_to_str(action)
            
            state = env.step(action)
            
            reward_val = state.reward or 0.0
            done = state.done or False
            info = state.metadata.get("info", "Nominal") if state.metadata else "Nominal"
            
            error_msg = None
            if "Penalty" in info or "Spike" in info:
                error_msg = info
                
            rewards.append(reward_val)
            
            log_step(step=steps_taken, action=action_string, reward=reward_val, done=done, error=error_msg)
            
        score = grade_task(env.history, task_name)
        success = score >= SUCCESS_SCORE_THRESHOLD

    finally:
        log_end(success=success, steps=steps_taken, score=score, rewards=rewards)

def main() -> None:
    # Initialize the client. The actual connection is handled safely inside the loop.
    client = OpenAI(base_url=API_BASE_URL, api_key=HF_TOKEN or "dummy_key")
    env = MyEnvironment()
    
    for task_name in TASKS.keys():
        run_task(client, env, task_name)

if __name__ == "__main__":
    main()