# server/app.py
import sys
from fastapi import HTTPException
from pydantic import BaseModel

# Try to import the official Meta SDK
try:
    from openenv.core.env_server.http_server import create_app
except ImportError as e:
    raise ImportError("openenv-core is required. Please install it.") from e

# --- DOUBLE-TRY IMPORT BLOCK (Fixes Docker vs Local paths) ---
try:
    # Relative imports (Works when run as a module)
    from ..models import CacheAction, CacheObservation
    from .my_env_environment import MyEnvironment, TASKS, grade_task
except (ImportError, ValueError, ModuleNotFoundError):
    # Absolute imports (Works inside Docker container)
    from models import CacheAction, CacheObservation
    from server.my_env_environment import MyEnvironment, TASKS, grade_task

# Import inference script safely for the /baseline endpoint
try:
    import inference
except ImportError:
    inference = None

# ==========================================
# CREATE THE OFFICIAL OPENENV APP
# ==========================================
app = create_app(
    MyEnvironment,
    CacheAction,
    CacheObservation,
    env_name="CacheMaster-Env",
    max_concurrent_envs=1, 
)

# ==========================================
# INJECT HACKATHON-MANDATED ENDPOINTS
# ==========================================

@app.get("/")
def home():
    """Provides a friendly message if someone loads the Space in a browser."""
    return {
        "message": "CacheMaster-Env API is Live!",
        "benchmark": "IEEE Multicore Cache Replacement (RL)",
        "status": "Ready for OpenEnv Evaluation"
    }

@app.get("/health")
def health():
    """Validator Requirement: Must return healthy status."""
    return {"status": "healthy"}

@app.get("/metadata")
def metadata():
    """Validator Requirement: Must return name and description."""
    return {
        "name": "CacheMaster-Env",
        "description": "IEEE Cache Replacement Policy RL Benchmark"
    }

@app.get("/schema")
def get_openenv_schema():
    """Validator Requirement: Returns action, observation, and state schemas."""
    return {
        "action": CacheAction.model_json_schema(),
        "observation": CacheObservation.model_json_schema(),
        "state": {"type": "object", "properties": {"episode_id": {"type": "string"}}}
    }

@app.get("/tasks")
def get_tasks():
    """Hackathon Requirement: Returns list of tasks and the action schema."""
    return {
        "tasks": list(TASKS.keys()),
        "action_schema": CacheAction.model_json_schema()
    }

@app.get("/grader")
def get_grader():
    """Hackathon Requirement: Returns current grader score."""
    # Grab the active environment from the server's env_manager
    env_instance = app.state.env_manager.get_env("default") 
    if not env_instance or not hasattr(env_instance, "history") or not env_instance.history:
        return {"score": 0.01}
    
    score = grade_task(env_instance.history, env_instance.current_task)
    return {"score": score}

@app.post("/baseline")
def run_baseline():
    """Hackathon Requirement: Trigger inference script."""
    if inference is None:
        raise HTTPException(status_code=500, detail="inference.py not found.")
    try:
        # Trigger the main logic of the inference script
        inference.main()
        return {"status": "Baseline script executed successfully. Check container STDOUT for logs."}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# ==========================================
# SERVER STARTUP
# ==========================================
def main(host: str = "0.0.0.0", port: int = 7860):
    import uvicorn
    uvicorn.run(app, host=host, port=port)

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()
    main(port=args.port)