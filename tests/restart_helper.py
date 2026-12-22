"""Process 1 of the restart test: start a flagged run, then die without closing anything.

Usage: python tests/restart_helper.py DB CHECKPOINTS
Prints "<run_id> <status>". Uses the scripted fake model, not Ollama.
"""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_pipeline import CLEAN
from test_resume import flagged_llm

from auditlens.agent.checkpoint import open_checkpointer
from auditlens.pipeline import Pipeline

db, checkpoints = sys.argv[1:3]
saver = open_checkpointer(checkpoints)
result = Pipeline(flagged_llm(), db, checkpointer=saver).run(CLEAN)
print(result.run_id, result.status, flush=True)
os._exit(0)  # no close, no cleanup: like a killed process or a crash
