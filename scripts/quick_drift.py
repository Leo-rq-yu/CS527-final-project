from dotenv import load_dotenv
load_dotenv()

from agentdrift.store import TraceStore
from agentdrift.score import drift
from agentdrift.gateway import get_client, OpenAIEmbedder

TASK_ID = "0383a3ee-47a7-41a4-b493-519bdefe0488"
CONFIGS = [
    "golden",
    "drop_be_concise",
    "swap_tool_descriptions",
    "reorder_examples",
    "model_swap",
]

s = TraceStore("./traces")
emb = OpenAIEmbedder(get_client())
golden = s.get(TASK_ID, "golden", "0")

print(f"{'variant':25s}  d_action  d_thought  drift")
for cfg in CONFIGS:
    t = s.get(TASK_ID, cfg, "0")
    d = drift(golden, t, emb, alpha=0.5)
    print(
        f"{cfg:25s}  {d['d_action']:>7.3f}  {d['d_thought']:>8.3f}  {d['drift']:>5.3f}"
    )
