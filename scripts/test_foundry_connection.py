import json
import os
import shutil
import subprocess
import sys
from openai import OpenAI

# Added guard: this script makes a real, billable request, so it is default-deny like the app.
if os.environ.get("AGENT_CANARY_ALLOW_LIVE", "").strip() != "1":
    sys.exit("Refusing to run: this script makes a real, billable Foundry request. Set AGENT_CANARY_ALLOW_LIVE=1 to proceed.")

ENDPOINT = os.environ["AGENT_CANARY_FOUNDRY_ENDPOINT"]
DEPLOYMENT = "agent-canary-gpt41-mini"

def get_token():
    result = subprocess.run(
        [
            shutil.which("az.cmd"),
            "account",
            "get-access-token",
            "--resource",
            "https://ai.azure.com",
            "--output",
            "json",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(result.stdout)["accessToken"]

client = OpenAI(
    base_url=ENDPOINT,
    api_key=get_token(),
    timeout=30.0,
    max_retries=0,
)

response = client.responses.create(
    model=DEPLOYMENT,
    input="Reply with exactly: Agent Canary connection successful.",
    max_output_tokens=50,
)

print("Model response:", response.output_text)
print("Connection test: SUCCESS")
