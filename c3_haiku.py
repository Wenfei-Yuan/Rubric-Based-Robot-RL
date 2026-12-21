"""Replay only the five C3 prompts and images, using a Claude Pro CLI login."""
import base64
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

SOURCE = Path(__file__).resolve().parent / "outputs" / "c3_500"
DEST = SOURCE / "haiku"
MODEL = "claude-haiku-5-5"


def request(t):
    original = json.loads((SOURCE / f"score{t}.json").read_text(encoding="utf8"))
    images = [f"frame{i:03}.png" for i in range(t-60, t+1, 20)]
    assert original["images"] == images
    content = []
    for name in images:
        data = base64.b64encode((SOURCE / name).read_bytes()).decode("ascii")
        content.append(dict(type="image", source=dict(type="base64", media_type="image/png", data=data)))
    content.append(dict(type="text", text=original["prompt"]))
    return dict(type="user", message=dict(role="user", content=content))


def main(cli):
    env = {k: v for k, v in os.environ.items()
           if not k.upper().startswith(("ANTHROPIC_", "CLAUDE_CODE_", "CLAUDE_CONFIG_"))}
    with tempfile.TemporaryDirectory() as cwd:
        def run(args, payload=""):
            return subprocess.run([cli, *args], cwd=cwd, env=env, input=payload, encoding="utf8",
                                  capture_output=True, timeout=150)
        auth = json.loads(run(["auth", "status"]).stdout)
        print({k:auth.get(k) for k in ("loggedIn", "authMethod", "apiProvider", "subscriptionType")})
        if not (auth.get("loggedIn") and auth.get("authMethod") == "claude.ai"
                and auth.get("apiProvider") == "firstParty" and auth.get("subscriptionType") == "pro"):
            sys.exit("Claude Pro subscription login required. No requests sent.")
        DEST.mkdir(exist_ok=True)
        rows = []
        for t in range(100, 501, 100):
            path = DEST / f"score{t}.json"
            if not path.exists():
                body = json.dumps(request(t)) + "\n"
                start = time.monotonic()
                p = run(["-p", "--model", MODEL, "--safe-mode", "--strict-mcp-config",
                         "--tools", "", "--no-session-persistence", "--effort", "low",
                         "--input-format", "stream-json", "--output-format", "stream-json",
                         "--verbose"], body)
                seconds = time.monotonic() - start
                if not p.stdout.strip():
                    sys.exit(p.stderr[:350] or "Empty CLI response")
                events = [json.loads(line) for line in p.stdout.splitlines() if line.strip()]
                results = [e for e in events if e.get("type") == "result"]
                if not results:
                    sys.exit(p.stderr[:350] or "No result in Claude event stream")
                result = results[-1]
                if p.returncode or result.get("is_error"):
                    sys.exit(str(result.get("result", "Claude CLI failed"))[:350])
                if not any(m.startswith(MODEL) for m in result["modelUsage"]):
                    sys.exit("Unexpected model: " + str(list(result["modelUsage"])))
                score, = json.loads(result["result"])
                assert type(score) in (int, float) and 0 <= score <= 1
                row = dict(step=t, seconds=seconds, score=score, raw=result["result"],
                           usage=result["usage"], models=result["modelUsage"],
                           api_equivalent_usd=result.get("total_cost_usd"))
                path.write_text(json.dumps(row, indent=2), encoding="utf8")
            row = json.loads(path.read_text(encoding="utf8"))
            rows.append(row)
            print(t, row["score"], row["seconds"], row["api_equivalent_usd"], flush=True)
        summary = dict(model=MODEL, effort="low", scores=[r["score"] for r in rows],
                       seconds=sum(r["seconds"] for r in rows),
                       api_equivalent_usd=sum(r["api_equivalent_usd"] for r in rows))
        (DEST / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf8")
        print(summary)


if __name__ == "__main__":
    main(sys.argv[1])
