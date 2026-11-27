"""The deployed subject-prior request outside the frozen submission/model.py: the user message of _call_prior, and the
Claude Code CLI and API transports with the settings and acceptance rules of src/prior_eval_extra.py."""
import json, os, re, subprocess, sys, urllib.request

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "submission"))
import model as M  # noqa: E402

ASK = "\n\nReply with only one number from 0 to 100: the percentage of this benchmark's items this system answers correctly."
_DROP = ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_BASE_URL", "CLAUDE_CODE_USE_BEDROCK", "CLAUDE_CODE_USE_VERTEX",
         "CLAUDE_CODE_USE_FOUNDRY", "ANTHROPIC_BEDROCK_BASE_URL", "ANTHROPIC_VERTEX_BASE_URL", "AWS_BEARER_TOKEN_BEDROCK", "MAX_THINKING_TOKENS")
_CLI_ENV = dict({k: v for k, v in os.environ.items() if k not in _DROP}, CLAUDE_CODE_MAX_OUTPUT_TOKENS="2048",
                CLAUDE_CODE_EFFORT_LEVEL="low", CLAUDE_CODE_MAX_RETRIES="0")


def prior_user(desc, texts):
    body = "\n\n".join("<item>\n" + t[:600] + "\n</item>" for t in texts)
    return ((M._ANCHOR_TXT + "\n\nNow the benchmark to estimate:\n\n") if M.USE_ANCHORS else "") + body + "\n\n" + desc + ASK


def parse_pct(text):
    nums = re.findall(r"\d+(?:\.\d+)?", text or "")
    return min(100.0, max(0.0, float(nums[-1]))) / 100.0 if nums else None


def ask_cli(user, model):
    r = subprocess.run(["claude", "-p", "--safe-mode", "--no-session-persistence", "--model", model, "--system-prompt", M.PRIOR_PROMPT,
                        "--tools", "", "--effort", "low", "--output-format", "json"],
                       input=user, capture_output=True, text=True, timeout=300, cwd="/tmp", env=_CLI_ENV)
    d = json.loads(r.stdout) if r.stdout.strip().startswith("{") else {}
    # the CLI may add a small side call, so the requested model must be among those served, not the only one
    if r.returncode != 0 or d.get("is_error") or d.get("stop_reason") != "end_turn" or model not in d.get("modelUsage", {}):
        return None
    return parse_pct(d.get("result"))


def ask_api(user, model):
    req = urllib.request.Request("https://api.anthropic.com/v1/messages",
        data=json.dumps({"model": model, "max_tokens": 2048, "output_config": {"effort": "low"}, "system": M.PRIOR_PROMPT,
                         "messages": [{"role": "user", "content": user}]}).encode(),
        headers={"x-api-key": os.environ["ANTHROPIC_API_KEY"], "anthropic-version": "2023-06-01", "content-type": "application/json"})
    out = json.load(M._urlopen_retry(req, 120))
    return parse_pct("".join(b.get("text", "") for b in out.get("content", [])))
