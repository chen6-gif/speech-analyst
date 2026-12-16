from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field

os.environ.setdefault("MODELSCOPE_LOG_LEVEL", "40")
logging.getLogger("modelscope").setLevel(logging.ERROR)

from main import SpeechAgent


DEFAULT_QUICK_PROMPTS = [
    "Please introduce yourself as a multi-function speech analysis agent.",
    "Transcribe demo_data/sample/meeting_segment.wav.",
    "Recognize the speech emotion in demo_data/sample/meeting_segment.wav.",
    "Analyze the target speaker in demo_data/sample/meeting_segment.wav using demo_data/sample/target_speaker_ref.wav.",
]


@dataclass
class ShellRun:
    query: str
    response: str
    rounds: int
    model_time: float
    local_tool_time: float
    total_time: float
    tool_calls: list[dict] = field(default_factory=list)


class SpeechAgentShell:
    def __init__(self, config_path: str, api_key: str, base_url: str):
        self.config_path = config_path
        self.api_key = api_key
        self.base_url = base_url
        self.agent = SpeechAgent(
            config_path=config_path,
            api_key=api_key,
            base_url=base_url,
        )

    def reset(self):
        self.agent.reset()

    def ask(self, query: str, max_rounds: int | None = None) -> ShellRun:
        result = self.agent.run(query, max_rounds=max_rounds)
        return ShellRun(
            query=query,
            response=result["response"],
            rounds=result["rounds"],
            model_time=result["model_time"],
            local_tool_time=result["local_tool_time"],
            total_time=result["total_time"],
            tool_calls=result.get("tool_calls", []),
        )

    def render_banner(self) -> str:
        return "\n".join(
            [
                "=" * 72,
                "SpeechAgent Shell",
                "Lightweight multi-function speech analysis interface",
                "=" * 72,
            ]
        )

    def render_help(self) -> str:
        return "\n".join(
            [
                "Commands:",
                "  /help   show this help",
                "  /tools  list supported tools",
                "  /demo   show quick example prompts",
                "  /reset  clear conversation context",
                "  /exit   quit the shell",
            ]
        )

    def render_tools(self) -> str:
        tool_names = [
            item.get("function", {}).get("name", "")
            for item in self.agent.tool_schemas
        ]
        lines = ["Available tools:"]
        lines.extend(f"  - {name}" for name in tool_names if name)
        return "\n".join(lines)

    def render_quick_prompts(self) -> str:
        lines = ["Sample prompts:"]
        lines.extend(f"  - {prompt}" for prompt in DEFAULT_QUICK_PROMPTS)
        return "\n".join(lines)

    def format_result(self, run: ShellRun) -> str:
        lines = [
            "=" * 72,
            "SpeechAgent Response",
            "-" * 72,
            run.response.strip(),
            "",
            f"Rounds: {run.rounds}",
            f"Model time: {run.model_time:.2f}s",
            f"Tool time: {run.local_tool_time:.2f}s",
            f"Total time: {run.total_time:.2f}s",
        ]

        if run.tool_calls:
            tool_names = ", ".join(call.get("name", "unknown") for call in run.tool_calls)
            lines.extend(["", f"Tools used: {tool_names}"])

        return "\n".join(lines)


def build_default_shell() -> SpeechAgentShell:
    api_key = os.getenv("SPEECHAGENT_API_KEY")
    if not api_key:
        raise ValueError("Please set SPEECHAGENT_API_KEY before running the shell.")

    return SpeechAgentShell(
        config_path=os.getenv("SPEECHAGENT_CONFIG", "config/config.json"),
        api_key=api_key,
        base_url=os.getenv("SPEECHAGENT_BASE_URL", "https://api.deepseek.com"),
    )


def run_interactive_shell():
    shell = build_default_shell()
    print(shell.render_banner())
    print(shell.render_help())
    print()

    while True:
        try:
            question = input("You> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye.")
            break

        if not question:
            continue

        command = question.lower()
        if command in {"exit", "quit", "q", "/exit"}:
            print("Bye.")
            break
        if command in {"/help", "help", "?"}:
            print(shell.render_help())
            continue
        if command == "/tools":
            print(shell.render_tools())
            continue
        if command == "/demo":
            print(shell.render_quick_prompts())
            continue
        if command == "/reset":
            shell.reset()
            print("Conversation context cleared.")
            continue

        run = shell.ask(question)
        print(shell.format_result(run))
        print()
