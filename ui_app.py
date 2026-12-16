from __future__ import annotations

import os
import math
import threading
import tkinter as tk
from pathlib import Path
from tkinter import messagebox


PROJECT_ROOT = Path(__file__).resolve().parent

LOCAL_HINT = (
    "Hi, I am SpeechAgent. Ask me to transcribe audio, recognize emotion, "
    "compare speakers, detect overlap, or generate a spoken summary."
)


class SpeechAgentDesktop:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("SpeechAgent")
        self.root.geometry("900x680")
        self.root.minsize(760, 560)
        self.root.configure(bg="#f7f7f8")

        self.shell = None
        self.worker = None
        self.status_text = tk.StringVar(value="Ready")

        self._build_layout()
        self.add_assistant_message(LOCAL_HINT)

    def _build_layout(self):
        self.root.grid_rowconfigure(1, weight=1)
        self.root.grid_columnconfigure(0, weight=1)

        header = tk.Frame(self.root, bg="#ffffff", height=72)
        header.grid(row=0, column=0, sticky="ew")
        header.grid_columnconfigure(0, weight=1)
        header.grid_propagate(False)

        title_area = tk.Frame(header, bg="#ffffff")
        title_area.grid(row=0, column=0, sticky="w", padx=24, pady=12)
        tk.Label(
            title_area,
            text="SpeechAgent",
            bg="#ffffff",
            fg="#111827",
            font=("Segoe UI", 18, "bold"),
        ).pack(anchor="w")
        tk.Label(
            title_area,
            text="Lightweight multi-function speech AI",
            bg="#ffffff",
            fg="#6b7280",
            font=("Segoe UI", 10),
        ).pack(anchor="w")

        status = tk.Label(
            header,
            textvariable=self.status_text,
            bg="#ffffff",
            fg="#6b7280",
            font=("Segoe UI", 10),
        )
        status.grid(row=0, column=1, sticky="e", padx=24)

        body = tk.Frame(self.root, bg="#f7f7f8")
        body.grid(row=1, column=0, sticky="nsew")
        body.grid_rowconfigure(0, weight=1)
        body.grid_columnconfigure(0, weight=1)

        self.canvas = tk.Canvas(body, bg="#f7f7f8", highlightthickness=0)
        self.canvas.grid(row=0, column=0, sticky="nsew", padx=(0, 0))

        scrollbar = tk.Scrollbar(body, orient="vertical", command=self.canvas.yview)
        scrollbar.grid(row=0, column=1, sticky="ns")
        self.canvas.configure(yscrollcommand=scrollbar.set)
        self.root.bind_all("<MouseWheel>", self._on_mousewheel)
        self.root.bind_all("<Button-4>", self._on_mousewheel)
        self.root.bind_all("<Button-5>", self._on_mousewheel)

        self.message_frame = tk.Frame(self.canvas, bg="#f7f7f8")
        self.message_window = self.canvas.create_window((0, 0), window=self.message_frame, anchor="nw")
        self.message_frame.bind("<Configure>", self._on_message_configure)
        self.canvas.bind("<Configure>", self._on_canvas_configure)

        input_shell = tk.Frame(self.root, bg="#f7f7f8")
        input_shell.grid(row=2, column=0, sticky="ew", padx=24, pady=(12, 20))
        input_shell.grid_columnconfigure(0, weight=1)

        input_card = tk.Frame(input_shell, bg="#ffffff", highlightthickness=1, highlightbackground="#d1d5db")
        input_card.grid(row=0, column=0, sticky="ew")
        input_card.grid_columnconfigure(0, weight=1)

        self.input_box = tk.Text(
            input_card,
            height=3,
            wrap="word",
            bg="#ffffff",
            fg="#111827",
            relief="flat",
            bd=0,
            font=("Segoe UI", 11),
            insertbackground="#111827",
        )
        self.input_box.grid(row=0, column=0, sticky="ew", padx=(14, 8), pady=10)
        self.input_box.bind("<Control-Return>", lambda _event: self.send_message())

        send_button = tk.Button(
            input_card,
            text="Send",
            command=self.send_message,
            bg="#111827",
            fg="#ffffff",
            activebackground="#374151",
            activeforeground="#ffffff",
            relief="flat",
            bd=0,
            padx=18,
            pady=9,
            font=("Segoe UI", 10, "bold"),
            cursor="hand2",
        )
        send_button.grid(row=0, column=1, sticky="e", padx=(0, 10), pady=10)

        tk.Label(
            input_shell,
            text="Press Ctrl+Enter to send. Local speech tools are called when the agent selects them.",
            bg="#f7f7f8",
            fg="#9ca3af",
            font=("Segoe UI", 9),
        ).grid(row=1, column=0, sticky="w", pady=(6, 0))

    def _on_message_configure(self, _event):
        self.canvas.configure(scrollregion=self.canvas.bbox("all"))

    def _on_canvas_configure(self, event):
        self.canvas.itemconfigure(self.message_window, width=event.width)

    def _on_mousewheel(self, event):
        if event.widget == self.input_box:
            return
        if getattr(event, "num", None) == 4:
            direction = -1
        elif getattr(event, "num", None) == 5:
            direction = 1
        else:
            direction = int(-1 * (event.delta / 120))
        self.canvas.yview_scroll(direction, "units")

    def _scroll_to_bottom(self):
        self.canvas.update_idletasks()
        self.canvas.yview_moveto(1.0)

    def _bubble(self, role: str, text: str, align: str, bg: str, fg: str, width_ratio: float):
        row = tk.Frame(self.message_frame, bg="#f7f7f8")
        row.pack(fill="x", padx=28, pady=8)

        bubble = tk.Frame(row, bg=bg)
        bubble.pack(anchor=align)

        max_width = max(360, int(self.root.winfo_width() * width_ratio))
        tk.Label(
            bubble,
            text=role,
            bg=bg,
            fg="#6b7280" if role == "SpeechAgent" else "#e5e7eb",
            font=("Segoe UI", 8, "bold"),
            anchor="w",
        ).pack(fill="x", padx=16, pady=(10, 0))
        text_width = max(46, min(90, int(max_width / 9)))
        text_height = max(1, min(24, sum(max(1, math.ceil(len(line) / text_width)) for line in text.splitlines() or [""])))
        message = tk.Text(
            bubble,
            height=text_height,
            width=text_width,
            wrap="word",
            bg=bg,
            fg=fg,
            font=("Segoe UI", 11),
            relief="flat",
            bd=0,
            padx=0,
            pady=0,
            cursor="xterm",
            highlightthickness=0,
            selectbackground="#bfdbfe",
            selectforeground="#111827",
        )
        message.insert("1.0", text.strip())
        message.configure(state="disabled")
        message.pack(fill="x", padx=16, pady=(3, 12))
        self.root.after_idle(self._scroll_to_bottom)

    def add_user_message(self, text: str):
        self._bubble("You", text, "e", "#111827", "#ffffff", 0.62)

    def add_assistant_message(self, text: str):
        self._bubble("SpeechAgent", text, "w", "#ffffff", "#111827", 0.72)

    def add_system_message(self, text: str):
        self._bubble("System", text, "w", "#eef2ff", "#1f2937", 0.72)

    def set_prompt(self, prompt: str):
        self.input_box.delete("1.0", tk.END)
        self.input_box.insert("1.0", prompt)
        self.input_box.focus_set()

    def set_busy(self, text: str):
        self.status_text.set(text)
        self.root.config(cursor="watch")

    def set_ready(self):
        self.status_text.set("Ready")
        self.root.config(cursor="")

    def _run_in_thread(self, target):
        if self.worker and self.worker.is_alive():
            messagebox.showinfo("SpeechAgent", "SpeechAgent is still responding.")
            return
        self.worker = threading.Thread(target=target, daemon=True)
        self.worker.start()

    def _get_shell(self):
        if self.shell is None:
            api_key = os.getenv("SPEECHAGENT_API_KEY")
            if not api_key:
                raise RuntimeError(
                    "SPEECHAGENT_API_KEY is not set. Please set it before using chat mode."
                )

            from shell import SpeechAgentShell

            self.shell = SpeechAgentShell(
                config_path=os.getenv("SPEECHAGENT_CONFIG", "config/config.json"),
                api_key=api_key,
                base_url=os.getenv("SPEECHAGENT_BASE_URL", "https://api.deepseek.com"),
            )
        return self.shell

    def send_message(self):
        query = self.input_box.get("1.0", tk.END).strip()
        if not query:
            return

        self.input_box.delete("1.0", tk.END)
        self.add_user_message(query)

        def work():
            self.root.after(0, lambda: self.set_busy("Thinking..."))
            try:
                shell = self._get_shell()
                run = shell.ask(query)
                response = self._format_response(shell, run)
                self.root.after(0, lambda: self.add_assistant_message(response))
            except Exception as exc:
                self.root.after(0, lambda: self.add_system_message(str(exc)))
            finally:
                self.root.after(0, self.set_ready)

        self._run_in_thread(work)

    def _format_response(self, shell, run) -> str:
        response = run.response.strip()
        response = response.replace("<FUNCTION>", "").replace("<ARGS>", "").replace("<RETURN>", "")
        replacements = {
            "manual_review": "review required",
            "Do not infer": "Keep the result conservative",
        }
        for source, target in replacements.items():
            response = response.replace(source, target)
        return response.strip()


def main():
    root = tk.Tk()
    SpeechAgentDesktop(root)
    root.mainloop()


if __name__ == "__main__":
    main()
