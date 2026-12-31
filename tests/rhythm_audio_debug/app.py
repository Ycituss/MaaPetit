"""Debug UI for the rhythm challenge: a recording, the chart library and the audio detector.

Run from the repository root; every argument is optional:

    uv run python -m tests.rhythm_audio_debug

With no arguments the video area is a large "点击选择录屏" button. Loading a recording
extracts a 48 kHz mono WAV (from the recording, or a same-name .m4a next to it) and a
960-wide @30 fps proxy into ``<video_stem>_rhythm_debug/``, runs the offline detector,
and aligns the chart library (``charts.json``) to it.

Command-line parameters (all optional; see ``main``):

    --video PATH    load this recording at startup
    --audio PATH    use this audio instead (WAV as is, other formats through ffmpeg)
    --charts PATH   chart library (default: resource/audio/rhythm/charts.json, then a
                    .build/rhythm-charts/charts.json in or above the repository)
    --ffmpeg PATH   explicit ffmpeg executable
    --bar SECONDS   force the detector's bar duration instead of the whoosh spacing
    --start SECONDS seek here after loading
    --check         print the chart match, per-round keys and review list; no window
    --snapshot PNG  load, render the window into PNG and exit (game frame blurred)

Keys: Space play/pause · ←/→ previous/next round · Shift+←/→ ∓/± 0.1 s ·
PageUp/PageDown previous/next recording in the folder · L loop the round ·
N/P next/previous review item · H hit sounds · [/] slower/faster (0.5× to 2×) ·
1/2 speed 1×/0.5× · E edit mode ·
(edit) X/Y/Z set class, U toggle unsure, Delete remove · Ctrl+S save the library.
"""

from __future__ import annotations

import argparse
import bisect
import queue
import sys
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from obsyc.agent import rhythm_audio as ra

from . import charts
from .analysis import Recording, chart_hint, find_charts, load_recording, match_charts
from .player import AudioPlayer
from .timeline import COLORS, DEFAULT_VIEW_ROUNDS, TimelineModel, TimelineView, ViewRound
from .video import FrameSource, blur_frame, fit_frame, to_photo_image

VIDEO_W, VIDEO_H = 960, 540
SIDE_W = 350
BG = "#101014"
PANEL = "#17171f"
FIELD = "#1e1e28"
TEXT = "#d7d7e0"
MUTED = "#8c8ca0"
ACCENT = "#2d4a75"
UNSURE = "#ffa94d"
WARN = "#ffd43b"
FONT = ("Microsoft YaHei UI", 9)
FONT_B = ("Microsoft YaHei UI", 9, "bold")
MONO = ("Consolas", 9)
TITLE = "Obsyc · 节奏挑战调试"
AUTO = "自动识别"
# faster or slower playback plays the same samples at another rate, so the pitch follows
SPEEDS = {"0.5×": 0.5, "0.75×": 0.75, "1×": 1.0, "1.5×": 1.5, "2×": 2.0}
HIT_MODES = ("关", "示范", "示范+按键")
VIDEO_EXTS = (".mp4", ".mkv", ".mov", ".avi", ".webm")
STATUS_MARK = {"ok": "o", "key": "k", "weak": "~", "miss": "x"}
LEGEND = ("谱面：实心=检出 · 浅色=分数弱 · 空心=没检出 · 黄角=检出别的键 · 橙框?=待核对 · "
          "½=半拍 · •=未保存 · 虚线=PLAY 按键目标　检出：黄脚=谱上没有　"
          "证据：红 A · 绿 W · 蓝 D · 灰 whoosh")


def _fmt(t: float) -> str:
    sign = "-" if t < 0 else ""
    t = abs(t)
    return f"{sign}{int(t // 60):02d}:{t % 60:05.2f}"


def _score(x: float) -> str:
    return f"{x:.2f}"[1:] if 0.0 <= x < 1.0 else f"{x:.1f}"


class DebugApp(tk.Tk):
    def __init__(self, video: Path | None, audio: Path | None, ffmpeg: str | None,
                 bar: float | None, start: float | None = None, charts_path: Path | None = None,
                 snapshot: Path | None = None) -> None:
        super().__init__()
        self.title(TITLE)
        self.geometry("1350x970")
        self.minsize(1180, 880)
        if snapshot is not None:
            # invisible but painted: fully transparent (clicks pass through), no taskbar
            # button; an off-screen window would never receive WM_PAINT
            self.geometry("1350x960+0+0")
            self.attributes("-toolwindow", True)
            self.attributes("-alpha", 0.0)
        self.configure(bg=BG)
        self._init_style()
        self.audio_path = audio
        self.ffmpeg = ffmpeg
        self.bar = bar
        self.start_time = start
        self.snapshot = snapshot
        self.recording: Recording | None = None
        self.video_path: Path | None = None   # last recording asked for, loaded or not
        self.library: charts.ChartLibrary | None = None
        self.alignments: list[charts.Alignment] = []
        self.checks: list[charts.RoundCheck] = []
        self.review: list[charts.ReviewItem] = []
        self.selection: tuple[charts.RoundCheck, int] | None = None
        self.frames: FrameSource | None = None
        self.player: AudioPlayer | None = None
        self.playing = False
        self.speed = 1.0
        self.time = 0.0
        self.duration = 0.0
        self._audio_ok = False
        self._clock_t0 = 0.0
        self._clock_start = 0.0
        self._loop: tuple[float, float] | None = None
        self._last_frame_t = -1.0
        self._photo = None
        self._messages: queue.Queue = queue.Queue()
        self._updating_slider = False
        self._load_token = 0
        self._round_key: object = None
        self._tick_gen = 0
        self._flash_job: str | None = None
        self._base_status = "等待加载录屏…"
        self.loading = False

        self._build_ui()
        self._bind_keys()
        self.protocol("WM_DELETE_WINDOW", self._on_close)
        self.after(60, self._poll_messages)
        try:
            path = find_charts(charts_path)
            if path is not None:
                self._set_library(charts.load_library(path))
        except (OSError, ValueError) as exc:
            self._set_status(f"谱库读取失败：{exc}")
        if video:
            self._start_load(video)

    # ------------------------------------------------------------------- style
    def _init_style(self) -> None:
        style = ttk.Style(self)
        style.theme_use("clam")
        style.configure(".", background=BG, foreground=TEXT, fieldbackground=FIELD,
                        bordercolor="#2c2c38", lightcolor=BG, darkcolor=BG, font=FONT)
        style.configure("TFrame", background=BG)
        style.configure("Panel.TFrame", background=PANEL)
        style.configure("TLabel", background=BG, foreground=TEXT)
        style.configure("Muted.TLabel", background=BG, foreground=MUTED)
        style.configure("Panel.TLabel", background=PANEL, foreground=TEXT)
        style.configure("PanelMuted.TLabel", background=PANEL, foreground=MUTED)
        style.configure("Head.TLabel", background=PANEL, foreground="#b9c8ff", font=FONT_B)
        style.configure("TButton", background="#262632", foreground=TEXT, padding=(8, 3),
                        borderwidth=0, focuscolor=BG)
        style.map("TButton", background=[("disabled", "#1b1b22"), ("active", "#34344a")],
                  foreground=[("disabled", "#55556a")])
        style.configure("Accent.TButton", background=ACCENT)
        style.map("Accent.TButton", background=[("active", "#3a5d91")])
        style.configure("TCheckbutton", background=BG, foreground=TEXT, focuscolor=BG,
                        indicatorbackground=FIELD, indicatorforeground=TEXT)
        style.map("TCheckbutton", background=[("active", BG)],
                  indicatorbackground=[("selected", "#3a5d91")])
        style.configure("TCombobox", fieldbackground=FIELD, background="#262632",
                        foreground=TEXT, arrowcolor=TEXT)
        style.map("TCombobox", fieldbackground=[("readonly", FIELD)],
                  foreground=[("readonly", TEXT)], selectbackground=[("readonly", FIELD)],
                  selectforeground=[("readonly", TEXT)])
        style.configure("TSpinbox", fieldbackground=FIELD, foreground=TEXT, arrowcolor=TEXT,
                        background="#262632")
        style.configure("Treeview", background=FIELD, fieldbackground=FIELD, foreground=TEXT,
                        rowheight=20, borderwidth=0)
        style.configure("Treeview.Heading", background="#262632", foreground=MUTED,
                        borderwidth=0, relief="flat")
        style.map("Treeview", background=[("selected", ACCENT)])
        style.configure("Horizontal.TScale", background=BG, troughcolor="#262632")
        style.configure("Horizontal.TProgressbar", background="#5c9ded", troughcolor=FIELD)
        self.option_add("*TCombobox*Listbox.background", FIELD)
        self.option_add("*TCombobox*Listbox.foreground", TEXT)
        self.option_add("*TCombobox*Listbox.selectBackground", ACCENT)
        self.option_add("*TCombobox*Listbox.font", FONT)

    # ---------------------------------------------------------------------- UI
    def _build_ui(self) -> None:
        head = ttk.Frame(self)
        head.pack(fill="x", padx=10, pady=(8, 6))
        self.open_btn = ttk.Button(head, text="打开录屏…", style="Accent.TButton",
                                   command=self._choose_video, takefocus=False)
        self.open_btn.pack(side="left")
        self.prev_btn = ttk.Button(head, text="◀ 上一段", command=lambda: self._step_video(-1),
                                   takefocus=False)
        self.prev_btn.pack(side="left", padx=(6, 0))
        self.next_btn = ttk.Button(head, text="下一段 ▶", command=lambda: self._step_video(1),
                                   takefocus=False)
        self.next_btn.pack(side="left", padx=(6, 0))
        ttk.Button(head, text="打开谱库…", command=self._choose_charts,
                   takefocus=False).pack(side="left", padx=(6, 0))
        self.save_btn = ttk.Button(head, text="保存谱库", command=self._save_charts,
                                   takefocus=False, state="disabled")
        self.save_btn.pack(side="left", padx=(6, 0))
        self.edit_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(head, text="编辑谱面 (E)", variable=self.edit_var, takefocus=False,
                        command=self._on_edit_mode).pack(side="left", padx=(14, 0))
        ttk.Label(head, text="谱面").pack(side="left", padx=(16, 4))
        self.chart_var = tk.StringVar(value=AUTO)
        self.chart_box = ttk.Combobox(head, textvariable=self.chart_var, state="readonly",
                                      width=28, values=[AUTO], takefocus=False)
        self.chart_box.bind("<<ComboboxSelected>>", self._on_chart_choice)
        self.chart_box.pack(side="left")
        self.match_label = ttk.Label(head, text="", style="Muted.TLabel")
        self.match_label.pack(side="left", fill="x", expand=True, padx=(10, 0))

        main = ttk.Frame(self)
        main.pack(fill="x", padx=10)
        self.video_canvas = tk.Canvas(main, width=VIDEO_W, height=VIDEO_H, bg="#000000",
                                      highlightthickness=0)
        self.video_canvas.pack(side="left")
        self.video_canvas.bind("<Button-1>", self._on_video_click)
        side = ttk.Frame(main, style="Panel.TFrame", width=SIDE_W, height=VIDEO_H)
        side.pack(side="left", fill="y", padx=(8, 0))
        side.pack_propagate(False)
        self._build_side(side)

        transport = ttk.Frame(self)
        transport.pack(fill="x", padx=10, pady=(8, 2))
        ttk.Button(transport, text="◀ 上一轮", width=8, takefocus=False,
                   command=lambda: self._step_round(-1)).pack(side="left")
        self.play_btn = ttk.Button(transport, text="▶ 播放", width=8, takefocus=False,
                                   command=self.toggle_play)
        self.play_btn.pack(side="left", padx=4)
        ttk.Button(transport, text="下一轮 ▶", width=8, takefocus=False,
                   command=lambda: self._step_round(1)).pack(side="left")
        self.loop_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(transport, text="循环本轮 (L)", variable=self.loop_var, takefocus=False,
                        command=self._on_loop).pack(side="left", padx=(10, 0))
        self.slider = ttk.Scale(transport, from_=0.0, to=1.0, orient="horizontal",
                                command=self._on_slider, takefocus=False)
        self.slider.pack(side="left", fill="x", expand=True, padx=10)
        self.time_label = ttk.Label(transport, text="00:00.00 / 00:00.00", font=MONO)
        self.time_label.pack(side="left", padx=(0, 10))
        ttk.Label(transport, text="速度 [ ]").pack(side="left")
        self.speed_var = tk.StringVar(value="1×")
        box = ttk.Combobox(transport, textvariable=self.speed_var, values=list(SPEEDS),
                           state="readonly", width=6, takefocus=False)
        box.bind("<<ComboboxSelected>>", lambda _e: self._on_speed())
        box.pack(side="left", padx=(4, 10))
        ttk.Label(transport, text="提示音 (H)").pack(side="left")
        self.hits_var = tk.StringVar(value=HIT_MODES[0])
        box = ttk.Combobox(transport, textvariable=self.hits_var, values=list(HIT_MODES),
                           state="readonly", width=9, takefocus=False)
        box.bind("<<ComboboxSelected>>", lambda _e: self._on_hits())
        box.pack(side="left", padx=(4, 10))
        ttk.Label(transport, text="视野").pack(side="left")
        self.view_var = tk.IntVar(value=DEFAULT_VIEW_ROUNDS)
        spin = ttk.Spinbox(transport, from_=0, to=30, width=4, textvariable=self.view_var,
                           command=self._on_view_rounds)
        spin.bind("<Return>", lambda _e: self._on_view_rounds())
        spin.pack(side="left", padx=(4, 0))
        ttk.Label(transport, text="轮（0=全部）", style="Muted.TLabel").pack(side="left", padx=(2, 0))

        self.timeline = TimelineView(self, on_seek=self._seek_user, on_pick=self._on_pick,
                                     on_edit=self._on_edit)
        self.timeline.pack(fill="x", padx=10, pady=(6, 0))
        ttk.Label(self, text=LEGEND, style="Muted.TLabel").pack(fill="x", padx=12, pady=(2, 4))

        self.status = tk.Label(self, text=self._base_status, anchor="w", fg=TEXT, bg=PANEL,
                               font=MONO, padx=8, pady=3)
        self.status.pack(fill="x", padx=10, pady=(0, 6))
        self.progress = ttk.Progressbar(self, orient="horizontal", mode="determinate")
        self._show_placeholder("点击选择录屏", "MP4 / MKV / MOV · 无音轨时自动用同名 .m4a")

    def _build_side(self, side: ttk.Frame) -> None:
        ttk.Label(side, text="当前回合", style="Head.TLabel").pack(anchor="w", padx=10, pady=(8, 2))
        self.round_text = tk.Text(side, height=13, bg=FIELD, fg=TEXT, font=MONO, relief="flat",
                                  wrap="none", padx=8, pady=6, highlightthickness=0,
                                  insertbackground=TEXT, cursor="arrow", takefocus=0)
        for key, color in COLORS.items():
            if key:
                self.round_text.tag_configure(key, foreground=color)
        self.round_text.tag_configure("muted", foreground=MUTED)
        self.round_text.tag_configure("head", foreground="#b9c8ff")
        self.round_text.tag_configure("warn", foreground=WARN)
        self.round_text.tag_configure("unsure", foreground=UNSURE)
        self.round_text.pack(fill="x", padx=10)
        self.round_text.configure(state="disabled")

        ttk.Label(side, text="选中音符", style="Head.TLabel").pack(anchor="w", padx=10, pady=(10, 2))
        self.note_label = ttk.Label(side, text="点谱面行上的音符", style="PanelMuted.TLabel",
                                    wraplength=SIDE_W - 24, justify="left")
        self.note_label.pack(anchor="w", padx=10)
        buttons = ttk.Frame(side, style="Panel.TFrame")
        buttons.pack(fill="x", padx=10, pady=(4, 0))
        self.note_buttons = [
            ttk.Button(buttons, text="改组 X/Y/Z", command=self._cycle_selected, takefocus=False),
            ttk.Button(buttons, text="待核对 ⇄", command=self._toggle_unsure, takefocus=False),
            ttk.Button(buttons, text="删除", command=self._delete_selected, takefocus=False),
        ]
        for button in self.note_buttons:
            button.pack(side="left", padx=(0, 4))
            button.configure(state="disabled")

        bar = ttk.Frame(side, style="Panel.TFrame")
        bar.pack(fill="x", padx=10, pady=(10, 2))
        ttk.Label(bar, text="待核对清单", style="Head.TLabel").pack(side="left")
        self.review_count = ttk.Label(bar, text="", style="PanelMuted.TLabel")
        self.review_count.pack(side="left", padx=6)
        ttk.Label(bar, text="N/P 上下项", style="PanelMuted.TLabel").pack(side="right")
        self.review_tree = ttk.Treeview(side, columns=("time", "kind", "text"), show="headings",
                                        height=8, selectmode="browse")
        self.review_tree.heading("time", text="时间", anchor="w")
        self.review_tree.heading("kind", text="类型", anchor="w")
        self.review_tree.heading("text", text="说明", anchor="w")
        self.review_tree.column("time", width=62, stretch=False)
        self.review_tree.column("kind", width=46, stretch=False)
        self.review_tree.column("text", width=210, stretch=True)
        for kind, color in (("unsure", UNSURE), ("half", TEXT), ("miss", "#ff8787"),
                            ("key", WARN), ("extra", WARN), ("margin", "#b9c8ff")):
            self.review_tree.tag_configure(kind, foreground=color)
        self.review_tree.pack(fill="both", expand=True, padx=10, pady=(2, 10))
        self.review_tree.bind("<<TreeviewSelect>>", self._on_review_select)

    def _bind_keys(self) -> None:
        self.bind("<KeyPress>", self._on_key)

    # ------------------------------------------------------------- placeholder
    def _show_placeholder(self, title: str, subtitle: str = "") -> None:
        self.video_canvas.delete("all")
        w, h = VIDEO_W, VIDEO_H
        self.video_canvas.create_rectangle(24, 24, w - 24, h - 24, outline="#3c3c50", width=2,
                                           dash=(10, 7))
        self.video_canvas.create_rectangle(w / 2 - 170, h / 2 - 46, w / 2 + 170, h / 2 + 46,
                                           fill="#1c1c26", outline="#55556a")
        self.video_canvas.create_text(w / 2, h / 2 - 16, text=title, fill="#e8e8f0",
                                      font=("Microsoft YaHei UI", 17, "bold"))
        if subtitle:
            self.video_canvas.create_text(w / 2, h / 2 + 20, text=subtitle, fill=MUTED,
                                          font=("Microsoft YaHei UI", 10))
        self.video_canvas.configure(cursor="hand2")

    def _on_video_click(self, _event) -> None:
        if not self.loading and self.recording is None:
            self._choose_video()

    # ------------------------------------------------------------------- status
    def _set_status(self, text: str) -> None:
        self._base_status = text
        if self._flash_job is None:
            self.status.configure(text=text)

    def _flash(self, text: str, ms: int = 5000) -> None:
        if self._flash_job is not None:
            self.after_cancel(self._flash_job)
        self.status.configure(text=text)

        def done() -> None:
            self._flash_job = None
            self.status.configure(text=self._base_status)

        self._flash_job = self.after(ms, done)

    def _update_title(self) -> None:
        name = self.recording.video.name if self.recording else ""
        dirty = " *" if self.library is not None and self.library.dirty else ""
        self.title(f"{TITLE} — {name}{dirty}" if name else TITLE + dirty)
        state = "normal" if self.library is not None and self.library.dirty else "disabled"
        self.save_btn.configure(state=state)

    # ------------------------------------------------------------------ library
    def _set_library(self, lib: charts.ChartLibrary) -> None:
        self.library = lib
        self.chart_box.configure(values=[AUTO] + [c.title for c in lib.charts])
        self.chart_var.set(AUTO)
        self._update_title()

    def _choose_charts(self) -> None:
        if not self._confirm_discard():
            return
        path = filedialog.askopenfilename(title="选择谱库 charts.json",
                                          filetypes=[("Chart library", "*.json"), ("All", "*.*")])
        if not path:
            return
        try:
            lib = charts.load_library(Path(path))
        except (OSError, ValueError, KeyError) as exc:
            messagebox.showerror("谱库读取失败", str(exc))
            return
        self._set_library(lib)
        if self.recording is not None:
            self.recording.library = lib
            self.recording.hint = chart_hint(self.recording.video, lib)
            self._set_alignments(match_charts(self.recording))
        self._flash(f"已读取谱库 {lib.path}（{len(lib.charts)} 张）")

    def _save_charts(self) -> None:
        if self.library is None:
            return
        try:
            backup = charts.save_library(self.library)
        except OSError as exc:
            messagebox.showerror("保存失败", str(exc))
            return
        if self.recording is not None:
            self._recheck_all()
        self._update_title()
        self._flash(f"已保存 {self.library.path}（原文件备份在 {backup.name}）", 8000)

    def _confirm_discard(self) -> bool:
        """True when it is fine to drop the library in memory (saved, or the user agrees)."""
        if self.library is None or not self.library.dirty:
            return True
        answer = messagebox.askyesnocancel("谱面有未保存的修改", f"保存到 {self.library.path}？")
        if answer is None:
            return False
        if answer:
            self._save_charts()
            return not self.library.dirty   # a failed save keeps them, and the window open
        return True

    # --------------------------------------------------------------------- load
    def _choose_video(self) -> None:
        options = {}
        if self.video_path is not None and self.video_path.parent.is_dir():
            options["initialdir"] = str(self.video_path.parent)
        path = filedialog.askopenfilename(
            title="选择录屏",
            filetypes=[("Video", " ".join(f"*{ext}" for ext in VIDEO_EXTS)), ("All", "*.*")],
            **options,
        )
        if path:
            self._load_other(Path(path))

    def _step_video(self, step: int) -> None:
        """Open the previous/next recording in the current one's folder, by file name."""
        if self.loading:
            return
        current = self.video_path
        if current is None:
            self._choose_video()
            return
        try:
            videos = sorted((p for p in current.parent.iterdir()
                             if p.is_file() and p.suffix.lower() in VIDEO_EXTS),
                            key=lambda p: p.name.lower())
        except OSError as exc:
            self._flash(f"读不了录屏所在的文件夹：{exc}")
            return
        names = [p.name.lower() for p in videos]
        here = current.name.lower()
        if here in names:
            j = names.index(here) + step
        else:  # the current file is gone: step from where it would sort
            j = bisect.bisect_left(names, here) + min(step, 0)
        if not 0 <= j < len(videos):
            self._flash("已经是文件夹里的第一段" if step < 0 else "已经是文件夹里的最后一段", 2500)
            return
        self._load_other(videos[j])

    def _load_other(self, path: Path) -> None:
        """Load a recording picked in the UI: --audio, --bar and --start were for the first one."""
        self.audio_path = None
        self.bar = None
        self.start_time = None
        self._start_load(path)

    def _set_load_buttons(self, state: str) -> None:
        for button in (self.open_btn, self.prev_btn, self.next_btn):
            button.configure(state=state)

    def _start_load(self, path: Path) -> None:
        if self.loading:
            return
        self.loading = True
        self._stop_playback()
        if self.player is not None:
            self.player.close()
            self.player = None
        if self.frames is not None:
            self.frames.close()
            self.frames = None
        self._set_load_buttons("disabled")
        self.video_path = path
        # the loop range is a time in the old recording: a new one starts with the loop off
        self.loop_var.set(False)
        self._loop = None
        self.recording = None
        self.alignments, self.checks, self.review, self.selection = [], [], [], None
        self.duration = 0.0
        self.time = 0.0
        self._last_frame_t = -1.0
        self.timeline.set_model(None)
        self._fill_review()
        self._update_note_panel()
        self._write_round_panel([])
        self._show_placeholder("正在加载录屏…", path.name)
        self.slider.configure(to=1.0)
        self.slider.set(0.0)
        self.time_label.configure(text="00:00.00 / 00:00.00")
        self.progress.pack(fill="x", padx=10, pady=(0, 8))
        self.progress["value"] = 0
        self._load_token += 1
        token = self._load_token
        self._set_status(f"加载 {path.name} …")
        library = self.library
        thread = threading.Thread(target=self._load_worker, args=(path, token, library), daemon=True)
        thread.start()

    def _load_worker(self, path: Path, token: int, library: charts.ChartLibrary | None) -> None:
        try:
            rec = load_recording(
                path,
                audio=self.audio_path,
                ffmpeg=self.ffmpeg,
                bar=self.bar,
                library=library,
                progress=lambda stage, frac: self._messages.put(("progress", stage, frac, token)),
            )
            self._messages.put(("loaded", rec, token))
        except Exception as exc:  # pragma: no cover - shown in the UI
            self._messages.put(("error", f"{type(exc).__name__}: {exc}", token))

    def _poll_messages(self) -> None:
        try:
            while True:
                msg = self._messages.get_nowait()
                if msg[-1] != self._load_token:
                    continue
                if msg[0] == "progress":
                    self._set_status(msg[1])
                    self.progress["value"] = msg[2] * 100
                elif msg[0] == "loaded":
                    try:
                        self._on_loaded(msg[1])
                    except Exception as exc:  # pragma: no cover - shown in the UI
                        self._set_status(f"加载失败：{type(exc).__name__}: {exc}")
                        self._load_failed()
                elif msg[0] == "error":
                    self._set_status(f"加载失败：{msg[1]}")
                    self._load_failed()
        except queue.Empty:
            pass
        self.after(60, self._poll_messages)

    def _load_failed(self) -> None:
        self.loading = False
        self._set_load_buttons("normal")
        self.progress.pack_forget()
        self._show_placeholder("加载失败，点击重新选择", "详情见下方状态栏")

    def _on_loaded(self, rec: Recording) -> None:
        self.recording = rec
        if rec.library is not None and rec.library is not self.library:
            self._set_library(rec.library)
        self.video_canvas.delete("all")
        self.video_canvas.configure(cursor="")
        self.frames = FrameSource(rec.proxy)
        self.duration = rec.duration
        if self.frames.duration > 0:
            self.duration = min(self.duration, self.frames.duration)
        self.slider.configure(to=max(1e-3, self.duration))
        self.player = AudioPlayer(rec.samples, ra.SR)
        self.chart_var.set(AUTO)
        self._set_alignments(rec.alignments, keep_view=False)
        an = rec.analysis
        lib = f"谱库 {rec.library.path.name}（{len(rec.library.charts)} 张）" if rec.library else "无谱库"
        self._set_status(
            f"{rec.video.name} · {_fmt(rec.duration)} · 检出 {len(an.notes)} 音 · "
            f"whoosh {len(an.whooshes)} · 3-2-1×{len(an.countdowns)} · {lib} · "
            f"ffmpeg {'有' if rec.ffmpeg else '无'}"
        )
        self.progress.pack_forget()
        self.loading = False
        self._set_load_buttons("normal")
        self._update_title()
        if self.start_time is not None:
            start = self.start_time
        elif self.checks:
            start = self.checks[0].listen - 0.5
        elif an.rounds:
            start = an.rounds[0].listen_start - 0.5
        else:
            start = 0.0
        self.seek(max(0.0, start))
        self.focus_set()
        if self.snapshot is not None:
            self.after(300, self._snapshot_setup)

    # --------------------------------------------------------------- alignment
    def _set_alignments(self, alignments: list[charts.Alignment], keep_view: bool = True) -> None:
        self.alignments = alignments
        self.selection = None
        self._recheck_all(keep_view=keep_view)
        self._update_match_label()

    def _recheck_all(self, keep_view: bool = True) -> None:
        rec = self.recording
        if rec is None:
            return
        self.checks = [rc for al in self.alignments
                       for rc in charts.check_alignment(al, rec.analysis.notes, rec.evidence)]
        if self.selection is not None:
            old, idx = self.selection
            match = [rc for rc in self.checks if rc.alignment is old.alignment and rc.round == old.round]
            self.selection = (match[0], idx) if match and idx < len(match[0].notes) else None
        self._after_checks(keep_view)

    def _after_checks(self, keep_view: bool = True) -> None:
        self.review = charts.review_items(self.checks)
        self._rebuild_model(keep_view)
        self.timeline.set_selection(self.selection)
        self._fill_review()
        self._update_note_panel()
        self._round_key = None
        self._update_round_panel()
        self._update_title()

    def _rebuild_model(self, keep_view: bool = True) -> None:
        rec = self.recording
        if rec is None:
            self.timeline.set_model(None)
            return
        rounds: list[ViewRound] = []
        for al in self.alignments:
            first = True
            for rc in self.checks:
                if rc.alignment is al:
                    rounds.append(ViewRound(rc.listen, rc.bar, rc.label, rc,
                                            al.chart.title if first else ""))
                    first = False
        covered = [(al.start - 0.3, al.end) for al in self.alignments]
        for r in rec.analysis.rounds:
            if not any(a <= r.listen_start < b for a, b in covered):
                rounds.append(ViewRound(r.listen_start, r.bar, f"S{r.song}·R{r.index:02d}"))
        rounds.sort(key=lambda v: v.listen)
        off_chart = {id(d) for rc in self.checks for d in rc.extras}
        model = TimelineModel(rounds, rec.analysis.notes, off_chart, rec.evidence, self.duration)
        self.timeline.time = self.time
        self.timeline.set_model(model, keep_view=keep_view and self.timeline.model is not None)

    def _update_match_label(self) -> None:
        rec = self.recording
        if rec is None:
            self.match_label.configure(text="")
            return
        if rec.library is None:
            text = "没有谱库：用「打开谱库…」选择 charts.json"
        elif not self.alignments:
            text = "没有匹配到谱面，可在左边手动选择"
        else:
            # One chart gets the full line; with several only the number, level,
            # rounds and F1 fit (the round panel names the song).
            many = len(self.alignments) > 1
            parts = []
            for al in self.alignments:
                how = "手动" if al.manual else "识别"
                name = (f"{al.chart.number:02d}·{charts.LEVELS.get(al.chart.level, al.chart.level)}"
                        if many else al.chart.title)
                hits = "" if many else f" · 命中 {al.hits}/{al.expected}"
                parts.append(f"{how} {name} R{al.first + 1:02d}-R{al.stop:02d}{hits} · F1 {al.f1:.2f}")
            text = " ｜ ".join(parts)
            if rec.hint is not None and all(al.chart is not rec.hint for al in self.alignments):
                text += f"　⚠ 文件名是 {rec.hint.title}"
        self.match_label.configure(text=text)

    def _on_chart_choice(self, _event=None) -> None:
        self.focus_set()
        rec = self.recording
        if rec is None or self.library is None:
            return
        value = self.chart_var.get()
        chart = None
        if value != AUTO:
            chart = next((c for c in self.library.charts if c.title == value), None)
        self._set_alignments(match_charts(rec, chart))
        if self.alignments:
            self._seek_user(self.alignments[0].start - 0.5)

    # ------------------------------------------------------------- side panel
    def _write_round_panel(self, segments: list[tuple[str, str | None]]) -> None:
        self.round_text.configure(state="normal")
        self.round_text.delete("1.0", "end")
        for text, tag in segments:
            self.round_text.insert("end", text, tag or ())
        self.round_text.configure(state="disabled")

    def _update_round_panel(self) -> None:
        vr = self.timeline.current_round()
        key = (id(vr.check) if vr and vr.check else id(vr)) if vr else None
        if key == self._round_key:
            return
        self._round_key = key
        if vr is None:
            self._write_round_panel([("（播放头不在任何回合里）", "muted")])
            return
        rc = vr.check
        if rc is None:
            self._write_round_panel([
                (f"{vr.label}（没有对上谱面）\n", "head"),
                (f"LISTEN {vr.listen:.2f}s · 小节 {vr.bar:.3f}s\n", "muted"),
            ] + self._detected_row(vr))
            return
        al = rc.alignment
        rnd = al.chart.rounds[rc.round]
        seg: list[tuple[str, str | None]] = [
            (f"{al.chart.title}", "head"),
            (f"  {rc.label}/{len(al.chart.rounds):02d}\n", None),
            (f"LISTEN {rc.listen:.2f}s · 小节 {rc.bar:.4f}s\n", "muted"),
        ]
        runner = "".join(rc.runner_up.get(c, "") for c in rnd.classes())
        seg.append((f"同键 {rnd.pattern or '-'} · 余量 {rc.margin:.2f}"
                    + (f" · 次选 {runner}" if runner else "") + "\n", "muted"))
        seg += [("谱面 ", "muted"), (charts.row_text(rc, "classes") + "\n", None)]
        seg.append(("按键 ", "muted"))
        seg += self._colored(charts.row_text(rc, "keys"))
        seg.append(("\n", None))
        seg.append(("检出 ", "muted"))
        seg += self._colored(charts.row_text(rc, "detected"))
        seg.append(("\n\n slot cls key   A   W   D  heard\n", "muted"))
        for it in rc.notes:
            det = f"{it.detection.key} {_score(it.detection.score)}" if it.detection else "-"
            seg.append((f" {charts.fmt_slot(it.note.slot):>4} {it.note.cls:^3} ", None))
            seg.append((f"{it.key or '?':^3}", it.key or None))
            seg.append((" " + " ".join(f"{_score(it.scores[k]):>3}" for k in charts.KEYS), None))
            tag = "warn" if it.status in ("key", "miss") else None
            seg.append((f"  {det} {STATUS_MARK[it.status]}", tag))
            if it.note.unsure:
                seg.append((" ?", "unsure"))
            seg.append(("\n", None))
        if rc.extras:
            extras = ", ".join(f"{d.key}@{rc.slot_of(d.t, d.key):.1f}({_score(d.score)})" for d in rc.extras)
            seg.append((f" 谱外检出 {extras}\n", "warn"))
        self._write_round_panel(seg)

    def _detected_row(self, vr: ViewRound) -> list[tuple[str, str | None]]:
        rec = self.recording
        if rec is None:
            return []
        s16 = vr.bar / 16.0
        cells = ["."] * 16
        for d in rec.analysis.notes:
            slot = (d.t - charts.DELTA.get(d.key, 0.0) - vr.listen) / s16 - charts.SLOT_OFFSET
            j = int(round(slot))
            if 0 <= j < 16 and abs(slot - j) <= 0.4:
                cells[j] = d.key
        return [("检出 ", "muted")] + self._colored("".join(cells)) + [("\n", None)]

    @staticmethod
    def _colored(row: str) -> list[tuple[str, str | None]]:
        return [(ch, ch if ch in COLORS and ch else None) for ch in row]

    def _update_note_panel(self) -> None:
        edit = self.edit_var.get()
        if self.selection is None:
            self.note_label.configure(text="点谱面行上的音符" + ("；编辑模式下点空位加音" if edit else ""),
                                      style="PanelMuted.TLabel")
            for button in self.note_buttons:
                button.configure(state="disabled")
            return
        rc, idx = self.selection
        it = rc.notes[idx]
        scores = "  ".join(f"{k} {_score(it.scores[k])}" for k in charts.KEYS)
        det = f"检出 {it.detection.key} {_score(it.detection.score)}" if it.detection else "没有检出"
        status = {"ok": "检出与选键一致", "key": "检出的键和选键不同", "weak": "只有弱分数",
                  "miss": "这里没有声音证据"}[it.status]
        lines = [
            f"{rc.alignment.chart.title} {rc.label} 第 {charts.fmt_slot(it.note.slot)} 位 · "
            f"组 {it.note.cls} → 键 {it.key or '?'}",
            f"{scores} · {det}（{status}）",
        ]
        if it.note.unsure:
            lines.append("谱上标记：待核对")
        if it.note.edited:
            lines.append("已修改，未保存")
        self.note_label.configure(text="\n".join(lines), style="Panel.TLabel")
        for button in self.note_buttons:
            button.configure(state="normal" if edit else "disabled")

    def _fill_review(self) -> None:
        tree = self.review_tree
        tree.delete(*tree.get_children())
        for i, item in enumerate(self.review):
            tree.insert("", "end", iid=str(i), tags=(item.kind,),
                        values=(_fmt(item.t), charts.REVIEW_KINDS[item.kind], item.text))
        counts: dict[str, int] = {}
        for item in self.review:
            counts[item.kind] = counts.get(item.kind, 0) + 1
        detail = " · ".join(f"{charts.REVIEW_KINDS[k]} {n}" for k, n in counts.items())
        self.review_count.configure(text=f"{len(self.review)} 项" + (f"（{detail}）" if detail else ""))

    def _on_review_select(self, _event=None) -> None:
        sel = self.review_tree.selection()
        if not sel:
            return
        item = self.review[int(sel[0])]
        rc = item.check
        self.selection = (rc, item.note) if item.note is not None else None
        self.timeline.set_selection(self.selection)
        self._update_note_panel()
        self._seek_user(rc.listen - 0.15)

    def _review_step(self, step: int) -> None:
        if not self.review:
            return
        sel = self.review_tree.selection()
        if sel:
            i = int(sel[0]) + step
        else:
            after = [j for j, item in enumerate(self.review) if item.t > self.time + 0.01]
            i = (after[0] if after else 0) if step > 0 else (after[0] - 1 if after else len(self.review) - 1)
        i = max(0, min(len(self.review) - 1, i))
        self.review_tree.selection_set(str(i))
        self.review_tree.see(str(i))

    # -------------------------------------------------------------------- edits
    def _on_pick(self, rc: charts.RoundCheck, idx: int) -> None:
        self.selection = (rc, idx)
        self.timeline.set_selection(self.selection)
        self._update_note_panel()
        if not self.edit_var.get():
            self._seek_user(rc.listen - 0.15)

    def _on_edit_mode(self) -> None:
        self.timeline.edit_mode = self.edit_var.get()
        self.timeline.redraw()
        self._update_note_panel()

    def _toggle_edit(self) -> None:
        self.edit_var.set(not self.edit_var.get())
        self._on_edit_mode()

    def _require_edit(self) -> bool:
        if self.library is None or self.recording is None:
            return False
        if not self.edit_var.get():
            self._flash("先打开「编辑谱面」（E）")
            return False
        return True

    def _on_edit(self, action: str, rc: charts.RoundCheck, arg) -> None:
        if not self._require_edit():
            return
        rnd = rc.alignment.chart.rounds[rc.round]
        if action == "add":
            slot = float(arg)
            if any(abs(n.slot - slot) < 0.25 for n in rnd.notes):
                return
            note = charts.ChartNote(slot, "X", edited=True)
            rnd.notes.append(note)
            rnd.sort()
            self._after_edit(rc, rnd.notes.index(note))
        elif action == "cycle":
            self.selection = (rc, int(arg))
            self._cycle_selected()

    def _selected_note(self) -> tuple[charts.RoundCheck, charts.ChartNote] | None:
        if self.selection is None or not self._require_edit():
            return None
        rc, idx = self.selection
        return rc, rc.notes[idx].note

    def _cycle_selected(self) -> None:
        picked = self._selected_note()
        if picked is None:
            return
        rc, note = picked
        cls = charts.CLASSES
        note.cls = cls[(cls.index(note.cls) + 1) % len(cls)] if note.cls in cls else "X"
        note.edited = True
        self._after_edit(rc, self.selection[1] if self.selection else None)

    def _set_class(self, cls: str) -> None:
        picked = self._selected_note()
        if picked is None:
            return
        rc, note = picked
        note.cls = cls
        note.edited = True
        self._after_edit(rc, self.selection[1] if self.selection else None)

    def _toggle_unsure(self) -> None:
        picked = self._selected_note()
        if picked is None:
            return
        rc, note = picked
        note.unsure = not note.unsure
        note.edited = True
        self._after_edit(rc, self.selection[1] if self.selection else None)

    def _delete_selected(self) -> None:
        picked = self._selected_note()
        if picked is None:
            return
        rc, note = picked
        rc.alignment.chart.rounds[rc.round].notes.remove(note)
        self._after_edit(rc, None)

    def _after_edit(self, rc: charts.RoundCheck, idx: int | None) -> None:
        rec = self.recording
        if rec is None or self.library is None:
            return
        self.library.dirty = True
        fresh = charts.check_round(rc.alignment, rc.round, rec.analysis.notes, rec.evidence)
        self.checks = [fresh if c is rc else c for c in self.checks]
        self.selection = (fresh, idx) if idx is not None and idx < len(fresh.notes) else None
        self._after_checks()
        if self.playing and self.hits_var.get() != HIT_MODES[0]:
            self._restart_playback()

    # ----------------------------------------------------------------- playback
    def _clicks(self) -> list[tuple[float, str]]:
        mode = self.hits_var.get()
        if mode == HIT_MODES[0]:
            return []
        out = []
        for rc in self.checks:
            for it in rc.notes:
                t = it.t + charts.DELTA.get(it.key, -0.036)
                out.append((t, it.key))
                if mode == HIT_MODES[2]:
                    out.append((t + rc.bar, it.key))
        return out

    def toggle_play(self) -> None:
        if self.recording is None:
            return
        if self.playing:
            self._stop_playback()
        else:
            self._start_playback()

    def _start_playback(self) -> None:
        if self.time >= self.duration - 0.05:
            self.time = self._loop[0] if self._loop else 0.0
        self.playing = True
        self._restart_playback()
        self.play_btn.configure(text="⏸ 暂停")
        self._tick_gen += 1
        gen = self._tick_gen
        self.after(15, lambda: self._tick(gen))

    def _restart_playback(self) -> None:
        self._audio_ok = bool(self.player and self.player.play(self.time, self.speed, self._clicks()))
        self._clock_t0 = self.time
        self._clock_start = time.perf_counter()
        if not self._audio_ok and self.player is not None and self.player.error:
            self._flash(f"无声播放：{self.player.error}")

    def _stop_playback(self) -> None:
        self.playing = False
        if self.player is not None:
            self.player.stop()
        self.play_btn.configure(text="▶ 播放")

    def _clock(self) -> float:
        if self._audio_ok and self.player is not None:
            pos = self.player.position()
            if pos is not None:
                return pos
        return self._clock_t0 + (time.perf_counter() - self._clock_start) * self.speed

    def _tick(self, gen: int) -> None:
        if not self.playing or gen != self._tick_gen:
            return
        t = self._clock()
        if self._loop is not None and t >= self._loop[1]:
            self.time = self._loop[0]
            self._restart_playback()
        elif self._audio_ok and self.player is not None and self.player.finished():
            if self.player.end_time < self.duration - 0.05:
                self.time = self.player.end_time
                self._restart_playback()
            else:
                self.time = self.duration
                self._stop_playback()
        elif t >= self.duration:
            self.time = self.duration
            self._stop_playback()
        else:
            self.time = t
        self._update_views()
        if self.playing:
            self.after(15, lambda: self._tick(gen))

    def seek(self, t: float) -> None:
        self.time = max(0.0, min(t, self.duration))
        if self.playing:
            self._restart_playback()
        self._update_views(force_video=True)

    def _seek_user(self, t: float) -> None:
        self.seek(t)
        if self.loop_var.get():
            self._set_loop_here()

    def _set_loop_here(self) -> None:
        i = self.timeline.round_index_at(self.time)
        model = self.timeline.model
        if i < 0 or model is None:
            self._loop = None
            return
        vr = model.rounds[i]
        self._loop = (vr.listen - 0.15, vr.listen + 2.0 * vr.bar)

    def _on_loop(self) -> None:
        if self.loop_var.get():
            self._set_loop_here()
            if self._loop is None:
                self._flash("播放头不在回合里，循环会在跳到回合后生效")
        else:
            self._loop = None

    def _step_round(self, step: int) -> None:
        model = self.timeline.model
        if model is None or not model.rounds:
            return
        starts = [vr.listen for vr in model.rounds]
        i = self.timeline.round_index_at(self.time)
        if i < 0:
            later = [j for j, s in enumerate(starts) if s > self.time]
            i = later[0] if step > 0 and later else (later[0] - 1 if later else len(starts) - 1)
            i = max(0, i)
        else:
            i = max(0, min(len(starts) - 1, i + step))
        self._seek_user(starts[i] - 0.15)

    def _on_slider(self, value) -> None:
        if self._updating_slider or self.recording is None:
            return
        self._seek_user(float(value))

    def _on_speed(self) -> None:
        self.focus_set()
        self.speed = SPEEDS.get(self.speed_var.get(), 1.0)
        if self.playing:
            self._restart_playback()

    def _step_speed(self, step: int) -> None:
        names = list(SPEEDS)
        here = self.speed_var.get()
        i = names.index(here) if here in names else names.index("1×")
        j = min(max(i + step, 0), len(names) - 1)
        if j != i:
            self.speed_var.set(names[j])
            self._on_speed()
        self._flash(f"速度：{names[j]}", 1500)

    def _on_hits(self) -> None:
        self.focus_set()
        if self.playing:
            self._restart_playback()

    def _on_view_rounds(self) -> None:
        try:
            rounds = int(self.view_var.get())
        except (tk.TclError, ValueError):
            return
        self.timeline.set_view_rounds(rounds)
        self.focus_set()

    def _update_views(self, force_video: bool = False) -> None:
        self._updating_slider = True
        try:
            self.slider.set(self.time)
        finally:
            self._updating_slider = False
        self.time_label.configure(text=f"{_fmt(self.time)} / {_fmt(self.duration)}")
        self.timeline.set_time(self.time)
        self._update_video(force_video)
        self._update_round_panel()

    def _update_video(self, force: bool = False) -> None:
        if self.frames is None:
            return
        if not force and abs(self.time - self._last_frame_t) < 1.0 / 32.0:
            return
        frame = self.frames.frame_at(self.time)
        if frame is None:
            return
        self._last_frame_t = self.time
        frame = fit_frame(frame, VIDEO_W, VIDEO_H)
        if self.snapshot is not None:
            frame = blur_frame(frame)  # screenshots may be shared: no readable UID or names
        photo = to_photo_image(frame, tk)
        if photo is not None:
            self._photo = photo
            self.video_canvas.delete("all")
            x = (VIDEO_W - frame.shape[1]) // 2
            y = (VIDEO_H - frame.shape[0]) // 2
            self.video_canvas.create_image(x, y, anchor="nw", image=photo)

    # --------------------------------------------------------------------- keys
    def _on_key(self, event) -> str | None:
        widget = event.widget
        cls = widget.winfo_class() if hasattr(widget, "winfo_class") else ""
        if cls in ("TCombobox", "TSpinbox", "Spinbox", "Entry", "TEntry"):
            return None
        key = event.keysym
        ctrl = bool(event.state & 0x4)
        shift = bool(event.state & 0x1)
        lower = key.lower()
        if key == "space":
            self.toggle_play()
        elif key in ("Left", "Right"):
            step = -1 if key == "Left" else 1
            if shift:
                self._seek_user(self.time + 0.1 * step)
            else:
                self._step_round(step)
        elif key in ("Prior", "Next"):  # PageUp / PageDown
            self._step_video(-1 if key == "Prior" else 1)
        elif ctrl and lower == "s":
            self._save_charts()
        elif ctrl:
            return None
        elif lower == "l":
            self.loop_var.set(not self.loop_var.get())
            self._on_loop()
        elif lower == "e":
            self._toggle_edit()
        elif lower == "n":
            self._review_step(1)
        elif lower == "p":
            self._review_step(-1)
        elif lower == "h":
            modes = list(HIT_MODES)
            self.hits_var.set(modes[(modes.index(self.hits_var.get()) + 1) % len(modes)])
            self._on_hits()
            self._flash(f"提示音：{self.hits_var.get()}", 2000)
        elif key in ("1", "2"):
            self.speed_var.set("1×" if key == "1" else "0.5×")
            self._on_speed()
        elif key in ("bracketleft", "bracketright"):
            self._step_speed(-1 if key == "bracketleft" else 1)
        elif lower in ("x", "y", "z"):
            self._set_class(lower.upper())
        elif lower == "u":
            self._toggle_unsure()
        elif key in ("Delete", "BackSpace"):
            self._delete_selected()
        else:
            return None
        return "break"

    # ------------------------------------------------------------------- close
    def _on_close(self) -> None:
        if not self._confirm_discard():
            return
        self.destroy()

    def destroy(self) -> None:
        self.playing = False
        if self.player is not None:
            self.player.close()
        if self.frames is not None:
            self.frames.close()
        super().destroy()

    # ----------------------------------------------------------------- snapshot
    def _snapshot_setup(self) -> None:
        first = next((i for i, item in enumerate(self.review) if item.note is not None), None)
        vr = self.timeline.current_round()
        if self.start_time is None and first is not None:
            self.review_tree.selection_set(str(first))
            self.review_tree.see(str(first))
        elif vr is not None and vr.check is not None and vr.check.notes:
            self._on_pick(vr.check, len(vr.check.notes) // 2)
        self.after(1200, self._snapshot_take)

    def _snapshot_take(self) -> None:
        import cv2

        from .snapshot import grab_window

        self.update_idletasks()
        self.update()
        image = grab_window(self.wm_frame())
        if image is None or self.snapshot is None:
            print("snapshot: failed", flush=True)
        else:
            self.snapshot.parent.mkdir(parents=True, exist_ok=True)
            ok, buf = cv2.imencode(".png", image)
            if ok:
                self.snapshot.write_bytes(buf.tobytes())
            print(f"snapshot: {self.snapshot} {image.shape[1]}x{image.shape[0]} "
                  f"mean {float(image.mean()):.1f}", flush=True)
        self.destroy()


def print_report(rec: Recording) -> None:
    an = rec.analysis
    print(f"录屏 {rec.video.name} · 时长 {rec.duration:.1f}s · 检出 {len(an.notes)} 音 · "
          f"whoosh {len(an.whooshes)} · 3-2-1×{len(an.countdowns)} · 检测器小节 {an.bar:.3f}s")
    if rec.library is None:
        print("谱库：未找到（用 --charts 指定）")
        return
    print(f"谱库：{rec.library.path}（{len(rec.library.charts)} 张）")
    if rec.hint is not None:
        print(f"文件名指向：{rec.hint.title}")
    if not rec.alignments:
        print("谱面识别：没有匹配")
    checks: list[charts.RoundCheck] = []
    for al in rec.alignments:
        verdict = ""
        if rec.hint is not None:
            verdict = "（与文件名一致）" if al.chart is rec.hint else "（与文件名不符！）"
        print(("手动谱面：" if al.manual else "谱面识别：") + al.summary() + verdict)
        for rc in charts.check_alignment(al, an.notes, rec.evidence):
            checks.append(rc)
            rnd = al.chart.rounds[rc.round]
            marks = "".join(STATUS_MARK[it.status] for it in rc.notes)
            print(f"  {rc.label} @{rc.listen:8.3f}  键 {charts.row_text(rc, 'keys')}  "
                  f"{rnd.pattern:<6} 余量 {rc.margin:4.2f}  检出 {charts.row_text(rc, 'detected')}  "
                  f"{marks}{'  谱外 ' + str(len(rc.extras)) if rc.extras else ''}")
    items = charts.review_items(checks)
    print(f"待核对 {len(items)} 项")
    for item in items:
        print(f"  {_fmt(item.t)}  [{charts.REVIEW_KINDS[item.kind]}] {item.text}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="节奏挑战调试 UI（录屏 + 谱库 + 音频检出）")
    parser.add_argument("--video", type=Path, help="录屏文件（mp4/mkv）")
    parser.add_argument("--audio", type=Path, help="可选：音频文件（wav 直接用，其它格式经 ffmpeg）")
    parser.add_argument("--charts", type=Path, help="谱库 charts.json")
    parser.add_argument("--ffmpeg", help="ffmpeg 可执行文件路径")
    parser.add_argument("--bar", type=float, help="强制检测器的小节时长（秒）")
    parser.add_argument("--start", type=float, help="启动时跳到的秒数")
    parser.add_argument("--check", action="store_true", help="只打印谱面匹配与待核对清单，不开窗口")
    parser.add_argument("--snapshot", type=Path, help="加载后把窗口截成 PNG 并退出")
    args = parser.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")

    if args.check:
        if not args.video:
            parser.error("--check 需要 --video")
        rec = load_recording(args.video, audio=args.audio, ffmpeg=args.ffmpeg, bar=args.bar,
                             charts_path=args.charts, make_proxy=False)
        print_report(rec)
        return 0
    if args.snapshot and not args.video:
        parser.error("--snapshot 需要 --video")

    app = DebugApp(args.video, args.audio, args.ffmpeg, args.bar, args.start, args.charts,
                   args.snapshot)
    app.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
