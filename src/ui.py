import threading
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from PIL import Image, ImageTk
import torch

if __package__:
    from .data import IMAGE_EXTENSIONS
    from .inference import load_generator, upscale_image_tiled
    from .model import Generator
else:
    from data import IMAGE_EXTENSIONS
    from inference import load_generator, upscale_image_tiled
    from model import Generator


IMAGE_FILE_TYPES = [
    ("Image files", "*.bmp *.jpeg *.jpg *.png *.tif *.tiff *.webp"),
    ("All files", "*.*"),
]
MIN_PREVIEW_SCALE = 0.05
MAX_PREVIEW_PIXELS = 16_000_000
MAX_PREVIEW_DIMENSION = 12_000
COLORS = {
    "background": "#1e1e1e",
    "surface": "#252526",
    "surface_hover": "#333333",
    "foreground": "#e6e6e6",
    "muted": "#a0a0a0",
    "border": "#3c3c3c",
    "canvas": "#181818",
}


class UpscalerApp:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("4x GAN Image Upscaler")
        self.root.geometry("1320x1100")
        self.root.minsize(900, 760)
        self.root.state("zoomed")

        self.image_path: Path | None = None
        self.original: Image.Image | None = None
        self.gan_result: Image.Image | None = None
        self.generator_cache: tuple[str, str, Generator] | None = None
        self.preview_references: list[ImageTk.PhotoImage | None] = [None, None, None]
        self.preview_sources: list[Image.Image | None] = [None, None, None]
        self.preview_zoom = [1.0, 1.0, 1.0]
        self.preview_user_adjusted = [False, False, False]
        self.preview_items: list[int | None] = [None, None, None]
        self.preview_render_sizes = [(0, 0), (0, 0), (0, 0)]
        self.preview_details = ["", "", ""]
        self.preview_zoom_after_ids: list[str | None] = [None, None, None]
        self.preview_zoom_anchors: list[tuple[float, float, int, int] | None] = [
            None,
            None,
            None,
        ]

        self.checkpoint_var = tk.StringVar(value="checkpoints/generator.pt")
        self.device_var = tk.StringVar(value="auto")
        self.status_var = tk.StringVar(value="Choose an image to begin.")

        self._configure_theme()
        self._build_ui()

    def _configure_theme(self) -> None:
        self.root.configure(background=COLORS["background"])
        style = ttk.Style(self.root)
        if "clam" in style.theme_names():
            style.theme_use("clam")

        style.configure(
            ".",
            background=COLORS["background"],
            foreground=COLORS["foreground"],
            fieldbackground=COLORS["surface"],
        )
        style.configure("TFrame", background=COLORS["background"])
        style.configure("TLabel", background=COLORS["background"], foreground=COLORS["foreground"])
        style.configure(
            "TLabelframe",
            background=COLORS["background"],
            foreground=COLORS["foreground"],
            bordercolor=COLORS["border"],
        )
        style.configure(
            "TLabelframe.Label",
            background=COLORS["background"],
            foreground=COLORS["foreground"],
        )
        style.configure(
            "TButton",
            background=COLORS["surface_hover"],
            foreground=COLORS["foreground"],
            bordercolor=COLORS["border"],
            padding=(10, 5),
        )
        style.map(
            "TButton",
            background=[
                ("disabled", COLORS["surface"]),
                ("pressed", COLORS["border"]),
                ("active", "#454545"),
            ],
            foreground=[("disabled", COLORS["muted"])],
        )
        style.configure(
            "TCombobox",
            fieldbackground=COLORS["surface"],
            background=COLORS["surface_hover"],
            foreground=COLORS["foreground"],
            arrowcolor=COLORS["foreground"],
            bordercolor=COLORS["border"],
        )
        style.map(
            "TCombobox",
            fieldbackground=[("readonly", COLORS["surface"])],
            foreground=[("readonly", COLORS["foreground"])],
            selectbackground=[("readonly", COLORS["surface"])],
            selectforeground=[("readonly", COLORS["foreground"])],
        )
        style.configure(
            "TScrollbar",
            background=COLORS["surface_hover"],
            troughcolor=COLORS["surface"],
            bordercolor=COLORS["background"],
            arrowcolor=COLORS["foreground"],
        )

    def _build_ui(self) -> None:
        controls = ttk.Frame(self.root, padding=12)
        controls.pack(fill=tk.X)

        self.image_button = ttk.Button(controls, text="Choose image", command=self.choose_image)
        self.image_button.pack(
            side=tk.LEFT, padx=(0, 8)
        )
        self.checkpoint_button = ttk.Button(
            controls, text="Choose model", command=self.choose_checkpoint
        )
        self.checkpoint_button.pack(
            side=tk.LEFT, padx=(0, 8)
        )
        ttk.Label(controls, textvariable=self.checkpoint_var).pack(
            side=tk.LEFT, padx=(0, 16)
        )
        ttk.Label(controls, text="Device:").pack(side=tk.LEFT, padx=(0, 4))
        self.device_combo = ttk.Combobox(
            controls,
            textvariable=self.device_var,
            values=("auto", "cuda", "cpu"),
            state="readonly",
            width=8,
        )
        self.device_combo.pack(side=tk.LEFT, padx=(0, 12))

        self.upscale_button = ttk.Button(
            controls,
            text="Upscale with GAN",
            command=self.start_upscaling,
            state=tk.DISABLED,
        )
        self.upscale_button.pack(side=tk.LEFT, padx=(0, 8))
        self.save_button = ttk.Button(
            controls,
            text="Save GAN result",
            command=self.save_result,
            state=tk.DISABLED,
        )
        self.save_button.pack(side=tk.LEFT)

        panels = ttk.Frame(self.root, padding=(12, 0, 12, 8))
        panels.pack(fill=tk.BOTH, expand=True)
        self.preview_canvases: list[tk.Canvas] = []
        self.placeholder_items: list[int | None] = []
        self.dimension_labels: list[ttk.Label] = []
        titles = ("Original image", "Simple 4x resize (no GAN)", "GAN 4x")
        panels.columnconfigure(0, weight=1, uniform="preview")
        panels.columnconfigure(1, weight=1, uniform="preview")
        panels.rowconfigure(0, weight=1)
        panels.rowconfigure(1, weight=1)
        for column, title in enumerate(titles):
            panel = ttk.LabelFrame(panels, text=title, padding=8)
            if column == 0:
                panel.grid(row=0, column=0, columnspan=2, sticky="nsew", padx=5, pady=5)
            else:
                panel.grid(row=1, column=column - 1, sticky="nsew", padx=5, pady=5)
            panel.rowconfigure(1, weight=1)
            panel.columnconfigure(0, weight=1)

            dimension_label = ttk.Label(panel, text="No image selected")
            dimension_label.grid(row=0, column=0, sticky="w", pady=(0, 6))
            self.dimension_labels.append(dimension_label)

            image_frame = ttk.Frame(panel)
            image_frame.grid(row=1, column=0, sticky="nsew")
            image_frame.rowconfigure(0, weight=1)
            image_frame.columnconfigure(0, weight=1)
            image_canvas = tk.Canvas(
                image_frame,
                background=COLORS["canvas"],
                highlightthickness=0,
            )
            vertical_scrollbar = ttk.Scrollbar(
                image_frame,
                orient=tk.VERTICAL,
                command=image_canvas.yview,
            )
            horizontal_scrollbar = ttk.Scrollbar(
                image_frame,
                orient=tk.HORIZONTAL,
                command=image_canvas.xview,
            )
            image_canvas.configure(
                yscrollcommand=vertical_scrollbar.set,
                xscrollcommand=horizontal_scrollbar.set,
            )
            image_canvas.grid(row=0, column=0, sticky="nsew")
            vertical_scrollbar.grid(row=0, column=1, sticky="ns")
            horizontal_scrollbar.grid(row=1, column=0, sticky="ew")
            placeholder = image_canvas.create_text(
                200,
                150,
                text="Choose an image" if column == 0 else "No result yet",
                fill=COLORS["muted"],
                anchor=tk.CENTER,
            )
            image_canvas.bind(
                "<Configure>",
                lambda event, index=column: self._on_preview_resize(event, index),
            )
            image_canvas.bind(
                "<ButtonPress-1>",
                lambda event, index=column: self._start_pan(event, index),
            )
            image_canvas.bind(
                "<B1-Motion>",
                lambda event, index=column: self._pan_image(event, index),
            )
            image_canvas.bind(
                "<MouseWheel>",
                lambda event, index=column: self._zoom_image(event, index),
            )
            self.preview_canvases.append(image_canvas)
            self.placeholder_items.append(placeholder)

        ttk.Label(self.root, textvariable=self.status_var, padding=(12, 0, 12, 10)).pack(
            fill=tk.X
        )

    def choose_image(self) -> None:
        filename = filedialog.askopenfilename(
            title="Choose an image",
            filetypes=IMAGE_FILE_TYPES,
        )
        if not filename:
            return

        try:
            with Image.open(filename) as image:
                self.original = image.convert("RGB")
        except (OSError, ValueError) as error:
            messagebox.showerror("Could not open image", str(error))
            return

        self.image_path = Path(filename)
        self.gan_result = None
        self.save_button.configure(state=tk.DISABLED)
        self.upscale_button.configure(state=tk.NORMAL)
        width, height = self.original.size
        self._show_preview(0, self.original, f"{width} × {height} (native size)")

        simple_resize = self.original.resize(
            (width * 4, height * 4),
            resample=Image.Resampling.NEAREST,
        )
        self._show_preview(
            1,
            simple_resize,
            f"{simple_resize.width} × {simple_resize.height} (nearest-neighbor)",
        )
        self._clear_preview(2, "Run GAN upscaling to see the result")
        self.status_var.set(f"Selected: {self.image_path}")

    def choose_checkpoint(self) -> None:
        filename = filedialog.askopenfilename(
            title="Choose a trained generator checkpoint",
            initialdir=str(Path("checkpoints").resolve()),
            filetypes=(("PyTorch checkpoints", "*.pt *.pth"), ("All files", "*.*")),
        )
        if filename:
            self.checkpoint_var.set(filename)
            self.generator_cache = None

    def start_upscaling(self) -> None:
        if self.image_path is None or self.original is None:
            messagebox.showinfo("Choose an image", "Choose an input image first.")
            return

        checkpoint_path = Path(self.checkpoint_var.get()).expanduser()
        if not checkpoint_path.is_file():
            messagebox.showerror(
                "Model checkpoint not found",
                f"Choose a trained generator checkpoint.\n\n{checkpoint_path}",
            )
            return

        device_name = self.device_var.get()
        image = self.original.copy()
        self._set_processing(True)
        self.status_var.set("Loading model and processing image tiles...")

        worker = threading.Thread(
            target=self._upscale_worker,
            args=(image, checkpoint_path, device_name),
            daemon=True,
        )
        worker.start()

    def _upscale_worker(
        self,
        image: Image.Image,
        checkpoint_path: Path,
        device_name: str,
    ) -> None:
        try:
            if device_name == "cuda" and not torch.cuda.is_available():
                raise RuntimeError(
                    "CUDA was requested, but it is not available in this PyTorch installation."
                )
            device = torch.device(
                "cuda"
                if device_name == "cuda"
                or (device_name == "auto" and torch.cuda.is_available())
                else "cpu"
            )
            cache_key = (str(checkpoint_path.resolve()), str(device))
            if (
                self.generator_cache is None
                or self.generator_cache[:2] != cache_key
            ):
                generator = load_generator(checkpoint_path, device)
                self.generator_cache = (cache_key[0], cache_key[1], generator)
            else:
                generator = self.generator_cache[2]

            result = upscale_image_tiled(image, generator, device)
        except (OSError, ValueError, RuntimeError, KeyError, TypeError) as error:
            self.root.after(0, self._upscale_failed, str(error))
            return

        self.root.after(0, self._upscale_finished, result, str(device))

    def _upscale_failed(self, error: str) -> None:
        self._set_processing(False)
        self.status_var.set("Upscaling failed.")
        messagebox.showerror("Upscaling failed", error)

    def _upscale_finished(self, result: Image.Image, device_name: str) -> None:
        self.gan_result = result
        self._show_preview(
            2,
            result,
            f"{result.width} × {result.height} (GAN, {device_name})",
        )
        self._set_processing(False)
        self.save_button.configure(state=tk.NORMAL)
        self.status_var.set("GAN upscaling complete. You can save the result.")

    def _set_processing(self, processing: bool) -> None:
        image_state = tk.DISABLED if processing else tk.NORMAL
        self.image_button.configure(state=image_state)
        self.checkpoint_button.configure(state=image_state)
        self.device_combo.configure(state=tk.DISABLED if processing else "readonly")
        self.upscale_button.configure(
            state=tk.DISABLED if processing or self.original is None else tk.NORMAL
        )
        self.save_button.configure(
            state=tk.NORMAL
            if not processing and self.gan_result is not None
            else tk.DISABLED
        )

    def _show_preview(self, index: int, image: Image.Image, details: str) -> None:
        self._cancel_pending_zoom(index)
        self.preview_sources[index] = image if image.mode == "RGB" else image.convert("RGB")
        self.preview_details[index] = details
        self.preview_user_adjusted[index] = False
        self.preview_zoom[index] = 1.0
        self._fit_preview(index)

    def _fit_preview(self, index: int) -> None:
        image = self.preview_sources[index]
        if image is None:
            return
        canvas = self.preview_canvases[index]
        width = max(1, canvas.winfo_width() - 2)
        height = max(1, canvas.winfo_height() - 2)
        self.preview_zoom[index] = min(
            1.0,
            width / image.width,
            height / image.height,
        )
        self._render_preview(index)

    def _maximum_preview_scale(self, image: Image.Image) -> float:
        pixel_limit_scale = (MAX_PREVIEW_PIXELS / (image.width * image.height)) ** 0.5
        dimension_limit_scale = MAX_PREVIEW_DIMENSION / max(image.width, image.height)
        return min(4.0, pixel_limit_scale, dimension_limit_scale)

    def _render_preview(
        self,
        index: int,
        anchor: tuple[float, float, int, int] | None = None,
    ) -> None:
        image = self.preview_sources[index]
        if image is None:
            return

        canvas = self.preview_canvases[index]
        view_width = max(1, canvas.winfo_width())
        view_height = max(1, canvas.winfo_height())
        scale = min(
            self.preview_zoom[index],
            self._maximum_preview_scale(image),
        )
        self.preview_zoom[index] = scale
        render_width = max(1, round(image.width * scale))
        render_height = max(1, round(image.height * scale))
        if (render_width, render_height) == image.size:
            rendered = image
        else:
            rendered = image.resize(
                (render_width, render_height),
                resample=Image.Resampling.LANCZOS,
            )

        photo = ImageTk.PhotoImage(rendered)
        self.preview_references[index] = photo
        canvas.delete("all")
        image_x = max(0, (view_width - render_width) // 2)
        image_y = max(0, (view_height - render_height) // 2)
        self.preview_items[index] = canvas.create_image(
            image_x,
            image_y,
            image=photo,
            anchor=tk.NW,
        )
        scroll_width = max(view_width, image_x + render_width)
        scroll_height = max(view_height, image_y + render_height)
        canvas.configure(scrollregion=(0, 0, scroll_width, scroll_height))
        self.preview_render_sizes[index] = (render_width, render_height)
        self.dimension_labels[index].configure(text=self.preview_details[index])

        if anchor is None:
            left = max(0, image_x + render_width / 2 - view_width / 2)
            top = max(0, image_y + render_height / 2 - view_height / 2)
        else:
            relative_x, relative_y, pointer_x, pointer_y = anchor
            left = image_x + relative_x * render_width - pointer_x
            top = image_y + relative_y * render_height - pointer_y
        left = min(max(0, left), max(0, scroll_width - view_width))
        top = min(max(0, top), max(0, scroll_height - view_height))
        canvas.xview_moveto(left / scroll_width)
        canvas.yview_moveto(top / scroll_height)

    def _on_preview_resize(self, event: tk.Event, index: int) -> None:
        if self.preview_sources[index] is None:
            placeholder = self.placeholder_items[index]
            if placeholder is not None:
                self.preview_canvases[index].coords(
                    placeholder,
                    event.width / 2,
                    event.height / 2,
                )
                self.preview_canvases[index].configure(
                    scrollregion=(0, 0, max(1, event.width), max(1, event.height))
                )
        elif not self.preview_user_adjusted[index]:
            self._fit_preview(index)

    def _start_pan(self, event: tk.Event, index: int) -> None:
        if self.preview_items[index] is not None:
            self.preview_canvases[index].scan_mark(event.x, event.y)
            self.preview_user_adjusted[index] = True

    def _pan_image(self, event: tk.Event, index: int) -> None:
        if self.preview_items[index] is not None:
            self.preview_canvases[index].scan_dragto(event.x, event.y, gain=1)

    def _zoom_image(self, event: tk.Event, index: int) -> str:
        image = self.preview_sources[index]
        if image is None or event.delta == 0:
            return "break"

        canvas = self.preview_canvases[index]
        image_item = self.preview_items[index]
        if image_item is None:
            return "break"
        image_x, image_y = canvas.coords(image_item)
        render_width, render_height = self.preview_render_sizes[index]
        pointer_x = canvas.canvasx(event.x)
        pointer_y = canvas.canvasy(event.y)
        relative_x = min(1.0, max(0.0, (pointer_x - image_x) / render_width))
        relative_y = min(1.0, max(0.0, (pointer_y - image_y) / render_height))

        factor = 1.15 if event.delta > 0 else 1 / 1.15
        updated_zoom = min(
            self._maximum_preview_scale(image),
            max(MIN_PREVIEW_SCALE, self.preview_zoom[index] * factor),
        )
        if updated_zoom == self.preview_zoom[index]:
            return "break"
        self.preview_zoom[index] = updated_zoom
        self.preview_user_adjusted[index] = True
        self.preview_zoom_anchors[index] = (
            relative_x,
            relative_y,
            event.x,
            event.y,
        )
        if self.preview_zoom_after_ids[index] is None:
            self.preview_zoom_after_ids[index] = self.root.after(
                40,
                self._apply_pending_zoom,
                index,
            )
        return "break"

    def _apply_pending_zoom(self, index: int) -> None:
        self.preview_zoom_after_ids[index] = None
        anchor = self.preview_zoom_anchors[index]
        self.preview_zoom_anchors[index] = None
        self._render_preview(index, anchor)

    def _cancel_pending_zoom(self, index: int) -> None:
        after_id = self.preview_zoom_after_ids[index]
        if after_id is not None:
            self.root.after_cancel(after_id)
            self.preview_zoom_after_ids[index] = None
        self.preview_zoom_anchors[index] = None

    def _clear_preview(self, index: int, message: str) -> None:
        self._cancel_pending_zoom(index)
        self.preview_references[index] = None
        self.preview_sources[index] = None
        self.preview_items[index] = None
        self.preview_user_adjusted[index] = False
        canvas = self.preview_canvases[index]
        canvas.delete("all")
        self.placeholder_items[index] = canvas.create_text(
            max(1, canvas.winfo_width() / 2),
            max(1, canvas.winfo_height() / 2),
            text=message,
            fill=COLORS["muted"],
            anchor=tk.CENTER,
        )
        canvas.configure(scrollregion=(0, 0, canvas.winfo_width(), canvas.winfo_height()))
        self.dimension_labels[index].configure(text="Not generated")

    def save_result(self) -> None:
        if self.gan_result is None:
            return

        default_name = (
            f"{self.image_path.stem}_gan_4x.png"
            if self.image_path is not None
            else "upscaled_4x.png"
        )
        filename = filedialog.asksaveasfilename(
            title="Save GAN-upscaled image",
            initialfile=default_name,
            defaultextension=".png",
            filetypes=(("PNG image", "*.png"), ("JPEG image", "*.jpg")),
        )
        if not filename:
            return
        try:
            self.gan_result.save(filename)
        except OSError as error:
            messagebox.showerror("Could not save image", str(error))
            return
        self.status_var.set(f"Saved result: {filename}")


def main() -> None:
    root = tk.Tk()
    UpscalerApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
