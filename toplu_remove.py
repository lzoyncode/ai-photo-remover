#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
TOPLU AI REMOVE — nArt
Picsart'ın "Remove" özelliği tarzında, yapay zeka (LaMa modeli) destekli
nesne silme aracı. Farkı: birden çok fotoğrafı ekleyip her birinde
silinecek bölgeleri fırçayla işaretledikten sonra TEK TIKLA hepsini
işleyip otomatik kaydeder.

Motorlar:
  - AI (LaMa)  : simple-lama-inpainting + torch
  - Hızlı      : OpenCV TELEA inpaint (yedek mod)

Kısayollar:
  Sol tık + sürükle : fırça / silgi
  Sağ tık + sürükle : kaydır (pan)
  Fare tekerleği    : yakınlaştır / uzaklaştır
  Ctrl+Z            : son fırça darbesini geri al
  [ ve ]            : fırça boyutu küçült / büyüt
  E                 : fırça <-> silgi
  Delete            : seçili fotoğrafı listeden çıkar
"""

import os
import sys
import time
import threading
import traceback
import importlib.util

import numpy as np
from PIL import Image, ImageDraw, ImageOps, ImageFilter

Image.MAX_IMAGE_PIXELS = None

SUPPORTED_EXT = (".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff")

# ─────────────────────────────────────── TEMA  (siyah-beyaz)
BG       = "#080808"   # saf siyah zemin
BG2      = "#0d0d0d"   # header / sidebar
BG3      = "#141414"   # düğme / kart
BG4      = "#1e1e1e"   # hover
FG       = "#f0f0f0"   # ana metin
FG_DIM   = "#333333"   # soluk
FG_MED   = "#707070"   # orta gri
ACCENT   = "#f0f0f0"   # beyaz (toggle aktif fg)
ACCENT_H = "#ffffff"   # parlak beyaz hover
ACCENT_D = "#1e1e1e"   # toggle aktif bg (koyu)
RED      = "#ff3b5c"   # maske fırça / hata
GREEN    = "#2ecc71"   # başarı
YELLOW   = "#e0a020"   # uyarı
BORDER   = "#161616"   # ince çizgi

STATUS_ICON  = {"bos": "○", "maskeli": "●", "tamam": "✓", "hata": "!"}
STATUS_COLOR = {"bos": FG_DIM, "maskeli": FG_MED, "tamam": GREEN, "hata": YELLOW}


# ================================================================ veri
class Stroke:
    __slots__ = ("points", "radius", "erase")

    def __init__(self, points, radius, erase=False):
        self.points = points
        self.radius = max(1.0, radius)
        self.erase  = erase


class PhotoItem:
    def __init__(self, path):
        self.path     = path
        self.name     = os.path.basename(path)
        self.strokes  = []
        self.status   = "bos"
        self.error    = ""
        self.out_path = ""
        self.size     = None

    def refresh_status(self):
        if self.status in ("tamam", "hata"):
            return
        self.status = "maskeli" if self.strokes else "bos"

    def label(self):
        n     = len(self.strokes)
        extra = f"  · {n}d" if n else ""
        return f"{STATUS_ICON[self.status]}  {self.name}{extra}"


def load_image(path):
    img = Image.open(path)
    img = ImageOps.exif_transpose(img)
    return img.convert("RGB")


def build_mask(item, size):
    mask = Image.new("L", size, 0)
    d    = ImageDraw.Draw(mask)
    for s in item.strokes:
        color = 0 if s.erase else 255
        r     = s.radius
        w     = max(1, int(round(2 * r)))
        pts   = [(float(x), float(y)) for x, y in s.points]
        if len(pts) > 1:
            d.line(pts, fill=color, width=w, joint="curve")
        for (x, y) in pts:
            d.ellipse([x - r, y - r, x + r, y + r], fill=color)
    return mask


# ================================================================ motor
class Engine:
    def __init__(self):
        self.mode  = "ai"
        self._lama = None
        self._lock = threading.Lock()

    @staticmethod
    def ai_available():
        return (importlib.util.find_spec("torch") is not None and
                importlib.util.find_spec("simple_lama_inpainting") is not None)

    def inpaint(self, img, mask, status_cb):
        if not (np.asarray(mask) > 127).any():
            return img
        if self.mode == "ai":
            try:
                self._ensure_lama(status_cb)
                status_cb("AI (LaMa) çalışıyor…")
                result = self._ai_smart(img, mask, status_cb)
                status_cb("AI (LaMa) tamamlandı.")
                return result
            except Exception as e:
                traceback.print_exc()   # konsola tam hata bas
                status_cb(f"⚠ AI motoru başarısız: {e}  →  OpenCV (Hızlı) ile devam ediliyor.")
                return self._cv2_inpaint(img, mask)
        status_cb("OpenCV (Hızlı) çalışıyor…")
        return self._cv2_inpaint(img, mask)

    def _ensure_lama(self, status_cb):
        with self._lock:
            if self._lama is not None:
                return
            status_cb("AI modeli hazırlanıyor (ilk çalıştırmada ~200 MB indirilir)...")
            import torch
            # Model CUDA ile kaydedilmiş olabilir; CUDA yoksa CPU'ya zorla yükle
            _orig = torch.jit.load
            torch.jit.load = lambda *a, **kw: _orig(
                *a, map_location=torch.device("cpu"), **kw)
            try:
                from simple_lama_inpainting import SimpleLama
                self._lama = SimpleLama()
            finally:
                torch.jit.load = _orig  # her durumda geri yükle
            status_cb("AI modeli hazır (CPU modu).")

    def _lama_run(self, img, mask):
        orig_size = img.size
        res = self._lama(img.convert("RGB"), mask.convert("L"))
        if res.size != orig_size:
            # LaMa 8'in katına yuvarlayıp pad edebilir — önce kırp, uymuyorsa resize
            res = res.crop((0, 0, orig_size[0], orig_size[1]))
            if res.size != orig_size:
                res = res.resize(orig_size, Image.LANCZOS)
        return res

    def _ai_smart(self, img, mask, status_cb):
        W, H     = img.size
        mask_np  = np.asarray(mask)
        boxes    = self._regions(mask_np, W, H)
        total    = sum((b[2] - b[0]) * (b[3] - b[1]) for b in boxes)
        out      = img.convert("RGB").copy()
        if not boxes or total > 0.65 * W * H or len(boxes) > 8:
            res = self._lama_run(out, mask)
            return self._composite(out, res, mask, offset=(0, 0))
        for i, (x0, y0, x1, y1) in enumerate(boxes, 1):
            if len(boxes) > 1:
                status_cb(f"    bölge {i}/{len(boxes)} işleniyor...")
            crop_img  = out.crop((x0, y0, x1, y1))
            crop_mask = mask.crop((x0, y0, x1, y1))
            res       = self._lama_run(crop_img, crop_mask)
            out       = self._composite(out, res, crop_mask, offset=(x0, y0))
        return out

    @staticmethod
    def _regions(mask_np, W, H):
        import cv2
        m = (mask_np > 127).astype(np.uint8) * 255
        m = cv2.dilate(m, np.ones((15, 15), np.uint8))
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        boxes = []
        for c in cnts:
            x, y, w, h = cv2.boundingRect(c)
            pad = max(96, int(0.6 * max(w, h)))
            boxes.append([max(0, x - pad), max(0, y - pad),
                          min(W, x + w + pad), min(H, y + h + pad)])
        changed = True
        while changed:
            changed = False
            merged  = []
            while boxes:
                b = boxes.pop()
                i = 0
                while i < len(boxes):
                    o = boxes[i]
                    if not (b[2] < o[0] or o[2] < b[0] or
                            b[3] < o[1] or o[3] < b[1]):
                        b = [min(b[0], o[0]), min(b[1], o[1]),
                             max(b[2], o[2]), max(b[3], o[3])]
                        boxes.pop(i)
                        changed = True
                    else:
                        i += 1
                merged.append(b)
            boxes = merged
        return boxes

    @staticmethod
    def _composite(base, patch, patch_mask, offset):
        # Sadece kenar geçişi için hafif blur — MaxFilter kaldırıldı (merkezi bulanıklaştırıyordu)
        fm = patch_mask.point(lambda v: 255 if v > 127 else 0)
        fm = fm.filter(ImageFilter.GaussianBlur(1))
        base.paste(patch, offset, fm)
        return base

    @staticmethod
    def _cv2_inpaint(img, mask):
        import cv2
        im  = cv2.cvtColor(np.asarray(img.convert("RGB")), cv2.COLOR_RGB2BGR)
        m   = (np.asarray(mask) > 127).astype(np.uint8) * 255
        res = cv2.inpaint(im, m, 5, cv2.INPAINT_TELEA)
        return Image.fromarray(cv2.cvtColor(res, cv2.COLOR_BGR2RGB))


# ================================================================ GUI
def run_gui():
    import tkinter as tk
    from tkinter import ttk, filedialog, messagebox
    from PIL import ImageTk

    try:
        from tkinterdnd2 import DND_FILES, TkinterDnD
        RootClass, HAS_DND = TkinterDnD.Tk, True
    except Exception:
        RootClass, HAS_DND = tk.Tk, False

    # ── Yardımcı fonksiyonlar ────────────────────────────────────────

    def flat_btn(parent, text, cmd, kind="normal", padx=11, pady=6):
        """Hover efektli, tk.Label tabanlı modern düğme."""
        _map = {
            "normal": (BG3,      FG_MED,  BG4,      FG),
            "accent": ("#f0f0f0","#080808","#ffffff","#000000"),
            "danger": (BG3,      "#cc3344",BG4,     "#ff3b5c"),
        }
        bg, fg, hbg, hfg = _map.get(kind, _map["normal"])
        lbl = tk.Label(parent, text=text, bg=bg, fg=fg,
                       font=("Segoe UI", 9), padx=padx, pady=pady,
                       cursor="hand2")
        lbl.bind("<Enter>",    lambda e: lbl.configure(bg=hbg, fg=hfg))
        lbl.bind("<Leave>",    lambda e: lbl.configure(bg=bg,  fg=fg))
        lbl.bind("<Button-1>", lambda e: cmd())
        return lbl

    def vsep(parent):
        return tk.Frame(parent, bg=BORDER, width=1)

    def group_label(parent, text):
        return tk.Label(parent, text=text, bg=BG, fg="#2a2a2a",
                        font=("Segoe UI", 7))

    # ── Toggle düğmesi (pill-style radio) ───────────────────────────

    class ToggleBtn:
        def __init__(self, parent, text, value, var, cmd=None):
            self.value   = value
            self.var     = var
            self.cmd     = cmd
            self.enabled = True
            self.lbl     = tk.Label(parent, text=text, font=("Segoe UI", 9),
                                    padx=10, pady=5, cursor="hand2")
            self._refresh()
            self.lbl.bind("<Enter>",    self._hover)
            self.lbl.bind("<Leave>",    lambda e: self._refresh())
            self.lbl.bind("<Button-1>", self._click)
            var.trace_add("write", lambda *_: self._refresh())

        def _refresh(self, *_):
            if not self.enabled:
                self.lbl.configure(bg=BG3, fg=FG_DIM)
                return
            active = self.var.get() == self.value
            # Aktif: beyaz pill, siyah yazı  |  Pasif: koyu, gri yazı
            self.lbl.configure(bg="#e8e8e8" if active else BG3,
                               fg="#080808" if active else FG_MED)

        def _hover(self, e):
            if self.enabled and self.var.get() != self.value:
                self.lbl.configure(bg=BG4, fg=FG)

        def _click(self, e):
            if not self.enabled:
                return
            self.var.set(self.value)
            if self.cmd:
                self.cmd()

        def pack(self, **kw):
            self.lbl.pack(**kw)

        def disable(self):
            self.enabled = False
            self._refresh()
            self.lbl.configure(cursor="")

    # ── Ana uygulama ─────────────────────────────────────────────────

    class App:
        def __init__(self, root):
            self.root        = root
            self.engine      = Engine()
            self.items       = []
            self.cur         = None
            self.cur_img     = None
            self.cur_mask    = None
            self.cur_result  = None
            self._img_cache  = {}
            self._photo      = None
            self.out_dir     = ""

            self.scale       = 1.0
            self.dx          = 0.0
            self.dy          = 0.0
            self.user_zoomed = False
            self._pan_xy     = (0, 0)

            self.stroke_img_pts    = []
            self.stroke_canvas_pts = []
            self._live_line        = None
            self._resize_job       = None

            self.processing = False
            self.stop_flag  = False

            self._build_ui()
            self._bind_keys()

            if HAS_DND:
                for w in (self.canvas, self.listbox):
                    w.drop_target_register(DND_FILES)
                    w.dnd_bind("<<Drop>>", self._on_drop)

            if not Engine.ai_available():
                self.engine.mode = "fast"
                self.mode_var.set("fast")
                self._rb_ai.disable()
                self.set_status("⚠  AI paketi bulunamadı (torch / simple-lama). "
                                "start.bat ile kurulum yapın — şimdilik Hızlı mod aktif.")
            else:
                self.set_status("Hazır  ·  Fotoğraf ekleyin, silinecek alanları boyayın, ardından İşle'ye basın.")

        # ════ UI kurulumu ════════════════════════════════════════════

        def _build_ui(self):
            r = self.root
            r.title("AI Remove  —  nArt")
            r.geometry("1380x880")
            r.minsize(1100, 700)
            r.configure(bg=BG)

            # ttk (sadece progressbar için)
            st = ttk.Style(r)
            st.theme_use("clam")
            st.configure("Slim.Horizontal.TProgressbar",
                         background="#e0e0e0", troughcolor="#181818",
                         borderwidth=0, thickness=3)

            # ── HEADER ──────────────────────────────────────────────
            hdr = tk.Frame(r, bg=BG2, height=54)
            hdr.pack(fill="x")
            hdr.pack_propagate(False)

            tk.Label(hdr, text="  AI", bg=BG2, fg=FG,
                     font=("Segoe UI", 14, "bold")).pack(side="left", padx=(18, 0), pady=14)
            tk.Label(hdr, text="Remove", bg=BG2, fg=FG_MED,
                     font=("Segoe UI", 14)).pack(side="left")
            tk.Label(hdr, text="   ·   toplu nesne silme", bg=BG2, fg=FG_DIM,
                     font=("Segoe UI", 8)).pack(side="left")

            self.btn_run = flat_btn(hdr, "  İşle ve Kaydet  ",
                                    self.process_all, kind="accent",
                                    padx=16, pady=9)
            self.btn_run.pack(side="right", padx=18, pady=10)
            flat_btn(hdr, "Çıktı Klasörü",
                     self.choose_outdir).pack(side="right", pady=10, padx=(0, 4))

            tk.Frame(r, bg=BORDER, height=1).pack(fill="x")

            # ── TOOL STRIP ──────────────────────────────────────────
            strip = tk.Frame(r, bg=BG)
            strip.pack(fill="x", padx=14, pady=(9, 8))

            # Grup 1 — Dosya
            g1 = tk.Frame(strip, bg=BG)
            group_label(g1, "DOSYA").pack(anchor="w", pady=(0, 3))
            r1 = tk.Frame(g1, bg=BG)
            r1.pack()
            flat_btn(r1, "+ Ekle",   self.add_photos).pack(side="left", padx=(0, 3))
            flat_btn(r1, "× Çıkar",  self.remove_selected, kind="danger").pack(side="left")
            g1.pack(side="left", padx=(0, 14))
            vsep(strip).pack(side="left", fill="y", pady=2, padx=6)

            # Grup 2 — Fırça
            g2 = tk.Frame(strip, bg=BG)
            group_label(g2, "FIRÇA").pack(anchor="w", pady=(0, 3))
            r2 = tk.Frame(g2, bg=BG)
            r2.pack()
            self.tool_var  = tk.StringVar(value="brush")
            self._tb_brush = ToggleBtn(r2, "Fırça", "brush", self.tool_var)
            self._tb_brush.pack(side="left", padx=(0, 2))
            self._tb_erase = ToggleBtn(r2, "Silgi", "erase", self.tool_var)
            self._tb_erase.pack(side="left", padx=(0, 10))

            tk.Label(r2, text="Boyut", bg=BG, fg=FG_DIM,
                     font=("Segoe UI", 8)).pack(side="left", padx=(0, 4))
            self.brush_var   = tk.IntVar(value=36)
            self.brush_scale = tk.Scale(
                r2, from_=4, to=160, orient="horizontal",
                length=110, showvalue=False, command=self._on_brush_change,
                bg=BG, fg=FG, troughcolor=BG3, highlightthickness=0,
                activebackground=ACCENT, sliderrelief="flat", bd=0, sliderlength=14)
            self.brush_scale.set(36)
            self.brush_scale.pack(side="left")
            self.brush_lbl = tk.Label(r2, text="36 px", bg=BG, fg=FG_MED,
                                      font=("Segoe UI", 9), width=5)
            self.brush_lbl.pack(side="left", padx=(4, 0))
            g2.pack(side="left", padx=(0, 14))
            vsep(strip).pack(side="left", fill="y", pady=2, padx=6)

            # Grup 3 — Düzenle
            g3 = tk.Frame(strip, bg=BG)
            group_label(g3, "DÜZENLE").pack(anchor="w", pady=(0, 3))
            r3 = tk.Frame(g3, bg=BG)
            r3.pack()
            flat_btn(r3, "↩ Geri", self.undo).pack(side="left", padx=(0, 3))
            flat_btn(r3, "× Temizle", self.clear_mask).pack(side="left")
            g3.pack(side="left", padx=(0, 14))
            vsep(strip).pack(side="left", fill="y", pady=2, padx=6)

            # Grup 4 — Motor
            g4 = tk.Frame(strip, bg=BG)
            group_label(g4, "MOTOR").pack(anchor="w", pady=(0, 3))
            r4 = tk.Frame(g4, bg=BG)
            r4.pack()
            self.mode_var = tk.StringVar(value="ai")
            self._rb_ai   = ToggleBtn(r4, "AI", "ai",   self.mode_var, self._on_mode)
            self._rb_ai.pack(side="left", padx=(0, 2))
            ToggleBtn(r4, "Hızlı", "fast", self.mode_var, self._on_mode).pack(side="left")
            g4.pack(side="left", padx=(0, 14))

            # Grup 5 — Önizleme (sağa yasla)
            g5 = tk.Frame(strip, bg=BG)
            group_label(g5, "ÖNİZLEME").pack(anchor="w", pady=(0, 3))
            r5 = tk.Frame(g5, bg=BG)
            r5.pack()
            self.result_var = tk.BooleanVar(value=False)
            self._chk_lbl   = tk.Label(r5, text="Sonucu Göster",
                                       bg=BG3, fg=FG_MED,
                                       font=("Segoe UI", 9),
                                       padx=10, pady=5, cursor="hand2")
            self._chk_lbl.pack()
            self._chk_lbl.bind("<Button-1>", self._toggle_result)
            self.result_var.trace_add("write", self._update_chk)
            g5.pack(side="right")

            tk.Frame(r, bg=BORDER, height=1).pack(fill="x")

            # ── GÖVDE ───────────────────────────────────────────────
            body = tk.Frame(r, bg=BG)
            body.pack(fill="both", expand=True)

            # Sidebar
            sidebar = tk.Frame(body, bg=BG2, width=268)
            sidebar.pack(side="left", fill="y")
            sidebar.pack_propagate(False)

            sh = tk.Frame(sidebar, bg=BG2)
            sh.pack(fill="x", padx=12, pady=(12, 6))
            self.count_lbl = tk.Label(sh, text="Henüz fotoğraf yok",
                                      bg=BG2, fg=FG_MED,
                                      font=("Segoe UI", 8, "bold"))
            self.count_lbl.pack(side="left")

            lf = tk.Frame(sidebar, bg=BG3)
            lf.pack(fill="both", expand=True, padx=8, pady=(0, 4))

            self.listbox = tk.Listbox(
                lf, bg=BG3, fg=FG,
                selectbackground=ACCENT_D, selectforeground="#fff",
                activestyle="none", highlightthickness=0,
                borderwidth=0, font=("Segoe UI", 9),
                selectborderwidth=0, relief="flat", cursor="hand2")
            sb2 = tk.Scrollbar(lf, orient="vertical",
                               command=self.listbox.yview,
                               bg=BG3, troughcolor=BG3,
                               activebackground=BG4,
                               highlightthickness=0, bd=0, width=5)
            self.listbox.configure(yscrollcommand=sb2.set)
            self.listbox.pack(side="left", fill="both", expand=True,
                              padx=(4, 0), pady=4)
            sb2.pack(side="right", fill="y", pady=4)
            self.listbox.bind("<<ListboxSelect>>", self._on_select)

            tk.Frame(sidebar, bg=BORDER, height=1).pack(fill="x", padx=8)
            sa = tk.Frame(sidebar, bg=BG2)
            sa.pack(fill="x", padx=12, pady=8)
            self.masked_lbl = tk.Label(sa, text="", bg=BG2, fg=FG_DIM,
                                       font=("Segoe UI", 8))
            self.masked_lbl.pack(anchor="w")

            # Separator
            tk.Frame(body, bg=BORDER, width=1).pack(side="left", fill="y")

            # Canvas
            self.canvas = tk.Canvas(body, bg="#000000",
                                    highlightthickness=0, cursor="crosshair")
            self.canvas.pack(side="left", fill="both", expand=True)
            self.canvas.bind("<Configure>",       self._on_resize)
            self.canvas.bind("<ButtonPress-1>",   self._stroke_start)
            self.canvas.bind("<B1-Motion>",       self._stroke_move)
            self.canvas.bind("<ButtonRelease-1>", self._stroke_end)
            self.canvas.bind("<ButtonPress-3>",   self._pan_start)
            self.canvas.bind("<B3-Motion>",       self._pan_move)
            self.canvas.bind("<ButtonPress-2>",   self._pan_start)
            self.canvas.bind("<B2-Motion>",       self._pan_move)
            self.canvas.bind("<MouseWheel>",      self._on_wheel)
            self.canvas.bind("<Button-4>", lambda e: self._zoom(1.15, e.x, e.y))
            self.canvas.bind("<Button-5>", lambda e: self._zoom(1/1.15, e.x, e.y))
            self.canvas.bind("<Motion>",   self._cursor_move)
            self.canvas.bind("<Leave>",    lambda e: self.canvas.delete("cursor"))

            # ── STATUS BAR ──────────────────────────────────────────
            tk.Frame(r, bg=BORDER, height=1).pack(fill="x")
            sbar = tk.Frame(r, bg=BG2, height=34)
            sbar.pack(fill="x", side="bottom")
            sbar.pack_propagate(False)

            self.status_lbl = tk.Label(sbar, text="", bg=BG2, fg=FG_MED,
                                       font=("Segoe UI", 9), anchor="w")
            self.status_lbl.pack(side="left", fill="x", expand=True, padx=16)

            pf = tk.Frame(sbar, bg=BG2)
            pf.pack(side="right", padx=16)
            self.prog_txt = tk.Label(pf, text="", bg=BG2, fg=FG_DIM,
                                     font=("Segoe UI", 8))
            self.prog_txt.pack(side="left", padx=(0, 8))
            self.progress = ttk.Progressbar(pf, mode="determinate",
                                            length=160,
                                            style="Slim.Horizontal.TProgressbar")
            self.progress.pack(side="left")

        # ── Yardımcılar ──────────────────────────────────────────────

        def _toggle_result(self, e=None):
            self.result_var.set(not self.result_var.get())
            self.render()

        def _update_chk(self, *_):
            active = self.result_var.get()
            self._chk_lbl.configure(bg="#e8e8e8" if active else BG3,
                                    fg="#080808" if active else FG_MED)

        def set_status(self, text):
            self.status_lbl.configure(text=text)

        def _on_mode(self):
            self.engine.mode = self.mode_var.get()

        def _on_brush_change(self, val):
            v = int(float(val))
            self.brush_var.set(v)
            self.brush_lbl.configure(text=f"{v} px")

        def _nudge_brush(self, d):
            v = min(160, max(4, self.brush_var.get() + d))
            self.brush_scale.set(v)

        def _toggle_tool(self):
            self.tool_var.set("erase" if self.tool_var.get() == "brush" else "brush")

        def _bind_keys(self):
            r = self.root
            r.bind("<Control-z>", lambda e: self.undo())
            r.bind("<Delete>",    lambda e: self.remove_selected())
            r.bind("[",           lambda e: self._nudge_brush(-6))
            r.bind("]",           lambda e: self._nudge_brush(+6))
            r.bind("e",           lambda e: self._toggle_tool())
            r.bind("E",           lambda e: self._toggle_tool())

        def _load_cached(self, path):
            if path in self._img_cache:
                img = self._img_cache.pop(path)
            else:
                img = load_image(path)
            self._img_cache[path] = img
            while len(self._img_cache) > 4:
                self._img_cache.pop(next(iter(self._img_cache)))
            return img

        # ── Fotoğraf listesi ─────────────────────────────────────────

        def add_photos(self):
            paths = filedialog.askopenfilenames(
                title="Fotoğraf seç",
                filetypes=[("Görseller",
                            " ".join("*" + e for e in SUPPORTED_EXT)),
                           ("Tümü", "*.*")])
            self._add_paths(paths)

        def _on_drop(self, event):
            self._add_paths(self.root.tk.splitlist(event.data))

        def _add_paths(self, paths):
            added    = 0
            existing = {it.path for it in self.items}
            for p in paths:
                p = p.strip("{}")
                if os.path.isdir(p):
                    for f in sorted(os.listdir(p)):
                        fp = os.path.join(p, f)
                        if fp.lower().endswith(SUPPORTED_EXT) and fp not in existing:
                            self.items.append(PhotoItem(fp))
                            existing.add(fp)
                            added += 1
                elif p.lower().endswith(SUPPORTED_EXT) and p not in existing:
                    self.items.append(PhotoItem(p))
                    existing.add(p)
                    added += 1
            if added:
                self.refresh_list()
                if self.cur is None:
                    self.listbox.selection_clear(0, "end")
                    self.listbox.selection_set(0)
                    self._on_select()
                self.set_status(f"{added} fotoğraf eklendi.")

        def remove_selected(self):
            sel = list(self.listbox.curselection())
            if not sel:
                return
            for i in reversed(sel):
                it = self.items.pop(i)
                self._img_cache.pop(it.path, None)
                if it is self.cur:
                    self.cur        = None
                    self.cur_img    = None
                    self.cur_mask   = None
                    self.cur_result = None
            self.refresh_list()
            self.render()

        def refresh_list(self):
            sel = self.listbox.curselection()
            self.listbox.delete(0, "end")
            for it in self.items:
                it.refresh_status()
                self.listbox.insert("end", "  " + it.label())
                self.listbox.itemconfigure("end",
                                           foreground=STATUS_COLOR[it.status])
            n      = len(self.items)
            masked = sum(1 for it in self.items if it.strokes)
            done   = sum(1 for it in self.items if it.status == "tamam")
            self.count_lbl.configure(
                text=f"{n} fotoğraf  ·  {masked} işaretli" if n
                else "Henüz fotoğraf yok")
            self.masked_lbl.configure(
                text=f"✓ {done} tamamlandı" if done else "")
            if sel:
                i = min(sel[0], len(self.items) - 1)
                if i >= 0:
                    self.listbox.selection_set(i)

        def _on_select(self, event=None):
            sel = self.listbox.curselection()
            if not sel:
                return
            it = self.items[sel[0]]
            if it is self.cur:
                return
            self.cur = it
            try:
                self.cur_img = self._load_cached(it.path)
            except Exception as e:
                messagebox.showerror("Hata", f"{it.name} açılamadı:\n{e}")
                return
            it.size         = self.cur_img.size
            self.cur_mask   = build_mask(it, it.size)
            self.cur_result = None
            self.user_zoomed = False
            self._fit()
            self.render()

        # ── Görünüm / Render ─────────────────────────────────────────

        def _fit(self):
            if not self.cur_img:
                return
            cw = max(1, self.canvas.winfo_width())
            ch = max(1, self.canvas.winfo_height())
            W, H = self.cur_img.size
            self.scale = min(cw / W, ch / H)
            self.dx    = (cw - W * self.scale) / 2
            self.dy    = (ch - H * self.scale) / 2

        def _clamp_view(self):
            if not self.cur_img:
                return
            cw = max(1, self.canvas.winfo_width())
            ch = max(1, self.canvas.winfo_height())
            W, H = self.cur_img.size
            iw, ih = W * self.scale, H * self.scale
            self.dx = (cw - iw) / 2 if iw <= cw else min(0, max(cw - iw, self.dx))
            self.dy = (ch - ih) / 2 if ih <= ch else min(0, max(ch - ih, self.dy))

        def _on_resize(self, event):
            if self._resize_job:
                self.root.after_cancel(self._resize_job)
            self._resize_job = self.root.after(60, self._resize_apply)

        def _resize_apply(self):
            self._resize_job = None
            if self.cur_img and not self.user_zoomed:
                self._fit()
            self._clamp_view()
            self.render()

        def _on_wheel(self, event):
            factor = 1.15 ** (event.delta / 120)
            self._zoom(factor, event.x, event.y)

        def _zoom(self, factor, cx, cy):
            if not self.cur_img:
                return
            new_scale = min(16.0, max(0.02, self.scale * factor))
            if abs(new_scale - self.scale) < 1e-6:
                return
            self.dx    = cx - (cx - self.dx) * (new_scale / self.scale)
            self.dy    = cy - (cy - self.dy) * (new_scale / self.scale)
            self.scale = new_scale
            self.user_zoomed = True
            self._clamp_view()
            self.render()

        def _pan_start(self, event):
            self._pan_xy = (event.x, event.y)

        def _pan_move(self, event):
            px, py   = self._pan_xy
            self.dx += event.x - px
            self.dy += event.y - py
            self._pan_xy     = (event.x, event.y)
            self.user_zoomed = True
            self._clamp_view()
            self.render()

        def _c2i(self, cx, cy):
            return (cx - self.dx) / self.scale, (cy - self.dy) / self.scale

        def render(self):
            c = self.canvas
            c.delete("img")
            if not self.cur_img:
                c.delete("all")
                cw = c.winfo_width()  // 2
                ch = c.winfo_height() // 2
                c.create_text(cw, ch - 14,
                              text="Fotoğrafları buraya sürükleyin",
                              fill="#222222", font=("Segoe UI", 13), tags="img")
                c.create_text(cw, ch + 12,
                              text="veya  + Ekle  düğmesini kullanın",
                              fill="#1a1a1a", font=("Segoe UI", 9), tags="img")
                return

            show_result = (self.result_var.get() and self.cur and
                           self.cur.status == "tamam" and
                           self.cur.out_path and os.path.exists(self.cur.out_path))
            if show_result and self.cur_result is None:
                try:
                    self.cur_result = load_image(self.cur.out_path)
                except Exception:
                    show_result = False
            base = self.cur_result if show_result else self.cur_img

            cw   = max(1, c.winfo_width())
            ch   = max(1, c.winfo_height())
            W, H = base.size
            s    = self.scale

            x0 = max(0, int((-self.dx) / s))
            y0 = max(0, int((-self.dy) / s))
            x1 = min(W, int((cw - self.dx) / s) + 2)
            y1 = min(H, int((ch - self.dy) / s) + 2)
            if x1 <= x0 or y1 <= y0:
                return

            dw = max(1, int(round((x1 - x0) * s)))
            dh = max(1, int(round((y1 - y0) * s)))
            resample = Image.LANCZOS if s < 1 else Image.NEAREST
            disp     = base.crop((x0, y0, x1, y1)).resize((dw, dh), resample)

            if not show_result and self.cur_mask is not None:
                mk      = self.cur_mask.crop((x0, y0, x1, y1)).resize(
                              (dw, dh), Image.NEAREST)
                overlay = Image.new("RGBA", (dw, dh), (255, 59, 92, 0))
                overlay.putalpha(mk.point(lambda v: 115 if v > 127 else 0))
                disp    = disp.convert("RGBA")
                disp.alpha_composite(overlay)

            self._photo = ImageTk.PhotoImage(disp)
            c.create_image(int(self.dx + x0 * s), int(self.dy + y0 * s),
                           anchor="nw", image=self._photo, tags="img")
            c.tag_lower("img")

        # ── Fırça ────────────────────────────────────────────────────

        def _cursor_move(self, event):
            c = self.canvas
            c.delete("cursor")
            if not self.cur_img:
                return
            d     = self.brush_var.get()
            color = RED if self.tool_var.get() == "brush" else "#4a9fff"
            c.create_oval(event.x - d/2, event.y - d/2,
                          event.x + d/2, event.y + d/2,
                          outline=color, width=2, tags="cursor")

        def _stroke_start(self, event):
            if not self.cur_img or self.processing:
                return
            self.stroke_img_pts    = [self._c2i(event.x, event.y)]
            self.stroke_canvas_pts = [event.x, event.y, event.x + 1, event.y + 1]
            self._draw_live()

        def _stroke_move(self, event):
            if not self.stroke_img_pts:
                return
            lx, ly = self.stroke_canvas_pts[-2], self.stroke_canvas_pts[-1]
            if (event.x - lx) ** 2 + (event.y - ly) ** 2 < 4:
                return
            self.stroke_canvas_pts += [event.x, event.y]
            self.stroke_img_pts.append(self._c2i(event.x, event.y))
            self._draw_live()
            self._cursor_move(event)

        def _draw_live(self):
            c = self.canvas
            if self._live_line:
                c.delete(self._live_line)
            color = RED if self.tool_var.get() == "brush" else "#4a9fff"
            self._live_line = c.create_line(
                *self.stroke_canvas_pts, fill=color,
                width=max(1, self.brush_var.get()),
                capstyle="round", joinstyle="round",
                smooth=True, stipple="gray50")

        def _stroke_end(self, event):
            if not self.stroke_img_pts or not self.cur:
                return
            radius = self.brush_var.get() / (2 * self.scale)
            erase  = self.tool_var.get() == "erase"
            self.cur.strokes.append(Stroke(self.stroke_img_pts, radius, erase))
            if self.cur.status in ("tamam", "hata"):
                self.cur.status = "maskeli"
            self.stroke_img_pts    = []
            self.stroke_canvas_pts = []
            if self._live_line:
                self.canvas.delete(self._live_line)
                self._live_line = None
            self.cur_mask = build_mask(self.cur, self.cur_img.size)
            self.refresh_list()
            self.render()

        def undo(self):
            if not self.cur or not self.cur.strokes:
                return
            self.cur.strokes.pop()
            self.cur_mask = build_mask(self.cur, self.cur_img.size)
            self.refresh_list()
            self.render()

        def clear_mask(self):
            if not self.cur or not self.cur.strokes:
                return
            self.cur.strokes.clear()
            self.cur_mask = build_mask(self.cur, self.cur_img.size)
            self.refresh_list()
            self.render()

        # ── Toplu işleme ──────────────────────────────────────────────

        def choose_outdir(self):
            d = filedialog.askdirectory(title="Çıktı klasörü seç")
            if d:
                self.out_dir = d
                self.set_status(f"Çıktı klasörü: {d}")

        def _default_outdir(self):
            base = os.path.dirname(self.items[0].path) if self.items else os.getcwd()
            return os.path.join(base, "removed_output")

        def process_all(self):
            if self.processing:
                self.stop_flag = True
                self.set_status("Durduruluyor…  (mevcut fotoğraf tamamlanınca durur)")
                return
            todo = [it for it in self.items if it.strokes and it.status != "tamam"]
            redo = [it for it in self.items if it.strokes and it.status == "tamam"]
            if not todo and redo:
                if messagebox.askyesno("Yeniden işle",
                                       "İşaretli fotoğrafların hepsi zaten işlendi. "
                                       "Yeniden işlensin mi?"):
                    for it in redo:
                        it.status = "maskeli"
                    todo = redo
            if not todo:
                messagebox.showinfo(
                    "Bölge yok",
                    "Önce en az bir fotoğrafta silinecek alanları fırçayla boyayın.")
                return

            out_dir = self.out_dir or self._default_outdir()
            try:
                os.makedirs(out_dir, exist_ok=True)
            except Exception as e:
                messagebox.showerror("Hata", f"Çıktı klasörü oluşturulamadı:\n{e}")
                return
            self.out_dir = out_dir

            self.processing = True
            self.stop_flag  = False
            self.btn_run.configure(text="  Durdur  ")
            self.progress.configure(maximum=len(todo), value=0)
            threading.Thread(target=self._worker, args=(todo, out_dir),
                             daemon=True).start()

        def _ui(self, fn, *a, **kw):
            self.root.after(0, lambda: fn(*a, **kw))

        def _worker(self, todo, out_dir):
            ok = err = 0
            t0 = time.time()
            for i, it in enumerate(todo, 1):
                if self.stop_flag:
                    break
                self._ui(self.set_status,
                         f"({i}/{len(todo)})  {it.name}  işleniyor…")
                self._ui(self.prog_txt.configure, text=f"{i} / {len(todo)}")
                try:
                    img  = load_image(it.path)
                    mask = build_mask(it, img.size)
                    res  = self.engine.inpaint(
                        img, mask,
                        lambda t: self._ui(self.set_status,
                                           f"({i}/{len(todo)})  {it.name}  —  {t}"))
                    it.out_path = self._save(res, it.path, out_dir)
                    it.status   = "tamam"
                    it.error    = ""
                    ok += 1
                    if it is self.cur:
                        self.cur_result = None
                except Exception as e:
                    it.status = "hata"
                    it.error  = str(e)
                    err += 1
                    traceback.print_exc()
                self._ui(self.progress.configure, value=i)
                self._ui(self.refresh_list)
                self._ui(self.render)
            dt = time.time() - t0
            self._ui(self._done, ok, err, out_dir, dt)

        @staticmethod
        def _save(img, src_path, out_dir):
            stem, ext = os.path.splitext(os.path.basename(src_path))
            ext = ".png" if ext.lower() == ".png" else ".jpg"
            out = os.path.join(out_dir, f"{stem}_temiz{ext}")
            n   = 2
            while os.path.exists(out):
                out = os.path.join(out_dir, f"{stem}_temiz_{n}{ext}")
                n  += 1
            if ext == ".png":
                img.save(out)
            else:
                img.save(out, quality=95)
            return out

        def _done(self, ok, err, out_dir, dt):
            self.processing = False
            self.stop_flag  = False
            self.btn_run.configure(text="  İşle ve Kaydet  ")
            self.prog_txt.configure(text="")
            msg = f"✓  {ok} fotoğraf işlendi"
            if err:
                msg += f"  ·  ⚠ {err} hata"
            msg += f"  ·  {dt:.0f} sn  ·  {out_dir}"
            self.set_status(msg)
            if ok and messagebox.askyesno(
                    "Tamamlandı",
                    f"{ok} fotoğraf işlendi ve kaydedildi.\n\n"
                    f"{out_dir}\n\nKlasörü açmak ister misiniz?"):
                self._open_folder(out_dir)

        @staticmethod
        def _open_folder(path):
            try:
                if sys.platform.startswith("win"):
                    os.startfile(path)  # noqa
                elif sys.platform == "darwin":
                    import subprocess
                    subprocess.Popen(["open", path])
                else:
                    import subprocess
                    subprocess.Popen(["xdg-open", path])
            except Exception:
                pass

    root = RootClass()
    App(root)
    root.mainloop()


if __name__ == "__main__":
    run_gui()
