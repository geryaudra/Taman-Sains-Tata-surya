import sys
import numpy as np
import matplotlib

if any(a in sys.argv for a in ("--test", "--bukti", "--dokumentasi")):
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.widgets import Button, CheckButtons, RadioButtons, Slider
from matplotlib.animation import FuncAnimation
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from mpl_toolkits.mplot3d import proj3d
import itertools
import os
import time

plt.rcParams["toolbar"] = "None"
for _k in list(plt.rcParams.keys()):
    if _k.startswith("keymap.") and _k not in ("keymap.quit", "keymap.quit_all", "keymap.fullscreen"):
        plt.rcParams[_k] = []

# =============================================================================
# 1. PARAMETER SCENE  (satuan: 1 unit = ukuran relatif, bukan skala nyata)
# =============================================================================
R_MATAHARI, R_BUMI, R_BULAN, R_MARS = 1.8, 0.55, 0.20, 0.40
JARAK_BUMI, JARAK_MARS = 6.5, 9.8
JARAK_BULAN, JARAK_SATELIT, JARAK_WAHANA = 1.25, 0.95, 12.6
TILT_BUMI, TILT_BULAN, TILT_SATELIT, TILT_MARS, TILT_WAHANA = 23.5, 5.1, 55.0, 25.0, 16.0

# Periode (detik simulasi pada kecepatan 1x) -> langkah animasi terdefinisi
PERIODE = dict(
    matahari_rotasi=20.0, bumi_revolusi=36.0, bumi_rotasi=2.0, bulan_revolusi=3.0,
    satelit_revolusi=1.2, mars_revolusi=67.7, mars_rotasi=2.05, wahana_revolusi=90.0,
    panel_ayun=6.0,
)
DT = 1.0 / 25.0          
VIEW_AWAL = dict(elev=28, azim=-62)
ZOOM_AWAL = 1.45

# Warna antarmuka
BG, PANEL, TEKS, REDUP, AKSEN = "#05070f", "#0e1424", "#e6e9f5", "#8f98b5", "#ffcc33"
BTN, BTN_H = "#1c2748", "#34508f"


# =============================================================================
# 2. MATRIKS TRANSFORMASI 4x4 (koordinat homogen)
# =============================================================================
def mat_T(v):
    M = np.eye(4); M[:3, 3] = v; return M

def mat_S(s):
    return np.diag([s[0], s[1], s[2], 1.0])

def mat_Rx(a):
    c, s = np.cos(a), np.sin(a); M = np.eye(4)
    M[1, 1], M[1, 2], M[2, 1], M[2, 2] = c, -s, s, c; return M

def mat_Ry(a):
    c, s = np.cos(a), np.sin(a); M = np.eye(4)
    M[0, 0], M[0, 2], M[2, 0], M[2, 2] = c, s, -s, c; return M

def mat_Rz(a):
    c, s = np.cos(a), np.sin(a); M = np.eye(4)
    M[0, 0], M[0, 1], M[1, 0], M[1, 1] = c, -s, s, c; return M


# =============================================================================
# 3. PRIMITIF 3D: bola, balok, silinder, kerucut 
# =============================================================================
class Mesh:
    """Kumpulan permukaan segiempat (F,4,3) + warna dasar tiap permukaan (F,3)."""
    def __init__(self, faces, base, bulat=False):
        self.faces = np.asarray(faces, float)
        self.base = np.asarray(base, float)
        self.centers = self.faces.mean(axis=1)
        if bulat:                                   # bola: normal = arah dari pusat
            n = self.centers.copy()
        else:                                       # bentuk cembung: normal dari diagonal
            n = np.cross(self.faces[:, 2] - self.faces[:, 0], self.faces[:, 3] - self.faces[:, 1])
            arah_luar = self.centers - self.faces.reshape(-1, 3).mean(axis=0)
            n[np.sum(n * arah_luar, axis=1) < 0] *= -1
        self.normals = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)


def mesh_bola(n_lon, n_lat, fungsi_warna):
    lon = np.linspace(0, 2 * np.pi, n_lon + 1)
    lat = np.linspace(-np.pi / 2, np.pi / 2, n_lat + 1)
    P = lambda i, j: (np.cos(lat[j]) * np.cos(lon[i]), np.cos(lat[j]) * np.sin(lon[i]), np.sin(lat[j]))
    faces, warna = [], []
    for i in range(n_lon):
        for j in range(n_lat):
            faces.append([P(i, j), P(i + 1, j), P(i + 1, j + 1), P(i, j + 1)])
            warna.append(fungsi_warna((lon[i] + lon[i + 1]) / 2, (lat[j] + lat[j + 1]) / 2))
    return Mesh(faces, warna, bulat=True)


def mesh_balok(warna):
    v = np.array([[x, y, z] for x in (-.5, .5) for y in (-.5, .5) for z in (-.5, .5)])
    idx = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    return Mesh([v[list(i)] for i in idx], [warna] * 6)


def mesh_silinder(warna, n=14):
    a = np.linspace(0, 2 * np.pi, n + 1)
    p = lambda i, z: (.5 * np.cos(a[i]), .5 * np.sin(a[i]), z)
    faces = []
    for i in range(n):
        faces.append([p(i, -.5), p(i + 1, -.5), p(i + 1, .5), p(i, .5)])
        faces.append([(0, 0, .5), p(i, .5), p(i + 1, .5), p(i + 1, .5)])  
        faces.append([(0, 0, -.5), p(i + 1, -.5), p(i, -.5), p(i, -.5)])     
    return Mesh(faces, [warna] * len(faces))


def mesh_kerucut(warna, n=16):
    a = np.linspace(0, 2 * np.pi, n + 1)
    p = lambda i: (.5 * np.cos(a[i]), .5 * np.sin(a[i]), -.5)
    faces = []
    for i in range(n):
        faces.append([p(i), p(i + 1), (0, 0, .5), (0, 0, .5)])              
        faces.append([(0, 0, -.5), p(i + 1), p(i), p(i)])                  
    return Mesh(faces, [warna] * len(faces))


# --- tekstur sederhana per permukaan bola ---------
def warna_bumi(lon, lat):
    if abs(lat) > 1.2:
        return (0.95, 0.97, 1.00)                                             
    darat = np.sin(2 * lon + .5) * np.cos(1.5 * lat) + .6 * np.sin(3 * lon - 1) * np.sin(2 * lat + .3) > .45
    return (0.20, 0.62, 0.28) if darat else (0.10, 0.36, 0.82)

def warna_mars(lon, lat):
    if abs(lat) > 1.25:
        return (0.95, 0.93, 0.90)
    gelap = np.sin(3 * lon + 1) * np.cos(2 * lat) + .5 * np.sin(5 * lon) > .5
    return (0.55, 0.22, 0.12) if gelap else (0.82, 0.37, 0.19)

def warna_bulan(lon, lat):
    kawah = np.sin(4 * lon) * np.sin(5 * lat + .4) + .5 * np.sin(2 * lon + 1) > .45
    return (0.46, 0.46, 0.50) if kawah else (0.75, 0.75, 0.78)

def warna_matahari(lon, lat):
    bintik = np.sin(3 * lon + .5) * np.sin(4 * lat) > .62
    return (1.0, 0.52, 0.05) if bintik else (1.0, 0.83, 0.18)


# =============================================================================
# 4. GRAF SCENE: Node dengan relasi induk-anak
# =============================================================================
class Node:
    """
    Satu simpul hierarki.  M_lokal = T(position) . T(pivot) . R . T(-pivot) . S
    R = Rz . Ry . Rx  (rot = (rx, ry, rz) dalam radian).
    M_dunia = M_dunia(induk) . M_lokal   -> transformasi induk otomatis ikut ke anak.
    """
    def __init__(self, nama, induk=None, mesh=None, emisif=False,
                 position=(0, 0, 0), rot=(0, 0, 0), scale=(1, 1, 1), pivot=(0, 0, 0)):
        self.nama, self.induk, self.anak, self.mesh, self.emisif = nama, induk, [], mesh, emisif
        self.position = np.array(position, float)
        self.rot = np.array(rot, float)
        self.scale = np.array(scale if np.ndim(scale) else (scale,) * 3, float)
        self.pivot = np.array(pivot, float)
        self.world = np.eye(4)
        if induk is not None:
            induk.anak.append(self)

    def lokal(self):
        R = mat_Rz(self.rot[2]) @ mat_Ry(self.rot[1]) @ mat_Rx(self.rot[0])
        return mat_T(self.position) @ mat_T(self.pivot) @ R @ mat_T(-self.pivot) @ mat_S(self.scale)

    def update(self, world_induk=None):
        W = np.eye(4) if world_induk is None else world_induk
        self.world = W @ self.lokal()
        for a in self.anak:
            a.update(self.world)

    def pos_dunia(self):
        return self.world[:3, 3].copy()

    def cetak(self, tingkat=0, keluar=print):
        keluar("    " * tingkat + ("+-- " if tingkat else "") + self.nama + ("  [mesh]" if self.mesh else ""))
        for a in self.anak:
            a.cetak(tingkat + 1, keluar)


class Skena:
    """Membangun seluruh objek + hierarki, dan menghitung warna berarsir (shading)."""
    def __init__(self):
        self.n, self.mesh_nodes = {}, []
        d = np.radians
        n = self._buat
        root = n("Semesta", None)
        # Matahari (bola emisif, tidak diarsir)
        n("Matahari", root, mesh_bola(20, 12, warna_matahari), emisif=True, scale=R_MATAHARI)
        # ---- Sistem Bumi (objek majemuk 1) ----
        n("OrbitBumi", root)
        n("SistemBumi", self.n["OrbitBumi"], position=(JARAK_BUMI, 0, 0))
        n("KemiringanBumi", self.n["SistemBumi"], rot=(d(TILT_BUMI), 0, 0))
        n("Bumi", self.n["KemiringanBumi"], mesh_bola(24, 14, warna_bumi), scale=R_BUMI)
        n("KemiringanOrbitBulan", self.n["SistemBumi"], rot=(d(TILT_BULAN), 0, 0))
        n("OrbitBulan", self.n["KemiringanOrbitBulan"])
        n("Bulan", self.n["OrbitBulan"], mesh_bola(16, 10, warna_bulan), position=(JARAK_BULAN, 0, 0), scale=R_BULAN)
        # ---- Satelit buatan (objek majemuk 2) ----
        n("KemiringanOrbitSatelit", self.n["SistemBumi"], rot=(d(TILT_SATELIT), 0, 0))
        n("OrbitSatelit", self.n["KemiringanOrbitSatelit"])
        n("Satelit", self.n["OrbitSatelit"], position=(JARAK_SATELIT, 0, 0))
        n("BadanSatelit", self.n["Satelit"], mesh_balok((0.92, 0.80, 0.30)), scale=(.12, .12, .12))
        n("PanelSatelitKiri", self.n["Satelit"], mesh_balok((0.18, 0.38, 0.90)),
          position=(-.21, 0, 0), pivot=(.15, 0, 0), scale=(.30, .10, .012))
        n("PanelSatelitKanan", self.n["Satelit"], mesh_balok((0.18, 0.38, 0.90)),
          position=(.21, 0, 0), pivot=(-.15, 0, 0), scale=(.30, .10, .012))
        # ---- Planet tambahan: Mars ----
        n("OrbitMars", root)
        n("KemiringanMars", self.n["OrbitMars"], position=(JARAK_MARS, 0, 0), rot=(d(TILT_MARS), 0, 0))
        n("Mars", self.n["KemiringanMars"], mesh_bola(20, 12, warna_mars), scale=R_MARS)
        # ---- Wahana pengamat (objek majemuk 3) ----
        n("KemiringanOrbitWahana", root, rot=(d(TILT_WAHANA), 0, 0))
        n("OrbitWahana", self.n["KemiringanOrbitWahana"])
        n("Wahana", self.n["OrbitWahana"], position=(JARAK_WAHANA, 0, 0))
        n("BadanWahana", self.n["Wahana"], mesh_silinder((0.86, 0.87, 0.92)), scale=(.40, .40, .70))
        n("ParabolaWahana", self.n["Wahana"], mesh_kerucut((0.93, 0.76, 0.20)), position=(0, 0, .52), scale=(.58, .58, .34))
        n("PanelWahanaKiri", self.n["Wahana"], mesh_balok((0.15, 0.30, 0.78)),
          position=(-.70, 0, 0), pivot=(.50, 0, 0), scale=(1.0, .32, .03))
        n("PanelWahanaKanan", self.n["Wahana"], mesh_balok((0.15, 0.30, 0.78)),
          position=(.70, 0, 0), pivot=(-.50, 0, 0), scale=(1.0, .32, .03))
        self.root = root
        self.set_waktu(0.0)

    def _buat(self, nama, induk, mesh=None, **kw):
        nd = Node(nama, induk, mesh, **kw)
        self.n[nama] = nd
        if mesh is not None:
            self.mesh_nodes.append(nd)
        return nd

    # ---- animasi berbasis waktu: semua sudut adalah fungsi dari t -------------
    def set_waktu(self, t):
        P, n, tp = PERIODE, self.n, 2 * np.pi
        th_b = tp * t / P["bumi_revolusi"]
        th_m = tp * t / P["mars_revolusi"]
        n["Matahari"].rot[2] = tp * t / P["matahari_rotasi"]
        n["OrbitBumi"].rot[2] = th_b                              # revolusi Bumi (membawa seluruh SistemBumi)
        n["KemiringanBumi"].rot[2] = -th_b                        # sumbu Bumi tetap menunjuk arah ruang yang sama
        n["Bumi"].rot[2] = tp * t / P["bumi_rotasi"]              # rotasi Bumi (hanya Bumi)
        n["KemiringanOrbitBulan"].rot[2] = -th_b
        n["OrbitBulan"].rot[2] = tp * t / P["bulan_revolusi"]     # revolusi Bulan
        n["KemiringanOrbitSatelit"].rot[2] = -th_b
        n["OrbitSatelit"].rot[2] = tp * t / P["satelit_revolusi"]
        n["OrbitMars"].rot[2] = th_m
        n["KemiringanMars"].rot[2] = -th_m
        n["Mars"].rot[2] = tp * t / P["mars_rotasi"]
        n["OrbitWahana"].rot[2] = tp * t / P["wahana_revolusi"]
        ayun = 0.45 * np.sin(tp * t / P["panel_ayun"])         
        n["PanelSatelitKiri"].rot[1], n["PanelSatelitKanan"].rot[1] = ayun * .6, -ayun * .6
        n["PanelWahanaKiri"].rot[1], n["PanelWahanaKanan"].rot[1] = ayun, -ayun
        self.root.update()

    # ---- warna berarsir (shading Lambert) ---------------------------------------
    def shade(self, nd, mode):
        M, m = nd.world, nd.mesh
        A, tpos = M[:3, :3], M[:3, 3]
        v = m.faces @ A.T + tpos
        if nd.emisif:
            return v, m.base
        c = m.centers @ A.T + tpos
        nr = m.normals @ np.linalg.inv(A)
        nr /= np.linalg.norm(nr, axis=1, keepdims=True)
        if mode == "matahari":     
            L = self.n["Matahari"].pos_dunia() - c
            L /= np.linalg.norm(L, axis=1, keepdims=True)
            k = 0.10 + 0.95 * np.clip(np.sum(nr * L, axis=1), 0, 1)
        else:                       
            L = np.array([.4, -.5, .8]); L /= np.linalg.norm(L)
            k = 0.45 + 0.65 * np.clip(nr @ L, 0, 1)
        return v, np.clip(m.base * k[:, None], 0, 1)

    def render(self, mode):
        V, C = zip(*(self.shade(nd, mode) for nd in self.mesh_nodes))
        return np.concatenate(V), np.concatenate(C)


# =============================================================================
# 5. APLIKASI (jendela, kontrol, animasi)
# =============================================================================
class Aplikasi:
    def __init__(self):
        self.skena = Skena()
        self.t, self.speed, self.running = 0.0, 1.0, True
        self.projection, self.cahaya = "Perspektif", "matahari"
        self.zoom = ZOOM_AWAL
        self.ani = None
        self._bangun_figure()
        self._bangun_artist()
        self._bangun_panel()
        self.refresh()

    def _bangun_figure(self):
        self.fig = plt.figure(figsize=(14, 7.8), facecolor=BG)
        try:
            self.fig.canvas.manager.set_window_title("Taman Sains Tata Surya - Grafika Komputer")
        except Exception:
            pass
        rng = np.random.default_rng(7)                          
        self.ax_bg = self.fig.add_axes([0, 0, 1, 1], zorder=0)
        self.ax_bg.set_axis_off(); self.ax_bg.set_navigate(False)
        self.ax_bg.set_xlim(0, 1); self.ax_bg.set_ylim(0, 1)
        self.ax_bg.scatter(rng.random(260), rng.random(260), s=rng.random(260) * 2.2 + .2,
                           c="white", alpha=.55, linewidths=0)

        self.ax = self.fig.add_axes([0.0, 0.0, 0.71, 1.0], projection="3d", zorder=1)
        self.ax.set_facecolor("none"); self.ax.set_axis_off()
        L = 14.0
        self.ax.set_xlim(-L, L); self.ax.set_ylim(-L, L); self.ax.set_zlim(-.55 * L, .55 * L)
        self.ax.view_init(**VIEW_AWAL)
        self._terapkan_proyeksi()
        self._terapkan_zoom()

        self.fig.text(0.012, 0.012,
                      "Skala & periode disederhanakan: 1 tahun Bumi = 36 dtk | 1 rotasi Bumi = 2 dtk | "
                      "1 revolusi Bulan = 3 dtk | ukuran & jarak tidak sesuai skala nyata.",
                      color=REDUP, fontsize=8)
        self.fig.text(0.012, 0.965, "Seret mouse kiri untuk memutar kamera  |  klik kanan + seret untuk zoom",
                      color=REDUP, fontsize=9)

    def _terapkan_proyeksi(self):
        if self.projection == "Ortografis":
            self.ax.set_proj_type("ortho")
        else:
            self.ax.set_proj_type("persp", focal_length=0.35)

    def _terapkan_zoom(self):
        self.ax.set_box_aspect((1, 1, .55), zoom=self.zoom)

    def _bangun_artist(self):
        v, c = self.skena.render(self.cahaya)
        self.poly = Poly3DCollection(v, facecolors=c, edgecolors=c, linewidths=0.4)
        self.ax.add_collection3d(self.poly)

        # lintasan orbit: (node induk bidang orbit, radius, warna)
        spek = [("Semesta", JARAK_BUMI, "#5fb4ff"), ("Semesta", JARAK_MARS, "#ff8c66"),
                ("KemiringanOrbitWahana", JARAK_WAHANA, "#b6e07a"),
                ("KemiringanOrbitBulan", JARAK_BULAN, "#cfd3e0"),
                ("KemiringanOrbitSatelit", JARAK_SATELIT, "#ffd75e")]
        a = np.linspace(0, 2 * np.pi, 121)
        self.orbit = []
        for nama, r, w in spek:
            pts = np.stack([r * np.cos(a), r * np.sin(a), 0 * a, 1 + 0 * a], axis=1)
            ln, = self.ax.plot([], [], [], color=w, lw=1.0, alpha=.65)
            self.orbit.append((ln, nama, pts))

        # penanda sumbu rotasi: (node, setengah panjang lokal, warna)
        self.sumbu = []
        for nama, h, w in [("Matahari", 1.55, "#ffe066"), ("KemiringanBumi", 1.0, "#ff5577"),
                           ("KemiringanMars", 0.75, "#ff5577")]:
            pts = np.array([[0, 0, -h, 1], [0, 0, h, 1]], float)
            ln, = self.ax.plot([], [], [], color=w, lw=1.8)
            tip, = self.ax.plot([], [], [], color=w, marker="o", ms=4, ls="none")
            self.sumbu.append((ln, tip, nama, pts))

        # label nama benda: (teks, node, offset z)
        self.label = []
        for teks, nama, dz in [("Matahari", "Matahari", 3.0), ("Bumi", "Bumi", 1.3), ("Bulan", "Bulan", .65),
                               ("Mars", "Mars", .95), ("Satelit", "Satelit", -.75), ("Wahana Pengamat", "Wahana", 1.0)]:
            tx = self.ax.text(0, 0, 0, teks, color="white", fontsize=8.5, ha="center", fontweight="bold")
            self.label.append((tx, nama, dz))

    def _bangun_panel(self):
        PX, PY, PW, PH = 0.72, 0.02, 0.272, 0.96
        R = lambda x, y, w, h: [PX + x * PW, PY + y * PH, w * PW, h * PH]     # koordinat relatif panel
        panel = self.fig.add_axes([PX, PY, PW, PH], facecolor=PANEL, zorder=2)
        panel.set_xticks([]); panel.set_yticks([]); panel.set_navigate(False)
        for s in panel.spines.values():
            s.set_color("#27325a")
        T = lambda x, y, s, **k: panel.text(x, y, s, transform=panel.transAxes, **k)
        T(.5, .958, "TAMAN SAINS TATA SURYA", color=AKSEN, fontsize=13.5, fontweight="bold", ha="center")
        T(.5, .928, "Tugas Besar Grafika Komputer  |  Pilihan 3", color=REDUP, fontsize=8, ha="center")
        self.status = T(.05, .915, "", color=TEKS, fontsize=8.2, family="monospace", va="top", linespacing=1.35)

        def bagian(y, s):
            T(.05, y, s, color=AKSEN, fontsize=8, fontweight="bold", va="center")

        def tombol(rect, label, cb):
            ax = self.fig.add_axes(R(*rect), zorder=3)
            b = Button(ax, label, color=BTN, hovercolor=BTN_H)
            b.label.set_color(TEKS); b.label.set_fontsize(8.5)
            b.on_clicked(lambda _e: cb()); return b

        bagian(.718, "ANIMASI")
        self.b_jeda = tombol((.05, .655, .43, .050), "Jeda  (Spasi)", self.toggle_pause)
        self.b_ulang = tombol((.52, .655, .43, .050), "Ulang Waktu  (T)", self.reset_waktu)
        bagian(.632, "KAMERA")
        tombol((.05, .572, .28, .050), "Atas (1)", lambda: self.set_view("atas"))
        tombol((.36, .572, .28, .050), "Samping (2)", lambda: self.set_view("samping"))
        tombol((.67, .572, .28, .050), "Serong (3)", lambda: self.set_view("serong"))
        tombol((.05, .510, .43, .050), "Reset Tampilan (R)", self.reset_view)
        tombol((.52, .510, .43, .050), "Simpan Gambar", self.simpan_gambar)

        bagian(.485, "PROYEKSI (P)")
        T(.52, .485, "CAHAYA (L)", color=AKSEN, fontsize=8, fontweight="bold", va="center")
        self.radio_proj = self._radio(R(.05, .385, .44, .085), ["Perspektif", "Ortografis"], self.set_projection)
        self.radio_cahaya = self._radio(R(.52, .385, .45, .085), ["Matahari", "Studio"],
                                        lambda s: self.set_cahaya(s.lower()))

        bagian(.360, "TAMPILKAN")
        self.cek = self._cek(R(.05, .262, .90, .088), ["Lintasan orbit (O)", "Sumbu rotasi (A)", "Label nama (N)"])

        bagian(.238, "KECEPATAN & ZOOM  (+ / -)")
        sl1 = self.fig.add_axes(R(.30, .192, .52, .028), zorder=3)
        self.sl_speed = Slider(sl1, "Kecepatan", 0.1, 4.0, valinit=1.0, color=AKSEN)
        sl2 = self.fig.add_axes(R(.30, .148, .52, .028), zorder=3)
        self.sl_zoom = Slider(sl2, "Zoom", 0.6, 2.6, valinit=ZOOM_AWAL, color="#5fb4ff")
        for s in (self.sl_speed, self.sl_zoom):
            s.label.set_color(TEKS); s.label.set_fontsize(8.5)
            s.valtext.set_color(TEKS); s.valtext.set_fontsize(8.5)
            s.ax.set_facecolor("#1a2340")
        self.sl_speed.on_changed(self._ubah_speed)
        self.sl_zoom.on_changed(self._ubah_zoom)

        T(.05, .125, "LEGENDA KONTROL", color=AKSEN, fontsize=8, fontweight="bold", va="center")
        T(.05, .108,
          "Spasi : jeda/lanjut     T : ulang waktu\n"
          "R : reset tampilan      P : proyeksi\n"
          "L : cahaya   O/A/N : orbit/sumbu/label\n"
          "1/2/3 : tampilan atas/samping/serong\n"
          "Garis merah = sumbu rotasi Bumi/Mars",
          color=REDUP, fontsize=7.6, va="top", family="monospace", linespacing=1.4)

        self.fig.canvas.mpl_connect("key_press_event", self._on_key)

    def _radio(self, rect, labels, cb):
        ax = self.fig.add_axes(rect, facecolor="#141c36", zorder=3)
        for s in ax.spines.values():
            s.set_color("#27325a")
        try:
            r = RadioButtons(ax, labels, active=0,
                             label_props={"color": [TEKS] * len(labels), "fontsize": [8.5] * len(labels)},
                             radio_props={"edgecolor": [REDUP] * len(labels), "facecolor": [AKSEN] * len(labels)})
        except TypeError:
            r = RadioButtons(ax, labels, active=0, activecolor=AKSEN)
            for lb in r.labels:
                lb.set_color(TEKS); lb.set_fontsize(8.5)
        r.on_clicked(cb)
        return r

    def _cek(self, rect, labels):
        ax = self.fig.add_axes(rect, facecolor="#141c36", zorder=3)
        for s in ax.spines.values():
            s.set_color("#27325a")
        try:
            c = CheckButtons(ax, labels, [True, True, True],
                             label_props={"color": [TEKS] * 3, "fontsize": [8.5] * 3},
                             frame_props={"edgecolor": [REDUP] * 3, "facecolor": ["#141c36"] * 3},
                             check_props={"color": [AKSEN] * 3})
        except TypeError:
            c = CheckButtons(ax, labels, [True, True, True])
            for lb in c.labels:
                lb.set_color(TEKS); lb.set_fontsize(8.5)
        c.on_clicked(lambda _l: self._terapkan_visibilitas())
        return c

    def refresh(self, gambar=True):
        """Hitung ulang scene pada waktu t lalu perbarui seluruh artist."""
        sk = self.skena
        sk.set_waktu(self.t)
        v, c = sk.render(self.cahaya)
        self.poly.set_verts(v)
        self.poly.set_facecolor(c)
        self.poly.set_edgecolor(c)
        for ln, nama, pts in self.orbit:
            w = pts @ sk.n[nama].world.T
            ln.set_data_3d(w[:, 0], w[:, 1], w[:, 2])
        for ln, tip, nama, pts in self.sumbu:
            w = pts @ sk.n[nama].world.T
            ln.set_data_3d(w[:, 0], w[:, 1], w[:, 2])
            tip.set_data_3d(w[1:, 0], w[1:, 1], w[1:, 2])
        for tx, nama, dz in self.label:
            p = sk.n[nama].pos_dunia()
            tx.set_position_3d((p[0], p[1], p[2] + dz))
        self._terapkan_visibilitas(gambar=False)
        self._status()
        if gambar:
            self.fig.canvas.draw_idle()

    def _terapkan_visibilitas(self, gambar=True):
        o, a, n = self.cek.get_status()
        for ln, _, _ in self.orbit:
            ln.set_visible(o)
        for ln, tip, _, _ in self.sumbu:
            ln.set_visible(a); tip.set_visible(a)
        for tx, _, _ in self.label:
            tx.set_visible(n)
        if gambar:
            self.fig.canvas.draw_idle()

    def _status(self):
        P, t = PERIODE, self.t
        self.status.set_text(
            f"Status          : {'BERJALAN' if self.running else 'DIJEDA'}\n"
            f"Waktu simulasi  : {t:7.1f} dtk\n"
            f"Revolusi Bumi   : {t / P['bumi_revolusi']:7.2f} putaran\n"
            f"Rotasi Bumi     : {t / P['bumi_rotasi']:7.1f} putaran\n"
            f"Revolusi Bulan  : {t / P['bulan_revolusi']:7.1f} putaran\n"
            f"Kecepatan       : {self.speed:7.2f} x\n"
            f"Proyeksi        : {self.projection}\n"
            f"Cahaya          : {'Matahari (arsiran siang-malam)' if self.cahaya == 'matahari' else 'Studio (merata)'}")

    def step(self, n=1):
        """Satu/lebih langkah animasi (hanya bila tidak dijeda)."""
        if self.running:
            self.t += DT * self.speed * n
            self.refresh(gambar=False)

    def _frame(self, _i):
        self.step()
        return []

    def jalankan(self):
        self.ani = FuncAnimation(self.fig, self._frame, frames=itertools.count(),
                                 interval=40, blit=False, cache_frame_data=False)
        plt.show()

    def toggle_pause(self):
        self.running = not self.running
        self.b_jeda.label.set_text("Jeda  (Spasi)" if self.running else "Lanjut  (Spasi)")
        if self.ani is not None:
            (self.ani.resume if self.running else self.ani.pause)()
        self.refresh()

    def reset_waktu(self):
        self.t = 0.0
        self.refresh()

    def set_projection(self, nama):
        self.projection = nama
        self._terapkan_proyeksi()
        if self.radio_proj.value_selected != nama:
            self.radio_proj.set_active(["Perspektif", "Ortografis"].index(nama))
        self.refresh()

    def set_cahaya(self, mode):
        self.cahaya = mode
        if self.radio_cahaya.value_selected.lower() != mode:
            self.radio_cahaya.set_active(["matahari", "studio"].index(mode))
        self.refresh()

    def set_view(self, nama):
        elev, azim = {"atas": (90, -90), "samping": (0, -90), "serong": (35, -135)}[nama]
        self.ax.view_init(elev=elev, azim=azim)
        self.fig.canvas.draw_idle()

    def reset_view(self):
        self.ax.view_init(**VIEW_AWAL)
        self.sl_zoom.set_val(ZOOM_AWAL)
        self.set_projection("Perspektif")

    def _ubah_speed(self, v):
        self.speed = float(v); self._status(); self.fig.canvas.draw_idle()

    def _ubah_zoom(self, v):
        self.zoom = float(v); self._terapkan_zoom(); self.fig.canvas.draw_idle()

    def simpan_gambar(self):
        os.makedirs("tangkapan", exist_ok=True)
        nama = os.path.join("tangkapan", time.strftime("tata_surya_%Y%m%d_%H%M%S.png"))
        self.fig.savefig(nama, dpi=130, facecolor=self.fig.get_facecolor())
        print("Gambar disimpan:", nama)

    def _on_key(self, e):
        k = (e.key or "").lower()
        if k == " ":
            self.toggle_pause()
        elif k == "t":
            self.reset_waktu()
        elif k == "r":
            self.reset_view()
        elif k == "p":
            self.set_projection("Ortografis" if self.projection == "Perspektif" else "Perspektif")
        elif k == "l":
            self.set_cahaya("studio" if self.cahaya == "matahari" else "matahari")
        elif k in ("o", "a", "n"):
            self.cek.set_active("oan".index(k))
        elif k in ("+", "="):
            self.sl_speed.set_val(min(4.0, self.speed + .25))
        elif k in ("-", "_"):
            self.sl_speed.set_val(max(0.1, self.speed - .25))
        elif k in ("1", "2", "3"):
            self.set_view(("atas", "samping", "serong")[int(k) - 1])


# =============================================================================
# 6. DOKUMENTASI TRANSFORMASI & UJI OTOMATIS 
# =============================================================================
def dokumentasi(app, keluar=print):
    sk = app.skena
    keluar("=" * 78 + "\nHIERARKI OBJEK\n" + "=" * 78)
    sk.root.cetak(keluar=keluar)
    keluar("\n" + "=" * 78 + "\nNILAI TRANSFORMASI DUA KEADAAN (derajat / satuan scene)\n" + "=" * 78)
    keluar(f"{'Node':<18}{'Parameter':<10}{'Keadaan A (t=0)':>22}{'Keadaan B (t=9 dtk)':>24}")
    sisi = {}
    for lab, t in (("A", 0.0), ("B", 9.0)):
        sk.set_waktu(t)
        d = {}
        for nm in ("OrbitBumi", "SistemBumi", "Bumi", "OrbitBulan", "Bulan"):
            nd = sk.n[nm]
            d[nm] = dict(rot_z=f"{np.degrees(nd.rot[2]) % 360:.1f}", pos=tuple(np.round(nd.position, 2)),
                         scale=f"{nd.scale[0]:.2f}", dunia=tuple(np.round(nd.pos_dunia(), 2)))
        sisi[lab] = d
    for nm in ("OrbitBumi", "SistemBumi", "Bumi", "OrbitBulan", "Bulan"):
        for par, key in (("rot z", "rot_z"), ("posisi", "pos"), ("skala", "scale"), ("posisi dunia", "dunia")):
            keluar(f"{nm:<18}{par:<13}{str(sisi['A'][nm][key]):>19}{str(sisi['B'][nm][key]):>24}")
    sk.set_waktu(app.t)
    keluar("\nBukti induk -> anak: pada t=9 dtk Bumi berpindah ke (0, 6.5, 0) dan Bulan ikut berpindah "
           "(selalu berjarak 1.25 dari Bumi).")


def jalankan_uji(app, keluar=print):
    sk, n, hasil = app.skena, app.skena.n, []
    simpan = (app.t, app.speed, app.running)
    app.running = True

    def catat(nama, langkah, harapan, aktual, lulus):
        hasil.append((len(hasil) + 1, nama, langkah, harapan, aktual, bool(lulus)))

    Tq = PERIODE["bumi_revolusi"] / 4
    # U1 translasi
    sk.set_waktu(0); a = n["Bumi"].pos_dunia(); sk.set_waktu(Tq); b = n["Bumi"].pos_dunia()
    catat("Translasi", "Posisi Bumi pada t=0 dan seperempat tahun",
          "(6.5,0,0) lalu (0,6.5,0)", f"{np.round(a, 2).tolist()} lalu {np.round(b, 2).tolist()}",
          np.allclose(a, [6.5, 0, 0]) and np.allclose(b, [0, 6.5, 0], atol=1e-9))
    # U2 rotasi
    p = mat_Rz(np.pi / 2) @ np.array([1, 0, 0, 1.0]); sk.set_waktu(PERIODE["bumi_rotasi"] / 4)
    catat("Rotasi", "Rz(90) pada titik (1,0,0); sudut rotasi Bumi di seperempat periode",
          "(0,1,0); 90 derajat", f"{np.round(p[:3], 3).tolist()}; {np.degrees(n['Bumi'].rot[2]):.1f} derajat",
          np.allclose(p[:3], [0, 1, 0]) and abs(np.degrees(n["Bumi"].rot[2]) - 90) < 1e-6)
    # U3 skala
    sk.set_waktu(0); v = n["Bumi"].mesh.faces.reshape(-1, 3) @ n["Bumi"].world[:3, :3].T
    rad = np.linalg.norm(v, axis=1).max()
    catat("Skala", "Radius Bumi di dunia dari bola satuan dan S=0.55", "0.55", f"{rad:.3f}", abs(rad - R_BUMI) < 1e-9)
    # U4 induk -> anak
    jarak = []
    for t in (0, Tq, 2 * Tq):
        sk.set_waktu(t); jarak.append(np.linalg.norm(n["Bulan"].pos_dunia() - n["Bumi"].pos_dunia()))
    sk.set_waktu(Tq); pos_bulan = n["Bulan"].pos_dunia()
    catat("Induk-anak (translasi)", "Jarak Bulan-Bumi di 3 waktu; Bulan ikut Bumi ke sekitar (0,6.5,0)",
          "1.25 selalu; |Bulan - (0,6.5,0)| <= 1.25",
          f"{[round(float(j), 3) for j in jarak]}; {np.linalg.norm(pos_bulan - [0, 6.5, 0]):.2f}",
          np.allclose(jarak, JARAK_BULAN) and np.linalg.norm(pos_bulan - [0, 6.5, 0]) <= JARAK_BULAN + 1e-9)
    # U5 rotasi Bumi tidak memutar orbit Bulan
    sk.set_waktu(5.0); wb, we = n["Bulan"].world.copy(), n["Bumi"].world.copy()
    n["Bumi"].rot[2] += 1.0; sk.root.update()
    catat("Rotasi Bumi vs orbit Bulan", "Tambah rotasi Bumi 1 rad, bandingkan matriks dunia Bulan",
          "Bulan tidak berubah, Bumi berubah",
          f"Bulan sama: {np.allclose(wb, n['Bulan'].world)}; Bumi berubah: {not np.allclose(we, n['Bumi'].world)}",
          np.allclose(wb, n["Bulan"].world) and not np.allclose(we, n["Bumi"].world))
    # U6 transformasi induk ikut mengubah anak
    sk.set_waktu(5.0); lama = n["Bulan"].pos_dunia()
    n["OrbitBumi"].rot[2] += np.pi / 2; sk.root.update(); baru = n["Bulan"].pos_dunia()
    target = (mat_Rz(np.pi / 2) @ np.append(lama, 1))[:3]
    catat("Transformasi induk -> anak", "Putar node induk OrbitBumi +90 derajat, posisi Bulan",
          "Bulan berotasi 90 derajat terhadap Matahari", f"{np.round(lama, 2).tolist()} -> {np.round(baru, 2).tolist()}",
          np.allclose(baru, target))
    # U7 urutan transformasi
    th, ph = 1.3, 0.7
    sk.set_waktu(0); n["OrbitBumi"].rot[2] = th; n["KemiringanBumi"].rot[2] = -th; n["Bumi"].rot[2] = ph
    sk.root.update()
    M = (mat_Rz(th) @ mat_T([JARAK_BUMI, 0, 0]) @ mat_Rz(-th) @ mat_Rx(np.radians(TILT_BUMI))
         @ mat_Rz(ph) @ mat_S([R_BUMI] * 3))
    catat("Urutan transformasi", "M = Rz(th).T.Rz(-th).Rx(23.5).Rz(phi).S dibanding matriks hierarki",
          "Kedua matriks sama", f"selisih maks = {np.abs(M - n['Bumi'].world).max():.1e}", np.allclose(M, n["Bumi"].world))
    # U8 titik poros panel
    sk.set_waktu(0); n["PanelWahanaKanan"].rot[1] = 0.5; sk.root.update()
    engsel_lokal = np.array([-0.50, 0, 0, 1.0])          # engsel (pivot) dalam koordinat Wahana
    w = n["PanelWahanaKanan"]
    tepi = w.world @ np.array([-.5, 0, 0, 1.0])          # tepi dalam mesh -> dunia
    tepi0 = n["Wahana"].world @ np.array([.70 - .50, 0, 0, 1.0])
    catat("Titik poros panel", "Panel diputar 0.5 rad pada engsel; tepi engsel tidak bergeser",
          "tepi dalam tetap di engsel", f"selisih = {np.linalg.norm(tepi - tepi0):.1e}", np.linalg.norm(tepi - tepi0) < 1e-9)
    # U9 proyeksi
    app.set_projection("Ortografis"); orto = np.isinf(app.ax._focal_length)
    r_orto = _rasio_dekat_jauh(app)
    app.set_projection("Perspektif"); pers = np.isfinite(app.ax._focal_length)
    r_pers = _rasio_dekat_jauh(app)
    catat("Pergantian proyeksi", "Ganti ke ortografis lalu perspektif; ukuran layar dua ruas sama panjang (dekat vs jauh)",
          "rasio ortografis = 1.00; perspektif > 1.1",
          f"ortografis {r_orto:.2f}; perspektif {r_pers:.2f}", orto and pers and abs(r_orto - 1) < 0.01 and r_pers > 1.1)
    # U10 reset kamera
    app.ax.view_init(elev=80, azim=10); app.set_projection("Ortografis"); app.reset_view()
    catat("Reset kamera", "Ubah kamera (80,10) + ortografis, tekan Reset",
          f"elev={VIEW_AWAL['elev']}, azim={VIEW_AWAL['azim']}, Perspektif",
          f"elev={app.ax.elev:.0f}, azim={app.ax.azim:.0f}, {app.projection}",
          app.ax.elev == VIEW_AWAL["elev"] and app.ax.azim == VIEW_AWAL["azim"] and app.projection == "Perspektif")
    # U11 jeda & lanjut
    app.running = True; app.t = 0.0; app.step(10); t1 = app.t
    app.toggle_pause(); app.step(10); t2 = app.t
    app.toggle_pause(); app.step(10); t3 = app.t
    catat("Jeda dan lanjut", "10 langkah jalan, 10 langkah dijeda, 10 langkah lanjut",
          "t naik - tetap - naik", f"{t1:.2f} - {t2:.2f} - {t3:.2f}", t1 > 0 and t2 == t1 and t3 > t2)
    # U12 kecepatan
    app.sl_speed.set_val(1.0); app.t = 0; app.step(25); a1 = app.t
    app.sl_speed.set_val(2.0); app.t = 0; app.step(25); a2 = app.t
    app.sl_speed.set_val(1.0)
    catat("Kontrol kecepatan", "25 langkah pada 1x dan 2x", "waktu 1.00 dtk dan 2.00 dtk",
          f"{a1:.2f} dtk dan {a2:.2f} dtk", abs(a1 - 1) < 1e-9 and abs(a2 - 2) < 1e-9)
    # U13 cahaya
    app.t = 0.0
    app.set_cahaya("matahari"); sk.set_waktu(0); _, cm = sk.shade(n["Bumi"], "matahari")
    app.set_cahaya("studio"); _, cs = sk.shade(n["Bumi"], "studio")
    catat("Keadaan cahaya", "Kecerahan terendah permukaan Bumi di mode Matahari vs Studio",
          "sisi malam lebih gelap di mode Matahari", f"{cm.sum(1).min():.2f} vs {cs.sum(1).min():.2f}",
          cm.sum(1).min() < cs.sum(1).min())
    # U14 visibilitas lintasan
    app.cek.set_active(0); sembunyi = not app.orbit[0][0].get_visible()
    app.cek.set_active(0); tampil = app.orbit[0][0].get_visible()
    catat("Visibilitas lintasan", "Matikan lalu nyalakan 'Lintasan orbit'", "tersembunyi lalu tampil",
          f"tersembunyi={sembunyi}, tampil={tampil}", sembunyi and tampil)

    app.t, app.speed, app.running = simpan
    app.refresh(gambar=False)
    keluar("=" * 78 + "\nHASIL UJI OTOMATIS\n" + "=" * 78)
    for no, nm, lg, hp, ak, ok in hasil:
        keluar(f"U{no:02d} [{'LULUS' if ok else 'GAGAL'}] {nm}\n      langkah : {lg}\n      harapan : {hp}\n      aktual  : {ak}")
    keluar(f"\nRingkasan: {sum(h[-1] for h in hasil)}/{len(hasil)} uji lulus")
    return hasil


def _rasio_dekat_jauh(app):
    """Dua ruas sama panjang (2 unit), satu dekat kamera dan satu jauh -> rasio panjang di layar."""
    az, el = np.radians(app.ax.azim), np.radians(app.ax.elev)
    e = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
    u = np.array([-np.sin(az), np.cos(az), 0.0])
    M = app.ax.get_proj()

    def panjang(c):
        a, b = c - u, c + u
        xa, ya, _ = proj3d.proj_transform(a[0], a[1], a[2], M)
        xb, yb, _ = proj3d.proj_transform(b[0], b[1], b[2], M)
        return np.hypot(xb - xa, yb - ya)
    return panjang(5 * e) / panjang(-5 * e)


def buat_bukti(app, folder="bukti"):
    os.makedirs(folder, exist_ok=True)
    baris = []
    app.t = 6.0
    app.ax.view_init(elev=28, azim=-62)
    for proj in ("Perspektif", "Ortografis"):
        app.set_projection(proj); app.fig.savefig(f"{folder}/proyeksi_{proj.lower()}.png", dpi=110, facecolor=BG)
    app.set_projection("Perspektif")
    for mode in ("matahari", "studio"):
        app.set_cahaya(mode); app.fig.savefig(f"{folder}/cahaya_{mode}.png", dpi=110, facecolor=BG)
    app.set_cahaya("matahari")
    app.set_view("atas"); app.fig.savefig(f"{folder}/tampilan_atas.png", dpi=110, facecolor=BG)
    app.reset_view()
    hasil = jalankan_uji(app, keluar=baris.append)
    with open(f"{folder}/hasil_uji.md", "w", encoding="utf-8") as f:
        f.write("| No | Uji | Langkah | Hasil diharapkan | Hasil aktual | Status |\n|---|---|---|---|---|---|\n")
        for no, nm, lg, hp, ak, ok in hasil:
            f.write(f"| U{no:02d} | {nm} | {lg} | {hp} | {ak} | {'LULUS' if ok else 'GAGAL'} |\n")
    doc = []
    dokumentasi(app, keluar=doc.append)
    with open(f"{folder}/dokumentasi_transformasi.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(doc))
    print(f"Bukti tersimpan di folder ./{folder}  (gambar, hasil_uji.md, dokumentasi_transformasi.txt)")
    print("\n".join(baris[-1:]))


# =============================================================================
# 7. PROGRAM UTAMA
# =============================================================================
def main():
    app = Aplikasi()
    if "--test" in sys.argv:
        hasil = jalankan_uji(app)
        sys.exit(0 if all(h[-1] for h in hasil) else 1)
    elif "--dokumentasi" in sys.argv:
        dokumentasi(app)
    elif "--bukti" in sys.argv:
        buat_bukti(app)
    else:
        if matplotlib.get_backend().lower() == "agg":
            print("Backend Matplotlib tidak mendukung GUI. Pasang Tkinter atau PyQt, mis.: pip install pyqt5")
        app.jalankan()


if __name__ == "__main__":
    main()
