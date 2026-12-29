"""hlabels.py: the canvases of HercuLabels' 2D shelf (dl/herculabels/2d): their masks, meshes and measured faces."""
import glob, json, os
import numpy as np, tifffile
from PIL import Image
Image.MAX_IMAGE_PIXELS = None
H = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "dl", "herculabels", "2d")
class Canvas:
    """a: tifxyz nodes zyx in level-0 voxels / q (q 4: the 9.6 um level of a 2.4 um scan), s nodes a canvas pixel, ok; ink, vou: masks; side: +1 where the written
    face lies along the normal n = d_row x d_col, -1 against it; the faces as offsets along n on a lattice of 4 pixels"""
    def __init__(self, d):
        self.dir, self.name, self.zone = d, os.path.basename(d), os.path.basename(os.path.dirname(d)); r = json.load(open(d + "/record.json")); g = d + "/geometry/"
        self.scroll, self.q = r["scroll"], 4 if "2.40um" in d.replace("\\", "/") else 1; self.um = r.get("voxel_um", 9.362) * self.q; self.pxum = r["pixel_um"]
        z = np.stack([tifffile.imread(f"{d}/surface/{c}.tif").astype(np.float64) for c in "zyx"], -1)
        self.ok = np.isfinite(z).all(-1) & (z >= 0).all(-1) & (z != 0).any(-1); self.a = (z + .5) / self.q - .5; self.a[~self.ok] = np.nan; self.s = r.get("surface_scale")
        self.ink = np.array(Image.open(d + "/ink.png")) > 0; self.vou = np.array(Image.open(d + "/vouched.png")) > 0
        self.s = self.s or self.ok.shape[1] / self.ink.shape[1]  # some records name neither the scale nor the voxel
        L = json.load(open(g + "lattice.json")); self.side = L["written_side"]
        im = lambda f: np.array(Image.open(g + f)); tf = lambda f: tifffile.imread(g + f).astype(np.float64)
        self.face, self.basis = tf("face_offset.tif") / self.q, im("face_basis.png"); self.wf, self.bf = tf("written_face.tif") / self.q, tf("back_face.tif") / self.q
        self.annot, self.steady, self.gap = im("annotated_sheet.png"), im("steady.png"), tf("written_gap.tif")
    def normals(self):
        n = np.cross(np.gradient(self.a, axis=0), np.gradient(self.a, axis=1)); return n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-12)
    def box(self, m=0):
        """the box of the marked pixels' nodes, voxels"""
        i, j = np.nonzero(self.vou | self.ink); i, j = (np.minimum((k * self.s).astype(int), n - 1) for k, n in zip((i, j), self.ok.shape)); p = self.a[i, j]; p = p[np.isfinite(p[:, 0])]
        return (*np.floor(p.min(0) - m).astype(int), *np.ceil(p.max(0) + m + 1).astype(int))
    def boxes(self, m=230):
        """the same as many 256^3 cells"""
        i, j = np.nonzero(self.vou | self.ink); i, j = (np.minimum((k * self.s).astype(int), n - 1) for k, n in zip((i, j), self.ok.shape)); p = self.a[i, j]; p = p[np.isfinite(p[:, 0])]
        c = np.unique(np.floor(p / 256).astype(int), axis=0) * 256; return [(*(b - m), *(b + 256 + m)) for b in c]
def canvases(zones):
    return [d.replace("\\", "/") for z in zones for d in sorted(glob.glob(f"{H}/*/*/{z}/*")) if os.path.exists(d + "/surface/x.tif")]
