"""Render an intensity landscape and the largest tree in the 2d1 FITS case."""
import sys
import subprocess
from importlib.resources import files
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from scipy.ndimage import gaussian_filter
from astropy.io import fits
from astro_tree_rs import compute

W,H = 1200,900
x = fits.getdata(files('astrodendro')/'tests/benchmark_data/2d.fits')
tree = compute(x,2.5,min_npix=20)
root = max(tree.trunk,key=lambda s:s.get_npix())
rng = np.random.default_rng(73)
# Sub-pixel samples give the FITS pixels a diffuse, dust-like appearance.
r,c = np.nonzero(x>0)
v = x[r,c].astype(float)
sel = rng.choice(len(v),390000,p=v**2/(v**2).sum())
u = (c[sel]-197+rng.normal(0,.62,len(sel))).astype('f')
w = (r[sel]-221+rng.normal(0,.62,len(sel))).astype('f')
z = (v[sel]+rng.normal(0,.12,len(sel))).astype('f')
bg = np.array([5,9,16])
density = np.linspace(0,1,4096)
colors = np.array([[0,0,0],[5,13,32],[17,49,85],[38,109,147],[102,176,192],[246,157,88],[255,219,155],[255,252,235]])
lut = np.stack([np.interp(density,[0,.08,.22,.38,.51,.65,.82,1],col) for col in colors.T],axis=-1)
stars = rng.uniform([0,0],[W,H],(950,2))
leaves = []
edges = []
def layout(s):
    if s.is_leaf:
        leaves.append(s)
        return len(leaves)-1, s.vmax
    children = [layout(ch) for ch in s.children]
    point = (np.mean([a for a,b in children]),s.height)
    edges.extend((ch,point) for ch in children)
    return point
base = layout(root)
edges.append((base,(base[0],2.45)))
def frame(t):
    phase = 2*np.pi*t
    angle = .29+.48*np.sin(phase)
    ca,sa = np.cos(angle),np.sin(angle)
    tilt = .45+.16*np.cos(phase)
    def project(a,b,h):
        return 590+5.9*(ca*a-sa*b),585+5.9*tilt*(sa*a+ca*b)-38*h
    px,py = project(u,w,z)
    ix,iy = px.astype(int),py.astype(int)
    ok = (ix>=0)&(ix<W)&(iy>=0)&(iy<H)
    raster = np.bincount(iy[ok]*W+ix[ok],weights=z[ok],minlength=W*H).reshape(H,W).astype('f')
    soft = gaussian_filter(raster,1.45)
    glow = gaussian_filter(soft[::6,::6],4)
    light = .25*raster+.75*soft+.45*np.asarray(Image.fromarray(glow).resize((W,H)))
    alpha = np.clip(min((t-.45)*6,(.98-t)*7),0,1)
    alpha = alpha**2*(3-2*alpha)
    rgb = lut[np.minimum(4095,(4095*(1-np.exp(-light*.046))).astype(int))]
    im = Image.fromarray(np.uint8(np.minimum(255,bg+rgb*(1-.78*alpha))))
    draw = ImageDraw.Draw(im,'RGBA')
    for j,(a,b) in enumerate(stars):
        draw.point((a+4*np.sin(phase+j),b),fill=(185,222,255,40+j%135))
    def coord(p):
        return 125+p[0]*950/(len(leaves)-1),710-(p[1]-2.45)*69
    for a,b in edges:
        xa,ya=coord(a)
        xb,yb=coord(b)
        reveal = float(np.clip((t-.54)*4,0,1))
        if alpha and reveal:
            draw.line([(xa,ya),(xa,ya+(yb-ya)*min(1,2*reveal)),(xa+(xb-xa)*max(0,2*reveal-1),ya+(yb-ya)*min(1,2*reveal))],(117,218,238,int(255*alpha)),3)
    for i,s in enumerate(leaves):
        (row,col),h=s.get_peak()
        a,b=project(col-197,row-221,h)
        tx,ty=coord((i,h))
        a,b=a+(tx-a)*alpha,b+(ty-b)*alpha
        f = max(alpha,np.clip((t-.12)*8-i*.10,0,1)*np.clip((.99-t)*12,0,1))
        if f:
            for radius,opacity in [(12,60),(5,240)]:
                draw.ellipse((a-radius,b-radius,a+radius,b+radius),outline=(255,199,120,int(opacity*f)),width=2)
            draw.ellipse((a-2,b-2,a+2,b+2),fill=(255,244,210,int(255*f)))
    return im

if __name__=='__main__':
    frame(.43).save('legacy-poster.jpg',quality=94)
    if '--still' not in sys.argv:
        cmd = 'ffmpeg -loglevel error -y -f rawvideo -pix_fmt rgb24 -s 1200x900 -r 24 -i - -an -c:v libx264 -threads 3 -crf 17 -preset fast -pix_fmt yuv420p -movflags +faststart legacy-structure.mp4'
        with subprocess.Popen(cmd.split(),stdin=subprocess.PIPE) as enc:
            for j in range(336):
                enc.stdin.write(frame(j/336).tobytes())
        if enc.returncode:
            raise RuntimeError('encoding failed')
