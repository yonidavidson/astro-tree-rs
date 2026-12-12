"""Original data animation. Run from project root on Linux, see film README."""
import math, os, sys, subprocess
from functools import lru_cache
from multiprocessing import get_context
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter, zoom
from astropy.io import fits
from PIL import Image, ImageDraw, ImageFont, ImageFilter
from astro_tree_rs import build, catalog

W,H=1200,900
FPS=24
base=Path(os.environ['KOKORO_DIR'])
data=Path(os.environ['DATA_DIR'])
blue='#9deaff'
white='#f6f7f5'
gold='#ffc581'
dim='#99afc7'
bg='#040816'
rng=np.random.default_rng(43)
sky=fits.getdata(data/'l1448.fits')
hydrogen=fits.getdata(data/'reduced_TAN_C14.fits')
centers=catalog(build(hydrogen,1,.5,20))
assert len(centers)==431
sources=list(zip(centers['x_cen']%150,centers['y_cen']%150))
trees=[build(sky,c,.3,20) for c in (1,1.3,1.6)]
tree=trees[0]
assert [len(t.leaf_ids) for t in trees]==[73,61,47]
assert tree.children[55]==[84,121]
tex=sky[17:41,62:79,33:51].max(axis=1).T
tex=zoom(tex.astype('f'),(900/18,1200/24),order=3)
stars=rng.uniform([0,0,.1],[W,H,1],(1100,3))
def samples(data,cut,center,depth,power):
    z,y,x=np.where(data>cut)
    values=data[z,y,x].astype('f')
    p=values**power
    k=rng.choice(len(p),460000,p=p/p.sum())
    def a(x,c):return (x[k]-c+rng.normal(0,.39,len(k))).astype('f')
    return a(x,center[0]),a(y,center[1]),a(z,center[2])*depth,values[k]
gas=samples(sky,.7,(49,63,27),1.7,3.8)
hi=samples(hydrogen,1,(74,77,256),1.15,1.45)
def palette(pts):
    return np.uint8(np.stack([np.interp(np.linspace(0,1,4096),np.linspace(0,1,len(pts)),c) for c in zip(*pts)],axis=-1))
lut=palette([(4,8,20),(10,23,51),(27,62,110),(35,130,166),(109,211,219),(218,227,214),(255,172,91),(255,221,159),(255,253,240)])
heat=palette([(3,6,16),(6,15,36),(12,42,75),(24,90,130),(73,174,195),(255,173,88),(255,246,201)])
def s(x):
    q=max(0,min(1,x))
    return q*q*(3-2*q)
def ease(t,a,b):return s((t-a)/(b-a))
@lru_cache(None)
def font(size,face):
    name={'b':'liberation/LiberationSans-Bold','r':'liberation/LiberationSans-Regular','i':'liberation/LiberationSerif-Italic','m':'liberation/LiberationMono-Regular'}[face]
    return ImageFont.truetype('/usr/share/fonts/truetype/'+name+'.ttf',size)
def text(d,x,y,val,size,col=white,face='b',anchor='lm'):
    d.text((x,y),val,font=font(size,face),fill=col,anchor=anchor,stroke_width=0)
def top(d,title,num):
    text(d,60,58,title,28,blue,'m')
    text(d,1140,58,num,28,gold,'m','rm')
    d.line((60,98,1140,98),'#395266',2)
def dot(d,x,y,r,col):
    d.ellipse((x-r,y-r,x+r,y+r),fill=col)
def ring(d,x,y,r,col):
    d.ellipse((x-r,y-r,x+r,y+r),outline=col,width=3)
def shade(im,opacity):
    return Image.blend(im,Image.new('RGB',im.size,bg),opacity)
def scatter(im,t):
    d=ImageDraw.Draw(im,'RGBA')
    for x,y,k in stars:
        a=(x+t*4*k)%W
        b=(y-t*k)%H
        dot(d,a,b,k**4*1.7,(187,222,250,int(28+140*k**3)))
def cloud(t,points,angle,tilt,scale,cy=450,cut=0):
    x,y,z,v=points
    ca,sa=math.cos(angle),math.sin(angle)
    ct,st=math.cos(tilt),math.sin(tilt)
    def project(x,y,z):
        u=ca*x-sa*z
        w=sa*x+ca*z
        factor=scale*290/(290+ct*w+st*y)
        return 600+factor*u,cy-factor*(ct*y-st*w)
    a,b=project(x,y,z)
    ix,iy=(a*.7).astype('i'),(b*.7).astype('i')
    ok=(ix>=0)&(ix<840)&(iy>=0)&(iy<630)&(v>=cut)
    wt=(v/2)**1.8 if points is gas else (v/14)**.65
    f=np.bincount(iy[ok]*840+ix[ok],weights=wt[ok],minlength=840*630).reshape(630,840).astype('f')
    soft=gaussian_filter(f,1.25)
    glow=np.asarray(Image.fromarray(gaussian_filter(f[::3,::3],3)).resize((840,630)))
    light=(f*.20+soft*.8+glow*.34)*((scale/10)**1.3)*(.085 if points is gas else .235)
    rgb=lut[(4095*(1-np.exp(-np.maximum(0,light)))).astype('i')]
    im=Image.fromarray(rgb).resize((W,H),Image.Resampling.LANCZOS)
    scatter(im,t)
    return im,project

def layout(tree):
    xy={}
    leaves=[]
    def walk(i):
        kids=tree.children[i]
        if kids: x=np.mean([walk(k) for k in kids])
        else:
            x=len(leaves)
            leaves.append(i)
        xy[i]=(x,tree.heights[i])
        return x
    walk(0)
    return {i:(70+x*1060/(len(leaves)-1),690-(y-1)*165) for i,(x,y) in xy.items()}
coords=layout(tree)
def treeplot(im,t):
    overlay=Image.new('RGBA',im.size)
    d=ImageDraw.Draw(overlay)
    for i,(x,y) in coords.items():
        for j in tree.children[i]:
            a,b=coords[j]
            p=ease(t,11.45+(b-180)*.005,12.7+(y-180)*.005)
            if p:
                d.line((a,b,a,b+(y-b)*min(1,p*1.5),a+(x-a)*max(0,p*3-2),b+(y-b)*min(1,p*1.5)),gold if j in (84,121) else blue,3)
        if not tree.children[i] and t>11.45+(y-180)*.005:
            dot(d,x,y,5,gold)
    for blur in [10,4]:
        g=overlay.filter(ImageFilter.GaussianBlur(blur))
        im.paste(g,mask=g.getchannel('A'))
    im.paste(overlay,mask=overlay.getchannel('A'))
    d=ImageDraw.Draw(im)
    for i in [84,121]:
        x,y=coords[i]
        ring(d,x,y,12+5*math.sin(t*3),gold)
    top(d,'L1448   /   LARGEST TREE','02   /   06')
    text(d,60,762,'65 peaks',68,gold)
    text(d,405,762,'One branching structure',55,white,'i')

def threshold(t):
    level=3.72-.55*ease(t,8.6,10.8)
    idx=np.int32(np.clip((tex-2.1)/1.93,0,1)*4095)
    rgb=heat[idx]
    below=tex<level
    rgb[below]=rgb[below]*.36
    rgb[np.abs(tex-level)<.009]=[255,223,153]
    rgb[np.abs((tex+.05)% .12-.06)<.002]=[61,114,142]
    im=Image.fromarray(rgb)
    d=ImageDraw.Draw(im)
    vignette(im)
    top(d,'L1448   /   SPECTRAL DETAIL','01   /   06')
    for x,y,j in [(313,529,'A'),(886,370,'B')]:
        ring(d,x,y,25+3*math.sin(t*2),bg)
        ring(d,x,y,22+3*math.sin(t*2),white)
        dot(d,x+50,y-38,24,bg)
        text(d,x+50,y-38,j,33,white,'b','mm')
    text(d,60,734,f'{level:.2f}',87,gold)
    text(d,62,800,'INTENSITY CUTOFF',24,white,'m')
    text(d,1140,756,'Two peaks' if level>3.45 else 'One branch',81,white,'i','rm')
    return im

def vignette(im,bottom=.86):
    mask=Image.fromarray(np.uint8(255*np.interp(np.arange(H),[0,110,240,530,730,899],[.95,.65,0,0,bottom*.9,bottom]))[:,None]).resize(im.size)
    im.paste((4,8,20),(0,0,W,H),mask)
    return im

def survey(im,proj,u):
    d=ImageDraw.Draw(im,'RGBA')
    corners=[(-74,-77),(75,-77),(75,72),(-74,72)]
    def face(v):
        return [proj(a,b,v) for a,b in corners]
    lo,hi=face(-55),face(78)
    for pts in (lo,hi):
        d.line(pts+[pts[0]],(147,219,255,107),2)
    for p,q in zip(lo,hi): d.line((p,q),(147,219,255,107),2)
    pts=face(-55+133*ease(u,0,7.8))
    d.polygon(pts,(255,184,109,16))
    d.line(pts+[pts[0]],(255,193,135,208),3)
    return im

# The third FITS axis records optical velocity in m/s. Each leaf's
# channel profile sums its assigned intensities, normalized for display.
header = fits.getheader(data/'l1448.fits')
assert header['CTYPE3']=='VOPT' and header['CUNIT3']=='m s-1'
velocity = (header['CRVAL3']+(np.arange(len(sky))+1-header['CRPIX3'])*header['CDELT3'])/1000
profiles = [np.where(tree.index_map==i,sky,0.).sum(axis=(1,2),dtype=float) for i in (84,121)]
means = [np.average(velocity,weights=p) for p in profiles]
assert round((means[1]-means[0])*1000)==649

def spectra(u):
    im,_=cloud(u,gas,.96+.035*u,.61,11.5)
    im=shade(im,.85)
    d=ImageDraw.Draw(im)
    top(d,'L1448   /   GAS MOTION','13CO')
    text(d,600,184,'Do the clumps move together?',68,white,'i','mm')
    x=lambda v: round(105+(v-3.5)*550)
    d.line((105,594,1095,594),dim,2)
    for v in [3.5,4,4.5,5]:
        d.line((x(v),594,x(v),605),dim,2)
        text(d,x(v),638,f'{v:.1f}',30,dim,'m','mm')
    for i,(a,m,c) in enumerate(zip(profiles,means,[gold,blue])):
        scale=ease(u,1+i*1.25,3+i*1.25)
        pts=[(x(v),593-round(200*scale*h/a.max())) for v,h in zip(velocity,a) if 3.5<=v<=5.3]
        if scale>0:
            d.line(pts,c,6,joint='curve')
            for y in range(337,590,16):
                d.line((x(m),y,x(m),y+7),c,2)
            text(d,x(m),290,f'{"AB"[i]}  {m:.2f} km/s',37,c,'b','mm')
    if u>=6.2:
        z=round(x(means[0])+(x(means[1])-x(means[0]))*ease(u,6.2,7.7))
        d.line((x(means[0]),350,z,350),white,4)
        for k in [x(means[0]),z]:dot(d,k,350,7,white)
    text(d,600,755,'Line of sight   /   km/s' if u<7.6 else 'About 650 m/s apart',63,white if u<7.6 else gold,'b','mm')
    return im

def stage(t):
    if 17.31 <= t < 31.31:
        return spectra(t-17.31)
    if t>=31.31:
        t-=14
    if t<4.18:
        im,_=cloud(t,gas,-.72+.18*t,.37,11+14*(1-ease(t,-1,5)),430)
        vignette(im)
        d=ImageDraw.Draw(im)
        top(d,'L1448   /   MOLECULAR GAS','13CO')
        text(d,57,668,'Where does one',79)
        text(d,57,764,'cloud end?',118,blue,'i')
    elif t<11.14:
        im=threshold(t)
    elif t<17.31:
        im,_=cloud(t,gas,.48+.09*(t-11),.54,10)
        im=shade(im,.79)
        treeplot(im,t)
    elif t<24.45:
        u=t-17.31
        im,_=cloud(t,gas,.42+t*.12,.32,18,400)
        im=shade(im,.79)
        d=ImageDraw.Draw(im)
        top(d,'ASTRO-TREE-RS   /   ENGINE','03   /   06')
        # A field of particles accelerates into parallel streams.
        g=Image.new('RGBA',im.size)
        q=ImageDraw.Draw(g)
        for a,b,k in stars[:580]:
            x=(a+u*(110+k*190))%1300-50
            y=470+(b-450)*(.055+.4*abs((x-600)/600)**1.7)
            q.line((x,y,x+5+18*k,y),(255,173,94,int(220*k)) if x>600 else (103,210,250,int(210*k)),2)
        haze=g.filter(ImageFilter.GaussianBlur(6))
        im.paste(haze,mask=haze.getchannel('A'))
        im.paste(g,mask=g.getchannel('A'))
        text(d,60,215,'AI-assisted port',85,white)
        text(d,60,325,'Python',108,blue,'i')
        if u>1.1:
            text(d,465,321,'→',76,white,'r')
            text(d,620+105*(1-ease(u,1.1,1.65)),321,'Rust',122,gold)
        if u>3.5:
            text(d,60,642,'Keep your Python workflow.',65)
            text(d,62,739,'from astro_tree_rs import build'[:int((u-3.5)*19)],44,blue,'m')
    elif t<32.45:
        u=t-24.45
        im,proj=cloud(t,hi,.36+u*.16,.45-.064*u,4.25+.5*math.cos(u*.7),418)
        survey(im,proj,u)
        vignette(im)
        im=shade(im,.1)
        d=ImageDraw.Draw(im)
        top(d,'HI4PI   /   NEUTRAL HYDROGEN','04   /   06')
        text(d,60,180,f'{round(10125000*ease(u,0,1.48)):,}',86,white)
        text(d,64,257,'VOXELS   /   450 × 150 × 150',29,blue,'m')
        for j,(a,b) in enumerate([('Read','FITS'),('Build','TREE'),('Measure','CENTERS'),('Save','HDF5')]):
            x=60+j*275
            on=u>[.1,2.6,4.35,6.0][j]
            d.line((x,685,x+248,685),gold if on else '#425465',5)
            text(d,x,739,a,51,white if on else dim)
            text(d,x,797,b,26,gold if on else dim,'m')
    elif t<47:
        u=max(0,t-32.5)*10.74382/10.5
        im,_=cloud(t,hi,.84+.036*u,.38,8)
        im=shade(im,.88)
        d=ImageDraw.Draw(im)
        top(d,'HI4PI   /   FULL WORKFLOW','05   /   06')
        if u<10.74382:
            text(d,60,200,'Same data. Same task.' if u<6.8 else '29.7× faster',74,white if u<6.8 else gold,'i')
            for j,(name,end,col) in enumerate([('astrodendro',10.74382,blue),('Rust + Python',.36224,gold)]):
                y=359+j*195
                text(d,60,y,name,56,col)
                text(d,1140,y,f'{min(end,u):.2f} s',59,white,'m','rm')
                d.rounded_rectangle((60,y+60,1140,y+92),16,fill='#25374c')
                px=60+1080*min(u,end)/10.74382
                d.rounded_rectangle((60,y+60,max(62,px),y+92),min(16,(px-60)/2),fill=col)
                if u<end:dot(d,px,y+76,14,white)
            text(d,60,766,'v0.7   /   4 workers   /   median of 3 runs',32,dim,'m')
        else:
            for j,(x,y) in enumerate(sources):
                if j<431*ease(u,10.5,12.25):
                    dot(d,70+x*7,128+y*3.22,3,'#42798b')
            text(d,600,300,'29.7×',206,gold,'b','mm')
            text(d,600,480,'faster',108,white,'i','mm')
            text(d,600,665,'431 of 431 structures matched',62,white,'b','mm')
            text(d,600,760,'10.74 s   →   0.36 s',43,blue,'m','mm')
    elif t<52.93:
        u=t-47
        j=int(u>1.95)+int(u>3.68)
        c=[1,1.3,1.6][j]
        im,project=cloud(t,gas,.4+u*.1,.49,8.7,370,c)
        vignette(im)
        d=ImageDraw.Draw(im)
        top(d,'L1448   /   CHANGE THE CUTOFF','06   /   06')
        for z,y,x in peaks[j]:
            a,b=project(x-49,y-63,(z-27)*1.7)
            ring(d,a,b,8,bg)
            ring(d,a,b,6,gold)
        text(d,60,749,f'{c:.1f}',85,blue)
        text(d,62,813,'CUTOFF',25,white,'m')
        text(d,1140,761,f'{len(trees[j].leaf_ids)} peaks',86,gold,'b','rm')
    else:
        im,_=cloud(t,gas,.12+(t-53)*.052,.62,11.4)
        im=shade(im,.58)
        d=ImageDraw.Draw(im)
        text(d,600,286,'AI-ASSISTED RUST PORT',34,gold,'m','mm')
        text(d,600,415,'astro-tree-rs',150,white,'b','mm')
        text(d,600,564,'pip install astro-tree-rs',46,blue,'m','mm')
        text(d,600,752,'github.com/yonidavidson/astro-tree-rs',32,white,'m','mm')
    return im

peaks=[]
for tr in trees:
    points=[]
    for i in tr.leaf_ids:
        pos=np.argwhere((tr.index_map==i)&(sky==tr.heights[i]))[0]
        points.append(tuple(map(int,pos)))
    peaks.append(points)

def frame(j):
    t=j/FPS
    im=stage(t)
    for when in [4.18,11.14,17.31,31.31,38.45,46.45,57.01,61,66.93]:
        if abs(t-when)<.22:
            im=Image.blend(im,Image.new('RGB',im.size,'#a9dafa'),.29*(1-abs(t-when)/.22)**2)
    if t>71.1:im=shade(im,ease(t,71.1,72))
    return im.tobytes()

if __name__=='__main__':
    if 'preview' in sys.argv:
        grid=Image.new('RGB',(1200,1200))
        for i,t in enumerate([1.1,6,10.8,16,23,28,36.8,40.7,53.5,59,62,69]):
            grid.paste(stage(t).resize((400,300)),(i%3*400,i//3*300))
        grid.save(base/'review.jpg',quality=94)
    else:
        stage(1.35).save('docs/poster.jpg',quality=96)
        cmd='ffmpeg -y -loglevel error -f rawvideo -pix_fmt rgb24 -s 1200x900 -r 24 -i - -i'.split()
        cmd += [str(base/'mix.wav')]
        cmd += '-c:v libx264 -threads 2 -preset veryfast -crf 18 -pix_fmt yuv420p -c:a aac -b:a 192k -movflags +faststart docs/structure.mp4'.split()
        with get_context('fork').Pool(3) as pool,subprocess.Popen(cmd,stdin=subprocess.PIPE) as enc:
            for j,buf in enumerate(pool.imap(frame,range(72*FPS))):
                if j%120==0:print(j,flush=True)
                enc.stdin.write(buf)
        if enc.returncode:raise RuntimeError("encoding failed")
