"""Stereo score, synthetic narration mix and synchronized English WebVTT."""
from pathlib import Path
import numpy as np
import os
import soundfile as sf
from scipy import signal
from narrate import lines

D=72
R=48000
root=Path(os.environ['KOKORO_DIR'])
start=[.72,4.42,8.62,11.34,17.48,23.64,31.65,36.06,38.82,46.85,50.05,54.12,57.45,61.12,67.20]
rng=np.random.default_rng(9)
music=np.zeros((R*D,2))
speech=np.zeros(R*D)
def sec(t):return round(t*R)
def hz(m):return 440*2**((m-69)/12)
def time(n):return np.arange(sec(n))/R
def place(t,x,p=0):
    a=sec(t)
    music[a:a+len(x)]+=x[:len(music)-a,None]*np.sqrt([1-p,1+p])
def stamp(t):return f"00:{int(t//60):02}:{t%60:06.3f}"
vtt=['WEBVTT','']
for i,(s,line) in enumerate(zip(start,lines)):
    x,r=sf.read(root/f'line{i}.wav')
    x=signal.resample_poly(x,R,r)
    x=signal.sosfilt(signal.butter(2,75,'highpass',fs=R,output='sos'),x)
    x=.78*np.tanh(x*(.23/np.std(x)))
    assert s + len(x)/R < (start+[D])[i+1], (i, len(x)/R)
    speech[sec(s):sec(s)+len(x)]=x
    line=line.replace("Astro dendro","astrodendro").replace("A I","AI").replace("Astro Tree R S","astro-tree-rs").replace("Rust powered","Rust-powered").replace("tree building","tree-building").replace("four hundred and thirty one","431")
    words=line.split()
    m=int(np.ceil(len(line)/58))
    for j in range(m):
        lo,hi=[round(len(words)*k/m) for k in [j,j+1]]
        vtt.extend([f'{stamp(s+len(x)/R*lo/len(words))} --> {stamp(s+len(x)/R*hi/len(words))}', ' '.join(words[lo:hi]),''])
Path('docs/structure.vtt').write_text('\n'.join(vtt))
# Slowly evolving open fifths, glass harmonics, and a low two-beat pulse.
chords=[[38,45,53,60,64],[34,41,53,57,62],[41,48,55,60,64],[36,43,52,55,62],
        [38,45,53,57,64],[34,41,50,57,60],[36,43,52,55,62],[38,45,53,60,64],
        [34,41,53,57,65],[36,43,52,60,67],[38,45,53,57,64],[41,48,55,60,69],
        [34,41,53,57,65],[38,45,52,57,62]]
chords[4:4]=chords[1:4]
for i,ch in enumerate(chords):
    s=i*4.15
    t=time(7)
    env=np.minimum(1,t/1.55)*np.minimum(1,(7-t)/2.9)
    for k,n in enumerate(ch):
        f=hz(n)
        for side in [-1,1]:
            a=2*np.pi*(f+side*.18)*t+.22*np.sin(2*t+k)+rng.random()*4
            place(s,env*(.033 if k<2 else .017)*(np.sin(a)+.22*np.sin(2*a)),side*.68)
    for j in range(8):
        if i<2 or (i<4 and j%2):continue
        a=s+.51875*j
        t=time(2.6)
        phase=2*np.pi*t*hz(ch[[2,3,4,1,3,4,2,3][j]]+12)
        place(a,.038*np.exp(-t*3.3)*(1-np.exp(-t*90))*(np.sin(phase)+.29*np.sin(2.001*phase)),.68*np.sin(j*2))
        if j%2==0 and a<67:
            place(a,.10*np.sin(2*np.pi*(48*t-2.2*np.exp(-24*t)))*np.exp(-t*9)*(1-np.exp(-t*120)))
for s in [0,4.1,10.45,17.35,24.3,31.35,38.48,46.45,57.05,66.86]:
    t=time(3.6)
    place(s,.21*np.sin(2*np.pi*(42*t-6*np.exp(-11*t)))*np.exp(-t*2)*(1-np.exp(-t*160)))
    if s:
        for side in [-1,1]:
            t=time(2.4)
            noise=signal.sosfilt(signal.butter(2,[280,3200],fs=R,btype='band',output='sos'),rng.standard_normal(len(t)))
            place(s-1.5,.085*noise*np.exp(-((t-1.42)/.35)**2),side*.85)
for s in [10.45,24.2,46.86,57.05,63,64.7,67]:
    for k,n in enumerate([74,81,88]):
        t=time(2)
        place(s+.072*k,.073*np.sin(t*2*np.pi*hz(n))*(1-np.exp(-150*t))*np.exp(-3*t),.4*(k-1))
for j in range(21):
    t=time(.08)
    place(46.5+.5*j,.033*np.sin(2*np.pi*1150*t)*np.exp(-80*t))
duck=np.convolve(np.mean(abs(speech.reshape(-1,480)),axis=1),np.ones(41)/41,'same')
music*=np.repeat(1.28-.66*np.clip(duck/.06,0,1),480)[:,None]
mix=music+speech[:,None]
mix*=np.clip((D-time(D))[:,None]/1.7,0,1)
sf.write(root/'mix.wav',.92*np.tanh(mix),R,subtype='PCM_24')
