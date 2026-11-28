import json, numpy as np
d=json.load(open('/data/pm-delay-budget-2026-11-29/longi.json'))
# event classes: (kind, |dc| lo, hi) -> median v0, c0, dc, and t10/50/90 medians
cls=[]
for kind,lo,hi in (('accel_from_rest',0.5,1.5),('accel_from_rest',1.5,2.5),('brake',0.5,1.5),('brake',1.5,2.5),('brake',2.5,3.5),('brake',3.5,10)):
    R=[r for r in d if r['car']=='comp' and r['kind']==kind and lo<=abs(r['dc'])<hi]
    f=lambda k: np.array([r.get(k) if r.get(k) is not None else np.nan for r in R],float)
    cls.append(dict(kind=kind,n=len(R),v0=np.nanmedian(f('v0')),c0=np.nanmedian(f('c0')),dc=np.nanmedian(f('dc')),
        t=np.array([np.nanmedian(f('t10')),np.nanmedian(f('t50')),np.nanmedian(f('t90'))])))
dt=0.001
a_max,v_sw,a_br,c_roll,c_drag=5.604,7.0,5.0,None,None
import sys; sys.path.insert(0,'/home/shchon11/F1tenth_E2E/f1sim')
from f1sim.params import Config
cfg=Config(); c_roll=cfg.vehicle.c_roll; c_drag=cfg.vehicle.c_drag
def sim(v0,c0,dc,dv,Ru,Rd,tau,T=1.6):
    n=int(T/dt); v=v0; vr=c0 if v0>0.3 else 0.0; c1=c0+dc
    out=np.zeros(n)
    for i in range(n):
        t=(i+1)*dt
        c = c1 if t>=dv else c0
        # setpoint ramp: toward c at Ru when |vr| grows (accelerating forward), Rd when it shrinks
        up = c>vr
        R = Ru if (up and vr>=0) else Rd
        vr = vr + np.clip(c-vr, -R*dt, R*dt)
        a=(vr-v)/tau
        alim=a_max*min(1.0, v_sw/max(abs(v),1e-3))
        a=min(max(a,-a_br),alim)
        res=c_roll*np.tanh(v/0.05)+c_drag*v*abs(v); res=np.sign(v)*min(abs(res),abs(v)/dt)
        v=v+(a-res)*dt
        out[i]=v
    s=np.sign(dc); dvv=s*(out-v0); tt=np.arange(1,n+1)*dt
    r=[]
    for p in (0.1,0.5,0.9):
        k=np.where(dvv>=p*abs(dc))[0]
        r.append(tt[k[0]] if len(k) else np.nan)
    return np.array(r)
for c in cls: print(c['kind'],c['n'],'v0 %.2f c0 %.2f dc %.2f'%(c['v0'],c['c0'],c['dc']),'t',np.round(c['t'],3))
best=[]
for dv in (0.02,):
  for Ru in (1.5,2,2.5,3,3.5,4,5):
    for Rd in (2,3,4,5,6,8):
      for tau in (0.03,0.05,0.08,0.12,0.16,0.2,0.25):
        E=[];P=[]
        for c in cls:
            v0=c['v0'] if c['kind']=='brake' else 0.0; c0=v0 if c['kind']=='brake' else 0.0
            r=sim(v0,c0,c['dc'],dv,Ru,Rd,tau); P.append(np.round(r,3)); E.append(np.nan_to_num(r-c['t'],nan=1.0))
        e=np.sqrt(np.mean(np.concatenate(E)**2)); best.append((e,dv,Ru,Rd,tau,P))
best.sort(key=lambda x:x[0])
for b in best[:8]:
    print('rmse %.3f dv %.3f Ru %.1f Rd %.1f tau %.3f'%b[:5]); 
    for c,p in zip(cls,b[5]): print('    %-16s dc %5.2f real %s model %s'%(c['kind'],c['dc'],np.round(c['t'],3),p))
