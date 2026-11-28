import numpy as np
src=open('fit_speed.py').read().split('best=[]')[0]
exec(src)
def sim2(v0,c0,dc,dv,Ru,Rd,tau,tau2,T=1.6):
    n=int(T/dt); v=v0; vr=c0 if v0>0.3 else 0.0; vf=vr; c1=c0+dc
    out=np.zeros(n)
    for i in range(n):
        t=(i+1)*dt
        c = c1 if t>=dv else c0
        up = c>vr
        R = Ru if (up and vr>=0) else Rd
        vr = vr + np.clip(c-vr, -R*dt, R*dt)
        vf = vf + (vr-vf)*dt/tau2
        a=(vf-v)/tau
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
best=[]
for dv in (0.02,):
  for Ru in (2,2.5,3,3.5,4):
    for Rd in (3,4,5,6):
      for tau in (0.04,0.06,0.08,0.1,0.12):
        for tau2 in (0.04,0.06,0.08,0.1,0.12,0.15):
          E=[];P=[]
          for c in cls:
            v0=c['v0'] if c['kind']=='brake' else 0.0; c0=v0 if c['kind']=='brake' else 0.0
            r=sim2(v0,c0,c['dc'],dv,Ru,Rd,tau,tau2); P.append(np.round(r,3)); E.append(np.nan_to_num(r-c['t'],nan=1.0))
          e=np.sqrt(np.mean(np.concatenate(E)**2)); best.append((e,dv,Ru,Rd,tau,tau2,P))
best.sort(key=lambda x:x[0])
for b in best[:4]:
    print('rmse %.3f dv %.3f Ru %.1f Rd %.1f tau %.3f tau2 %.3f'%b[:6]);
    for c,p in zip(cls,b[6]): print('    %-16s dc %5.2f real %s model %s'%(c['kind'],c['dc'],np.round(c['t'],3),p))
