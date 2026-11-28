import numpy as np
dt=0.001
def resp(d, ts, ty, dd=0.05, sv=3.2, pwm=0.02, phases=20, T=0.6, cmd_t=0.0):
    out=[]
    n=int(T/dt)
    t=np.arange(1,n+1)*dt
    for ph in range(phases):
        phi = ph*pwm/phases if pwm>0 else 0
        delta=0.0; teff=0.0; hold=0.0
        r=np.zeros(n)
        for i in range(n):
            ti=t[i]
            c = dd if ti - d >= cmd_t else 0.0   # delayed command
            if pwm>0:
                # edge if a pwm boundary (phi + m*pwm) falls in (ti-dt, ti]
                m_now=np.floor((ti-phi)/pwm); m_prev=np.floor((ti-dt-phi)/pwm)
                if m_now>m_prev: hold=c
                tgt=hold
            else: tgt=c
            rate=np.clip((tgt-delta)/ts, -sv, sv); delta+=rate*dt
            tk=np.tan(delta)
            if ty>0: teff+= (tk-teff)*dt/ty
            else: teff=tk
            r[i]=teff
        out.append(r)
    r=np.mean(out,0); r=r/np.tan(dd)
    res=[]
    for p in (0.1,0.5,0.9):
        k=np.argmax(r>=p); res.append(1e3*(t[k-1]+(p-r[k-1])/(r[k]-r[k-1])*dt))
    return res
tgt=np.array([47.5,80,125])
print('kin d.030 ts.04 no pwm', np.round(resp(0.030,0.04,0,pwm=0),1))
print('kin d.033 ts.04 + pwm', np.round(resp(0.033,0.04,0),1))
print('kin d.023 ts.04 + pwm', np.round(resp(0.023,0.04,0),1))
best=[]
for d in np.arange(0.010,0.0361,0.001):
  for ty in (0,0.005,0.01,0.015,0.02,0.025,0.03):
    for ts in (0.03,0.035,0.04):
      a=np.array(resp(d,ts,ty,phases=10)); b=np.array(resp(d,ts,ty,dd=0.15,phases=10))
      e=np.sqrt(np.mean(((a-tgt))**2)*0.5+np.mean((b-tgt)**2)*0.5)
      best.append((e,d,ts,ty,np.round(a,1),np.round(b,1)))
best.sort(key=lambda x:x[0])
for b in best[:15]: print('%.2f d %.3f ts %.3f ty %.3f small %s large %s'%b)
for ts in (0.03,0.035,0.04):
  sub=[b for b in best if abs(b[2]-ts)<1e-9]
  for ty in (0,0.01,0.02):
    s2=[b for b in sub if abs(b[3]-ty)<1e-9]
    print('best for ts',ts,'ty',ty,'->','%.2f d %.3f ts %.3f ty %.3f small %s large %s'%s2[0])
