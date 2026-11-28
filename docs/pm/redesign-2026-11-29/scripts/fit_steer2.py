import numpy as np, itertools
exec(open('fit_steer.py').read().split("tgt=np.array")[0])
tgt=np.array([47,80,126])
best=[]
for ts in (0.02,0.025,0.03,0.035):
  for ty in np.arange(0.005,0.0351,0.0025):
    for d in np.arange(0.014,0.040,0.002):
      a=np.array(resp(d,ts,ty,phases=10)); b=np.array(resp(d,ts,ty,dd=0.15,phases=10))
      e=np.sqrt(0.5*np.mean((a-tgt)**2)+0.5*np.mean((b-tgt)**2))
      best.append((e,d,ts,ty,np.round(a,1),np.round(b,1)))
best.sort(key=lambda x:x[0])
for b in best[:12]: print('%.2f d %.3f ts %.3f ty %.4f small %s large %s'%b)
