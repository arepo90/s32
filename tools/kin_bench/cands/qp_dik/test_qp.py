import numpy as np, time
from scipy.optimize import minimize
from qp import solve_qp
rng=np.random.default_rng(0)
worst=0; nfail=0; ts=[]
for trial in range(300):
    n=8
    A=rng.normal(size=(10,n)); H=A.T@A+1e-3*np.eye(n); g=rng.normal(size=n)*3
    lb=-rng.uniform(0.1,1,n); ub=rng.uniform(0.1,1,n)
    G=rng.normal(size=(2,n)); h=-rng.uniform(0.1,0.5,2)
    C=np.vstack([np.eye(n),-np.eye(n),G]); d=np.concatenate([lb,-ub,h])
    t0=time.perf_counter(); x,Aset,ok=solve_qp(H,g,C,d); ts.append(time.perf_counter()-t0)
    if not ok: nfail+=1; continue
    f=lambda x:0.5*x@H@x+g@x
    r=minimize(f,np.zeros(n),jac=lambda x:H@x+g,constraints=[{'type':'ineq','fun':lambda x:C@x-d,'jac':lambda x:C}],method='SLSQP',options=dict(ftol=1e-12,maxiter=500))
    worst=max(worst,f(x)-r.fun, -min(C@x-d))
print('fail',nfail,'worst',worst,'ms p99',1e3*np.percentile(ts,99))
