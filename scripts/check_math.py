#!/usr/bin/env python3
"""Independent FP64 check; not a native Rust execution test. Requires NumPy."""
import numpy as np

def main():
    rng=np.random.default_rng(42)
    err=normerr=0.0
    num=0
    for d in (8,16,128,384,512,768,1024):
        for b in (2,4):
            levels=np.array([-1.5104176,-.45278004,.45278004,1.5104176] if b==2 else [-2.7311945,-2.067441,-1.6164382,-1.2547154,-.9410289,-.6557474,-.38741016,-.128177,.128177,.38741016,.6557474,.9410289,1.2547154,1.6164382,2.067441,2.7311945],np.float32).astype(float)
            for i in range(100):
                c=rng.normal(size=d);c/=np.linalg.norm(c)
                if i<10:
                    c=np.zeros(d);c[0]=1;c[1]=10.**(-i-3);c/=np.linalg.norm(c)
                v=c.copy()
                v[0]=-np.dot(c[1:],c[1:])/(1+c[0]) if c[0]>0 else c[0]-1
                n=np.linalg.norm(v)
                if n>0:v/=n
                def h(x):
                    return x-2*np.dot(x,v)*v
                if np.linalg.norm(h(c)-np.eye(1,d)[0])>=1e-12:
                    raise ValueError("reflector failed")
                k=rng.integers(0,2**b,size=d-1);g=int(rng.integers(4));t=rng.uniform(0,np.pi)
                q=rng.normal(size=d);q/=np.linalg.norm(q)
                code=bytearray(d*b//8+1)
                for j,a in enumerate(k):
                    p=j*b;code[p//8]|=int(a)<<(p%8)
                p=(d-1)*b;code[p//8]|=g<<(p%8)
                kk=np.array([(code[j*b//8]>>(j*b%8))&((1<<b)-1) for j in range(d-1)])
                if not np.array_equal(kk,k) or ((code[p//8]>>(p%8))&3)!=g:
                    raise ValueError("packing failed")
                w=levels[kk];z=np.r_[0,w/np.linalg.norm(w)]
                y=np.cos(t)*c+np.sin(t)*h(z)
                sc=np.cos(t)*np.dot(q,c)+np.sin(t)*np.dot(h(q)[1:],w)/np.linalg.norm(w)
                err=max(err,abs(sc-np.dot(q,y)));normerr=max(normerr,abs(np.linalg.norm(y)-1));num+=1
    if err>=1e-12 or normerr>=1e-12:
        raise ValueError("mathematical contract failed")
    print("Independent math checks:",num,"maximum score error:",err,"maximum norm error:",normerr)

if __name__=="__main__":
    main()
