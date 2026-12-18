"""Small algebra checks. No checkpoint and no benchmark."""
import torch,math
from pairing import sign_plan,read,compress,TAU,KAPPA,D,R

def checks():
    torch.set_num_threads(1)
    torch.manual_seed(500)
    b,h,g,n,d=3,8,2,94,12
    q,k,v=[torch.randn(b,H,n,d) for H in (h,g,g)]
    mask=torch.arange(n)[None,:]>=torch.tensor([0,24,35])[:,None]
    scale=d**-.5
    for mode in ('p58','p59','alt','den59','dense'):
        y,state,z=read(q,k,v,mask,scale,None,mode)
        assert torch.isfinite(y).all()
        if z:
            assert z[0][:,2].tolist()==[2,2,1]
        for j in [35,36,47,70,89,93]:
            part=read(q[:,:,:j+1],k[:,:,:j+1],v[:,:,:j+1],mask[:,:j+1],scale,None,mode)[0]
            torch.testing.assert_close(y[:,j],part[:,-1],atol=2e-6,rtol=2e-5)
        for i in range(b):
            start=int((~mask[i]).sum())
            bare=read(q[i:i+1,:,start:],k[i:i+1,:,start:],v[i:i+1,:,start:],mask[i:i+1,start:],scale,None,mode)[0]
            torch.testing.assert_close(bare[0],y[i,start:],atol=3e-6,rtol=2e-5)
            if state is not None:
                assert (state[0][i].sum(1)==0).all()
                assert int(state[0][i].abs().sum())==g*32*int(z[0][i,2])
        step=read(q[:,:,-1:],k,v,mask,scale,state,mode)[0]
        torch.testing.assert_close(step,y[:,-1:],atol=3e-6,rtol=2e-5)
    # Independent reference, unrolled vectors in the finite kernel Gram basis.
    keys=torch.randn(1,32,12,dtype=torch.float64)
    probes=torch.randn(1,19,12,dtype=torch.float64)
    a=keys[0]-keys[0].mean(0)
    x=torch.cat([a,probes[0]])
    x=x/(x.norm(dim=1,keepdim=True)/math.sqrt(R)).clamp_min(1.)
    emb=torch.linalg.cholesky(torch.exp(x@x.T))
    f=emb[:32:2]-emb[1:32:2]
    u=torch.cat((emb[32:],f/4))
    r=[u.clone()]
    for j in reversed(range(16)):
        a=r[-1].clone()
        a[:19]-=(a[:19]@f[j])[:,None]*f[j]/TAU
        a[19+j+1:]-=(a[19+j+1:]@f[j])[:,None]*f[j]/TAU
        r.append(a)
    r=r[::-1]
    for norm in (False,True):
        sign,debug=sign_plan(keys,probes,norm,True)
        y=torch.zeros_like(u)
        for i in range(16):
            vals=[]
            for s in [1,-1]:
                a=y.clone()
                a[:19]+=s*f[i]
                a[19+i+1:]+=s*f[i]
                cost=(KAPPA*TAU*((r[0] if norm else u).square().sum(1)-r[i+1].square().sum(1))).exp()*torch.cosh((r[i+1]*a).sum(1))
                vals.append(cost[:19].mean()+math.exp(-TAU/384)*cost[19:].mean())
            torch.testing.assert_close(torch.stack(vals),debug[0,i],rtol=1.e-10,atol=1.e-10)
            y[:19]+=sign[0,i]*f[i]
            y[19+i+1:]+=sign[0,i]*f[i]
    print('causality, padding, decision energies, mass and readback OK')
if __name__=='__main__':checks()
