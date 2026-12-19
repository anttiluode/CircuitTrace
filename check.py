from lab import Lab,torch,DynamicCache
import sys
a=Lab('--real' not in sys.argv)
with torch.inference_mode():
    ids=a.tensor([1,4,6,8,2,7])
    y=a.net(ids,use_cache=False).logits[0,-1].float()
    z=a.step(ids,a.base,{})
    print('native max logit difference',float((y-z).abs().max()))
    torch.testing.assert_close(y,z,atol=.03 if not a.tiny else 1e-5,rtol=.01)
    modes=a.base.copy()
    modes[:4]=['off','noAttn','noMLP','bridge']
    a.fit([3],['a simple sentence','Who lives in the sea?'],4)
    for ms in (a.base,modes):
        kv=DynamicCache(config=a.net.config)
        gain=a.gains({'2-0':0})
        full=a.step(ids,ms,gain)
        a.step(ids[:,:-1],ms,gain,0,kv)
        last=a.step(ids[:,-1:],ms,gain,5,kv)
        torch.testing.assert_close(full,last,atol=.25 if not a.tiny else 1e-5,rtol=.05)
    assert a.cost(a.base)==0 and a.cost(modes)>0
    assert torch.equal(z,a.step(ids,a.base,{}))
    print('passed',a.info)
