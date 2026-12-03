import copy
import torch
import pytest
from pitchbev.segmentation.continue_experiment import restore,assert_state_equal


def test_restored_optimizer_and_sampler_continue_same_next_update():
    torch.manual_seed(42)
    a=torch.nn.Linear(3,2);oa=torch.optim.AdamW(a.parameters(),lr=.0003,weight_decay=0)
    x=torch.randn(4,3);y=torch.randn(4,2)
    for _ in range(3):
        oa.zero_grad();((a(x)-y)**2).mean().backward();oa.step()
    g=torch.Generator().manual_seed(7);torch.randperm(1000,generator=g)
    saved=copy.deepcopy({'model':a.state_dict(),'optimizer':oa.state_dict(),'epoch':5,'best':.2,'best_epoch':5,'loader_generator_state':g.get_state(),'rng_state':torch.get_rng_state()})
    b=torch.nn.Linear(3,2);ob=torch.optim.AdamW(b.parameters(),lr=.01);gb=torch.Generator()
    assert restore(b,ob,gb,saved)==6
    assert torch.equal(torch.randperm(1000,generator=g),torch.randperm(1000,generator=gb))
    for model,opt in [(a,oa),(b,ob)]:
        opt.zero_grad();((model(x)-y)**2).mean().backward();opt.step()
    assert_state_equal(a.state_dict(),b.state_dict());assert_state_equal(oa.state_dict(),ob.state_dict())


def test_missing_optimizer_state_is_rejected():
    model=torch.nn.Linear(3,2);optimizer=torch.optim.AdamW(model.parameters());generator=torch.Generator()
    with pytest.raises(ValueError,match='required continuation state'):restore(model,optimizer,generator,{'model':model.state_dict()})
