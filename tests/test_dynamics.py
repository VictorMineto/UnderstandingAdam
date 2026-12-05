import math
import numpy as np
import pytest

from understanding_adam.dynamics import signed_add, simulate, slope, theory
from understanding_adam.experiments import objective, grid, bifurcation


def test_signed_arithmetic():
    assert signed_add(0.,1,0.,-1)[1] == 0
    log_value, sign = signed_add(math.log(3),1,math.log(2),-1)
    assert sign == 1
    assert math.exp(log_value) == pytest.approx(1.)


@pytest.mark.parametrize("method,bias",[("gd",False),("adam",False),("adam",True)])
def test_first_step(method,bias):
    a=simulate(steps=1,method=method,bias=bias)
    assert np.exp(a.column("log_abs_x")[-1]) == pytest.approx(.999,abs=1e-12)


@pytest.mark.parametrize("k",[4,6,8])
def test_rate(k):
    a=simulate(k=k)
    assert slope(a,4000,6000) == pytest.approx(theory(k,.9,.93).rate,rel=1e-8)


def test_theory_regions():
    assert theory(4,.9,.91).stable
    assert not theory(4,.9,.895).stable
    assert not theory(4,.9,.8).exists


@pytest.mark.parametrize("bias",[False,True])
def test_independent_direct_recurrence(bias):
    x=1.
    m=v=0. if bias else 1.
    a=simulate(steps=100,bias=bias)
    for t in range(100):
        g=x**3
        m=.9*m+.1*g
        v=.93*v+.07*g*g
        mh=m/(1-.9**(t+1)) if bias else m
        vh=v/(1-.93**(t+1)) if bias else v
        x-=.001*mh/math.sqrt(vh)
        assert np.exp(a.column("log_abs_x")[t+1])*a.column("sign_x")[t+1] == pytest.approx(x,abs=1e-12)


def test_epsilon():
    assert simulate(eps=1e-8).final_log_loss > simulate().final_log_loss


def test_record_false():
    a,b=simulate(steps=100),simulate(steps=100,record=False)
    assert b.rows.shape == (1,9)
    np.testing.assert_allclose(a.rows[-1],b.rows[-1])


def test_invalid_config():
    with pytest.raises(ValueError):
        simulate(k=3)
    with pytest.raises(ValueError):
        simulate(b2=1.)


@pytest.mark.parametrize("k",range(4))
def test_gradient(k):
    x,y,h=.8,1.1,1e-6
    _,gx,gy=objective(k,x,y)
    assert gx == pytest.approx((objective(k,x+h,y)[0]-objective(k,x-h,y)[0])/(2*h),rel=1e-7)
    assert gy == pytest.approx((objective(k,x,y+h)[0]-objective(k,x,y-h)[0])/(2*h),rel=1e-7)


def test_grid_and_bifurcation():
    rows=list(grid(4,3,10))
    assert len(rows)==9
    assert np.isfinite(np.array(rows)[:,6]).all()
    points,escaped=bifurcation(16,30)
    assert len(points)>0 and len(escaped)>0


def test_legacy_rate_regression():
    # Regression targets from the archived JavaScript experiment, not hardcoded output.
    expected=[-.07257069283485112,-.054428019626150584,-.0483804618899072]
    for k,target in zip((4,6,8),expected):
        assert slope(simulate(k=k),4000,6000) == pytest.approx(target,abs=1e-10)
