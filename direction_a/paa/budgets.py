"""Exact balanced risk for anonymous class names with perfect visual recognition."""
from math import comb
import csv
import numpy as np


def missing_risk(k,bmax):
    # State r is the number of unrepresented IDs after b independent draws.
    r=np.arange(k+1)
    mass=np.eye(1,k+1,k).ravel()
    risk=[]
    for b in range(bmax+1):
        risk.append(mass@np.maximum(r-1,0)/k)
        new=mass*r/k
        mass=mass-new+np.roll(new,-1)
    return np.array(risk)


def bounds(k,bmax):
    b=np.arange(bmax+1)
    single=(1-1/k)**b
    pair=(k-1)*(1-2/k)**b
    size=2+(k-2)*((k-3)/(k-2))**b
    return np.maximum(single-1/k,pair/size),np.minimum(single,pair/2)


def finite_risk(counts):
    # Coefficient of z^b in the product of ((1+z)^n_i-1) counts full covers.
    n=sum(counts)
    k=len(counts)
    polynomial=np.array([1],dtype=object)
    for count in counts:
        polynomial=np.convolve(polynomial,[0]+[comb(count,j) for j in range(1,count+1)])
    return np.array([(sum(comb(n-c,b) for c in counts)-comb(n,b)+polynomial[b])/(k*comb(n,b))
                     for b in range(n+1)],dtype=float)


def table():
    with open('budgets.csv','w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['k','epsilon','exact','necessary','sufficient','perfect_selection','balanced_six'])
        for k in (5,10,20,30,50):
            risk=missing_risk(k,20*k)
            low,high=bounds(k,20*k)
            finite=finite_risk([6]*k)
            for epsilon in (.1,.05,.01,.001):
                def first(a):
                    return np.flatnonzero(a<=epsilon+1.e-15)[0]
                writer.writerow([k,epsilon,first(risk),first(low),first(high),
                                 max(0,k-1-int(k*epsilon)),first(finite)])


if __name__=='__main__':
    table()


def finite_bounds(counts,b):
    from itertools import combinations
    n,k=sum(counts),len(counts)
    den=comb(n,b)
    a=sum(comb(n-i,b) for i in counts)/den
    pairs=2*sum(comb(n-i-j,b) for i,j in combinations(counts,2))/den
    return max(a-1,pairs/(2+a))/k,min(a,pairs/2)/k
