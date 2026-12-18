"""Constant-interaction thermodynamics and sequential transport in eV, V and s."""
from __future__ import annotations

import operator

import numpy as np


_Q = 1.602176634e-19
_KB = 8.617333262e-5


def _axis(values, name):
    axis = np.asarray(values, dtype=float)
    if axis.ndim != 1 or not axis.size or not np.isfinite(axis).all():
        raise ValueError(f"{name} needs a nonempty, finite one-dimensional array")
    return axis


def _multiplicity(degeneracy):
    copies = operator.index(degeneracy)
    if copies < 1:
        raise ValueError("orbital degeneracy must be a positive integer")
    return copies


def stability_diagram(result, left, right, *, point=0, degeneracy=2):
    """Ground-state electron counts (right voltage, left voltage, site) at equilibrium.
    Each localized orbital can hold 'degeneracy' electrons. The site energies,
    screened interaction matrix and lever arms are frozen at the reference bias.
    Both voltage axes are absolute plunger voltages in V.
    """
    left, right = _axis(left, "left"), _axis(right, "right")
    copies = _multiplicity(degeneracy)
    u = result.charging_energies()[point]
    if u.shape != (2,2):
        raise ValueError("charge stability needs a double dot")
    ref = result.points[point]
    v = ref["bias"]
    if v["source"] != v["drain"]:
        raise ValueError("ground-state charge stability needs a common lead voltage")
    a = result.lever_arms()[point][:, [result.contacts.index("left"), result.contacts.index("right")]]
    site = np.asarray(ref["site_energies"]) + v["source"]
    site = site - (left[None,:,None]-v["left"])*a[:,0] - (right[:,None,None]-v["right"])*a[:,1]
    ground = np.full(site.shape[:-1], np.inf)
    charge = np.zeros(site.shape, dtype=int)
    for l in range(copies+1):
        for r in range(copies+1):
            energy = l*site[...,0]+r*site[...,1]+u[0,0]*l*(l-1)/2+u[1,1]*r*(r-1)/2+u[0,1]*l*r
            lower = energy < ground
            ground[lower] = energy[lower]
            charge[lower] = (l,r)
    return charge


def _canonical(levels, kt):
    # Row p omits orbital p. The last row includes all orbitals. Column n
    # sums the Boltzmann weights of exactly n occupied spin orbitals.
    m = len(levels)
    log_z = np.full((m+1,m+1), -np.inf)
    log_z[:,0] = 0.
    log_w = -(levels-levels[0])/kt
    for p,w in enumerate(log_w):
        added = log_z[:,:p+1] + w
        added[p] = -np.inf
        log_z[:,1:p+2] = np.logaddexp(log_z[:,1:p+2], added)
    without = log_z[:-1,:-1].T
    # One transition link per n -> n+1. Empty is conditional on n,
    # occupied on n+1. Hard-to-populate charge sectors remain representable.
    empty = without-log_z[-1,:-1,None]
    occupied = without+log_w-log_z[-1,1:,None]
    return empty, occupied


def sequential_tunnelling(levels, charging_energy, temperature, gate, drain, *, rates,
                          alpha_gate=1., alpha_drain=0., source=0., degeneracy=1):
    """Charge master equation with rapid thermalization within each charge sector.
    Levels (eV) refer to zero gate and drain. Adding electron N+1 costs its
    orbital energy plus N*charging_energy. 'rates' are the source and drain
    rates (s^-1), each scalar or one per orbital before repeating degeneracies.
    Returns current (A) and dI/dVd (S) of shape (len(drain), len(gate)).
    Positive current counts electrons moving from source to drain.
    """
    levels, gate, drain = _axis(levels, "levels"), _axis(gate, "gate"), _axis(drain, "drain")
    if not np.isfinite([charging_energy, temperature, alpha_gate, alpha_drain, source]).all() or temperature<=0 or charging_energy<0:
        raise ValueError("supply positive temperature, nonnegative charging energy and finite voltages and lever arms")
    copies = _multiplicity(degeneracy)
    if len(rates) != 2:
        raise ValueError("supply source and drain rates")
    source_rates, drain_rates = [np.broadcast_to(np.asarray(a,dtype=float), levels.shape) for a in rates]
    if any(not np.isfinite(a).all() or np.any(a < 0) for a in (source_rates,drain_rates)):
        raise ValueError("tunnel rates must be finite and nonnegative")
    shape = (len(drain),len(gate))
    if not source_rates.any() or not drain_rates.any():
        return dict(current=np.zeros(shape), conductance=np.zeros(shape))
    with np.errstate(divide="ignore"):
        gamma = [np.repeat(np.log(r), copies) for r in (source_rates,drain_rates)]
    states = np.repeat(levels, copies)
    m = len(states)
    kt = _KB*temperature
    empty, occupied = _canonical(states, kt)
    addition = charging_energy*np.arange(m)[:,None]+states
    empty = [empty+rate for rate in gamma]
    occupied = [occupied+rate for rate in gamma]

    def flux(vd, gates):
        if vd == source:
            return np.zeros(len(gates))
        energy = (addition[None,:,:] - alpha_gate*gates[:,None,None] - alpha_drain*vd)/kt
        ins, outs = [], []
        for k,v in enumerate((source,vd)):
            delta = energy+v/kt
            ins.append(np.logaddexp.reduce(empty[k]-np.logaddexp(0.,delta), axis=-1))
            outs.append(np.logaddexp.reduce(occupied[k]-np.logaddexp(0.,-delta), axis=-1))
        # The sum of the lead fluxes vanishes on each link of the stationary
        # birth-death chain. P[n+1]/P[n] is its up/down rate ratio.
        down = np.logaddexp(*outs)
        ratios = np.logaddexp(*ins)-down
        log_p = np.concatenate((np.zeros((len(gates),1)),np.cumsum(ratios,axis=1)),axis=1)
        log_p -= np.logaddexp.reduce(log_p,axis=1,keepdims=True)
        # Detailed balance within each reservoir gives the backward/forward
        # cycle ratio exactly. expm1 preserves the linear-response current.
        forward = ins[0]+outs[1] if vd>source else ins[1]+outs[0]
        cycles = np.exp(np.logaddexp.reduce(log_p[:,:-1]+forward-down,axis=1))
        return np.sign(vd-source)*_Q*cycles*(-np.expm1(-abs(vd-source)/kt))

    current, conductance = np.empty(shape), np.empty(shape)
    step = kt*1e-4
    chunk = max(1, 250_000//(m*m))
    for j,vd in enumerate(drain):
        for first in range(0,len(gate),chunk):
            sl = slice(first,first+chunk)
            current[j,sl] = flux(vd, gate[sl])
            conductance[j,sl] = (flux(vd+step,gate[sl])-flux(vd-step,gate[sl]))/(2*step)
    return dict(current=current, conductance=conductance)


def diamonds(result, gate, drain, *, rates, point=0, degeneracy=2):
    """Single-dot current and differential conductance against absolute plunger
    and drain voltages. Other electrodes remain at the reference bias.
    """
    u = result.charging_energies()[point]
    if u.shape != (1,1):
        raise ValueError("Coulomb diamonds require a single dot")
    bias = result.points[point]["bias"]
    ag, ad = (result.lever_arms(c)[point,0] for c in ("plunger","drain"))
    energies = result.levels()[point]+ag*bias["plunger"]+ad*bias["drain"]
    return sequential_tunnelling(energies, u[0,0], result.temperature, gate, drain, rates=rates,
                                 alpha_gate=ag, alpha_drain=ad, source=bias["source"], degeneracy=degeneracy)
