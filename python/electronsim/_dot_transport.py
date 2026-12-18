"""Constant-interaction thermodynamics and sequential transport in eV, V and s."""
from __future__ import annotations

import operator

import numpy as np


_Q = 1.602176634e-19
_KB = 8.617333262e-5
_MU_B = 5.7883818e-5  # eV/T


def _axis(values, name):
    axis = np.asarray(values, dtype=float)
    if axis.ndim != 1 or not axis.size or not np.isfinite(axis).all():
        raise ValueError(f"{name} needs a nonempty, finite one-dimensional array")
    return axis


def _state_offsets(degeneracy, default, magnetic_field, g_factor, valley_splitting, orbitals):
    field = 0. if magnetic_field is None else magnetic_field
    if not np.isfinite([field, g_factor]).all():
        raise ValueError("magnetic field and g factor must be finite")
    if valley_splitting is not None:
        valley = np.broadcast_to(np.asarray(valley_splitting,dtype=float),(orbitals,))
        if not np.isfinite(valley).all() or np.any(valley < 0):
            raise ValueError("valley splitting must be finite and nonnegative")
    resolved = magnetic_field is not None or valley_splitting is not None
    minimum = 4 if valley_splitting is not None else 2
    copies = (minimum if resolved else default) if degeneracy is None else operator.index(degeneracy)
    if copies < 1:
        raise ValueError("orbital degeneracy must be a positive integer")
    if not resolved:
        return np.zeros((orbitals,copies))
    if copies % minimum:
        raise ValueError(f"resolved spectrum needs a multiplicity divisible by {minimum}")
    zeeman = abs(g_factor*field)*_MU_B/2
    spin = np.broadcast_to([-zeeman,zeeman],(orbitals,2))
    levels = spin if valley_splitting is None else np.column_stack((spin,spin+valley[:,None]))
    return np.repeat(np.sort(levels,axis=1),copies//minimum,axis=1)


def stability_diagram(result, left, right, *, point=0, degeneracy=None, magnetic_field=None,
                      g_factor=2., valley_splitting=None):
    """Ground-state electron counts (right voltage, left voltage, site) at equilibrium.
    Site energies acquire spin and optional valley offsets in eV. The
    screened interaction matrix and lever arms are frozen at the reference bias.
    Both voltage axes are absolute plunger voltages in V.
    """
    left, right = _axis(left, "left"), _axis(right, "right")
    u = result.charging_energies()[point]
    if u.shape != (2,2):
        raise ValueError("charge stability needs a double dot")
    ref = result.points[point]
    if valley_splitting is None:
        valley_splitting = ref.get("site_valley_splittings")
    offsets = _state_offsets(degeneracy, 2, magnetic_field, g_factor, valley_splitting, 2)
    if "site_valley_splittings" in ref:
        # The off-diagonal interface coupling gives eigenvalues ±Δ/2.
        offsets -= np.broadcast_to(valley_splitting,(2,))[:,None]/2
    shells = np.column_stack((np.zeros(2),np.cumsum(offsets,axis=1)))
    v = ref["bias"]
    if v["source"] != v["drain"]:
        raise ValueError("ground-state charge stability needs a common lead voltage")
    a = result.lever_arms()[point][:, [result.contacts.index("left"), result.contacts.index("right")]]
    site = np.asarray(ref["site_energies"]) + v["source"]
    site = site - (left[None,:,None]-v["left"])*a[:,0] - (right[:,None,None]-v["right"])*a[:,1]
    ground = np.full(site.shape[:-1], np.inf)
    charge = np.zeros(site.shape, dtype=int)
    for l in range(shells.shape[1]):
        for r in range(shells.shape[1]):
            energy = shells[0,l]+shells[1,r]+l*site[...,0]+r*site[...,1]+u[0,0]*l*(l-1)/2+u[1,1]*r*(r-1)/2+u[0,1]*l*r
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
                          alpha_gate=1., alpha_drain=0., source=0., degeneracy=None,
                          magnetic_field=None, g_factor=2., valley_splitting=None):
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
    offsets = _state_offsets(degeneracy, 1, magnetic_field, g_factor, valley_splitting, len(levels))
    copies = offsets.shape[1]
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
    states = (levels[:,None]+offsets).ravel()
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


def diamonds(result, gate, drain, *, rates, point=0, degeneracy=None, magnetic_field=None,
             g_factor=2., valley_splitting=None):
    """Single-dot current and differential conductance against absolute plunger
    and drain voltages. Other electrodes remain at the reference bias.
    """
    u = result.charging_energies()[point]
    if u.shape != (1,1):
        raise ValueError("Coulomb diamonds require a single dot")
    bias = result.points[point]["bias"]
    ag, ad = (result.lever_arms(c)[point,0] for c in ("plunger","drain"))
    energies = result.levels()[point]+ag*bias["plunger"]+ad*bias["drain"]
    interface_gaps = result.points[point]["orbitals"].get("valley_splittings")
    if interface_gaps is not None:
        if valley_splitting is None:
            valley_splitting = interface_gaps
        # The master equation takes the lower valley as its input level.
        energies = energies - np.asarray(valley_splitting,dtype=float)/2
    if degeneracy is None and valley_splitting is None:
        degeneracy = 2
    return sequential_tunnelling(energies, u[0,0], result.temperature, gate, drain, rates=rates,
                                 alpha_gate=ag, alpha_drain=ad, source=bias["source"], degeneracy=degeneracy,
                                 magnetic_field=magnetic_field, g_factor=g_factor, valley_splitting=valley_splitting)


def exchange_energy(result, detuning=None, *, point=0):
    """Two-electron triplet minus singlet ground energy (eV).
    Detuning is the total left minus right site energy in eV. Omit it to
    use the computed detuning. Tunnel and Coulomb integrals stay fixed.
    """
    u = result.charging_energies()[point]
    if u.shape != (2,2):
        raise ValueError("exchange requires a double dot")
    if detuning is None:
        left,right = result.points[point]["site_energies"]
        detuning = left-right
    delta = np.asarray(detuning,dtype=float)
    if not np.isfinite(delta).all():
        raise ValueError("detuning must be finite")
    t = result.tunnel_couplings()[point]
    mutual = (u[0,1]+u[1,0])/2
    a,b = u[0,0]-mutual+delta, u[1,1]-mutual-delta
    # Singlets (2,0), (1,1), (0,2), relative to the (1,1) triplet.
    singlet = np.zeros((*delta.shape,3,3))
    singlet[...,0,0],singlet[...,2,2] = a,b
    singlet[...,0,1] = singlet[...,1,0] = singlet[...,2,1] = singlet[...,1,2] = np.sqrt(2.)*t
    j = -np.linalg.eigvalsh(singlet)[...,0]
    # Recover very small gaps through the secular equation. Subtraction
    # near the singly occupied triplet costs precision for opaque barriers.
    inside = (a>0) & (b>0) & (j < .1*np.minimum(a,b))
    correction = (np.divide(t,a+j,out=np.zeros_like(j),where=inside)
                  + np.divide(t,b+j,out=np.zeros_like(j),where=inside))
    return np.where(inside,2*t*correction,j)
