/* Copyright 2026 The WarpX Community
 *
 * This file is part of WarpX.
 *
 * License: BSD-3-Clause-LBNL
 */
#ifndef WARPX_INFLOW_MOMENTS_H_
#define WARPX_INFLOW_MOMENTS_H_

#include <AMReX_Array.H>
#include <AMReX_GpuQualifiers.H>
#include <AMReX_Parser.H>
#include <AMReX_REAL.H>

#include <AMReX_BaseFwd.H>

#include <array>
#include <memory>

/** Prescribed plasma inflow through a domain side, for the deposited moments.
 *
 *  Sides flagged by boundary.inflow_moments_lo / boundary.inflow_moments_hi
 *  (one 0/1 per direction) carry a prescribed incoming plasma. The plasma
 *  outside the domain is not represented by particles nor by mirror images:
 *  particles deposit only while they are inside the domain at the deposit
 *  time, and the deposit of the outside plasma is added analytically from the
 *  prescribed moments, uniform along the normal direction,
 *
 *      inflow.rho_<d>_<side>(t1,t2,t)                 charge density
 *      inflow.Jx_<d>_<side>(t1,t2,t), Jy_..., Jz_...  current density
 *
 *  (t1, t2 the coordinates transverse to the side, as for the insulator;
 *  x, y in RZ are r, theta and Jx, Jy are J_r, J_theta). The outside deposit
 *  at a grid point is the moment times the fraction of the particle shape
 *  centred there that lies outside the domain. Each region is then counted
 *  once, at both the charge (full step) and current (half step) times, so a
 *  uniform inflow is reproduced exactly up to the boundary. Only the m = 0
 *  azimuthal mode is set in RZ. */
namespace warpx::inflow
{
    /** Sides flagged by boundary.inflow_moments_lo/hi */
    amrex::GpuArray<amrex::GpuArray<int,2>,AMREX_SPACEDIM> MomentSides ();

    /** Whether any side is flagged */
    bool AnyMomentSide ();

    /** Sides flagged by boundary.outflow_moments_lo/hi: a free outflow. The plasma
     *  outside is the zero-gradient continuation of the inside, represented by the
     *  even (mirror-image) fold of the deposit, so particles that are outside at the
     *  deposit time (already left, not yet removed) must not deposit as well. */
    amrex::GpuArray<amrex::GpuArray<int,2>,AMREX_SPACEDIM> OutflowSides ();

    /** Sides where particles outside the domain at the deposit time do not deposit
     *  (inflow_moments or outflow_moments) */
    amrex::GpuArray<amrex::GpuArray<int,2>,AMREX_SPACEDIM> MaskSides ();

    /** Whether any side masks the deposit */
    bool AnyMaskSide ();

    /** Fraction of a B-spline particle shape of the given order, centred at
     *  distance d (in cells) inside the domain, that lies outside it. */
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    amrex::Real OutsideFraction (int order, amrex::Real d)
    {
        using namespace amrex::literals;
        // CDF of the shape at x = -d, F(x) = 1 - F(-x)
        amrex::Real const x = -d;
        amrex::Real const ax = (x < 0._rt) ? x : -x;   // -|x|
        amrex::Real f = 0._rt;                          // F(-|x|)
        if (order == 1) {
            if (ax > -1._rt) { f = 0.5_rt*(1._rt + ax)*(1._rt + ax); }
        } else if (order == 2) {
            if (ax >= -0.5_rt) {
                f = 1._rt/6._rt + 0.75_rt*(ax + 0.5_rt) - (ax*ax*ax + 0.125_rt)/3._rt;
            } else if (ax > -1.5_rt) {
                f = (ax + 1.5_rt)*(ax + 1.5_rt)*(ax + 1.5_rt)/6._rt;
            }
        } else {  // order 3
            if (ax >= -1._rt) {
                f = 1._rt/24._rt + 2._rt/3._rt*(ax + 1._rt) - (ax*ax*ax + 1._rt)/3._rt
                    - (ax*ax*ax*ax - 1._rt)/8._rt;
            } else if (ax > -2._rt) {
                f = (ax + 2._rt)*(ax + 2._rt)*(ax + 2._rt)*(ax + 2._rt)/24._rt;
            }
        }
        return (x < 0._rt) ? f : 1._rt - f;
    }
}

class InflowMoments
{
public:

    InflowMoments ();

    /** Adds the outside deposit of the prescribed inflow to the m = 0
     *  component of each time slot in components [scomp, scomp+ncomp) of rho
     *  (after the volume scaling, in C/m^3). */
    void AddRho (amrex::MultiFab& rho, int scomp, int ncomp,
                 amrex::Geometry const& geom, amrex::Real time) const;

    /** Adds the outside deposit of the prescribed inflow current to the
     *  m = 0 component of J (after the volume scaling, in A/m^2). */
    void AddJ (std::array<amrex::MultiFab*, 3> const& J,
               amrex::Geometry const& geom, amrex::Real time) const;

    /** Free-outflow sides (boundary.outflow_moments_lo/hi): J is deposited at the
     *  half step, x - v dt/2, while the particles that left during the previous
     *  push are already removed, so a slab of width w = u dt/2 inside the side is
     *  empty in the J deposit (and so is its mirror image). Adds the deposit of
     *  that slab and its image, with the local J and u = J_n/rho taken a few
     *  cells inside (zero-gradient). m = 0 only; z sides in 2D only. */
    void AddOutflowSlab (std::array<amrex::MultiFab*, 3> const& J, amrex::MultiFab const& rho,
                         amrex::Geometry const& geom, amrex::Real dt) const;

    /** Free-outflow sides: refills the guard points across the side with the
     *  even mirror of the interior, components [scomp, scomp+ncomp). Called after
     *  the embedded-boundary fold, which the guard copy made by the domain fold
     *  predates: without it the guards next to an electrode miss the wall images
     *  and the boundary node there sees too little density and current. */
    void MirrorOutflowGuards (amrex::MultiFab& F, int scomp, int ncomp,
                              amrex::Geometry const& geom) const;

    /** Adds moment `which` (0 rho, 1-3 Jx-Jz) to component comp of F.
     *  (Public: it launches a device lambda.) */
    void Add (amrex::MultiFab& F, int comp, int which,
              amrex::Geometry const& geom, amrex::Real time) const;

private:

    // [idim][iside]: rho, Jx, Jy, Jz
    std::array<std::array<std::array<std::unique_ptr<amrex::Parser>, 4>, 2>, AMREX_SPACEDIM> m_parsers;
};

#endif // WARPX_INFLOW_MOMENTS_H_
