/* Copyright 2026 The WarpX Community
 *
 * This file is part of WarpX.
 *
 * License: BSD-3-Clause-LBNL
 */
#ifndef WARPX_HYBRID_EB_REFLECTING_FOLD_K_H_
#define WARPX_HYBRID_EB_REFLECTING_FOLD_K_H_

#include <AMReX_Algorithm.H>
#include <AMReX_Array4.H>
#include <AMReX_GpuContainers.H>
#include <AMReX_GpuQualifiers.H>
#include <AMReX_REAL.H>

#include <cmath>

#if defined(WARPX_DIM_3D) || defined(WARPX_DIM_XZ) || defined(WARPX_DIM_RZ)
/** Level-set kernels shared by the reflecting-EB deposit fold and the QDSMC
 *  marker reflection. The level set is the nodal signed distance to the EB,
 *  positive in the plasma. Positions are in the grid's own coordinates
 *  (x, z in XZ; r, z in RZ; x, y, z in 3D). */
namespace warpx::hybrid::eb_kernels
{
    using RV = amrex::GpuArray<amrex::Real, AMREX_SPACEDIM>;

    // Level-set value assigned to unfilled ghosts (domain boundary): far on
    // the plasma side, so they are never mirror targets or sources.
    constexpr amrex::Real phi_far = 1.0e30;

    /** Physical position of index (i,j,k) of a field with staggering stag
     *  (0 nodal, 0.5 cell-centered in each direction). */
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    RV position (int i, int j, [[maybe_unused]] int k, RV const& stag,
                 RV const& plo, RV const& dx)
    {
        RV x;
        x[0] = plo[0] + (i + stag[0])*dx[0];
        x[1] = plo[1] + (j + stag[1])*dx[1];
#if defined(WARPX_DIM_3D)
        x[2] = plo[2] + (k + stag[2])*dx[2];
#endif
        return x;
    }

    /** Multilinear sample of component n of f at the physical point x. Only
     *  stencil points that are inside the fab and accepted by pred
     *  contribute. Returns {sum w f, sum w}. */
    template <typename Pred>
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    amrex::GpuArray<amrex::Real, 2>
    sample (amrex::Array4<amrex::Real const> const& f, int n, RV const& x,
            RV const& stag, RV const& plo, RV const& dxi, Pred const& pred)
    {
        using namespace amrex::literals;
        int i0[3] = {0, 0, 0};
        amrex::Real w[3][2] = {{1._rt, 0._rt}, {1._rt, 0._rt}, {1._rt, 0._rt}};
        for (int d = 0; d < AMREX_SPACEDIM; ++d) {
            amrex::Real const t = (x[d] - plo[d])*dxi[d] - stag[d];
            amrex::Real const tf = std::floor(t);
            i0[d] = static_cast<int>(tf);
            w[d][1] = t - tf;
            w[d][0] = 1._rt - w[d][1];
        }
        amrex::Real v = 0._rt, ws = 0._rt;
#if defined(WARPX_DIM_3D)
        for (int c = 0; c < 2; ++c) {
#else
        int constexpr c = 0;
#endif
            for (int b = 0; b < 2; ++b) {
                for (int a = 0; a < 2; ++a) {
                    amrex::Real const ww = w[0][a]*w[1][b]*w[2][c];
                    int const i = i0[0] + a;
                    int const j = i0[1] + b;
                    int const k = i0[2] + c;
                    if (ww > 0._rt && f.contains(i, j, k) && pred(i, j, k)) {
                        v += ww*f(i, j, k, n);
                        ws += ww;
                    }
                }
            }
#if defined(WARPX_DIM_3D)
        }
#endif
        return {v, ws};
    }

    /** Level set at x (phi_far where no stencil point is available). Unfilled
     *  ghosts (phi_far, outside the domain) are left out of the stencil:
     *  blending them in puts a spurious ~1e29 gradient normal to the domain
     *  side, which turns the surface normal of a wall that meets that side,
     *  and the image of a fluid point next to the wall is then sampled in
     *  the plasma instead of behind the wall. */
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    amrex::Real phi_at (amrex::Array4<amrex::Real const> const& phi, RV const& x,
                        RV const& plo, RV const& dxi)
    {
        using namespace amrex::literals;
        RV const stag0{};
        auto const s = sample(phi, 0, x, stag0, plo, dxi,
                              [=] (int i, int j, int k) { return phi(i, j, k, 0) < 0.5_rt*phi_far; });
        return s[1] > 0._rt ? s[0]/s[1] : phi_far;
    }

    /** Unit normal of the level set at x (pointing into the plasma), from
     *  half-cell central differences of the interpolated level set. Returns
     *  false where the gradient vanishes or is not finite. */
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    bool normal_at (amrex::Array4<amrex::Real const> const& phi, RV const& x,
                    RV const& plo, RV const& dx, RV const& dxi, RV& nv)
    {
        using namespace amrex::literals;
        amrex::Real g2 = 0._rt;
        for (int d = 0; d < AMREX_SPACEDIM; ++d) {
            RV xp = x, xm = x;
            xp[d] += 0.5_rt*dx[d];
            xm[d] -= 0.5_rt*dx[d];
            nv[d] = (phi_at(phi, xp, plo, dxi) - phi_at(phi, xm, plo, dxi))*dxi[d];
            g2 += nv[d]*nv[d];
        }
        if (!std::isfinite(g2) || !(g2 > 0._rt)) { return false; }
        amrex::Real const inv = 1._rt/std::sqrt(g2);
        for (int d = 0; d < AMREX_SPACEDIM; ++d) { nv[d] *= inv; }
        return true;
    }

    /** Mirror image of x through the surface, x - 2 s n (s the level set at
     *  x). False if the image falls below the axis in RZ. */
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    bool mirror (RV const& x, amrex::Real s, RV const& nv,
                 [[maybe_unused]] RV const& plo, RV& xm)
    {
        for (int d = 0; d < AMREX_SPACEDIM; ++d) { xm[d] = x[d] - 2*s*nv[d]; }
#if defined(WARPX_DIM_RZ)
        if (xm[0] < plo[0]) { return false; }
#endif
        return true;
    }

    /** Specular reflection of a point that lies inside the conductor back
     *  into the plasma (unchanged if it is in the plasma or the normal is
     *  undefined). */
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    void reflect_into_plasma (amrex::Array4<amrex::Real const> const& phi, RV& x,
                              RV const& plo, RV const& dx, RV const& dxi)
    {
        using namespace amrex::literals;
        amrex::Real const s = phi_at(phi, x, plo, dxi);
        if (!(s < 0._rt)) { return; }
        RV nv;
        if (!normal_at(phi, x, plo, dx, dxi, nv)) { return; }
        for (int d = 0; d < AMREX_SPACEDIM; ++d) { x[d] -= 2._rt*s*nv[d]; }
#if defined(WARPX_DIM_RZ)
        x[0] = amrex::max(x[0], plo[0]);
#endif
    }
}

#endif // 3D, XZ, RZ

#endif // WARPX_HYBRID_EB_REFLECTING_FOLD_K_H_
