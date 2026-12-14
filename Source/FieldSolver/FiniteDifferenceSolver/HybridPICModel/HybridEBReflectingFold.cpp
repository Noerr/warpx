/* Copyright 2026 The WarpX Community
 *
 * This file is part of WarpX.
 *
 * License: BSD-3-Clause-LBNL
 */
#include "HybridEBReflectingFold.H"

#include "EmbeddedBoundary/Enabled.H"
#include "Utils/WarpXAlgorithmSelection.H"
#include "WarpX.H"

#include <ablastr/profiler/ProfilerWrapper.H>

#include <AMReX_Array4.H>
#include <AMReX_GpuContainers.H>
#include <AMReX_MFIter.H>
#include <AMReX_REAL.H>

#include <algorithm>
#include <array>
#include <cmath>

using namespace amrex::literals;

bool warpx::hybrid::UseEBReflectingFold ()
{
#if defined(WARPX_DIM_3D) || defined(WARPX_DIM_XZ) || defined(WARPX_DIM_RZ)
    return WarpX::electromagnetic_solver_id == ElectromagneticSolverAlgo::HybridPIC
        && EB::enabled()
        && (WarpX::eb_particle_boundary == ParticleBoundaryType::Reflecting
            || WarpX::eb_particle_boundary == ParticleBoundaryType::Thermal);
#else
    return false;
#endif
}

#if defined(WARPX_DIM_3D) || defined(WARPX_DIM_XZ) || defined(WARPX_DIM_RZ)
namespace
{
    using RV = amrex::GpuArray<amrex::Real, AMREX_SPACEDIM>;

    // Ghost width of the scratch copies the mirror samples read from: a
    // point two cells from the surface has its mirror four cells away, plus
    // the interpolation stencil and the half-cell gradient offsets.
    constexpr int ng_scratch = 6;
    // Reach of the fold, in cells, on each side of the surface. Current near
    // the EB is deposited with order-1 shape (m_eb_reduce_particle_shape) and
    // spreads at most one cell (plus half-cell staggering) past the surface;
    // charge of shape order <= 3 spreads at most two.
    constexpr amrex::Real band_cells = 2.0_rt;
    // Level-set value assigned to unfilled scratch ghosts (domain boundary):
    // far on the fluid side, so they are never mirror targets or sources.
    constexpr amrex::Real phi_far = 1.0e30_rt;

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

    /** Multilinear sample of component n of f at the physical point x.
     *  Only stencil points that are inside the fab and accepted by pred
     *  contribute. Returns {sum w f, sum w}. */
    template <typename Pred>
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    amrex::GpuArray<amrex::Real, 2>
    sample (amrex::Array4<amrex::Real const> const& f, int n, RV const& x,
            RV const& stag, RV const& plo, RV const& dxi, Pred const& pred)
    {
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

    /** Level set (signed distance, positive in the plasma) at x. */
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    amrex::Real phi_at (amrex::Array4<amrex::Real const> const& phi, RV const& x,
                        RV const& plo, RV const& dxi)
    {
        RV const stag0{};
        auto const s = sample(phi, 0, x, stag0, plo, dxi,
                              [] (int, int, int) { return true; });
        return s[1] > 0._rt ? s[0]/s[1] : phi_far;
    }

    /** Unit normal of the level set at x (pointing into the plasma), from
     *  half-cell central differences of the interpolated level set. Returns
     *  false where the gradient vanishes or is not finite. */
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    bool normal_at (amrex::Array4<amrex::Real const> const& phi, RV const& x,
                    RV const& plo, RV const& dx, RV const& dxi, RV& nv)
    {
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

    /** Mirror image of x through the surface: x - 2 s n. False if the image
     *  falls below the axis in RZ (a wall within reach of r = 0). */
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    bool mirror (RV const& x, amrex::Real s, RV const& nv,
                 [[maybe_unused]] RV const& plo, RV& xm)
    {
        for (int d = 0; d < AMREX_SPACEDIM; ++d) { xm[d] = x[d] - 2._rt*s*nv[d]; }
#if defined(WARPX_DIM_RZ)
        if (xm[0] < plo[0]) { return false; }
#endif
        return true;
    }

    /** Staggering of each direction of a MultiFab (0 nodal, 0.5 cell). */
    RV staggering (amrex::MultiFab const& mf)
    {
        RV stag;
        auto const t = mf.ixType();
        for (int d = 0; d < AMREX_SPACEDIM; ++d) {
            stag[d] = t.nodeCentered(d) ? 0._rt : 0.5_rt;
        }
        return stag;
    }

    /** Ghost-extended copy of the valid region of mf, ghosts filled from
     *  neighbors (and periodic images). */
    void make_scratch (amrex::MultiFab& dst, amrex::MultiFab const& src,
                       amrex::Real fill, amrex::Geometry const& geom)
    {
        dst.define(src.boxArray(), src.DistributionMap(), src.nComp(),
                   amrex::IntVect(ng_scratch));
        dst.setVal(fill);
        amrex::MultiFab::Copy(dst, src, 0, 0, src.nComp(), 0);
        dst.FillBoundary(geom.periodicity());
    }

    /** Component index (into the in-plane unit normal) along which field
     *  component c points, or -1 for the out-of-plane component (y in XZ,
     *  theta in RZ), which is always tangential to the surface. */
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    int normal_index (int c)
    {
#if defined(WARPX_DIM_3D)
        return c;
#else
        return (c == 0) ? 0 : ((c == 2) ? 1 : -1);
#endif
    }

    /** Component c of the reflected vector R g = g - 2 (g.n) n. */
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    amrex::Real reflect (int c, amrex::Real gx, amrex::Real gy, amrex::Real gz, RV const& nv)
    {
#if defined(WARPX_DIM_3D)
        amrex::Real const ndotg = nv[0]*gx + nv[1]*gy + nv[2]*gz;
#else
        amrex::ignore_unused(gy);
        amrex::Real const ndotg = nv[0]*gx + nv[1]*gz;
#endif
        amrex::Real const gc = (c == 0) ? gx : ((c == 1) ? gy : gz);
        int const ic = normal_index(c);
        return (ic < 0) ? gc : gc - 2._rt*ndotg*nv[ic];
    }
}
#endif

void warpx::hybrid::ReflectEBDepositScalar (
    amrex::MultiFab& rho,
    amrex::MultiFab const& distance_to_eb,
    amrex::Geometry const& geom)
{
#if defined(WARPX_DIM_3D) || defined(WARPX_DIM_XZ) || defined(WARPX_DIM_RZ)
    ABLASTR_PROFILE("warpx::hybrid::ReflectEBDepositScalar()");

    auto const plo = geom.ProbLoArray();
    auto const dx = geom.CellSizeArray();
    auto const dxi = geom.InvCellSizeArray();
    amrex::Real const h = *std::max_element(dx.begin(), dx.end());
    amrex::Real const band = band_cells*h;
    amrex::Real const tol = 1.e-6_rt*(*std::min_element(dx.begin(), dx.end()));
    RV const stag = staggering(rho);
    int const ncomp = rho.nComp();

    amrex::MultiFab phi_s;
    make_scratch(phi_s, distance_to_eb, phi_far, geom);

    // Step 1: add the image deposit to the fluid band (reads the raw
    // deposit from a scratch copy; writes only fluid points).
    {
        amrex::MultiFab raw;
        make_scratch(raw, rho, 0._rt, geom);
        for (amrex::MFIter mfi(rho, amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
            auto const& f = rho.array(mfi);
            auto const& src = raw.const_array(mfi);
            auto const& phi = phi_s.const_array(mfi);
            amrex::ParallelFor(mfi.tilebox(), ncomp,
                [=] AMREX_GPU_DEVICE (int i, int j, int k, int n)
            {
                RV const x = position(i, j, k, stag, plo, dx);
                amrex::Real const s = phi_at(phi, x, plo, dxi);
                if (s < -tol || s > band) { return; }
                RV nv, xm;
                if (!normal_at(phi, x, plo, dx, dxi, nv)) { return; }
                if (!mirror(x, s, nv, plo, xm)) { return; }
                // image charge of a reflected particle: same sign
                auto const g = sample(src, n, xm, stag, plo, dxi,
                                      [] (int, int, int) { return true; });
                f(i, j, k, n) += g[0];
            });
        }
    }

    // Step 2: even fill of the conductor band from the folded fluid values.
    {
        amrex::MultiFab folded;
        make_scratch(folded, rho, 0._rt, geom);
        for (amrex::MFIter mfi(rho, amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
            auto const& f = rho.array(mfi);
            auto const& src = folded.const_array(mfi);
            auto const& phi = phi_s.const_array(mfi);
            amrex::ParallelFor(mfi.tilebox(), ncomp,
                [=] AMREX_GPU_DEVICE (int i, int j, int k, int n)
            {
                RV const x = position(i, j, k, stag, plo, dx);
                amrex::Real const s = phi_at(phi, x, plo, dxi);
                if (s >= -tol || s < -band) { return; }
                RV nv, xm;
                if (!normal_at(phi, x, plo, dx, dxi, nv)) { return; }
                if (!mirror(x, s, nv, plo, xm)) { return; }
                auto const fluid = [=] (int ii, int jj, int kk) {
                    return phi_at(phi, position(ii, jj, kk, stag, plo, dx), plo, dxi) >= -tol;
                };
                auto const g = sample(src, n, xm, stag, plo, dxi, fluid);
                f(i, j, k, n) = (g[1] > 0._rt) ? g[0]/g[1] : 0._rt;
            });
        }
    }

    rho.FillBoundary(geom.periodicity());
#else
    amrex::ignore_unused(rho, distance_to_eb, geom);
#endif
}

void warpx::hybrid::ReflectEBDepositVector (
    amrex::MultiFab* Jx, amrex::MultiFab* Jy, amrex::MultiFab* Jz,
    amrex::MultiFab const& distance_to_eb,
    amrex::Geometry const& geom)
{
#if defined(WARPX_DIM_3D) || defined(WARPX_DIM_XZ) || defined(WARPX_DIM_RZ)
    ABLASTR_PROFILE("warpx::hybrid::ReflectEBDepositVector()");

    std::array<amrex::MultiFab*, 3> const J{Jx, Jy, Jz};
    auto const plo = geom.ProbLoArray();
    auto const dx = geom.CellSizeArray();
    auto const dxi = geom.InvCellSizeArray();
    amrex::Real const h = *std::max_element(dx.begin(), dx.end());
    amrex::Real const band = band_cells*h;
    amrex::Real const tol = 1.e-6_rt*(*std::min_element(dx.begin(), dx.end()));
    RV const stag_x = staggering(*Jx);
    RV const stag_y = staggering(*Jy);
    RV const stag_z = staggering(*Jz);

    amrex::MultiFab phi_s;
    make_scratch(phi_s, distance_to_eb, phi_far, geom);

    for (int step = 0; step < 2; ++step) {
        // step 0: add the image current to the fluid band (from the raw
        // deposit); step 1: reflected fill of the conductor band (from the
        // folded fluid values)
        std::array<amrex::MultiFab, 3> src;
        for (int c = 0; c < 3; ++c) { make_scratch(src[c], *J[c], 0._rt, geom); }

        for (int c = 0; c < 3; ++c) {
            RV const stag = staggering(*J[c]);
            int const ncomp = J[c]->nComp();
            for (amrex::MFIter mfi(*J[c], amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
                auto const& f = J[c]->array(mfi);
                auto const& sx = src[0].const_array(mfi);
                auto const& sy = src[1].const_array(mfi);
                auto const& sz = src[2].const_array(mfi);
                auto const& phi = phi_s.const_array(mfi);
                amrex::ParallelFor(mfi.tilebox(), ncomp,
                    [=] AMREX_GPU_DEVICE (int i, int j, int k, int n)
                {
                    RV const x = position(i, j, k, stag, plo, dx);
                    amrex::Real const s = phi_at(phi, x, plo, dxi);
                    if (step == 0 && (s < -tol || s > band)) { return; }
                    if (step == 1 && (s >= -tol || s < -band)) { return; }
                    RV nv, xm;
                    if (!normal_at(phi, x, plo, dx, dxi, nv)) { return; }
                    if (!mirror(x, s, nv, plo, xm)) { return; }

                    if (step == 0) {
                        // image current of a reflected particle, R J(x_m)
                        auto const all = [] (int, int, int) { return true; };
                        amrex::Real const gx = sample(sx, n, xm, stag_x, plo, dxi, all)[0];
                        amrex::Real const gy = sample(sy, n, xm, stag_y, plo, dxi, all)[0];
                        amrex::Real const gz = sample(sz, n, xm, stag_z, plo, dxi, all)[0];
                        f(i, j, k, n) += reflect(c, gx, gy, gz, nv);
                    } else {
                        auto const ratio = [] (amrex::GpuArray<amrex::Real, 2> const& g) {
                            return (g[1] > 0._rt) ? g[0]/g[1] : 0._rt;
                        };
                        auto const fx = [=] (int ii, int jj, int kk) {
                            return phi_at(phi, position(ii, jj, kk, stag_x, plo, dx), plo, dxi) >= -tol; };
                        auto const fy = [=] (int ii, int jj, int kk) {
                            return phi_at(phi, position(ii, jj, kk, stag_y, plo, dx), plo, dxi) >= -tol; };
                        auto const fz = [=] (int ii, int jj, int kk) {
                            return phi_at(phi, position(ii, jj, kk, stag_z, plo, dx), plo, dxi) >= -tol; };
                        amrex::Real const gx = ratio(sample(sx, n, xm, stag_x, plo, dxi, fx));
                        amrex::Real const gy = ratio(sample(sy, n, xm, stag_y, plo, dxi, fy));
                        amrex::Real const gz = ratio(sample(sz, n, xm, stag_z, plo, dxi, fz));
                        f(i, j, k, n) = reflect(c, gx, gy, gz, nv);
                    }
                });
            }
        }
    }

    for (int c = 0; c < 3; ++c) { J[c]->FillBoundary(geom.periodicity()); }
#else
    amrex::ignore_unused(Jx, Jy, Jz, distance_to_eb, geom);
#endif
}
