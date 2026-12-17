/* Copyright 2026 The WarpX Community
 *
 * This file is part of WarpX.
 *
 * License: BSD-3-Clause-LBNL
 */
#include "HybridEBReflectingFold.H"
#include "HybridEBReflectingFold_K.H"

#include "BoundaryConditions/InflowMoments.H"
#include "EmbeddedBoundary/Enabled.H"
#include "Utils/WarpXAlgorithmSelection.H"
#include "WarpX.H"

#include <ablastr/profiler/ProfilerWrapper.H>

#include <AMReX_Array4.H>
#include <AMReX_GpuContainers.H>
#include <AMReX_MFIter.H>
#include <AMReX_REAL.H>

#include <AMReX_ParmParse.H>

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

namespace
{
    int EBWallMode ()
    {
        static int const mode = [] {
            int value = 0;
            amrex::ParmParse const pp_hybrid("hybrid_pic_model");
            pp_hybrid.query("eb_wall_plasma_current", value);
            return value;
        }();
        return (WarpX::electromagnetic_solver_id == ElectromagneticSolverAlgo::HybridPIC
                && EB::enabled()) ? mode : 0;
    }
}

bool warpx::hybrid::UseEBWallPlasmaCurrent ()
{
    return EBWallMode() == 1;
}

bool warpx::hybrid::UseEBWallExtendB ()
{
    return EBWallMode() >= 1;
}

namespace
{
    /** For each point not updated (mask 0) with updated neighbors (mask 1)
     *  along the in-plane directions: f = base + mean over those neighbors of
     *  scale(neighbor, point) * (src - sub)(neighbor). Reads only updated
     *  points and writes only non-updated ones. Guard points are included:
     *  outside the domain the mask is read at the nearest point inside it
     *  (the masks there are pre-filled 1, so a conductor point in the guard
     *  layer of an insulator or PEC side would otherwise count as updated,
     *  and Ampere's surface current on it would reach the Hall term). */
    template <typename Scale>
    void FillFromUpdatedNeighbors (amrex::MultiFab& f, amrex::MultiFab const* sub,
                                   amrex::MultiFab const* base, amrex::iMultiFab const& mask,
                                   amrex::Box const& domain_cc, Scale const& scale)
    {
        int const ncomp = f.nComp();
        amrex::Box const dom = amrex::convert(domain_cc, mask.ixType());
        auto const dlo = amrex::lbound(dom);
        auto const dhi = amrex::ubound(dom);
        for (amrex::MFIter mfi(f, false); mfi.isValid(); ++mfi) {
            auto const& a = f.array(mfi);
            auto const& m = mask.const_array(mfi);
            bool const has_sub = (sub != nullptr);
            auto const sa = has_sub ? sub->const_array(mfi) : amrex::Array4<amrex::Real const>{};
            auto const ba = (base != nullptr) ? base->const_array(mfi) : amrex::Array4<amrex::Real const>{};
            bool const has_base = (base != nullptr);
            auto const mk = [=] AMREX_GPU_DEVICE (int i, int j, int k) {
                int const ic = amrex::Clamp(i, dlo.x, dhi.x);
                int const jc = amrex::Clamp(j, dlo.y, dhi.y);
                int const kc = amrex::Clamp(k, dlo.z, dhi.z);
                return m.contains(ic, jc, kc) ? m(ic, jc, kc) : 1;
            };
            amrex::Box const bx = mfi.growntilebox(f.nGrowVect()) & amrex::grow(mfi.validbox(), f.nGrowVect());
            amrex::ParallelFor(bx, ncomp, [=] AMREX_GPU_DEVICE (int i, int j, int k, int n)
            {
                if (mk(i, j, k) != 0) { return; }
                amrex::Real acc = 0._rt; int cnt = 0;
                for (int d = 0; d < AMREX_SPACEDIM; ++d) {
                    for (int s = -1; s <= 1; s += 2) {
                        int ii = i, jj = j, kk = k;
                        if (d == 0) { ii += s; } else if (d == 1) { jj += s; } else { kk += s; }
                        if (!a.contains(ii, jj, kk) || mk(ii, jj, kk) == 0) { continue; }
                        amrex::Real v = a(ii, jj, kk, n);
                        if (has_sub) { v -= sa(ii, jj, kk, n); }
                        acc += scale(i, ii)*v; ++cnt;
                    }
                }
                if (cnt == 0) { return; }
                a(i, j, k, n) = (has_base ? ba(i, j, k, n) : 0._rt) + acc/cnt;
            });
        }
    }
}

void warpx::hybrid::EBWallPlasmaCurrent (
    std::array<amrex::MultiFab*, 3> const& J,
    std::array<amrex::MultiFab const*, 3> const& Ji,
    std::array<std::unique_ptr<amrex::iMultiFab>, 3> const& eb_update_E,
    amrex::Geometry const& geom)
{
    ABLASTR_PROFILE("warpx::hybrid::EBWallPlasmaCurrent()");
    auto const one = [] AMREX_GPU_HOST_DEVICE (int, int) { return 1._rt; };
    for (int c = 0; c < 3; ++c) {
        // J = J_i + (J - J_i)(neighbors): zero-gradient electron current
        FillFromUpdatedNeighbors(*J[c], Ji[c], Ji[c], *eb_update_E[c], geom.Domain(), one);
        J[c]->FillBoundary(geom.periodicity());
    }
}

void warpx::hybrid::EBWallExtendB (
    std::array<amrex::MultiFab*, 3> const& B,
    std::array<std::unique_ptr<amrex::iMultiFab>, 3> const& eb_update_B,
    amrex::Geometry const& geom)
{
    ABLASTR_PROFILE("warpx::hybrid::EBWallExtendB()");
    for (int c = 0; c < 3; ++c) {
#if defined(WARPX_DIM_RZ)
        // r B_theta held across the wall (current-free); other components copied
        amrex::Real const rmin = geom.ProbLo(0);
        amrex::Real const dr = geom.CellSize(0);
        amrex::Real const sr = B[c]->ixType().nodeCentered(0) ? 0._rt : 0.5_rt;
        bool const theta = (c == 1);
        auto const scale = [=] AMREX_GPU_HOST_DEVICE (int i, int ii) {
            if (!theta) { return 1._rt; }
            amrex::Real const r = rmin + (i + sr)*dr;
            amrex::Real const rn = rmin + (ii + sr)*dr;
            return (r > 0._rt) ? rn/r : 1._rt;
        };
#else
        auto const scale = [] AMREX_GPU_HOST_DEVICE (int, int) { return 1._rt; };
#endif
        FillFromUpdatedNeighbors(*B[c], nullptr, nullptr, *eb_update_B[c], geom.Domain(), scale);
        B[c]->FillBoundary(geom.periodicity());
    }
}

bool warpx::hybrid::UseEBCutCellsAsPlasma ()
{
    static bool const flag = [] {
        bool value = false;
        amrex::ParmParse const pp_hybrid("hybrid_pic_model");
        pp_hybrid.query("eb_cut_cells_as_plasma", value);
        return value;
    }();
    return flag && WarpX::electromagnetic_solver_id == ElectromagneticSolverAlgo::HybridPIC
        && EB::enabled();
}

#if defined(WARPX_DIM_3D) || defined(WARPX_DIM_XZ) || defined(WARPX_DIM_RZ)
namespace
{
    using namespace warpx::hybrid::eb_kernels;

    // Ghost width of the scratch copies the mirror samples read from: a
    // point two cells from the surface has its mirror four cells away, plus
    // the interpolation stencil and the half-cell gradient offsets.
    constexpr int ng_scratch = 6;
    // Reach of the fold, in cells, on each side of the surface. Current near
    // the EB is deposited with order-1 shape (m_eb_reduce_particle_shape) and
    // spreads at most one cell (plus half-cell staggering) past the surface;
    // charge of shape order <= 3 spreads at most two.
    constexpr amrex::Real band_cells = 2.0_rt;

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

    using Sides = amrex::GpuArray<amrex::GpuArray<int,2>,AMREX_SPACEDIM>;

    /** Domain sides whose deposit the domain fold already reflects (the test of
     *  PEC::ApplyReflectiveBoundarytoRhofield/Jfield; prescribed-inflow sides are
     *  not folded). */
    Sides DomainFoldSides ()
    {
        auto const inflow = warpx::inflow::MomentSides();
        Sides sides{};
        for (int d = 0; d < AMREX_SPACEDIM; ++d) {
            for (int iside = 0; iside < 2; ++iside) {
                auto const pb = (iside == 0) ? WarpX::particle_boundary_lo[d] : WarpX::particle_boundary_hi[d];
                auto const fb = (iside == 0) ? WarpX::field_boundary_lo[d] : WarpX::field_boundary_hi[d];
                bool const folded = pb == ParticleBoundaryType::Reflecting || pb == ParticleBoundaryType::Thermal
                    || fb == FieldBoundaryType::PMC || fb == FieldBoundaryType::PEC
                    || fb == FieldBoundaryType::PEC_Insulator;
                sides[d][iside] = (folded && !inflow[d][iside]) ? 1 : 0;
            }
        }
        return sides;
    }

    /** Whether the image point xm lies on or across a domain side that the
     *  domain fold reflects, for a surface parallel to that side (|n_d| > 1/2).
     *  The domain fold has then already added that image: a surface lying on
     *  a reflecting domain side would otherwise be folded twice, the node on
     *  it (its own image, s = 0) counted double. */
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    bool folded_by_domain (RV const& xm, RV const& nv, RV const& plo, RV const& phi,
                           Sides const& sides, amrex::Real tol)
    {
        for (int d = 0; d < AMREX_SPACEDIM; ++d) {
            if (amrex::Math::abs(nv[d]) <= 0.5_rt) { continue; }
            if (sides[d][0] && xm[d] < plo[d] + tol) { return true; }
            if (sides[d][1] && xm[d] > phi[d] - tol) { return true; }
        }
        return false;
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
    auto const phi_hi = geom.ProbHiArray();
    auto const dx = geom.CellSizeArray();
    auto const dxi = geom.InvCellSizeArray();
    amrex::Real const h = *std::max_element(dx.begin(), dx.end());
    amrex::Real const band = band_cells*h;
    amrex::Real const tol = 1.e-6_rt*(*std::min_element(dx.begin(), dx.end()));
    auto const dom_sides = DomainFoldSides();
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
                if (folded_by_domain(xm, nv, plo, phi_hi, dom_sides, tol)) { return; }
                // image charge of a reflected particle: same sign
                auto const g = sample(src, n, xm, stag, plo, dxi,
                                      [] (int, int, int) { return true; });
                f(i, j, k, n) += g[0];
            });
        }
    }

    // Step 2: even fill of the conductor band from the folded fluid values.
    FillEBBandEven(rho, distance_to_eb, geom);
#else
    amrex::ignore_unused(rho, distance_to_eb, geom);
#endif
}

void warpx::hybrid::FillEBBandEven (
    amrex::MultiFab& f,
    amrex::MultiFab const& distance_to_eb,
    amrex::Geometry const& geom)
{
#if defined(WARPX_DIM_3D) || defined(WARPX_DIM_XZ) || defined(WARPX_DIM_RZ)
    ABLASTR_PROFILE("warpx::hybrid::FillEBBandEven()");

    auto const plo = geom.ProbLoArray();
    auto const dx = geom.CellSizeArray();
    auto const dxi = geom.InvCellSizeArray();
    amrex::Real const h = *std::max_element(dx.begin(), dx.end());
    amrex::Real const band = band_cells*h;
    amrex::Real const tol = 1.e-6_rt*(*std::min_element(dx.begin(), dx.end()));
    RV const stag = staggering(f);
    int const ncomp = f.nComp();

    amrex::MultiFab phi_s, src;
    make_scratch(phi_s, distance_to_eb, phi_far, geom);
    make_scratch(src, f, 0._rt, geom);
    for (amrex::MFIter mfi(f, amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        auto const& fa = f.array(mfi);
        auto const& sa = src.const_array(mfi);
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
            auto const plasma = [=] (int ii, int jj, int kk) {
                return phi_at(phi, position(ii, jj, kk, stag, plo, dx), plo, dxi) >= -tol;
            };
            auto const g = sample(sa, n, xm, stag, plo, dxi, plasma);
            fa(i, j, k, n) = (g[1] > 0._rt) ? g[0]/g[1] : 0._rt;
        });
    }
    f.FillBoundary(geom.periodicity());
#else
    amrex::ignore_unused(f, distance_to_eb, geom);
#endif
}

void warpx::hybrid::MakeEBLevelSetScratch (
    amrex::MultiFab& dst,
    amrex::MultiFab const& distance_to_eb,
    amrex::Geometry const& geom)
{
#if defined(WARPX_DIM_3D) || defined(WARPX_DIM_XZ) || defined(WARPX_DIM_RZ)
    make_scratch(dst, distance_to_eb, phi_far, geom);
#else
    amrex::ignore_unused(dst, distance_to_eb, geom);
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
    auto const phi_hi = geom.ProbHiArray();
    auto const dom_sides = DomainFoldSides();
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
                        if (folded_by_domain(xm, nv, plo, phi_hi, dom_sides, tol)) { return; }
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
