/* Copyright 2026 The WarpX Community
 *
 * This file is part of WarpX.
 *
 * License: BSD-3-Clause-LBNL
 */
#include "BoundaryConditions/InflowMoments.H"

#include "Utils/Parser/ParserUtils.H"
#include "Utils/TextMsg.H"
#include "WarpX.H"

#include <AMReX_Array4.H>
#include <AMReX_Box.H>
#include <AMReX_Geometry.H>
#include <AMReX_GpuLaunch.H>
#include <AMReX_MFIter.H>
#include <AMReX_MultiFab.H>
#include <AMReX_ParmParse.H>

#include <string>
#include <vector>

namespace warpx::inflow
{
    amrex::GpuArray<amrex::GpuArray<int,2>,AMREX_SPACEDIM> MomentSides ()
    {
        static bool initialized = false;
        static amrex::GpuArray<amrex::GpuArray<int,2>,AMREX_SPACEDIM> sides{};
        if (!initialized) {
            const amrex::ParmParse pp_boundary("boundary");
            for (int iside = 0; iside < 2; ++iside) {
                std::vector<int> flags(AMREX_SPACEDIM, 0);
                pp_boundary.queryarr(iside == 0 ? "inflow_moments_lo" : "inflow_moments_hi", flags);
                for (int idim = 0; idim < AMREX_SPACEDIM; ++idim) { sides[idim][iside] = flags[idim]; }
            }
            initialized = true;
        }
        return sides;
    }

    bool AnyMomentSide ()
    {
        auto const sides = MomentSides();
        for (int idim = 0; idim < AMREX_SPACEDIM; ++idim) {
            if (sides[idim][0] || sides[idim][1]) { return true; }
        }
        return false;
    }

    amrex::GpuArray<amrex::GpuArray<int,2>,AMREX_SPACEDIM> OutflowSides ()
    {
        static bool initialized = false;
        static amrex::GpuArray<amrex::GpuArray<int,2>,AMREX_SPACEDIM> sides{};
        if (!initialized) {
            const amrex::ParmParse pp_boundary("boundary");
            for (int iside = 0; iside < 2; ++iside) {
                std::vector<int> flags(AMREX_SPACEDIM, 0);
                pp_boundary.queryarr(iside == 0 ? "outflow_moments_lo" : "outflow_moments_hi", flags);
                for (int idim = 0; idim < AMREX_SPACEDIM; ++idim) { sides[idim][iside] = flags[idim]; }
            }
            initialized = true;
        }
        return sides;
    }

    amrex::GpuArray<amrex::GpuArray<int,2>,AMREX_SPACEDIM> MaskSides ()
    {
        auto sides = MomentSides();
        auto const out = OutflowSides();
        for (int idim = 0; idim < AMREX_SPACEDIM; ++idim) {
            for (int iside = 0; iside < 2; ++iside) { sides[idim][iside] |= out[idim][iside]; }
        }
        return sides;
    }

    bool AnyMaskSide ()
    {
        auto const sides = MaskSides();
        for (int idim = 0; idim < AMREX_SPACEDIM; ++idim) {
            if (sides[idim][0] || sides[idim][1]) { return true; }
        }
        return false;
    }
}

namespace
{
    // Name of each direction in the parser names, and the transverse coordinates
#if defined(WARPX_DIM_3D)
    constexpr const char* dir_name[3] = {"x", "y", "z"};
#elif defined(WARPX_DIM_XZ) || defined(WARPX_DIM_RZ)
    constexpr const char* dir_name[2] = {"x", "z"};
#else
    constexpr const char* dir_name[1] = {"z"};
#endif

    std::array<std::string, 2> TransverseNames (int idim)
    {
        std::string const d = dir_name[idim];
        if (d == "x") { return {"y", "z"}; }
        if (d == "y") { return {"x", "z"}; }
        return {"x", "y"};
    }

    int ShapeOrder (int idim)
    {
        std::string const d = dir_name[idim];
        if (d == "x") { return WarpX::nox; }
        if (d == "y") { return WarpX::noy; }
        return WarpX::noz;
    }
}

InflowMoments::InflowMoments ()
{
    {
        auto const out = warpx::inflow::OutflowSides();
        for (int idim = 0; idim < AMREX_SPACEDIM; ++idim) {
#if defined(WARPX_DIM_RZ) || defined(WARPX_DIM_XZ)
            bool const ok = (idim == 1) || (!out[idim][0] && !out[idim][1]);
#else
            bool const ok = !out[idim][0] && !out[idim][1];
#endif
            WARPX_ALWAYS_ASSERT_WITH_MESSAGE(ok,
                "boundary.outflow_moments: only z sides in 2D (RZ, XZ) are supported");
            if (out[idim][0] || out[idim][1]) {
                int const order = ShapeOrder(idim);
                WARPX_ALWAYS_ASSERT_WITH_MESSAGE(order >= 1 && order <= 3,
                    "boundary.outflow_moments: only particle shapes of order 1 to 3 are supported");
            }
        }
    }
    const amrex::ParmParse pp_inflow("inflow");
    auto const sides = warpx::inflow::MomentSides();
    char const* const moment[4] = {"rho", "Jx", "Jy", "Jz"};
    for (int idim = 0; idim < AMREX_SPACEDIM; ++idim) {
        auto const tn = TransverseNames(idim);
        for (int iside = 0; iside < 2; ++iside) {
            if (!sides[idim][iside]) { continue; }
            int const order = ShapeOrder(idim);
            WARPX_ALWAYS_ASSERT_WITH_MESSAGE(order >= 1 && order <= 3,
                "boundary.inflow_moments: only particle shapes of order 1 to 3 are supported");
            for (int w = 0; w < 4; ++w) {
                std::string const name = std::string(moment[w]) + "_" + dir_name[idim]
                    + (iside == 0 ? "_lo(" : "_hi(") + tn[0] + "," + tn[1] + ",t)";
                std::string expr = "0";
                utils::parser::Query_parserString(pp_inflow, name, expr);
                m_parsers[idim][iside][w] = std::make_unique<amrex::Parser>(
                    utils::parser::makeParser(expr, {tn[0], tn[1], "t"}));
            }
        }
    }
}

void
InflowMoments::AddOutflowSlab (std::array<amrex::MultiFab*, 3> const& J, amrex::MultiFab const& rho,
                               amrex::Geometry const& geom, amrex::Real dt) const
{
    using namespace amrex::literals;
    auto const sides = warpx::inflow::OutflowSides();
#if defined(WARPX_DIM_RZ) || defined(WARPX_DIM_XZ)
    constexpr int iz = 1;
    for (int iside = 0; iside < 2; ++iside) {
        if (!sides[iz][iside]) { continue; }
        int const order = ShapeOrder(iz);
        amrex::Real const sgn = (iside == 0) ? -1._rt : 1._rt;   // outward along z
        auto const plo = geom.ProbLoArray();
        auto const phi = geom.ProbHiArray();
        auto const dx = geom.CellSizeArray();
        amrex::Real const xb = (iside == 0) ? plo[iz] : phi[iz];
        int const nref = 4;   // reference point, cells inside (beyond the shape + slab)

        // u_n = J_z/rho at the reference cell of J_z (node r, cell z) and the two
        // rho nodes around it, at node-r index i
        amrex::Box const domc = geom.Domain();
        int const jz_ref = (iside == 0) ? domc.smallEnd(iz) + nref - 1 : domc.bigEnd(iz) - nref + 1;

        for (int w = 0; w < 3; ++w) {
            amrex::MultiFab& F = *J[w];
            amrex::IndexType const ixt = F.ixType();
            bool const r_nodal = ixt.nodeCentered(0);
            bool const z_nodal = ixt.nodeCentered(iz);
            amrex::Real const stagz = z_nodal ? 0._rt : 0.5_rt;
            amrex::Box dom = amrex::convert(geom.Domain(), ixt);
            int const j_ref = (iside == 0) ? dom.smallEnd(iz) + nref : dom.bigEnd(iz) - nref;
            if (iside == 0) { dom.growLo(iz, F.nGrow(iz)); } else { dom.growHi(iz, F.nGrow(iz)); }

            for (amrex::MFIter mfi(F, false); mfi.isValid(); ++mfi) {
                amrex::Box const bx = mfi.fabbox() & dom;
                if (!bx.ok()) { continue; }
                amrex::Box const vbx = mfi.validbox();
                bool const touches = (iside == 0) ? vbx.smallEnd(iz) == geom.Domain().smallEnd(iz)
                                                  : vbx.bigEnd(iz) == geom.Domain().bigEnd(iz);
                if (!touches) { continue; }
                auto const& arr = F.array(mfi);
                auto const& jz = J[2]->const_array(mfi);
                auto const& rh = rho.const_array(mfi);
                amrex::ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
                {
                    amrex::ignore_unused(k);
                    amrex::Real const z = plo[iz] + (j + stagz)*dx[iz];
                    amrex::Real const d = ((iside == 0) ? (z - xb) : (xb - z))/dx[iz];
                    if (d > nref - 1) { return; }
                    // local outward speed at node-r index(es) of this point
                    int const i0 = i;
                    int const i1 = r_nodal ? i : i + 1;
                    amrex::Real un = 0._rt; int cnt = 0;
                    for (int ii = i0; ii <= i1; ++ii) {
                        if (!jz.contains(ii, jz_ref, 0) || !rh.contains(ii, jz_ref + 1, 0)) { continue; }
                        amrex::Real const rn = 0.5_rt*(rh(ii, jz_ref, 0, 0) + rh(ii, jz_ref + 1, 0, 0));
                        if (rn != 0._rt) { un += sgn*jz(ii, jz_ref, 0, 0)/rn; ++cnt; }
                    }
                    if (cnt == 0) { return; }
                    un /= cnt;
                    amrex::Real const wcells = amrex::min(0.5_rt*dt*amrex::max(un, 0._rt)/dx[iz], 0.9_rt);
                    if (wcells <= 0._rt) { return; }
                    amrex::Real const weight = warpx::inflow::OutsideFraction(order, d - wcells)
                                             - warpx::inflow::OutsideFraction(order, d + wcells);
                    if (weight <= 0._rt || !arr.contains(i, j_ref, 0)) { return; }
                    arr(i, j, k, 0) += weight*arr(i, j_ref, 0, 0);
                });
            }
        }
    }
#else
    amrex::ignore_unused(J, rho, geom, dt, sides);
#endif
}

void
InflowMoments::MirrorOutflowGuards (amrex::MultiFab& F, int scomp, int ncomp,
                                    amrex::Geometry const& geom) const
{
    auto const sides = warpx::inflow::OutflowSides();
    amrex::IndexType const ixt = F.ixType();
    for (int idim = 0; idim < AMREX_SPACEDIM; ++idim) {
        for (int iside = 0; iside < 2; ++iside) {
            if (!sides[idim][iside]) { continue; }
            amrex::Box const dom = amrex::convert(geom.Domain(), ixt);
            bool const nodal = ixt.nodeCentered(idim);
            // mirror index m = mfac - j: about the boundary node (nodal) or face (cell)
            int const mfac = (iside == 0) ? 2*dom.smallEnd(idim) - (nodal ? 0 : 1)
                                          : 2*dom.bigEnd(idim) + (nodal ? 0 : 1);
            for (amrex::MFIter mfi(F, false); mfi.isValid(); ++mfi) {
                amrex::Box gbx = mfi.fabbox();
                if (iside == 0) { gbx.setBig(idim, dom.smallEnd(idim) - 1); }
                else            { gbx.setSmall(idim, dom.bigEnd(idim) + 1); }
                if (!gbx.ok()) { continue; }
                auto const& arr = F.array(mfi);
                amrex::ParallelFor(gbx, ncomp, [=] AMREX_GPU_DEVICE (int i, int j, int k, int n) noexcept
                {
                    amrex::IntVect iv(AMREX_D_DECL(i, j, k));
                    amrex::IntVect im = iv;
                    im[idim] = mfac - iv[idim];
                    int m3[3] = {0, 0, 0};
                    for (int d = 0; d < AMREX_SPACEDIM; ++d) { m3[d] = im[d]; }
                    if (arr.contains(m3[0], m3[1], m3[2])) {
                        arr(iv, scomp + n) = arr(im, scomp + n);
                    }
                });
            }
        }
    }
}

void
InflowMoments::AddRho (amrex::MultiFab& rho, int scomp, int ncomp,
                       amrex::Geometry const& geom, amrex::Real time) const
{
    for (int c = scomp; c < scomp + ncomp; ++c) {
        if (c % WarpX::ncomps == 0) { Add(rho, c, 0, geom, time); }
    }
}

void
InflowMoments::AddJ (std::array<amrex::MultiFab*, 3> const& J,
                     amrex::Geometry const& geom, amrex::Real time) const
{
    for (int w = 0; w < 3; ++w) { Add(*J[w], 0, w + 1, geom, time); }
}

void
InflowMoments::Add (amrex::MultiFab& F, int comp, int which,
                    amrex::Geometry const& geom, amrex::Real time) const
{
    using namespace amrex::literals;
    auto const sides = warpx::inflow::MomentSides();
    amrex::IndexType const ixtype = F.ixType();
    amrex::GpuArray<amrex::Real,AMREX_SPACEDIM> stag;
    for (int d = 0; d < AMREX_SPACEDIM; ++d) { stag[d] = ixtype.nodeCentered(d) ? 0._rt : 0.5_rt; }
    auto const plo = geom.ProbLoArray();
    auto const phi = geom.ProbHiArray();
    auto const dx = geom.CellSizeArray();

    for (int idim = 0; idim < AMREX_SPACEDIM; ++idim) {
        for (int iside = 0; iside < 2; ++iside) {
            if (!sides[idim][iside]) { continue; }
            auto const parser = m_parsers[idim][iside][which]->compile<3>();
            int const order = ShapeOrder(idim);
            amrex::Real const xb = (iside == 0) ? plo[idim] : phi[idim];
            // 0: normal to x (transverse y, z), 1: normal to y (x, z), 2: normal to z (x, y)
            std::string const dn = dir_name[idim];
            int const normal = (dn == "x") ? 0 : ((dn == "y") ? 1 : 2);

            // Grid points of the domain plus the guard layer across this side
            amrex::Box dom = amrex::convert(geom.Domain(), ixtype);
            if (iside == 0) { dom.growLo(idim, F.nGrow(idim)); }
            else            { dom.growHi(idim, F.nGrow(idim)); }

            // No tiling: every box adds once to each of its points, guards included
            for (amrex::MFIter mfi(F, false); mfi.isValid(); ++mfi) {
                amrex::Box const bx = mfi.fabbox() & dom;
                if (!bx.ok()) { continue; }
                auto const& arr = F.array(mfi);
                amrex::ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
                {
                    amrex::ignore_unused(j, k);
                    int const iv[3] = {i, j, k};
                    amrex::Real pos[3] = {0._rt, 0._rt, 0._rt};
                    for (int d = 0; d < AMREX_SPACEDIM; ++d) { pos[d] = plo[d] + (iv[d] + stag[d])*dx[d]; }
                    amrex::Real const dist = ((iside == 0) ? (pos[idim] - xb) : (xb - pos[idim]))/dx[idim];
                    amrex::Real const frac = warpx::inflow::OutsideFraction(order, dist);
                    if (frac <= 0._rt) { return; }
                    // Coordinates transverse to the side, in the order of the parser arguments
                    amrex::Real x = 0._rt, y = 0._rt, z = 0._rt;
#if defined(WARPX_DIM_3D)
                    x = pos[0]; y = pos[1]; z = pos[2];
#elif defined(WARPX_DIM_XZ) || defined(WARPX_DIM_RZ)
                    x = pos[0]; z = pos[1];
#else
                    z = pos[0];
#endif
                    amrex::Real t1 = x, t2 = y;
                    if (normal == 0) { t1 = y; t2 = z; }
                    else if (normal == 1) { t1 = x; t2 = z; }
                    arr(i, j, k, comp) += frac*parser(t1, t2, time);
                });
            }
        }
    }
}
