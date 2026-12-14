/* Copyright 2026 The WarpX Community
 *
 * This file is part of WarpX.
 *
 * Authors: Marco Acciarri, Prabhat Kumar (Helion Energy Inc.)
 *
 * License: BSD-3-Clause-LBNL
 */

#include "QdsmcParticleContainer.H"

#include "FieldSolver/FiniteDifferenceSolver/HybridPICModel/HybridEBReflectingFold.H"
#include "FieldSolver/FiniteDifferenceSolver/HybridPICModel/HybridEBReflectingFold_K.H"
#include "FieldSolver/FiniteDifferenceSolver/HybridPICModel/HybridPICAzimuthalFT.H"
#include "Fields.H"
#include "Particles/Deposition/ChargeDeposition.H"
#include "Particles/Pusher/GetAndSetPosition.H"
#include "Utils/TextMsg.H"
#include "Utils/WarpXAlgorithmSelection.H"
#include "Utils/WarpXConst.H"
#include "WarpX.H"

#include <ablastr/particles/NodalFieldGather.H>
#include <ablastr/profiler/ProfilerWrapper.H>
#include <ablastr/utils/Communication.H>

#include <AMReX.H>
#include <AMReX_Algorithm.H>
#include <AMReX_AmrCore.H>
#include <AMReX_AmrParGDB.H>
#include <AMReX_Box.H>
#include <AMReX_GpuAtomic.H>
#include <AMReX_GpuControl.H>
#include <AMReX_GpuDevice.H>
#include <AMReX_GpuLaunch.H>
#include <AMReX_GpuQualifiers.H>
#include <AMReX_IntVect.H>
#include <AMReX_MFIter.H>
#include <AMReX_MultiFab.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_Particle.H>
#include <AMReX_ParticleContainer.H>
#include <AMReX_ParticleTile.H>
#include <AMReX_ParticleUtil.H>
#include <AMReX_Scan.H>
#include <AMReX_Utility.H>

#include <algorithm>
#include <cstdint>

using namespace amrex::literals;

// The QDSMC grid fields (K_e, the deposited weights and the nodal v_e) are
// stored with NODAL staggering and the markers sit on the nodes; every gather
// and scatter below uses the matching order-1 (linear) nodal weights, so a
// marker at rest returns its node values unchanged.

namespace
{
    /** Return the physical volume of the node control volume represented by a
     *  QDSMC marker at home position (x, y, z): half a cell wide on the faces of
     *  non-periodic directions. */
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    amrex::Real
    qdsmc_node_volume (
        [[maybe_unused]] amrex::Real x,
        [[maybe_unused]] amrex::Real y,
        [[maybe_unused]] amrex::Real z,
        amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> const& plo,
        amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> const& phi,
        amrex::GpuArray<int, AMREX_SPACEDIM> const& is_periodic,
        amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> const& dx)
    {
#if defined(WARPX_DIM_3D)
        amrex::Real const pos[AMREX_SPACEDIM] = {x, y, z};
#elif defined(WARPX_DIM_XZ) || defined(WARPX_DIM_RZ)
        amrex::Real const pos[AMREX_SPACEDIM] = {x, z};
#elif defined(WARPX_DIM_1D_Z)
        amrex::Real const pos[AMREX_SPACEDIM] = {z};
#else
        amrex::Real const pos[AMREX_SPACEDIM] = {x};
#endif
        amrex::Real vol = 1.0_rt;
        for (int d = 0; d < AMREX_SPACEDIM; ++d) {
            bool const on_face = !is_periodic[d] &&
                (pos[d] - plo[d] < 0.5_rt * dx[d] || phi[d] - pos[d] < 0.5_rt * dx[d]);
            vol *= on_face ? 0.5_rt * dx[d] : dx[d];
        }
#if defined(WARPX_DIM_RZ)
        // Annulus about the node; on a radial face its centroid lies a quarter
        // cell inside (dr/4 on the axis).
        amrex::Real r = pos[0];
        if (pos[0] - plo[0] < 0.5_rt * dx[0]) { r = plo[0] + 0.25_rt * dx[0]; }
        else if (phi[0] - pos[0] < 0.5_rt * dx[0]) { r = phi[0] - 0.25_rt * dx[0]; }
        vol *= 2.0_rt * MathConst::pi * r;
#endif
        return vol;
    }

#if defined(WARPX_DIM_RZ)
    /** Index of the azimuthal sample theta_t = 2 pi t / n_theta at which a
     *  multimode marker's home lies. */
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    int qdsmc_theta_index (amrex::Real theta_home, int n_theta)
    {
        auto const t = static_cast<int>(std::lround(
            theta_home * n_theta / (2.0_rt * MathConst::pi)));
        return ((t % n_theta) + n_theta) % n_theta;
    }
#endif
}


int QdsmcParticleContainer::NumThetaMarkers ()
{
#if defined(WARPX_DIM_RZ)
    if (WarpX::n_rz_azimuthal_modes > 1) {
        return HybridPICAzimuthalNTheta(WarpX::n_rz_azimuthal_modes);
    }
#endif
    return 1;
}


QdsmcParticleContainer::QdsmcParticleContainer (amrex::AmrCore* amr_core)
    : amrex::ParticleContainerPureSoA<QdsmcPIdx::nattribs, 0>(amr_core->GetParGDB())
{
    SetParticleSize();
}


void QdsmcParticleContainer::InitParticles (int lev)
{
    ABLASTR_PROFILE("QdsmcParticleContainer::InitParticles()");

    reserveData();
    resizeData();

    amrex::Geometry const & geom = Geom(lev);
    auto const dx_arr = geom.CellSizeArray();
    auto const plo    = geom.ProbLoArray();
    auto const phi    = geom.ProbHiArray();
    amrex::Box const & domain = geom.Domain();

    // Markers on the upper face of a non-periodic direction sit just inside the
    // domain, as PushX clamps them, so that Redistribute keeps them.
    amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> hi_bnd;
    for (int d = 0; d < AMREX_SPACEDIM; ++d) {
        hi_bnd[d] = geom.isPeriodic(d) ? phi[d] : phi[d] - 1.e-6_rt * dx_arr[d];
    }

    // Define particle tiles for every (grid, tile) pair on this level.
    for (auto mfi = MakeMFIter(lev); mfi.isValid(); ++mfi) {
        DefineAndReturnParticleTile(lev, mfi.index(), mfi.LocalTileIndex());
    }

    amrex::LayoutData<amrex::Real>* cost = WarpX::getCosts(lev);

    // Markers per node: one per azimuthal sample in multimode RZ, else one.
    int const n_mark = NumThetaMarkers();

    amrex::MFItInfo info;
    if (do_tiling && amrex::Gpu::notInLaunchRegion()) {
        info.EnableTiling(tile_size);
    }
#ifdef AMREX_USE_OMP
    info.SetDynamic(true);
#pragma omp parallel if (not WarpX::serialize_initial_conditions)
#endif
    for (amrex::MFIter mfi = MakeMFIter(lev, info); mfi.isValid(); ++mfi)
    {
        if (cost && WarpX::load_balance_costs_update_algo == LoadBalanceCostsUpdateAlgo::Timers)
        {
            amrex::Gpu::synchronize();
        }
        auto wt = static_cast<amrex::Real>(amrex::second());

        // One particle per node: each cell owns its lower node, and the cells on
        // the upper face of a non-periodic direction also own the face nodes.
        amrex::Box tile_box = mfi.tilebox();
        for (int d = 0; d < AMREX_SPACEDIM; ++d) {
            if (!geom.isPeriodic(d) && tile_box.bigEnd(d) == domain.bigEnd(d)) {
                tile_box.growHi(d, 1);
            }
        }
        int const grid_id = mfi.index();
        int const tile_id = mfi.LocalTileIndex();

        // Use exclusive scan to assign per-node offsets so the per-node writes
        // are race-free in parallel.
        amrex::Gpu::DeviceVector<amrex::Long> counts(tile_box.numPts(), n_mark);
        amrex::Gpu::DeviceVector<amrex::Long> offset(tile_box.numPts());
        amrex::Long const max_new_particles = amrex::Scan::ExclusiveSum(
            counts.size(), counts.data(), offset.data());

        // Reserve a globally-unique ID range for the new particles.
        amrex::Long pid;
#ifdef AMREX_USE_OMP
#pragma omp critical (qdsmc_init_nextid)
#endif
        {
            pid = ParticleType::NextID();
            ParticleType::NextID(pid + max_new_particles);
        }
        WARPX_ALWAYS_ASSERT_WITH_MESSAGE(
            pid + max_new_particles < amrex::LongParticleIds::LastParticleID,
            "QdsmcParticleContainer::InitParticles: overflow on particle id numbers");

        int const cpuid = amrex::ParallelDescriptor::MyProc();

        auto & particle_tile =
            GetParticles(lev)[std::make_pair(grid_id, tile_id)];

        if ((NumRuntimeRealComps() > 0) || (NumRuntimeIntComps() > 0)) {
            DefineAndReturnParticleTile(lev, grid_id, tile_id);
        }

        auto const old_size = static_cast<amrex::Long>(particle_tile.size());
        auto const new_size = old_size + max_new_particles;
        particle_tile.resize(new_size);

        auto & soa = particle_tile.GetStructOfArrays();

        amrex::GpuArray<amrex::ParticleReal*, QdsmcPIdx::nattribs> pa;
        for (int ia = 0; ia < QdsmcPIdx::nattribs; ++ia) {
            pa[ia] = soa.GetRealData(ia).data() + old_size;
        }
        std::uint64_t * AMREX_RESTRICT pa_idcpu =
            soa.GetIdCPUData().data() + old_size;

        auto * const poffset = offset.data();

        amrex::ParallelFor(tile_box,
        [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
            amrex::ignore_unused(j, k);  // unused below AMREX_SPACEDIM
            amrex::IntVect const iv(AMREX_D_DECL(i, j, k));
            long const ip0 = poffset[tile_box.index(iv)];

            for (int t = 0; t < n_mark; ++t) {
                long const ip = ip0 + t;
                pa_idcpu[ip] = amrex::SetParticleIDandCPU(pid + ip, cpuid);

                // Compute the node position in physical units. The field
                // dimension determines which axis indices are physically meaningful;
                // missing axes are set to 0 on the particle's home record.
                auto const node_pos = [=] (int d, int ii) {
                    return amrex::min(plo[d] + ii * dx_arr[d], hi_bnd[d]);
                };
    #if defined(WARPX_DIM_3D)
                amrex::Real const x_pos = node_pos(0, iv[0]);
                amrex::Real const y_pos = node_pos(1, iv[1]);
                amrex::Real const z_pos = node_pos(2, iv[2]);
                pa[QdsmcPIdx::x][ip] = x_pos;
                pa[QdsmcPIdx::y][ip] = y_pos;
                pa[QdsmcPIdx::z][ip] = z_pos;
    #elif defined(WARPX_DIM_XZ) || defined(WARPX_DIM_RZ)
                // In 2D Cartesian and RZ the second in-plane coord is z; the y
                // axis is the unused out-of-plane direction.
                amrex::Real const x_pos = node_pos(0, iv[0]);
                auto const y_pos = amrex::Real(0);
                amrex::Real const z_pos = node_pos(1, iv[1]);
                pa[QdsmcPIdx::x][ip] = x_pos;
                pa[QdsmcPIdx::z][ip] = z_pos;
    #elif defined(WARPX_DIM_1D_Z)
                auto const x_pos = amrex::Real(0);
                auto const y_pos = amrex::Real(0);
                amrex::Real const z_pos = node_pos(0, iv[0]);
                pa[QdsmcPIdx::z][ip] = z_pos;
    #else
                // WARPX_DIM_RCYLINDER / WARPX_DIM_RSPHERE: 1D radial; the single
                // AMReX-tracked position slot is x (= r). QDSMC is not validated
                // in these geometries (no radial volume weighting yet) and
                // HybridPICModel::ReadParameters refuses to enable the energy
                // equation there -- this branch only needs to compile and be sane.
                amrex::Real const x_pos = node_pos(0, iv[0]);
                auto const y_pos = amrex::Real(0);
                auto const z_pos = amrex::Real(0);
                pa[QdsmcPIdx::x][ip] = x_pos;
    #endif

                // Home position is always stored as a 3D vector.
                pa[QdsmcPIdx::x_node][ip] = x_pos;
                pa[QdsmcPIdx::y_node][ip] = y_pos;
                pa[QdsmcPIdx::z_node][ip] = z_pos;

                // Velocity, entropy and weight are populated each step by SetV/SetK.
                pa[QdsmcPIdx::vx][ip] = amrex::Real(0);
                pa[QdsmcPIdx::vy][ip] = amrex::Real(0);
                pa[QdsmcPIdx::vz][ip] = amrex::Real(0);
                pa[QdsmcPIdx::entropy][ip] = amrex::Real(0);
                pa[QdsmcPIdx::np_real][ip] = amrex::Real(0);
    #if defined(WARPX_DIM_RZ)
                // Azimuthal sample t of the multimode solver (0 with one mode).
                amrex::Real const theta_t =
                    (2.0_rt * MathConst::pi * t) / static_cast<amrex::Real>(n_mark);
                pa[QdsmcPIdx::theta][ip] = theta_t;
                pa[QdsmcPIdx::theta_node][ip] = theta_t;
    #endif
            }
        });

        amrex::Gpu::synchronize();

        if (cost && WarpX::load_balance_costs_update_algo == LoadBalanceCostsUpdateAlgo::Timers)
        {
            wt = static_cast<amrex::Real>(amrex::second()) - wt;
            amrex::HostDevice::Atomic::Add(&(*cost)[mfi.index()], wt);
        }
    }

    amrex::Gpu::synchronize();
}


void
QdsmcParticleContainer::SetV (int lev,
                              const amrex::MultiFab & Ux,
                              const amrex::MultiFab & Uy,
                              const amrex::MultiFab & Uz)
{
    ABLASTR_PROFILE("QdsmcParticleContainer::SetV()");

    auto & warpx = WarpX::GetInstance();
    [[maybe_unused]] int const n_mark = NumThetaMarkers();
    auto const plo = warpx.Geom(lev).ProbLoArray();
    auto const dxi = warpx.Geom(lev).InvCellSizeArray();

    for (iterator pti(*this, lev); pti.isValid(); ++pti)
    {
        long const np = pti.numParticles();
        auto & attribs = pti.GetStructOfArrays().GetRealData();

        amrex::ParticleReal* const AMREX_RESTRICT x_node =
            attribs[QdsmcPIdx::x_node].dataPtr();
        amrex::ParticleReal* const AMREX_RESTRICT y_node =
            attribs[QdsmcPIdx::y_node].dataPtr();
        amrex::ParticleReal* const AMREX_RESTRICT z_node =
            attribs[QdsmcPIdx::z_node].dataPtr();
        amrex::ParticleReal* const AMREX_RESTRICT vx =
            attribs[QdsmcPIdx::vx].dataPtr();
        amrex::ParticleReal* const AMREX_RESTRICT vy =
            attribs[QdsmcPIdx::vy].dataPtr();
        amrex::ParticleReal* const AMREX_RESTRICT vz =
            attribs[QdsmcPIdx::vz].dataPtr();

        auto const ux_arr = Ux.const_array(pti);
        auto const uy_arr = Uy.const_array(pti);
        auto const uz_arr = Uz.const_array(pti);

#if defined(WARPX_DIM_RZ)
        if (n_mark > 1) {
            // Multimode: read the cylindrical V_e at the marker's home node and
            // azimuthal sample, and rotate it to Cartesian at that angle.
            amrex::ParticleReal const* const AMREX_RESTRICT theta_node =
                attribs[QdsmcPIdx::theta_node].dataPtr();
            amrex::ParallelFor(np, [=] AMREX_GPU_DEVICE (long ip)
            {
                int const i = static_cast<int>(std::lround((x_node[ip] - plo[0]) * dxi[0]));
                int const j = static_cast<int>(std::lround((z_node[ip] - plo[1]) * dxi[1]));
                int const t = qdsmc_theta_index(theta_node[ip], n_mark);
                amrex::Real const vr = ux_arr(i, j, 0, t);
                amrex::Real const vt = uy_arr(i, j, 0, t);
                amrex::Real const c = std::cos(theta_node[ip]);
                amrex::Real const sn = std::sin(theta_node[ip]);
                vx[ip] = vr * c - vt * sn;
                vy[ip] = vr * sn + vt * c;
                vz[ip] = uz_arr(i, j, 0, t);
            });
            continue;
        }
#endif

        amrex::ParallelFor(np, [=] AMREX_GPU_DEVICE (long ip)
        {
            // Linear gather of the nodal field at the marker's home position.
            auto const v = ablastr::particles::doGatherVectorFieldNodal(
                x_node[ip], y_node[ip], z_node[ip],
                ux_arr, uy_arr, uz_arr, dxi, plo);

            vx[ip] = v[0];
            vy[ip] = v[1];
            vz[ip] = v[2];
        });
    }

    amrex::Gpu::synchronize();
}


void
QdsmcParticleContainer::SetK (int lev,
                              const amrex::MultiFab & Kfield,
                              const amrex::MultiFab & rhofield)
{
    ABLASTR_PROFILE("QdsmcParticleContainer::SetK()");

    auto & warpx = WarpX::GetInstance();
    [[maybe_unused]] int const n_mark = NumThetaMarkers();
    [[maybe_unused]] int const nmodes = WarpX::n_rz_azimuthal_modes;
    auto const plo = warpx.Geom(lev).ProbLoArray();
    auto const phi = warpx.Geom(lev).ProbHiArray();
    auto const dxi = warpx.Geom(lev).InvCellSizeArray();
    auto const dx = warpx.Geom(lev).CellSizeArray();
    amrex::GpuArray<int, AMREX_SPACEDIM> is_periodic;
    for (int d = 0; d < AMREX_SPACEDIM; ++d) {
        is_periodic[d] = warpx.Geom(lev).isPeriodic(d);
    }
    // Reflecting embedded boundary: markers homed inside the conductor carry
    // no electrons (the folded charge density fills the conductor band with
    // mirrored plasma values, which must not be transported into the plasma).
    bool const eb_wall = warpx::hybrid::UseEBReflectingFold();
    amrex::MultiFab const* const eb_phi = eb_wall
        ? warpx.m_fields.get(warpx::fields::FieldType::distance_to_eb, lev) : nullptr;
    [[maybe_unused]] amrex::Real const eb_tol = 1.e-6_rt * (*std::min_element(dx.begin(), dx.end()));

    for (iterator pti(*this, lev); pti.isValid(); ++pti)
    {
        long const np = pti.numParticles();
        auto & attribs = pti.GetStructOfArrays().GetRealData();
        [[maybe_unused]] amrex::Array4<amrex::Real const> const phi_eb =
            eb_wall ? eb_phi->const_array(pti) : amrex::Array4<amrex::Real const>{};

        amrex::ParticleReal* const AMREX_RESTRICT x_node =
            attribs[QdsmcPIdx::x_node].dataPtr();
        amrex::ParticleReal* const AMREX_RESTRICT y_node =
            attribs[QdsmcPIdx::y_node].dataPtr();
        amrex::ParticleReal* const AMREX_RESTRICT z_node =
            attribs[QdsmcPIdx::z_node].dataPtr();
        amrex::ParticleReal* const AMREX_RESTRICT entropy =
            attribs[QdsmcPIdx::entropy].dataPtr();
        amrex::ParticleReal* const AMREX_RESTRICT np_real =
            attribs[QdsmcPIdx::np_real].dataPtr();

        auto const K_arr   = Kfield.const_array(pti);
        auto const rho_arr = rhofield.const_array(pti);

#if defined(WARPX_DIM_RZ)
        if (n_mark > 1) {
            // Multimode: K_e holds azimuthal samples and rho holds modes. Each
            // marker carries the electron count of 1/n_mark of its node's
            // annulus at its own angle.
            amrex::ParticleReal const* const AMREX_RESTRICT theta_node =
                attribs[QdsmcPIdx::theta_node].dataPtr();
            amrex::ParallelFor(np, [=] AMREX_GPU_DEVICE (long ip)
            {
                int const i = static_cast<int>(std::lround((x_node[ip] - plo[0]) * dxi[0]));
                int const j = static_cast<int>(std::lround((z_node[ip] - plo[1]) * dxi[1]));
                int const t = qdsmc_theta_index(theta_node[ip], n_mark);
                if (eb_wall && phi_eb(i, j, 0) < -eb_tol) {
                    np_real[ip] = 0._prt;
                    entropy[ip] = 0._prt;
                    return;
                }
                amrex::Real rho_t = rho_arr(i, j, 0, 0);
                for (int m = 1; m < nmodes; ++m) {
                    rho_t += rho_arr(i, j, 0, 2*m - 1) * std::cos(m * theta_node[ip])
                           + rho_arr(i, j, 0, 2*m    ) * std::sin(m * theta_node[ip]);
                }
                np_real[ip] = rho_t / PhysConst::q_e
                    * qdsmc_node_volume(x_node[ip], y_node[ip], z_node[ip],
                                        plo, phi, is_periodic, dx)
                    / static_cast<amrex::Real>(n_mark);
                entropy[ip] = K_arr(i, j, 0, t) * np_real[ip];
            });
            continue;
        }
#endif

        amrex::ParallelFor(np, [=] AMREX_GPU_DEVICE (long ip)
        {
#if defined(WARPX_DIM_3D) || defined(WARPX_DIM_XZ) || defined(WARPX_DIM_RZ)
            if (eb_wall) {
                int const ih = static_cast<int>(std::lround((x_node[ip] - plo[0]) * dxi[0]));
#if defined(WARPX_DIM_3D)
                int const jh = static_cast<int>(std::lround((y_node[ip] - plo[1]) * dxi[1]));
                int const kh = static_cast<int>(std::lround((z_node[ip] - plo[2]) * dxi[2]));
#else
                int const jh = static_cast<int>(std::lround((z_node[ip] - plo[1]) * dxi[1]));
                int const kh = 0;
#endif
                if (phi_eb(ih, jh, kh) < -eb_tol) {
                    np_real[ip] = 0._prt;
                    entropy[ip] = 0._prt;
                    return;
                }
            }
#endif
            // Carry the extensive electron count N = n_e * node_volume and the
            // matching entropy content K*N. This conserves entropy when a
            // marker moves across RZ nodes with different physical volumes.
            amrex::Real const n_p = ablastr::particles::doGatherScalarFieldNodal(
                x_node[ip], y_node[ip], z_node[ip], rho_arr, dxi, plo)
                / PhysConst::q_e;
            amrex::Real const k_p = ablastr::particles::doGatherScalarFieldNodal(
                x_node[ip], y_node[ip], z_node[ip], K_arr, dxi, plo);

            np_real[ip] = n_p * qdsmc_node_volume(x_node[ip], y_node[ip], z_node[ip],
                                                  plo, phi, is_periodic, dx);
            entropy[ip] = k_p * np_real[ip];
        });
    }

    amrex::Gpu::synchronize();
}


void
QdsmcParticleContainer::PushX (int lev, amrex::Real dt)
{
    ABLASTR_PROFILE("QdsmcParticleContainer::PushX()");

    amrex::Geometry const & geom = Geom(lev);
    auto const plo = geom.ProbLoArray();
    auto const phi = geom.ProbHiArray();
    auto const dx_arr = geom.CellSizeArray();

    // Per-dimension domain clamp bounds. In non-periodic directions the
    // advected position is clamped just inside the domain (positions at or
    // beyond ProbHi count as outside) rather than handed to Redistribute,
    // which would DELETE the marker: since InitParticles runs only once, the
    // home node would then have no QDSMC marker for the rest of the run and
    // its T_e could never be updated again. Clamping instead accumulates the
    // carried entropy at the boundary nodes and preserves the
    // one-marker-per-node invariant (ResetParticles returns it home).
    // Periodic directions are left unclamped so Redistribute wraps them.
    amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> lo_bnd;
    amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> hi_bnd;
    amrex::GpuArray<int, AMREX_SPACEDIM> is_periodic;
    for (int d = 0; d < AMREX_SPACEDIM; ++d) {
        lo_bnd[d] = plo[d];
        hi_bnd[d] = phi[d] - 1.e-6_rt * dx_arr[d];
        is_periodic[d] = geom.isPeriodic(d);
    }
    [[maybe_unused]] int const n_mark = NumThetaMarkers();

    // Reflecting embedded boundary: a marker whose push ends inside the
    // conductor is reflected specularly through the level set, so no
    // electron entropy crosses the wall (adiabatic wall, like the clamp at
    // the domain walls). The level set is read from a ghost-extended copy:
    // the pushed marker can sit up to a cell outside its tile.
    bool const eb_wall = warpx::hybrid::UseEBReflectingFold();
    amrex::MultiFab eb_phi;
    if (eb_wall) {
        warpx::hybrid::MakeEBLevelSetScratch(
            eb_phi, *WarpX::GetInstance().m_fields.get(warpx::fields::FieldType::distance_to_eb, lev),
            geom);
    }
    [[maybe_unused]] auto const dxi_arr = geom.InvCellSizeArray();

    for (iterator pti(*this, lev); pti.isValid(); ++pti)
    {
        long const np = pti.numParticles();
        auto & attribs = pti.GetStructOfArrays().GetRealData();
        [[maybe_unused]] amrex::Array4<amrex::Real const> const phi_eb =
            eb_wall ? eb_phi.const_array(pti) : amrex::Array4<amrex::Real const>{};

#if defined(WARPX_DIM_RZ)
        if (n_mark > 1) {
            // Multimode: push in Cartesian coordinates from the home point
            // (r_home, theta_home), so the marker moves in theta with the
            // azimuthal electron flow (and straight through the axis), then
            // return to (r, theta). Only r and z are clamped.
            amrex::ParticleReal const* const AMREX_RESTRICT r_home = attribs[QdsmcPIdx::x_node].dataPtr();
            amrex::ParticleReal const* const AMREX_RESTRICT z_home = attribs[QdsmcPIdx::z_node].dataPtr();
            amrex::ParticleReal const* const AMREX_RESTRICT t_home = attribs[QdsmcPIdx::theta_node].dataPtr();
            amrex::ParticleReal const* const AMREX_RESTRICT vx = attribs[QdsmcPIdx::vx].dataPtr();
            amrex::ParticleReal const* const AMREX_RESTRICT vy = attribs[QdsmcPIdx::vy].dataPtr();
            amrex::ParticleReal const* const AMREX_RESTRICT vz = attribs[QdsmcPIdx::vz].dataPtr();
            amrex::ParticleReal const* const AMREX_RESTRICT np_real = attribs[QdsmcPIdx::np_real].dataPtr();
            amrex::ParticleReal* const AMREX_RESTRICT pa_r = attribs[QdsmcPIdx::x].dataPtr();
            amrex::ParticleReal* const AMREX_RESTRICT pa_z = attribs[QdsmcPIdx::z].dataPtr();
            amrex::ParticleReal* const AMREX_RESTRICT pa_t = attribs[QdsmcPIdx::theta].dataPtr();
            amrex::ParallelFor(np, [=] AMREX_GPU_DEVICE (long ip)
            {
                if (np_real[ip] <= amrex::Real(0)) { return; }
                amrex::Real const xc = r_home[ip] * std::cos(t_home[ip]) + vx[ip] * dt;
                amrex::Real const yc = r_home[ip] * std::sin(t_home[ip]) + vy[ip] * dt;
                amrex::Real const r = std::sqrt(xc*xc + yc*yc);
                pa_t[ip] = (r > amrex::Real(0)) ? std::atan2(yc, xc) : t_home[ip];
                // the wall is axisymmetric: reflect in (r, z), theta unchanged
                warpx::hybrid::eb_kernels::RV xn{r, z_home[ip] + vz[ip] * dt};
                if (eb_wall) {
                    warpx::hybrid::eb_kernels::reflect_into_plasma(phi_eb, xn, plo, dx_arr, dxi_arr);
                }
                pa_r[ip] = amrex::min(xn[0], hi_bnd[0]);
                pa_z[ip] = is_periodic[1] ? xn[1] : amrex::Clamp(xn[1], lo_bnd[1], hi_bnd[1]);
            });
            continue;
        }
#endif

        // Home and velocity components are only needed for the axes with an
        // AMReX-tracked position slot (x everywhere but 1D_Z, y only in 3D).
#if !defined(WARPX_DIM_1D_Z)
        amrex::ParticleReal* const AMREX_RESTRICT x_node =
            attribs[QdsmcPIdx::x_node].dataPtr();
        amrex::ParticleReal* const AMREX_RESTRICT vx =
            attribs[QdsmcPIdx::vx].dataPtr();
#endif
#if defined(WARPX_DIM_3D)
        amrex::ParticleReal* const AMREX_RESTRICT y_node =
            attribs[QdsmcPIdx::y_node].dataPtr();
        amrex::ParticleReal* const AMREX_RESTRICT vy =
            attribs[QdsmcPIdx::vy].dataPtr();
#endif
        amrex::ParticleReal* const AMREX_RESTRICT z_node =
            attribs[QdsmcPIdx::z_node].dataPtr();
        amrex::ParticleReal* const AMREX_RESTRICT vz =
            attribs[QdsmcPIdx::vz].dataPtr();
        amrex::ParticleReal* const AMREX_RESTRICT np_real =
            attribs[QdsmcPIdx::np_real].dataPtr();

        // Position attributes (only the AMReX-tracked subset). For
        // dimensions that are not represented in the field (y in 2D,
        // x and y in 1D Z), the position attribute does not exist as
        // an enum value, so the corresponding update is omitted.
#if !defined(WARPX_DIM_1D_Z)
        amrex::ParticleReal* const AMREX_RESTRICT pa_x =
            attribs[QdsmcPIdx::x].dataPtr();
#endif
#if defined(WARPX_DIM_3D)
        amrex::ParticleReal* const AMREX_RESTRICT pa_y =
            attribs[QdsmcPIdx::y].dataPtr();
#endif
        amrex::ParticleReal* const AMREX_RESTRICT pa_z =
            attribs[QdsmcPIdx::z].dataPtr();

        amrex::ParallelFor(np, [=] AMREX_GPU_DEVICE (long ip)
        {
            // Skip particles with no weight (e.g. just-reset particles
            // before a SetK call). They contribute nothing to the deposit.
            if (np_real[ip] <= amrex::Real(0)) { return; }

            // Forward-Euler push by one PIC step, reflected off a reflecting
            // EB, then clamped just inside the domain in non-periodic
            // directions (see the bound setup above). The caller owns the
            // CFL constraint |v| dt < dx (at most one cell per step).
            auto const clamp = [&] (amrex::Real xnew, int d)
            {
                return is_periodic[d] ? xnew
                                      : amrex::Clamp(xnew, lo_bnd[d], hi_bnd[d]);
            };

            // Write the new position to the AMReX-tracked position slots.
            // Axes not represented in the field have no enum slot and are
            // simply not tracked (consistent with field dimensionality).
#if defined(WARPX_DIM_3D)
            warpx::hybrid::eb_kernels::RV xn{x_node[ip] + vx[ip] * dt,
                                              y_node[ip] + vy[ip] * dt,
                                              z_node[ip] + vz[ip] * dt};
            if (eb_wall) {
                warpx::hybrid::eb_kernels::reflect_into_plasma(phi_eb, xn, plo, dx_arr, dxi_arr);
            }
            pa_x[ip] = clamp(xn[0], 0);
            pa_y[ip] = clamp(xn[1], 1);
            pa_z[ip] = clamp(xn[2], 2);
#elif defined(WARPX_DIM_XZ) || defined(WARPX_DIM_RZ)
            warpx::hybrid::eb_kernels::RV xn{x_node[ip] + vx[ip] * dt,
                                              z_node[ip] + vz[ip] * dt};
            if (eb_wall) {
                warpx::hybrid::eb_kernels::reflect_into_plasma(phi_eb, xn, plo, dx_arr, dxi_arr);
            }
            pa_x[ip] = clamp(xn[0], 0);
            pa_z[ip] = clamp(xn[1], 1);
#elif defined(WARPX_DIM_1D_Z)
            pa_z[ip] = clamp(z_node[ip] + vz[ip] * dt, 0);
#else
            // WARPX_DIM_RCYLINDER / WARPX_DIM_RSPHERE: x (= r) is the single
            // tracked position (QDSMC is refused at runtime in these
            // geometries); z is a plain attribute, advanced unclamped.
            pa_x[ip] = clamp(x_node[ip] + vx[ip] * dt, 0);
            pa_z[ip] = z_node[ip] + vz[ip] * dt;
#endif
        });
    }

    Redistribute();
    amrex::Gpu::synchronize();
}


void
QdsmcParticleContainer::ResetParticles (int lev)
{
    ABLASTR_PROFILE("QdsmcParticleContainer::ResetParticles()");

    for (iterator pti(*this, lev); pti.isValid(); ++pti)
    {
        long const np = pti.numParticles();
        auto & attribs = pti.GetStructOfArrays().GetRealData();

        // The home components are only needed where a matching AMReX-tracked
        // position slot exists (x everywhere but 1D_Z, y only in 3D).
#if !defined(WARPX_DIM_1D_Z)
        amrex::ParticleReal* const AMREX_RESTRICT x_node =
            attribs[QdsmcPIdx::x_node].dataPtr();
#endif
#if defined(WARPX_DIM_3D)
        amrex::ParticleReal* const AMREX_RESTRICT y_node =
            attribs[QdsmcPIdx::y_node].dataPtr();
#endif
        amrex::ParticleReal* const AMREX_RESTRICT z_node =
            attribs[QdsmcPIdx::z_node].dataPtr();
        amrex::ParticleReal* const AMREX_RESTRICT vx =
            attribs[QdsmcPIdx::vx].dataPtr();
        amrex::ParticleReal* const AMREX_RESTRICT vy =
            attribs[QdsmcPIdx::vy].dataPtr();
        amrex::ParticleReal* const AMREX_RESTRICT vz =
            attribs[QdsmcPIdx::vz].dataPtr();
        amrex::ParticleReal* const AMREX_RESTRICT entropy =
            attribs[QdsmcPIdx::entropy].dataPtr();
        amrex::ParticleReal* const AMREX_RESTRICT np_real =
            attribs[QdsmcPIdx::np_real].dataPtr();

#if !defined(WARPX_DIM_1D_Z)
        amrex::ParticleReal* const AMREX_RESTRICT pa_x =
            attribs[QdsmcPIdx::x].dataPtr();
#endif
#if defined(WARPX_DIM_3D)
        amrex::ParticleReal* const AMREX_RESTRICT pa_y =
            attribs[QdsmcPIdx::y].dataPtr();
#endif
        amrex::ParticleReal* const AMREX_RESTRICT pa_z =
            attribs[QdsmcPIdx::z].dataPtr();
#if defined(WARPX_DIM_RZ)
        amrex::ParticleReal* const AMREX_RESTRICT pa_theta =
            attribs[QdsmcPIdx::theta].dataPtr();
        amrex::ParticleReal const* const AMREX_RESTRICT theta_node =
            attribs[QdsmcPIdx::theta_node].dataPtr();
#endif

        amrex::ParallelFor(np, [=] AMREX_GPU_DEVICE (long ip)
        {
#if !defined(WARPX_DIM_1D_Z)
            pa_x[ip] = x_node[ip];
#endif
#if defined(WARPX_DIM_3D)
            pa_y[ip] = y_node[ip];
#endif
            pa_z[ip] = z_node[ip];

            vx[ip] = 0;
            vy[ip] = 0;
            vz[ip] = 0;
            entropy[ip] = 0;
            np_real[ip] = 0;
#if defined(WARPX_DIM_RZ)
            pa_theta[ip] = theta_node[ip];
#endif
        });
    }

    Redistribute();
    amrex::Gpu::synchronize();
}


void
QdsmcParticleContainer::DepositScalar (int lev, int const attr,
                                       amrex::Real const scale,
                                       amrex::MultiFab & field)
{
    auto & warpx = WarpX::GetInstance();
    amrex::Periodicity const & period = warpx.Geom(lev).periodicity();
    amrex::XDim3 const dinv = WarpX::InvCellSize(lev);

    field.setVal(0);
    [[maybe_unused]] int const n_mark = NumThetaMarkers();
    [[maybe_unused]] auto const plo = warpx.Geom(lev).ProbLoArray();
    [[maybe_unused]] auto const dxi = warpx.Geom(lev).InvCellSizeArray();

    for (iterator pti(*this, lev); pti.isValid(); ++pti)
    {
        long const np = pti.numParticles();
        auto & attribs = pti.GetStructOfArrays().GetRealData();

#if defined(WARPX_DIM_RZ)
        if (n_mark > 1) {
            // Multimode: linear weights in r and z, and trigonometric
            // interpolation weights in theta onto the n_mark azimuthal samples
            // (field component t holds theta_t):
            //   D(phi) = (1/n) [1 + 2 sum_{0<m<n/2} cos(m phi) + cos(n phi/2) (n even)],
            // phi = theta_p - theta_t. D is 1 at the marker's own sample and 0
            // at the others, so a marker at rest deposits exactly where it was
            // loaded, and every azimuthal harmonic below n/2 (all stored modes)
            // is shifted exactly by the marker's angular motion. Linear weights
            // in theta would instead slow and damp an m = 1 pattern at a rate
            // ~ Omega (1 - cos dtheta)/dtheta independent of dt. D has side
            // lobes of order the fractional angular step, so the deposited
            // weight is no longer strictly non-negative; QDSMCUpdateTe keeps
            // the previous T_e where it is not positive.
            amrex::ParticleReal const* const AMREX_RESTRICT pr = attribs[QdsmcPIdx::x].dataPtr();
            amrex::ParticleReal const* const AMREX_RESTRICT pz = attribs[QdsmcPIdx::z].dataPtr();
            amrex::ParticleReal const* const AMREX_RESTRICT pt = attribs[QdsmcPIdx::theta].dataPtr();
            amrex::ParticleReal const* const AMREX_RESTRICT pw = attribs[attr].dataPtr();
            amrex::Array4<amrex::Real> const& f = field.array(pti);
            amrex::Real const dtheta = 2.0_rt * MathConst::pi / n_mark;
            int const m_max = (n_mark - 1) / 2;          // harmonics with weight 2
            bool const n_even = (n_mark % 2 == 0);       // plus the Nyquist term
            amrex::ParallelFor(np, [=] AMREX_GPU_DEVICE (long ip)
            {
                amrex::Real const q = scale * pw[ip];
                if (q == amrex::Real(0)) { return; }
                amrex::Real const xr = (pr[ip] - plo[0]) * dxi[0];
                amrex::Real const xz = (pz[ip] - plo[1]) * dxi[1];
                int const i0 = static_cast<int>(std::floor(xr));
                int const j0 = static_cast<int>(std::floor(xz));
                amrex::Real const fr = xr - i0;
                amrex::Real const fz = xz - j0;
                amrex::Real const wr[2] = {1.0_rt - fr, fr};
                amrex::Real const wz[2] = {1.0_rt - fz, fz};
                for (int t = 0; t < n_mark; ++t) {
                    amrex::Real const phi = pt[ip] - t * dtheta;
                    amrex::Real D = 1.0_rt;
                    for (int m = 1; m <= m_max; ++m) { D += 2.0_rt * std::cos(m * phi); }
                    if (n_even) { D += std::cos(0.5_rt * n_mark * phi); }
                    D /= n_mark;
                    for (int b = 0; b < 2; ++b) {
                        for (int a = 0; a < 2; ++a) {
                            amrex::Gpu::Atomic::AddNoRet(&f(i0 + a, j0 + b, 0, t),
                                                         q * wr[a] * wz[b] * D);
                        }
                    }
                }
            });
            continue;
        }
#endif

        // Assemble the position functor by hand: its constructor indexes the
        // SoA with the physical-particle PIdx layout, which does not match
        // QdsmcPIdx, so it must not be used with this container. The y_node
        // attribute (identically zero outside 3D) stands in for the angle
        // components, so the azimuthal geometries evaluate to (r, 0, z).
        GetParticlePosition<PIdx> GetPosition;
#if defined(WARPX_DIM_3D)
        GetPosition.m_x = attribs[QdsmcPIdx::x].dataPtr();
        GetPosition.m_y = attribs[QdsmcPIdx::y].dataPtr();
        GetPosition.m_z = attribs[QdsmcPIdx::z].dataPtr();
#elif defined(WARPX_DIM_XZ)
        GetPosition.m_x = attribs[QdsmcPIdx::x].dataPtr();
        GetPosition.m_z = attribs[QdsmcPIdx::z].dataPtr();
#elif defined(WARPX_DIM_RZ)
        GetPosition.m_x = attribs[QdsmcPIdx::x].dataPtr();
        GetPosition.m_z = attribs[QdsmcPIdx::z].dataPtr();
        GetPosition.m_theta = attribs[QdsmcPIdx::y_node].dataPtr();
#elif defined(WARPX_DIM_1D_Z)
        GetPosition.m_z = attribs[QdsmcPIdx::z].dataPtr();
#elif defined(WARPX_DIM_RCYLINDER)
        GetPosition.m_x = attribs[QdsmcPIdx::x].dataPtr();
        GetPosition.m_theta = attribs[QdsmcPIdx::y_node].dataPtr();
#elif defined(WARPX_DIM_RSPHERE)
        GetPosition.m_x = attribs[QdsmcPIdx::x].dataPtr();
        GetPosition.m_theta = attribs[QdsmcPIdx::y_node].dataPtr();
        GetPosition.m_phi = attribs[QdsmcPIdx::y_node].dataPtr();
#endif

        amrex::Box tilebox = pti.tilebox();
        tilebox.grow(field.nGrowVect());
        amrex::Dim3 const lo = amrex::lbound(tilebox);
        amrex::XDim3 const xyzmin = WarpX::LowerCorner(tilebox, lev, 0.0_rt);

        doChargeDepositionShapeN<1>(GetPosition, attribs[attr].dataPtr(),
                                    nullptr, field[pti], np, dinv, xyzmin, lo,
                                    scale, WarpX::n_rz_azimuthal_modes);
    }

    amrex::Gpu::synchronize();

    ablastr::utils::communication::SumBoundary(
        field, 0, field.nComp(), field.nGrowVect(), field.nGrowVect(),
        WarpX::do_single_precision_comms, period);
}


void
QdsmcParticleContainer::DepositK (int lev, amrex::MultiFab & Kfield)
{
    ABLASTR_PROFILE("QdsmcParticleContainer::DepositK()");

    DepositScalar(lev, QdsmcPIdx::entropy, 1.0_rt, Kfield);
}


void
QdsmcParticleContainer::DepositField (int lev, amrex::MultiFab & Field)
{
    ABLASTR_PROFILE("QdsmcParticleContainer::DepositField()");

    // np_real carries the extensive electron count N_e = n_e * V_phys.
    // Deposit it without a second volume normalization; QDSMCUpdateTe uses
    // the deposited entropy and count as an extensive ratio.
    DepositScalar(lev, QdsmcPIdx::np_real, 1.0_rt, Field);
}
