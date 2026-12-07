/* This file is part of WarpX.
 *
 * Authors: Roelof Groenewald
 * License: BSD-3-Clause-LBNL
 */

#include "JFunctor.H"

#include "Fields.H"
#include "Parallelization/WarpXSumGuardCells.H"
#include "Particles/MultiParticleContainer.H"
#include "Particles/WarpXParticleContainer.H"
#include "Utils/WarpXAlgorithmSelection.H"
#include "WarpX.H"

#include <ablastr/fields/MultiFabRegister.H>
#include <ablastr/utils/Communication.H>

#include <AMReX.H>
#include <AMReX_Extension.H>
#include <AMReX_GpuContainers.H>
#include <AMReX_IntVect.H>
#include <AMReX_MultiFab.H>
#include <AMReX_REAL.H>

#include <array>
#include <map>
#include <utility>

using namespace amrex::literals;
using warpx::fields::FieldType;

namespace
{
    /** Momenta (ux, uy, uz) of one species on one level, saved tile by tile. */
    using SavedMomenta = std::map<std::pair<int,int>,
                                  std::array<amrex::Gpu::DeviceVector<amrex::ParticleReal>, 3>>;

    constexpr std::array<int, 3> momentum_comps {PIdx::ux, PIdx::uy, PIdx::uz};

    SavedMomenta
    SaveMomenta (WarpXParticleContainer& pc, int lev)
    {
        SavedMomenta saved;
        for (auto& [key, ptile] : pc.GetParticles(lev)) {
            auto& soa = ptile.GetStructOfArrays();
            auto& dst = saved[key];
            for (int i = 0; i < 3; ++i) {
                auto const& u = soa.GetRealData(momentum_comps[i]);
                dst[i].resize(u.size());
                amrex::Gpu::copyAsync(amrex::Gpu::deviceToDevice, u.begin(), u.end(), dst[i].begin());
            }
        }
        amrex::Gpu::streamSynchronize();
        return saved;
    }

    void
    RestoreMomenta (WarpXParticleContainer& pc, int lev, SavedMomenta const& saved)
    {
        for (auto& [key, ptile] : pc.GetParticles(lev)) {
            auto& soa = ptile.GetStructOfArrays();
            auto const& src = saved.at(key);
            for (int i = 0; i < 3; ++i) {
                auto& u = soa.GetRealData(momentum_comps[i]);
                WARPX_ALWAYS_ASSERT_WITH_MESSAGE(u.size() == src[i].size(),
                    "JFunctor: particle count changed while computing per-species current");
                amrex::Gpu::copyAsync(amrex::Gpu::deviceToDevice, src[i].begin(), src[i].end(), u.begin());
            }
        }
        amrex::Gpu::streamSynchronize();
    }
}

JFunctor::JFunctor (const int dir, int lev,
                   amrex::IntVect crse_ratio,
                   bool convertRZmodes2cartesian,
                   bool deposit_current,
                   int ncomp, int species_index)
    : ComputeDiagFunctor(ncomp, crse_ratio), m_dir(dir), m_lev(lev),
      m_convertRZmodes2cartesian(convertRZmodes2cartesian),
      m_deposit_current(deposit_current),
      m_species_index(species_index)
{ }

void
JFunctor::operator() (amrex::MultiFab& mf_dst, int dcomp, const int /*i_buffer*/) const
{
    using ablastr::fields::Direction;

    auto& warpx = WarpX::GetInstance();

    // Per-species path: redeposit just the requested species into fresh local
    // MultiFabs, then interpolate the requested direction into mf_dst. We must
    // NOT reuse warpx.m_fields current_fp slots here (that would overwrite the
    // live total current that physics needs).
    if (m_species_index >= 0) {
        amrex::MultiFab* live_jx = warpx.m_fields.get(FieldType::current_fp, Direction{0}, m_lev);
        amrex::MultiFab* live_jy = warpx.m_fields.get(FieldType::current_fp, Direction{1}, m_lev);
        amrex::MultiFab* live_jz = warpx.m_fields.get(FieldType::current_fp, Direction{2}, m_lev);

        amrex::MultiFab tmp_jx(live_jx->boxArray(), live_jx->DistributionMap(),
                               live_jx->nComp(), live_jx->nGrowVect());
        amrex::MultiFab tmp_jy(live_jy->boxArray(), live_jy->DistributionMap(),
                               live_jy->nComp(), live_jy->nGrowVect());
        amrex::MultiFab tmp_jz(live_jz->boxArray(), live_jz->DistributionMap(),
                               live_jz->nComp(), live_jz->nGrowVect());
        tmp_jx.setVal(0.0);
        tmp_jy.setVal(0.0);
        tmp_jz.setVal(0.0);

        ablastr::fields::MultiLevelVectorField jspec_temp {
            ablastr::fields::VectorField{ &tmp_jx, &tmp_jy, &tmp_jz }
        };

        auto& pc = warpx.GetPartContainer().GetParticleContainer(m_species_index);
        const amrex::Real dt = warpx.getdt(m_lev);

        if (m_deposit_current) {
            // No solver deposits current: the total j is also deposited here,
            // from the current particle state, so use the same convention.
            pc.DepositCurrent(jspec_temp, dt, 0.0_rt);
        } else if (warpx.evolve_scheme == EvolveScheme::Explicit) {
            // Reproduce the deposition of the explicit particle push, so that
            // the sum over species equals the total j: momenta at t^{n+1/2},
            // positions at t^{n+1}, and relative_time = -dt/2.
            // If the momenta were synchronized with the positions for the
            // diagnostics, push them back by dt/2 (as the next step will do)
            // and restore the saved values afterwards, so that the simulation
            // is unchanged by this diagnostic.
            const bool synchronized = warpx.getis_synchronized();
            SavedMomenta saved;
            if (synchronized) {
                saved = SaveMomenta(pc, m_lev);
                pc.PushP(m_lev, -0.5_rt*dt,
                    *warpx.m_fields.get(FieldType::Efield_aux, Direction{0}, m_lev),
                    *warpx.m_fields.get(FieldType::Efield_aux, Direction{1}, m_lev),
                    *warpx.m_fields.get(FieldType::Efield_aux, Direction{2}, m_lev),
                    *warpx.m_fields.get(FieldType::Bfield_aux, Direction{0}, m_lev),
                    *warpx.m_fields.get(FieldType::Bfield_aux, Direction{1}, m_lev),
                    *warpx.m_fields.get(FieldType::Bfield_aux, Direction{2}, m_lev),
                    MomentumPushType::Full);
            }
            pc.DepositCurrent(jspec_temp, dt, -0.5_rt*dt);
            if (synchronized) {
                RestoreMomenta(pc, m_lev, saved);
            }
        } else {
            // Implicit schemes deposit the current from the iterated mid-step
            // particle state, which is not available here: this is the current
            // of the end-of-step particle state.
            pc.DepositCurrent(jspec_temp, dt, 0.0_rt);
        }

        // Sum the guard-cell contributions, as WarpX::SyncCurrent does for the
        // total current. The filter (warpx.use_filter) is not applied:
        // per-species j is the unfiltered first moment q<v>(x), so with the
        // filter on, the sum over species differs from the total j by the
        // filter residual.
        const amrex::Periodicity& period = warpx.Geom(m_lev).periodicity();
        warpx.SumBoundaryJ(jspec_temp, m_lev, period);

        // Same post-deposition steps as the total current: field boundary
        // conditions and, in RZ, the inverse cell-volume scaling.
        warpx.FinalizeJOnLevel(m_lev, &tmp_jx, &tmp_jy, &tmp_jz, PatchType::fine);

        for (int idim = 0; idim < 3; ++idim) {
            jspec_temp[0][idim]->FillBoundary(period);
        }

        amrex::MultiFab* m_mf_src = jspec_temp[0][m_dir];
        WARPX_ALWAYS_ASSERT_WITH_MESSAGE(m_mf_src != nullptr, "m_mf_src can't be a nullptr.");
        AMREX_ASSUME(m_mf_src != nullptr);

        InterpolateMFForDiag(
            mf_dst, *m_mf_src, dcomp,
            warpx.DistributionMap(m_lev), m_convertRZmodes2cartesian);
        return;
    }

    /** pointer to source multifab (can be multi-component) */
    amrex::MultiFab* m_mf_src = warpx.m_fields.get(FieldType::current_fp,Direction{m_dir},m_lev);

    // Deposit current if no solver or the electrostatic solver is being used
    if (m_deposit_current)
    {
        // allocate temporary multifab to deposit current density into
        ablastr::fields::MultiLevelVectorField current_fp_temp {
            warpx.m_fields.get_alldirs(FieldType::current_fp, m_lev)
        };

        auto& mypc = warpx.GetPartContainer();
        mypc.DepositCurrent(current_fp_temp, warpx.getdt(m_lev), 0.0);

        // Sum deposited guard contributions without filtering.
        for (int idim = 0; idim < 3; ++idim) {
            auto& J = *current_fp_temp[0][idim];
            WarpXSumGuardCells(J, warpx.Geom(m_lev).periodicity(), J.nGrowVect(), 0, J.nComp());
        }

        warpx.FinalizeJOnLevel(m_lev,
            current_fp_temp[0][0], current_fp_temp[0][1], current_fp_temp[0][2],
            PatchType::fine);
    }

    WARPX_ALWAYS_ASSERT_WITH_MESSAGE(m_mf_src != nullptr, "m_mf_src can't be a nullptr.");
    AMREX_ASSUME(m_mf_src != nullptr);

    InterpolateMFForDiag(
        mf_dst, *m_mf_src, dcomp,
        warpx.DistributionMap(m_lev), m_convertRZmodes2cartesian);
}
