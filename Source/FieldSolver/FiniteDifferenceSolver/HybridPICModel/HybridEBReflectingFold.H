/* Copyright 2026 The WarpX Community
 *
 * This file is part of WarpX.
 *
 * License: BSD-3-Clause-LBNL
 */
#ifndef WARPX_HYBRID_EB_REFLECTING_FOLD_H_
#define WARPX_HYBRID_EB_REFLECTING_FOLD_H_

#include <AMReX_Geometry.H>
#include <AMReX_MultiFab.H>
#include <AMReX_iMultiFab.H>

#include <array>
#include <memory>

namespace warpx::hybrid
{
    /** \brief Whether the hybrid-PIC deposits are folded across the embedded
     *         boundary: hybrid solver, EB enabled, and particles reflected
     *         (or thermally re-emitted) at the EB, so no charge is collected
     *         by the conducting wall.
     */
    [[nodiscard]] bool UseEBReflectingFold ();

    /** \brief Whether the conductor walls (embedded boundaries) take B = 0
     *  inside with a floating surface current (hybrid_pic_model.eb_wall_plasma_current
     *  = 1, default 0): Ohm's law then uses the plasma-side current on the wall
     *  points (EBWallPlasmaCurrent) and the gather a current-free extension of B
     *  in the first conductor layer (EBWallExtendB). The deck sets B = 0 deeper
     *  in the conductor; Faraday never updates it there (E = 0). */
    [[nodiscard]] bool UseEBWallPlasmaCurrent ();

    /** \brief Whether the gather extension of B into the first conductor layer
     *  is applied (hybrid_pic_model.eb_wall_plasma_current = 1 or 2; 2 keeps
     *  B = 0 in the conductor but leaves the wall points of J at 0 in Ohm's law,
     *  since the zero-gradient electron current of mode 1 drains the wall and
     *  can drive a grid-scale wall mode). */
    [[nodiscard]] bool UseEBWallExtendB ();

    /** \brief Plasma-side current on the wall points: the J points the
     *  Ampere solve does not update (conductor side of the stair-case surface)
     *  that neighbor updated points take J = J_i + (J - J_i)(neighbors), the
     *  zero-gradient electron current. Without it they stay J = 0, which sets
     *  the electron velocity there to J_i/(n e); with B = 0 in the conductor,
     *  the Ampere value would instead carry the whole surface current (a
     *  grid-scale sheet) into the Hall term. */
    void EBWallPlasmaCurrent (
        std::array<amrex::MultiFab*, 3> const& J,
        std::array<amrex::MultiFab const*, 3> const& Ji,
        std::array<std::unique_ptr<amrex::iMultiFab>, 3> const& eb_update_E,
        amrex::Geometry const& geom);

    /** \brief Current-free extension of B into the first conductor layer:
     *  B points Faraday does not update that neighbor updated points take the
     *  neighbors' value (r B_theta held in RZ), so the particle gather next to
     *  the wall sees the field just outside it rather than B = 0. */
    void EBWallExtendB (
        std::array<amrex::MultiFab*, 3> const& B,
        std::array<std::unique_ptr<amrex::iMultiFab>, 3> const& eb_update_B,
        amrex::Geometry const& geom);

    /** \brief Whether the stair-case E/B update masks treat cut cells as plasma
     *         (hybrid_pic_model.eb_cut_cells_as_plasma, default false): the ions
     *         are reflected at the true surface, so they occupy the cut cells, and
     *         the field solve must not treat those cells as conductor (where E = 0
     *         would leave the ions there without the E_r that balances u x B).
     *         The stair-case conductor surface then lies on the covered side.
     */
    [[nodiscard]] bool UseEBCutCellsAsPlasma ();

    /** \brief Reflecting-wall fold of a raw (not yet volume-scaled) nodal
     *         charge deposit across the embedded boundary.
     *
     * The ions are reflected at the EB, but their shape functions still
     * spread charge onto points on and inside the conductor, and fluid points
     * near the wall miss the share they would have received from the plasma
     * beyond the surface. Both are corrected with image particles mirrored
     * through the level set (the EB counterpart of
     * PEC::ApplyReflectiveBoundarytoRhofield for a reflecting particle
     * boundary):
     *
     * 1. Every point within two cells of the surface on the fluid side
     *    (including points on the surface) receives the image deposit, the
     *    raw deposit sampled at its mirror point x - 2 phi n. For a wall on a
     *    grid node or cell midpoint this is exactly the domain-boundary fold.
     * 2. Points within two cells inside the conductor are set to the folded
     *    value at their fluid-side mirror point (even parity), so stencils
     *    that reach into the conductor see a zero normal gradient.
     *
     * Every component (azimuthal mode) is treated alike: the surface is
     * axisymmetric in RZ, so the reflection commutes with theta.
     */
    void ReflectEBDepositScalar (
        amrex::MultiFab& rho,
        amrex::MultiFab const& distance_to_eb,
        amrex::Geometry const& geom);

    /** \brief Even (zero normal gradient) fill of the conductor band of a
     *         field: points within two cells inside the embedded boundary are
     *         set to the field at their mirror point through the level set,
     *         sampled from plasma-side points only. Ghost cells are refreshed
     *         afterwards. Used for the folded charge density and for the
     *         electron temperature of the energy equation.
     */
    void FillEBBandEven (
        amrex::MultiFab& f,
        amrex::MultiFab const& distance_to_eb,
        amrex::Geometry const& geom);

    /** \brief Ghost-extended copy of the EB level set (ghosts filled from
     *         neighbors; unfilled domain-boundary ghosts far on the plasma
     *         side) for kernels that sample it up to a few cells away from
     *         their own box, such as the QDSMC marker reflection.
     */
    void MakeEBLevelSetScratch (
        amrex::MultiFab& dst,
        amrex::MultiFab const& distance_to_eb,
        amrex::Geometry const& geom);

    /** \brief Reflecting-wall fold of a raw (not yet volume-scaled) staggered
     *         current deposit across the embedded boundary.
     *
     * Same two steps as ReflectEBDepositScalar, with the image current of a
     * reflected particle, R J = J - 2 (J.n) n: tangential components even,
     * the normal component odd (matching PEC::ApplyReflectiveBoundarytoJfield
     * for a reflecting particle boundary). The normal ion current therefore
     * vanishes on the wall.
     */
    void ReflectEBDepositVector (
        amrex::MultiFab* Jx, amrex::MultiFab* Jy, amrex::MultiFab* Jz,
        amrex::MultiFab const& distance_to_eb,
        amrex::Geometry const& geom);
}

#endif // WARPX_HYBRID_EB_REFLECTING_FOLD_H_
