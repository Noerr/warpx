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

namespace warpx::hybrid
{
    /** \brief Whether the hybrid-PIC deposits are folded across the embedded
     *         boundary: hybrid solver, EB enabled, and particles reflected
     *         (or thermally re-emitted) at the EB, so no charge is collected
     *         by the conducting wall.
     */
    [[nodiscard]] bool UseEBReflectingFold ();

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
