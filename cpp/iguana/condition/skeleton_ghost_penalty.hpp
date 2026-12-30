/*
 * Copyright (c) 2026 Mario Caballero
 * SPDX-License-Identifier: MIT
 */

#ifndef IGUANA_CONDITION_SKELETON_GHOST_PENALTY_HPP
#define IGUANA_CONDITION_SKELETON_GHOST_PENALTY_HPP

#include <cstddef>

#include <Eigen/Core>

#include "iguana/assembly/element_values.hpp"
#include "iguana/element/trace.hpp"

namespace iguana
{

/**
 * @brief Ghost penalty extending the field of a trace smoothly across the
 *        interior faces of a grid
 *
 * @details It penalizes the jumps of the derivatives of every order that
 *          jumps across a face: with p the degree of its field across it
 *          and r the multiplicity of the knot of the face in the knot
 *          vector of that field, the orders p − r + 1 to p, the order p
 *          alone for splines of maximal continuity, and those of every
 *          velocity field for a velocity mapped by Piola, which mixes them.
 *          The jumps vanish on a field that is one polynomial across the
 *          faces, so the penalty is consistent. Its sign is that of the
 *          block of its field in the system, which it keeps definite:
 *          positive for the field of PoissonElement or the velocity of
 *          StokesElement, negative for the pressure of
 *          StokesStabilizedElement, whose block is negative in the
 *          symmetric form. Rows and columns follow the degrees of freedom
 *          of the cell before the face, then those of the cell after, each
 *          ordered as for Element
 *
 * @tparam Basis Basis of the patch, TensorBSpline or TensorNURBS
 * @tparam n Dimension of the physical space of the patch
 */
template<typename Basis, std::size_t n>
class SkeletonGhostPenalty final
{
public:
    /// @brief Floating-point type of the basis
    using Scalar = typename Basis::Scalar;

    /**
     * @brief Constructs the penalty on a trace
     *
     *     β h^(2l − 1 + s)
     *     β h^(2l − 1 + s) / ((l!)² (2l + 1)),    normalized
     *
     * @details The penalty of the jumps of order l on a face, with h the
     *          mean size of its two cells and s the scaling. Normalized,
     *          the term of an order on a face is the squared difference
     *          over a cell of size h between the polynomial of the cell and
     *          that of its neighbour extended into it, were the jump of
     *          that order the only one, [[∂ₙˡ u]] xˡ / l!, scaled by
     *          h^(−2 + s). On equal cells it is then VolumeGhostPenalty
     *          with half the penalty on a field whose derivatives of a
     *          single order jump across each face, as on any of maximal
     *          continuity, whatever the degree of the field across each
     *          face
     *
     * @param trace Trace whose jumps are penalized
     * @param penalty Penalty β, of the sign of the block of the field of
     *        @p trace
     * @param scaling Extra powers s of the size of the cells, two for the
     *        pressure of StokesStabilizedElement
     * @param normalized Whether to divide the penalty of each order l by
     *        (l!)² (2l + 1)
     *
     * @throws std::invalid_argument If the penalty is zero, or if the
     *         scaling is negative
     *
     * @pre @p trace reads the values of its field alone, as the field of
     *      PoissonElement does, or the velocity or the pressure mapped by
     *      Piola, so that it differentiates with them, and it outlives the
     *      penalty, which keeps a reference to it
     */
    SkeletonGhostPenalty(const Trace<Basis, n>& trace, Scalar penalty,
                         int scaling = 0, bool normalized = false);

    /// @brief Penalty β
    constexpr Scalar penalty() const noexcept
    { return penalty_; }

    /// @brief Extra powers s of the size of the cells
    constexpr int scaling() const noexcept
    { return scaling_; }

    /// @brief Whether the penalty of each order l is divided by
    ///        (l!)² (2l + 1)
    constexpr bool normalized() const noexcept
    { return normalized_; }

    /// @brief Optional values the penalty reads from ElementValues
    ValueFlags flags() const noexcept
    { return trace_.flags(); }

    /**
     * @brief Field the penalty extends, that of its trace
     *
     * @param num_fields Number of fields of the space
     */
    std::size_t field(std::size_t num_fields) const noexcept
    { return trace_.field(num_fields); }

    /**
     * @brief Tangent matrix of the penalty of the jumps of one order on one
     *        face, the same at any coefficients
     *
     * @param before Values of the cell before the face, differentiated
     *        across it at the face points
     * @param after Values of the cell after the face, differentiated across
     *        it at the same points
     * @param weights Face weights, one per point
     * @param order Order l of the derivatives the values hold
     * @param coefficients Coefficients of the unknowns on both cells
     *        together, one per row, as for SkeletonCondition
     * @param tangent Output of size (num_dofs, num_dofs) of both cells
     *        together, overwritten. It is resized when necessary
     *
     * @pre @p before and @p after were filled with flags() at the points of
     *      @p weights and differentiated across the face, and
     *      @p coefficients has num_dofs entries
     */
    void local_tangent(const ElementValues<Basis, n>& before,
                       const ElementValues<Basis, n>& after,
                       const Eigen::VectorX<Scalar>& weights, int order,
                       const Eigen::VectorX<Scalar>& coefficients,
                       Eigen::MatrixX<Scalar>& tangent) const;

    /**
     * @brief Residual vector of the penalty of the jumps of one order on
     *        one face at the coefficients, its tangent times them
     *
     * @param before Values of the cell before the face, differentiated
     *        across it at the face points
     * @param after Values of the cell after the face, differentiated across
     *        it at the same points
     * @param weights Face weights, one per point
     * @param order Order l of the derivatives the values hold
     * @param coefficients Coefficients of the unknowns on both cells
     *        together, one per row, as for SkeletonCondition
     * @param residual Output of size num_dofs of both cells together,
     *        overwritten. It is resized when necessary
     *
     * @pre As for local_tangent()
     */
    void local_residual(const ElementValues<Basis, n>& before,
                        const ElementValues<Basis, n>& after,
                        const Eigen::VectorX<Scalar>& weights, int order,
                        const Eigen::VectorX<Scalar>& coefficients,
                        Eigen::VectorX<Scalar>& residual) const;

private:
    /// @brief Trace whose jumps are penalized
    const Trace<Basis, n>& trace_;

    /// @brief Penalty β
    Scalar penalty_;

    /// @brief Extra powers s of the size of the cells
    int scaling_;

    /// @brief Whether the penalty of each order l is divided by
    ///        (l!)² (2l + 1)
    bool normalized_;
};

} // namespace iguana

#endif // IGUANA_CONDITION_SKELETON_GHOST_PENALTY_HPP
