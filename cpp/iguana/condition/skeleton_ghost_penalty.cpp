/*
 * Copyright (c) 2026 Mario Caballero
 * SPDX-License-Identifier: MIT
 */

#include "skeleton_ghost_penalty.hpp"

#include <concepts>
#include <cstddef>
#include <stdexcept>
#include <vector>

#include "iguana/basis/tensor_bspline.hpp"
#include "iguana/basis/tensor_nurbs.hpp"
#include "iguana/basis/thb_spline.hpp"

namespace iguana
{

namespace
{

/// @brief Rows of the jumps at a face that are not zero, those of the
///        functions they reach, the only ones the tangent couples
template<std::floating_point T>
std::vector<Eigen::Index> reached_rows(const Eigen::MatrixX<T>& jumps)
{
    std::vector<Eigen::Index> rows;

    for (Eigen::Index row = 0; row < jumps.rows(); ++row) {
        if ((jumps.row(row).array() != 0).any())
            rows.push_back(row);
    }

    return rows;
}

} // namespace

template<typename Basis, std::size_t n>
SkeletonGhostPenalty<Basis, n>::SkeletonGhostPenalty(
    const Trace<Basis, n>& trace, Scalar penalty, int scaling,
    bool normalized)
    : trace_(trace), penalty_(penalty), scaling_(scaling),
      normalized_(normalized)
{
    if (penalty == 0)
        throw std::invalid_argument("SkeletonGhostPenalty: "
                                    "the penalty must not be zero");

    if (scaling < 0)
        throw std::invalid_argument("SkeletonGhostPenalty: "
                                    "the scaling must be non-negative");
}

template<typename Basis, std::size_t n>
void SkeletonGhostPenalty<Basis, n>::local_tangent(
    const ElementValues<Basis, n>& before,
    const ElementValues<Basis, n>& after,
    const Eigen::VectorX<Scalar>& weights, int order,
    const Eigen::VectorX<Scalar>&, Eigen::MatrixX<Scalar>& tangent) const
{
    // [[∂ₙᵖ T(N_i)]], jumps of the derivatives, after the face minus before
    Eigen::MatrixX<Scalar> before_trace;
    Eigen::MatrixX<Scalar> after_trace;
    trace_.local_trace(before, before_trace);
    trace_.local_trace(after, after_trace);
    Eigen::MatrixX<Scalar> jumps(before_trace.rows() + after_trace.rows(),
                                 before_trace.cols());
    jumps << -before_trace, after_trace;

    // β, or β / ((p!)² (2p + 1)) normalized
    Scalar penalty = penalty_;

    if (normalized_) {
        Scalar factorial = 1;

        for (int k = 2; k <= order; ++k)
            factorial *= static_cast<Scalar>(k);

        penalty /= factorial * factorial * static_cast<Scalar>(2 * order + 1);
    }

    // Penalty times h^(2p−1+s), with h the mean size of the two cells
    const Scalar exponent = static_cast<Scalar>(2 * order - 1 + scaling_);
    const Eigen::ArrayX<Scalar> sizes = (before.sizes() + after.sizes()) / 2;
    const Eigen::VectorX<Scalar> penalized =
        (penalty * weights.array() * sizes.pow(exponent)).matrix();

    // The trace reaches the rows of its field alone, so the product runs
    // over those
    const std::vector<Eigen::Index> rows = reached_rows(jumps);
    const Eigen::MatrixX<Scalar> reached =
        jumps(rows, Eigen::placeholders::all);

    // K_ij = β ( [[∂ₙᵖ T(N_i)]], h^(2p−1+s) [[∂ₙᵖ T(N_j)]] )_Γ
    //      ≈ Σ_q w_q β h_q^(2p−1+s) J_iq J_jq
    tangent.setZero(jumps.rows(), jumps.rows());
    tangent(rows, rows) =
        reached * penalized.asDiagonal() * reached.transpose();
}

template<typename Basis, std::size_t n>
void SkeletonGhostPenalty<Basis, n>::local_residual(
    const ElementValues<Basis, n>& before,
    const ElementValues<Basis, n>& after,
    const Eigen::VectorX<Scalar>& weights, int order,
    const Eigen::VectorX<Scalar>& coefficients,
    Eigen::VectorX<Scalar>& residual) const
{
    Eigen::MatrixX<Scalar> tangent;
    local_tangent(before, after, weights, order, coefficients, tangent);

    // R_i = Σ_j K_ij c_j
    residual = tangent * coefficients;
}

template class SkeletonGhostPenalty<TensorBSpline<double, 2>, 2>;
template class SkeletonGhostPenalty<TensorBSpline<double, 2>, 3>;
template class SkeletonGhostPenalty<TensorBSpline<double, 3>, 3>;
template class SkeletonGhostPenalty<TensorNURBS<double, 2>, 2>;
template class SkeletonGhostPenalty<TensorNURBS<double, 2>, 3>;
template class SkeletonGhostPenalty<TensorNURBS<double, 3>, 3>;
template class SkeletonGhostPenalty<THBSpline<double, 2>, 2>;

} // namespace iguana
