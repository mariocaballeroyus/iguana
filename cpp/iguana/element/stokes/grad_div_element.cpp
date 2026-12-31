/*
 * Copyright (c) 2026 Mario Caballero
 * SPDX-License-Identifier: MIT
 */

#include "grad_div_element.hpp"

#include <cstddef>
#include <stdexcept>

#include "iguana/basis/tensor_bspline.hpp"
#include "iguana/basis/tensor_nurbs.hpp"
#include "iguana/basis/thb_spline.hpp"

namespace iguana
{

template<typename Basis, std::size_t n>
GradDivElement<Basis, n>::GradDivElement(Scalar penalty)
    : penalty_(penalty)
{
    if (penalty <= 0)
        throw std::invalid_argument("GradDivElement: "
                                    "the penalty must be positive");
}

template<typename Basis, std::size_t n>
void GradDivElement<Basis, n>::local_tangent(
    const ElementValues<Basis, n>& values,
    const Eigen::VectorX<Scalar>& weights, const Eigen::MatrixX<Scalar>&,
    const Eigen::VectorX<Scalar>&, Eigen::MatrixX<Scalar>& tangent) const
{
    Eigen::MatrixX<Scalar> divergences;
    divergence_.local_trace(values, divergences);

    // K_ij = β ( div Φ_i, div Φ_j )_Ω
    //      ≈ β Σ_q w_q div Φ_i(x_q) div Φ_j(x_q)
    tangent = penalty_ * divergences * weights.asDiagonal()
              * divergences.transpose();
}

template<typename Basis, std::size_t n>
void GradDivElement<Basis, n>::local_residual(
    const ElementValues<Basis, n>& values,
    const Eigen::VectorX<Scalar>& weights,
    const Eigen::MatrixX<Scalar>& source,
    const Eigen::VectorX<Scalar>& coefficients,
    Eigen::VectorX<Scalar>& residual) const
{
    Eigen::MatrixX<Scalar> tangent;
    local_tangent(values, weights, source, coefficients, tangent);

    // R_i = β ( div Φ_i, div u_h )_Ω
    //     ≈ Σ_j K_ij c_j
    residual = tangent * coefficients;
}

template<typename Basis, std::size_t n>
void GradDivElement<Basis, n>::local_mass(
    const ElementValues<Basis, n>& values, const Eigen::VectorX<Scalar>&,
    Eigen::MatrixX<Scalar>& mass) const
{
    // The trace has a row per unknown of the element
    Eigen::MatrixX<Scalar> divergences;
    divergence_.local_trace(values, divergences);
    mass.setZero(divergences.rows(), divergences.rows());
}

template class GradDivElement<TensorBSpline<double, 2>, 2>;
template class GradDivElement<TensorBSpline<double, 3>, 3>;
template class GradDivElement<TensorNURBS<double, 2>, 2>;
template class GradDivElement<TensorNURBS<double, 3>, 3>;
template class GradDivElement<THBSpline<double, 2>, 2>;

} // namespace iguana
