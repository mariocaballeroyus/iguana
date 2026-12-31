/*
 * Copyright (c) 2026 Mario Caballero
 * SPDX-License-Identifier: MIT
 */

#ifndef IGUANA_ELEMENT_STOKES_GRAD_DIV_ELEMENT_HPP
#define IGUANA_ELEMENT_STOKES_GRAD_DIV_ELEMENT_HPP

#include <cstddef>

#include <Eigen/Core>

#include "iguana/assembly/element_values.hpp"
#include "iguana/element/element.hpp"
#include "iguana/element/stokes/stokes_element.hpp"
#include "iguana/element/stokes/stokes_traces.hpp"

namespace iguana
{

/**
 * @brief Grad-div stabilization of the velocity of a fluid, a penalty on
 *        its divergence
 *
 *     β ( div u, div v )_Ω
 *
 * @details It adds to the momentum equations of a Stokes or Navier–Stokes
 *          element a term that vanishes on a divergence-free velocity and
 *          controls the divergence that the discrete continuity equation
 *          leaves, as on a Taylor-Hood space. Its unknowns are those of
 *          StokesElement, of which it reads the divergence of the velocity
 *          in physical space, which couples its components through the
 *          gradients of the map, or the divergence of a velocity mapped by
 *          Piola. It reads no source and has no mass
 *
 * @tparam Basis Basis of the patch, TensorBSpline, TensorNURBS or
 *         THBSpline
 * @tparam n Dimension of the physical space, the number of parametric
 *         directions
 */
template<typename Basis, std::size_t n>
class GradDivElement final : public Element<Basis, n>
{
    static_assert(Basis::dimension == n,
                  "GradDivElement: "
                  "the patch must be a domain");

public:
    /// @brief Floating-point type of the basis
    using Scalar = typename Basis::Scalar;

    /**
     * @brief Constructs the stabilization of a fluid
     *
     * @param penalty Penalty β, used as given, unscaled by the viscosity or
     *        the size of the cells
     *
     * @throws std::invalid_argument If the penalty is not positive
     */
    explicit GradDivElement(Scalar penalty);

    /// @brief Penalty β
    constexpr Scalar penalty() const noexcept
    { return penalty_; }

    ValueFlags flags() const noexcept override
    { return divergence_.flags(); }

    void local_tangent(const ElementValues<Basis, n>& values,
                       const Eigen::VectorX<Scalar>& weights,
                       const Eigen::MatrixX<Scalar>& source,
                       const Eigen::VectorX<Scalar>& coefficients,
                       Eigen::MatrixX<Scalar>& tangent) const override;

    void local_residual(const ElementValues<Basis, n>& values,
                        const Eigen::VectorX<Scalar>& weights,
                        const Eigen::MatrixX<Scalar>& source,
                        const Eigen::VectorX<Scalar>& coefficients,
                        Eigen::VectorX<Scalar>& residual) const override;

    void local_mass(const ElementValues<Basis, n>& values,
                    const Eigen::VectorX<Scalar>& weights,
                    Eigen::MatrixX<Scalar>& mass) const override;

private:
    /// @brief Penalty β
    Scalar penalty_;

    /// @brief Divergence of the velocity, in the rows of the unknowns
    typename StokesElement<Basis, n>::Divergence divergence_;
};

} // namespace iguana

#endif // IGUANA_ELEMENT_STOKES_GRAD_DIV_ELEMENT_HPP
