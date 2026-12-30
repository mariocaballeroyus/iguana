/*
 * Copyright (c) 2026 Mario Caballero
 * SPDX-License-Identifier: MIT
 */

#ifndef IGUANA_ELEMENT_STOKES_STOKES_TRACES_HPP
#define IGUANA_ELEMENT_STOKES_STOKES_TRACES_HPP

#include <array>
#include <cstddef>
#include <stdexcept>

#include <Eigen/Core>

#include "iguana/assembly/element_values.hpp"
#include "iguana/element/flux.hpp"
#include "iguana/element/stokes/stokes_element.hpp"
#include "iguana/element/trace.hpp"
#include "iguana/geometry/patch.hpp"

namespace iguana
{

/**
 * @brief Trace of a component of the velocity of the Stokes problem, on
 *        which a condition imposes values such as no slip
 *
 * @details Its matrix B holds the values of the active functions at the
 *          boundary points in the rows of its component, and zeros in those
 *          of the other components and of the pressure. On values shifted
 *          with the Stokes equation, whose further combinations hold the
 *          pressure gradient of each component, the rows of the pressure
 *          hold that of its component. On a space whose velocity Piola
 *          maps, B holds its component of the mapped functions in the rows
 *          of every velocity field
 *
 * @tparam Basis Basis of the patch, TensorBSpline, TensorNURBS or
 *         THBSpline
 * @tparam n Dimension of the physical space, the number of parametric
 *         directions
 */
template<typename Basis, std::size_t n>
class StokesElement<Basis, n>::U final : public Trace<Basis, n>
{
public:
    /**
     * @brief Constructs the trace of a component of the velocity
     *
     * @param component Component of the velocity, below n
     * @param pressure Whether the rows of the pressure hold the pressure
     *        gradient of a shift, which a test side keeping the velocity
     *        divergence-free leaves out
     *
     * @throws std::invalid_argument If the component is not one of the
     *         velocity
     */
    explicit U(std::size_t component, bool pressure = true)
        : component_(component), pressure_(pressure)
    {
        if (component >= n)
            throw std::invalid_argument("StokesElement::U: "
                                        "the component must be one of the "
                                        "velocity");
    }

    /// @brief Component of the velocity
    constexpr std::size_t component() const noexcept
    { return component_; }

    ValueFlags flags() const noexcept override
    { return {}; }

    std::size_t field(std::size_t num_fields) const noexcept override
    { return field_of(num_fields, component_); }

    void local_trace(const ElementValues<Basis, n>& values,
                     Eigen::MatrixX<Scalar>& trace) const override
    {
        // B_iq = Φ_ic(x_q) in the rows of every velocity field, which come
        // first
        if (values.piola()) {
            const Eigen::MatrixX<Scalar>& mapped =
                values.velocity_values(component_);
            trace.setZero(first_row(values, n + 1), mapped.cols());
            trace.topRows(mapped.rows()) = mapped;
            return;
        }

        const Eigen::MatrixX<Scalar>& functions =
            values.values(field_of(values.num_fields(), component_));

        // B_iq = N_i(x_q) in the rows of the component
        trace.setZero(first_row(values, n + 1), functions.cols());
        trace.middleRows(first_row(values, component_), functions.rows()) =
            functions;

        // The pressure gradient of the shift of the component, in the rows
        // of the pressure
        if (pressure_ && values.num_combinations() > component_) {
            const Eigen::MatrixX<Scalar>& gradient = values.combination(
                field_of(values.num_fields(), n), component_);
            trace.middleRows(first_row(values, n), gradient.rows()) =
                gradient;
        }
    }

private:
    /// @brief Component of the velocity
    std::size_t component_;

    /// @brief Whether the rows of the pressure hold its gradient of a shift
    bool pressure_;
};

/**
 * @brief Trace of the pressure of the Stokes problem, which a ghost penalty
 *        extends beyond the fluid
 *
 * @details Its matrix B holds the values of the active functions at the
 *          points in the rows of the pressure, divided by det J on a space
 *          whose velocity Piola maps, and zeros in those of the velocity
 *
 * @tparam Basis Basis of the patch, TensorBSpline, TensorNURBS or
 *         THBSpline
 * @tparam n Dimension of the physical space, the number of parametric
 *         directions
 */
template<typename Basis, std::size_t n>
class StokesElement<Basis, n>::P final : public Trace<Basis, n>
{
public:
    ValueFlags flags() const noexcept override
    { return {}; }

    std::size_t field(std::size_t num_fields) const noexcept override
    { return field_of(num_fields, n); }

    void local_trace(const ElementValues<Basis, n>& values,
                     Eigen::MatrixX<Scalar>& trace) const override
    {
        const Eigen::MatrixX<Scalar>& functions =
            values.piola()
                ? values.pressure_values()
                : values.values(field_of(values.num_fields(), n));

        // B_iq = N_i(x_q) in the rows of the pressure
        trace.setZero(first_row(values, n + 1), functions.cols());
        trace.middleRows(first_row(values, n), functions.rows()) = functions;
    }
};

/**
 * @brief Flux of a component of the velocity of the Stokes problem, that
 *        component of the traction, conjugate to its trace U
 *
 * @details The traction is the stress of the fluid applied to the normal,
 *          the stress being twice the viscosity times the symmetric
 *          gradient of the velocity, less the pressure times a factor,
 *          σ(u, c p) n, one for the traction itself. On a space whose
 *          velocity Piola maps, the velocity and the pressure are the mapped
 *          ones
 *
 * @tparam Basis Basis of the patch, TensorBSpline, TensorNURBS or
 *         THBSpline
 * @tparam n Dimension of the physical space, the number of parametric
 *         directions
 */
template<typename Basis, std::size_t n>
class StokesElement<Basis, n>::T final : public Flux<Basis, n>
{
public:
    /**
     * @brief Constructs the flux of a component of the velocity
     *
     * @param viscosity Dynamic viscosity μ of the fluid, that of the
     *        element
     * @param component Component of the traction, below n
     * @param pressure Factor c of the pressure: one for the traction, zero
     *        for a test side keeping the velocity divergence-free, which
     *        leaves the pressure out, and minus one for the test side of the
     *        skew-symmetric Nitsche method, whose adjoint then pairs the
     *        pressure with the normal velocity as the symmetric saddle point
     *        of the element does
     *
     * @throws std::invalid_argument If the viscosity is not positive, or if
     *         the component is not one of the velocity
     */
    T(Scalar viscosity, std::size_t component, Scalar pressure = 1)
        : viscosity_(viscosity), component_(component), pressure_(pressure)
    {
        if (viscosity <= 0)
            throw std::invalid_argument("StokesElement::T: "
                                        "the viscosity must be positive");

        if (component >= n)
            throw std::invalid_argument("StokesElement::T: "
                                        "the component must be one of the "
                                        "velocity");
    }

    /// @brief Dynamic viscosity μ of the fluid
    constexpr Scalar viscosity() const noexcept
    { return viscosity_; }

    /// @brief Component of the traction
    constexpr std::size_t component() const noexcept
    { return component_; }

    ValueFlags flags() const noexcept override
    { return {.physical_gradients = true}; }

    void local_flux(const ElementValues<Basis, n>& values,
                    const PointMatrix<Scalar, n>& normals,
                    Eigen::MatrixX<Scalar>& flux) const override
    {
        const std::size_t num_fields = values.num_fields();

        if (values.piola()) {
            local_piola_flux(values, normals, flux);
            return;
        }

        const Eigen::MatrixX<Scalar>& pressure =
            values.values(field_of(num_fields, n));

        flux.setZero(first_row(values, n + 1), pressure.cols());

        // F_iq = μ (δ_ab ∂N_i/∂n + ∂_a N_i n_b)(x_q) in the rows of the
        // component b of the velocity, for the component a of the traction
        for (std::size_t b = 0; b < n; ++b) {
            const std::array<Eigen::MatrixX<Scalar>, n>& grads =
                values.physical_gradients(field_of(num_fields, b));
            const Eigen::Index row = first_row(values, b);
            const Eigen::Index rows = grads[b].rows();

            flux.middleRows(row, rows) =
                viscosity_ * grads[component_] * normals.col(b).asDiagonal();

            // ∂N_i/∂n, the derivatives along the normal
            if (b == component_) {
                for (std::size_t c = 0; c < n; ++c)
                    flux.middleRows(row, rows) +=
                        viscosity_ * grads[c] * normals.col(c).asDiagonal();
            }
        }

        // F_iq = −c N_i(x_q) n_a(x_q) in the rows of the pressure
        flux.middleRows(first_row(values, n), pressure.rows()) =
            -pressure_ * pressure * normals.col(component_).asDiagonal();
    }

private:
    /// @brief Flux on a space whose velocity Piola maps, from the mapped
    ///        velocity and pressure functions
    void local_piola_flux(const ElementValues<Basis, n>& values,
                          const PointMatrix<Scalar, n>& normals,
                          Eigen::MatrixX<Scalar>& flux) const
    {
        const Eigen::MatrixX<Scalar>& pressure = values.pressure_values();
        const Eigen::Index rows = values.velocity_values(0).rows();

        flux.setZero(first_row(values, n + 1), pressure.cols());

        // F_iq = μ Σ_b (∂_b Φ_ia + ∂_a Φ_ib) n_b(x_q) in the rows of every
        // velocity field, for the component a of the traction
        for (std::size_t b = 0; b < n; ++b)
            flux.topRows(rows) +=
                viscosity_
                * (values.velocity_gradients(component_, b)
                   + values.velocity_gradients(b, component_))
                * normals.col(b).asDiagonal();

        // F_iq = −c q_i(x_q) n_a(x_q) in the rows of the pressure
        flux.middleRows(first_row(values, n), pressure.rows()) =
            -pressure_ * pressure * normals.col(component_).asDiagonal();
    }

    /// @brief Dynamic viscosity μ of the fluid
    Scalar viscosity_;

    /// @brief Component of the traction
    std::size_t component_;

    /// @brief Factor c of the pressure
    Scalar pressure_;
};

/**
 * @brief Trace of a derivative of a component of the velocity of the Stokes
 *        problem, ∂u_a / ∂x_b, at which the velocity gradient is evaluated
 *
 * @details Its matrix B holds that derivative of the active functions in
 *          physical space in the rows of the component, or on a space whose
 *          velocity Piola maps that derivative of the mapped functions in
 *          the rows of every velocity field, and zeros in the rows of the
 *          pressure
 *
 * @tparam Basis Basis of the patch, TensorBSpline, TensorNURBS or
 *         THBSpline
 * @tparam n Dimension of the physical space, the number of parametric
 *         directions
 */
template<typename Basis, std::size_t n>
class StokesElement<Basis, n>::Gradient final : public Trace<Basis, n>
{
public:
    /**
     * @brief Constructs the trace of a derivative of a component of the
     *        velocity
     *
     * @param component Component a of the velocity, below n
     * @param direction Coordinate x_b of the derivative, below n
     *
     * @throws std::invalid_argument If the component or the direction is not
     *         one of the velocity
     */
    Gradient(std::size_t component, std::size_t direction)
        : component_(component), direction_(direction)
    {
        if (component >= n || direction >= n)
            throw std::invalid_argument("StokesElement::Gradient: "
                                        "the component and the direction "
                                        "must be ones of the velocity");
    }

    /// @brief Component a of the velocity
    constexpr std::size_t component() const noexcept
    { return component_; }

    /// @brief Coordinate x_b of the derivative
    constexpr std::size_t direction() const noexcept
    { return direction_; }

    ValueFlags flags() const noexcept override
    { return {.physical_gradients = true}; }

    std::size_t field(std::size_t num_fields) const noexcept override
    { return field_of(num_fields, component_); }

    void local_trace(const ElementValues<Basis, n>& values,
                     Eigen::MatrixX<Scalar>& trace) const override
    {
        // B_iq = ∂Φ_ia / ∂x_b (x_q) in the rows of every velocity field
        if (values.piola()) {
            const Eigen::MatrixX<Scalar>& mapped =
                values.velocity_gradients(component_, direction_);
            trace.setZero(first_row(values, n + 1), mapped.cols());
            trace.topRows(mapped.rows()) = mapped;
            return;
        }

        // B_iq = ∂N_i / ∂x_b (x_q) in the rows of the component
        const Eigen::MatrixX<Scalar>& derivatives = values.physical_gradients(
            field_of(values.num_fields(), component_))[direction_];
        trace.setZero(first_row(values, n + 1), derivatives.cols());
        trace.middleRows(first_row(values, component_), derivatives.rows()) =
            derivatives;
    }

private:
    /// @brief Component a of the velocity
    std::size_t component_;

    /// @brief Coordinate x_b of the derivative
    std::size_t direction_;
};

/**
 * @brief Trace of the divergence of the velocity of the Stokes problem, at
 *        which it is evaluated
 *
 * @details Its matrix B holds ∂_a N_i in physical space in the rows of each
 *          component a, or on a space whose velocity Piola maps the
 *          divergences of the mapped functions, exact to rounding, in the
 *          rows of every velocity field, and zeros in the rows of the
 *          pressure
 *
 * @tparam Basis Basis of the patch, TensorBSpline, TensorNURBS or
 *         THBSpline
 * @tparam n Dimension of the physical space, the number of parametric
 *         directions
 */
template<typename Basis, std::size_t n>
class StokesElement<Basis, n>::Divergence final : public Trace<Basis, n>
{
public:
    ValueFlags flags() const noexcept override
    { return {.physical_gradients = true}; }

    /// @brief Field of the first component of the velocity, as the
    ///        divergence reads all of them
    std::size_t field(std::size_t num_fields) const noexcept override
    { return field_of(num_fields, 0); }

    void local_trace(const ElementValues<Basis, n>& values,
                     Eigen::MatrixX<Scalar>& trace) const override
    {
        // B_iq = div Φ_i(x_q) in the rows of every velocity field
        if (values.piola()) {
            const Eigen::MatrixX<Scalar>& mapped =
                values.velocity_divergences();
            trace.setZero(first_row(values, n + 1), mapped.cols());
            trace.topRows(mapped.rows()) = mapped;
            return;
        }

        trace.setZero(first_row(values, n + 1), values.values().cols());

        // B_iq = ∂N_i / ∂x_a (x_q) in the rows of the component a
        for (std::size_t a = 0; a < n; ++a) {
            const Eigen::MatrixX<Scalar>& derivatives =
                values.physical_gradients(field_of(values.num_fields(), a))[a];
            trace.middleRows(first_row(values, a), derivatives.rows()) =
                derivatives;
        }
    }
};

} // namespace iguana

#endif // IGUANA_ELEMENT_STOKES_STOKES_TRACES_HPP
