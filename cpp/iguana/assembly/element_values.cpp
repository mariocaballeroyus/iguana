/*
 * Copyright (c) 2026 Mario Caballero
 * SPDX-License-Identifier: MIT
 */

#include "element_values.hpp"

#include <array>
#include <cstddef>
#include <functional>
#include <stdexcept>
#include <vector>

#include <Eigen/LU>

#include "iguana/utils/multi_index.hpp"

namespace iguana
{

namespace
{

/// @brief Jacobian of a map at a point, its tangents as columns
template<typename Tangents, std::size_t n>
Eigen::Matrix<typename Tangents::Scalar, n, n> jacobian_at(
    const std::array<Tangents, n>& tangents, Eigen::Index point)
{
    Eigen::Matrix<typename Tangents::Scalar, n, n> jacobian;

    for (std::size_t direction = 0; direction < n; ++direction)
        jacobian.col(direction) = tangents[direction].row(point).transpose();

    return jacobian;
}

} // namespace

template<typename Basis, std::size_t n>
ElementValues<Basis, n>::ElementValues(const Patch<Basis, n>& patch,
                                       ValueFlags flags)
    : ElementValues(patch, patch.basis(), flags)
{
}

template<typename Basis, std::size_t n>
ElementValues<Basis, n>::ElementValues(const Patch<Basis, n>& patch,
                                       const Basis& basis, ValueFlags flags)
    : ElementValues(patch, std::vector{std::cref(basis)}, flags)
{
}

template<typename Basis, std::size_t n>
ElementValues<Basis, n>::ElementValues(
    const Patch<Basis, n>& patch,
    const std::vector<std::reference_wrapper<const Basis>>& bases,
    ValueFlags flags)
    : patch_(patch), flags_(flags), map_(patch.basis())
{
    if (bases.empty())
        throw std::invalid_argument("ElementValues: "
                                    "the values need at least one basis");

    // One element index locates the points in every basis, which share
    // their elements with the patch
    fields_.reserve(bases.size());

    for (const Basis& basis : bases) {
        if (!same_elements(basis.grid(), patch.basis().grid()))
            throw std::invalid_argument("ElementValues: "
                                        "every basis must have the elements "
                                        "of the patch");

        if (!map_field_ && basis == patch.basis())
            map_field_ = fields_.size();

        fields_.emplace_back(basis);
    }

    // J of a curve or surface is not square, so it has no inverse
    if constexpr (dim < n) {
        if (flags.physical_gradients || flags.physical_hessians) {
            throw std::invalid_argument("ElementValues: "
                                        "physical derivatives need a domain "
                                        "patch");
        }
    }
}

template<typename Basis, std::size_t n>
ElementValues<Basis, n>::ElementValues(const Patch<Basis, n>& patch,
                                       const MixedFunctionSpace<Basis>& space,
                                       ValueFlags flags)
    : ElementValues(patch, space.bases(), flags)
{
    piola_ = space.piola();

    // J of a curve or surface is not square, so it maps no velocity
    if constexpr (dim < n) {
        if (piola_)
            throw std::invalid_argument("ElementValues: "
                                        "a velocity mapped by Piola needs a "
                                        "domain patch");
    }
}

template<typename Basis, std::size_t n>
void ElementValues<Basis, n>::reinit(int element,
                                     const Eigen::MatrixX<Scalar>& points)
{
    using Map = Patch<Basis, n>;

    // Volume of the element in parameter space, the same in every basis
    const std::array<Scalar, dim> start =
        patch_.basis().grid().element_start(element);
    const std::array<Scalar, dim> end =
        patch_.basis().grid().element_end(element);
    Scalar volume = 1;

    for (std::size_t direction = 0; direction < dim; ++direction)
        volume *= end[direction] - start[direction];

    // The element and the points stay for a later shift
    element_ = element;
    points_ = points;

    for (Field& field : fields_) {
        evaluate(field, element, points);
        field.combinations.clear();
    }

    // A map in closed form gives its derivatives itself. Otherwise the
    // patch's own functions give them, which are those of a field when its
    // basis is the patch's
    if (!patch_.has_control_points()) {
        patch_.tangent_on_element(element, points, tangents_);

        if (second_derivatives())
            patch_.second_tangent_on_element(element, points,
                                             second_tangents_);
    }
    else {
        if (!map_field_)
            evaluate(map_, element, points);

        const Field& map = map_field_ ? fields_[*map_field_] : map_;
        patch_.tangent_on_element(map.actives, map.gradients, tangents_);

        if (second_derivatives())
            patch_.second_tangent_on_element(map.actives, map.hessians,
                                             second_tangents_);
    }

    Map::measure_on_element(tangents_, measures_);
    sizes_ = (volume * measures_).array().pow(1 / static_cast<Scalar>(dim));

    // The physical Hessians need the physical gradients, through the
    // curvature of the map
    if constexpr (dim == n) {
        for (Field& field : fields_) {
            if (flags_.physical_gradients || flags_.physical_hessians) {
                Map::physical_grad_on_element(tangents_, field.gradients,
                                              field.physical_gradients);
            }

            if (flags_.physical_hessians) {
                Map::physical_hess_on_element(tangents_, second_tangents_,
                                              field.physical_gradients,
                                              field.hessians,
                                              field.physical_hessians);
            }
        }

        if (piola_)
            map_velocity();
    }
}

template<typename Basis, std::size_t n>
void ElementValues<Basis, n>::shift(const Eigen::MatrixX<Scalar>& shifts,
                                    int order)
    requires std::same_as<Basis, TensorBSpline<Scalar, dim>>
             || std::same_as<Basis, THBSpline<Scalar, dim>>
{
    for (Field& field : fields_) {
        field.basis.taylor_on_element(element_, points_, shifts, order,
                                      field.values);
    }

    // The series gives the fields at the shifted points, where the map
    // takes them to the velocity and the pressure
    if constexpr (dim == n) {
        if (piola_) {
            const Eigen::MatrixX<Scalar> shifted = points_ + shifts;
            std::array<PointMatrix<Scalar, n>, dim> tangents;
            patch_.tangent_on_element(element_, shifted, tangents);
            map_values(tangents);
        }
    }
}

template<typename Basis, std::size_t n>
void ElementValues<Basis, n>::shift(
    const Eigen::MatrixX<Scalar>& shifts,
    const Eigen::MatrixX<Scalar>& weights,
    const std::vector<Eigen::MatrixX<Scalar>>& coupled, int order,
    ShiftCenter center)
    requires std::same_as<Basis, TensorBSpline<Scalar, dim>>
             || std::same_as<Basis, THBSpline<Scalar, dim>>
{
    // From the surrogate, the combinations add to the Taylor series of the
    // values and take the derivatives at the points themselves
    if (center == ShiftCenter::surrogate)
        shift(shifts, order);

    const Eigen::MatrixX<Scalar> at =
        center == ShiftCenter::surrogate
            ? points_
            : Eigen::MatrixX<Scalar>(points_ + shifts);
    Eigen::MatrixX<Scalar> combination;

    for (Field& field : fields_) {
        field.basis.combine_on_element(element_, at, weights, order,
                                       combination);
        field.values += combination;

        // The further combinations, apart from the values
        field.combinations.resize(coupled.size());

        for (std::size_t set = 0; set < coupled.size(); ++set) {
            field.basis.combine_on_element(element_, at, coupled[set],
                                           order, field.combinations[set]);
        }
    }
}

template<typename Basis, std::size_t n>
void ElementValues<Basis, n>::differentiate(std::size_t direction,
                                            int order)
    requires std::same_as<Basis, TensorBSpline<Scalar, dim>>
             || std::same_as<Basis, THBSpline<Scalar, dim>>
{
    // |J^-T e_k| is the measure of a knot line of the direction over that of
    // the patch, by Nanson's formula with the normal e_k
    Eigen::MatrixX<Scalar> normals =
        Eigen::MatrixX<Scalar>::Zero(points_.rows(), dim);
    normals.col(static_cast<Eigen::Index>(direction)).setOnes();

    Eigen::VectorX<Scalar> line_measures;
    Patch<Basis, n>::boundary_measure_on_element(tangents_, normals,
                                                 line_measures);

    // |J^-T e_k|^l, the same for every field
    const Eigen::VectorX<Scalar> scales =
        (line_measures.array() / measures_.array())
            .pow(static_cast<Scalar>(order));

    std::array<int, dim> orders{};
    orders[direction] = order;

    for (Field& field : fields_) {
        field.basis.deriv_on_element(element_, points_, orders,
                                     field.values);
        field.values *= scales.asDiagonal();
    }

    // The mapped velocity and pressure follow the derivatives, and the
    // divergence takes one more derivative of each velocity field along its
    // own direction
    if constexpr (dim == n) {
        if (piola_) {
            map_values(tangents_);

            const Eigen::Index num_points = points_.rows();
            Eigen::ArrayX<Scalar> factors(num_points);

            for (Eigen::Index point = 0; point < num_points; ++point)
                factors(point) =
                    scales(point) / jacobian_at(tangents_, point).determinant();

            velocity_divergences_.resize(velocity_values_[0].rows(),
                                         num_points);
            Eigen::MatrixX<Scalar> derivatives;
            Eigen::Index row = 0;

            for (std::size_t a = 0; a < n; ++a) {
                std::array<int, dim> divergence_orders = orders;
                ++divergence_orders[a];
                fields_[a].basis.deriv_on_element(element_, points_,
                                                  divergence_orders,
                                                  derivatives);

                velocity_divergences_.middleRows(row, derivatives.rows()) =
                    derivatives * factors.matrix().asDiagonal();
                row += derivatives.rows();
            }
        }
    }
}

template<typename Basis, std::size_t n>
void ElementValues<Basis, n>::differentiate(
    const std::vector<std::array<int, dim>>& orders)
    requires std::same_as<Basis, TensorBSpline<Scalar, dim>>
             || std::same_as<Basis, THBSpline<Scalar, dim>>
{
    for (std::size_t index = 0; index < fields_.size(); ++index) {
        Field& field = fields_[index];
        field.basis.deriv_on_element(element_, points_, orders[index],
                                     field.values);

        // J_kk^(−a_k) per direction, with the sign of J_kk
        Eigen::ArrayX<Scalar> scales =
            Eigen::ArrayX<Scalar>::Ones(points_.rows());

        for (std::size_t direction = 0; direction < dim; ++direction) {
            const Eigen::Index k = static_cast<Eigen::Index>(direction);
            const Scalar order = static_cast<Scalar>(orders[index][direction]);
            scales *= tangents_[direction].col(k).array().inverse().pow(order);
        }

        field.values *= scales.matrix().asDiagonal();
    }
}

template<typename Basis, std::size_t n>
void ElementValues<Basis, n>::evaluate(Field& field, int element,
                                       const Eigen::MatrixX<Scalar>& points)
{
    field.basis.active_on_element(element, field.actives);

    // One evaluation gives the second derivatives with the first
    if (second_derivatives()) {
        field.basis.hess_on_element(element, points, field.values,
                                    field.gradients, field.hessians);
    } else {
        field.basis.grad_on_element(element, points, field.values,
                                    field.gradients);
    }
}

template<typename Basis, std::size_t n>
void ElementValues<Basis, n>::map_values(
    const std::array<PointMatrix<Scalar, n>, dim>& tangents)
    requires (dim == n)
{
    const Eigen::Index num_points = points_.rows();
    Eigen::Index num_velocity = 0;

    for (std::size_t field = 0; field < n; ++field)
        num_velocity += fields_[field].values.rows();

    for (std::size_t c = 0; c < n; ++c)
        velocity_values_[c].resize(num_velocity, num_points);

    pressure_values_.resize(fields_[n].values.rows(), num_points);

    for (Eigen::Index point = 0; point < num_points; ++point) {
        const Eigen::Matrix<Scalar, n, n> jacobian =
            jacobian_at(tangents, point);
        const Scalar determinant = jacobian.determinant();
        const Eigen::Matrix<Scalar, n, n> piola = jacobian / determinant;

        // The functions of the velocity fields, field after field
        Eigen::Index row = 0;

        for (std::size_t a = 0; a < n; ++a) {
            const Eigen::MatrixX<Scalar>& values = fields_[a].values;
            const Eigen::Index rows = values.rows();

            for (std::size_t c = 0; c < n; ++c)
                velocity_values_[c].block(row, point, rows, 1) =
                    piola(c, a) * values.col(point);

            row += rows;
        }

        pressure_values_.col(point) =
            fields_[n].values.col(point) / determinant;
    }
}

template<typename Basis, std::size_t n>
void ElementValues<Basis, n>::map_velocity() requires (dim == n)
{
    map_values(tangents_);

    const bool gradients =
        flags_.physical_gradients || flags_.physical_hessians;
    const Eigen::Index num_points = points_.rows();
    const Eigen::Index num_velocity = velocity_values_[0].rows();

    if (gradients) {
        for (std::size_t c = 0; c < n; ++c) {
            for (std::size_t m = 0; m < n; ++m)
                velocity_gradients_[c][m].resize(num_velocity, num_points);
        }
    }

    velocity_divergences_.resize(num_velocity, num_points);

    for (Eigen::Index point = 0; point < num_points; ++point) {
        const Eigen::Matrix<Scalar, n, n> jacobian =
            jacobian_at(tangents_, point);
        const Scalar determinant = jacobian.determinant();
        const Eigen::Matrix<Scalar, n, n> inverse = jacobian.inverse();
        const Eigen::Matrix<Scalar, n, n> piola = jacobian / determinant;

        // ∂_b T from ∂_b J, whose column a is ∂²x / ∂ξ_a ∂ξ_b
        std::array<Eigen::Matrix<Scalar, n, n>, n> piola_derivs;

        if (gradients) {
            for (std::size_t b = 0; b < n; ++b) {
                Eigen::Matrix<Scalar, n, n> jacobian_deriv;

                for (std::size_t a = 0; a < n; ++a)
                    jacobian_deriv.col(a) =
                        second_tangents_[pair_index<n>(a, b)].row(point)
                            .transpose();

                const Scalar determinant_deriv =
                    determinant * (inverse * jacobian_deriv).trace();
                piola_derivs[b] =
                    jacobian_deriv / determinant
                    - jacobian * determinant_deriv
                          / (determinant * determinant);
            }
        }

        // The functions of the velocity fields, field after field
        Eigen::Index row = 0;

        for (std::size_t a = 0; a < n; ++a) {
            const Field& field = fields_[a];
            const Eigen::Index rows = field.values.rows();

            velocity_divergences_.block(row, point, rows, 1) =
                field.gradients[a].col(point) / determinant;

            if (gradients) {
                for (std::size_t c = 0; c < n; ++c) {
                    for (std::size_t m = 0; m < n; ++m) {
                        auto derivative = velocity_gradients_[c][m].block(
                            row, point, rows, 1);
                        derivative.setZero();

                        for (std::size_t b = 0; b < n; ++b)
                            derivative +=
                                inverse(b, m)
                                * (piola_derivs[b](c, a)
                                       * field.values.col(point)
                                   + piola(c, a)
                                         * field.gradients[b].col(point));
                    }
                }
            }

            row += rows;
        }
    }
}

template class ElementValues<TensorBSpline<double, 1>, 2>;
template class ElementValues<TensorBSpline<double, 1>, 3>;
template class ElementValues<TensorBSpline<double, 2>, 2>;
template class ElementValues<TensorBSpline<double, 2>, 3>;
template class ElementValues<TensorBSpline<double, 3>, 3>;
template class ElementValues<TensorNURBS<double, 1>, 2>;
template class ElementValues<TensorNURBS<double, 1>, 3>;
template class ElementValues<TensorNURBS<double, 2>, 2>;
template class ElementValues<TensorNURBS<double, 2>, 3>;
template class ElementValues<TensorNURBS<double, 3>, 3>;
template class ElementValues<THBSpline<double, 2>, 2>;
template class ElementValues<THBSpline<double, 2>, 3>;
template class ElementValues<THBSpline<double, 3>, 3>;

} // namespace iguana
