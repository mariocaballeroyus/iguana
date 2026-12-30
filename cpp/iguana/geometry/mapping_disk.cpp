/*
 * Copyright (c) 2026 Mario Caballero
 * SPDX-License-Identifier: MIT
 */

#include "mapping_disk.hpp"

#include <algorithm>
#include <cmath>
#include <numbers>
#include <stdexcept>

namespace iguana
{

namespace
{

/// @brief Stretch s(t) = √(1 − t²/2) of the map and its derivatives
template<std::floating_point T>
struct Stretch
{
    /// @brief Value s(t)
    T value;

    /// @brief First derivative s'(t) = −t / (2 s)
    T first;

    /// @brief Second derivative s''(t) = −1 / (2 s³)
    T second;
};

template<std::floating_point T>
Stretch<T> stretch(T t)
{
    const T s = std::sqrt(1 - t * t / 2);

    return {s, -t / (2 * s), -1 / (2 * s * s * s)};
}

} // namespace

template<std::floating_point T>
MappingDisk<T>::MappingDisk(const Eigen::Vector2<T>& centre, T radius)
    : centre_(centre), radius_(radius)
{
    if (!(radius > 0))
        throw std::invalid_argument("MappingDisk: "
                                    "the radius must be positive");
}

template<std::floating_point T>
void MappingDisk<T>::positions(const Eigen::MatrixX<T>& points,
                               PointMatrix<T, 2>& positions) const
{
    positions.resize(points.rows(), 2);

    for (Eigen::Index point = 0; point < points.rows(); ++point) {
        const T x1 = 2 * points(point, 0) - 1;
        const T x2 = 2 * points(point, 1) - 1;

        positions(point, 0) = centre_(0) + radius_ * x1 * stretch(x2).value;
        positions(point, 1) = centre_(1) + radius_ * x2 * stretch(x1).value;
    }
}

template<std::floating_point T>
void MappingDisk<T>::tangents(const Eigen::MatrixX<T>& points,
                              std::array<PointMatrix<T, 2>, 2>& tangents)
    const
{
    for (PointMatrix<T, 2>& tangent : tangents)
        tangent.resize(points.rows(), 2);

    // dX/dξ = 2 along each direction
    const T scale = 2 * radius_;

    for (Eigen::Index point = 0; point < points.rows(); ++point) {
        const T x1 = 2 * points(point, 0) - 1;
        const T x2 = 2 * points(point, 1) - 1;
        const Stretch<T> s1 = stretch(x1);
        const Stretch<T> s2 = stretch(x2);

        tangents[0](point, 0) = scale * s2.value;
        tangents[0](point, 1) = scale * x2 * s1.first;
        tangents[1](point, 0) = scale * x1 * s2.first;
        tangents[1](point, 1) = scale * s1.value;
    }
}

template<std::floating_point T>
void MappingDisk<T>::second_tangents(
    const Eigen::MatrixX<T>& points,
    std::array<PointMatrix<T, 2>, 3>& second_tangents) const
{
    for (PointMatrix<T, 2>& second_tangent : second_tangents)
        second_tangent.resize(points.rows(), 2);

    const T scale = 4 * radius_;

    for (Eigen::Index point = 0; point < points.rows(); ++point) {
        const T x1 = 2 * points(point, 0) - 1;
        const T x2 = 2 * points(point, 1) - 1;
        const Stretch<T> s1 = stretch(x1);
        const Stretch<T> s2 = stretch(x2);

        // ξ₁ξ₁, ξ₂ξ₂, then ξ₁ξ₂
        second_tangents[0](point, 0) = 0;
        second_tangents[0](point, 1) = scale * x2 * s1.second;
        second_tangents[1](point, 0) = scale * x1 * s2.second;
        second_tangents[1](point, 1) = 0;
        second_tangents[2](point, 0) = scale * s2.first;
        second_tangents[2](point, 1) = scale * s1.first;
    }
}

template<std::floating_point T>
void MappingDisk<T>::invert(const PointMatrix<T, 2>& positions,
                            PointMatrix<T, 2>& parameters) const
{
    constexpr T root2 = std::numbers::sqrt2_v<T>;

    // The radicands vanish only at the corners, where rounding may leave
    // them slightly negative
    const auto root = [](T value) { return std::sqrt(std::max(value, T{})); };

    parameters.resize(positions.rows(), 2);

    for (Eigen::Index point = 0; point < positions.rows(); ++point) {
        // Relative to the unit disk, and projected onto the circle from
        // outside, so that the positions may be inverted in place
        Eigen::Vector2<T> unit =
            (positions.row(point).transpose() - centre_) / radius_;
        const T scale = std::max(unit.norm(), T{1});
        unit /= scale;

        const T a = unit(0);
        const T b = unit(1);
        const T x1 = (root(2 + a * a - b * b + 2 * root2 * a)
                      - root(2 + a * a - b * b - 2 * root2 * a)) / 2;
        const T x2 = (root(2 - a * a + b * b + 2 * root2 * b)
                      - root(2 - a * a + b * b - 2 * root2 * b)) / 2;

        parameters(point, 0) = (scale * x1 + 1) / 2;
        parameters(point, 1) = (scale * x2 + 1) / 2;
    }
}

template class MappingDisk<double>;

} // namespace iguana
