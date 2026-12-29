/*
 * Copyright (c) 2026 Mario Caballero
 * SPDX-License-Identifier: MIT
 */

#ifndef IGUANA_GEOMETRY_MAPPING_DISK_HPP
#define IGUANA_GEOMETRY_MAPPING_DISK_HPP

#include <array>
#include <concepts>

#include <Eigen/Core>

#include "iguana/geometry/point_matrix.hpp"

namespace iguana
{

/**
 * @brief Closed-form map of the unit parameter square onto a disk, smooth
 *        inside and exact on the circle
 *
 *     x = c + R (X₁ s(X₂), X₂ s(X₁)),   X = 2ξ − 1,   s(t) = √(1 − t²/2)
 *
 * @details The elliptical grid map, whose lines of one parameter are
 *          ellipses. Each side of the square maps onto a quarter of the
 *          circle, and its corners onto the points at 45°, 135°, 225° and
 *          315°. There, and only there, the two tangents become parallel,
 *          so that the Jacobian vanishes, linearly in the distance to the
 *          corner, and a field mapped by J / det J grows as its inverse
 *
 * @tparam T Floating-point type
 */
template<std::floating_point T>
class MappingDisk
{
public:
    /**
     * @brief Constructs the map onto the disk of a centre and radius
     *
     * @param centre Centre c of the disk
     * @param radius Radius R of the disk
     *
     * @throws std::invalid_argument If the radius is not positive
     */
    MappingDisk(const Eigen::Vector2<T>& centre, T radius);

    /// @brief Centre c of the disk
    constexpr const Eigen::Vector2<T>& centre() const noexcept
    { return centre_; }

    /// @brief Radius R of the disk
    constexpr T radius() const noexcept
    { return radius_; }

    /**
     * @brief Positions of points in physical space
     *
     * @param points Parameters of the points, with size (num_points, 2)
     * @param positions Output of size (num_points, 2), resized when
     *        necessary
     *
     * @pre Every parameter lies in [0, 1]
     */
    void positions(const Eigen::MatrixX<T>& points,
                   PointMatrix<T, 2>& positions) const;

    /**
     * @brief Tangents of the map at points, its derivatives along each
     *        parametric direction, the columns of the Jacobian
     *
     * @param points Parameters of the points, with size (num_points, 2)
     * @param tangents Output with one buffer per direction, each of size
     *        (num_points, 2), resized when necessary
     *
     * @pre Every parameter lies in [0, 1]
     */
    void tangents(const Eigen::MatrixX<T>& points,
                  std::array<PointMatrix<T, 2>, 2>& tangents) const;

    /**
     * @brief Second derivatives of the map at points, along each pair of
     *        parametric directions
     *
     * @details They follow the order of TensorBSpline::hess_on_element():
     *          the pure pairs ξ₁ξ₁ and ξ₂ξ₂, then the mixed pair ξ₁ξ₂
     *
     * @param points Parameters of the points, with size (num_points, 2)
     * @param second_tangents Output with one buffer per pair, each of size
     *        (num_points, 2), resized when necessary
     *
     * @pre Every parameter lies in [0, 1]
     */
    void second_tangents(const Eigen::MatrixX<T>& points,
                         std::array<PointMatrix<T, 2>, 3>& second_tangents)
        const;

    /**
     * @brief Parameters of points in physical space, by the closed-form
     *        inverse of the map
     *
     * @details A point outside the disk, at ρ > 1 times the radius, gets
     *          ρ times the parameters X of its projection onto the circle,
     *          which lie outside the parameter square. Near a corner the
     *          inverse loses accuracy as the map degenerates, to about
     *          1e-11 in X at a distance of 1e-6
     *
     * @param positions Points in physical space, one per row
     * @param parameters Output of size (num_points, 2), resized when
     *        necessary
     */
    void invert(const PointMatrix<T, 2>& positions,
                PointMatrix<T, 2>& parameters) const;

private:
    /// @brief Centre c of the disk
    Eigen::Vector2<T> centre_;

    /// @brief Radius R of the disk
    T radius_;
};

} // namespace iguana

#endif // IGUANA_GEOMETRY_MAPPING_DISK_HPP
