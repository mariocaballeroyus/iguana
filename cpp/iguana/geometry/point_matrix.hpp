/*
 * Copyright (c) 2026 Mario Caballero
 * SPDX-License-Identifier: MIT
 */

#ifndef IGUANA_GEOMETRY_POINT_MATRIX_HPP
#define IGUANA_GEOMETRY_POINT_MATRIX_HPP

#include <concepts>
#include <cstddef>

#include <Eigen/Core>

namespace iguana
{

/**
 * @brief Matrix of points in physical space, one per row. The storage is
 *        row-major, so that a point is contiguous
 *
 * @tparam T Floating-point type of the coordinates
 * @tparam n Dimension of the physical space
 */
template<std::floating_point T, std::size_t n>
using PointMatrix = Eigen::Matrix<T, Eigen::Dynamic, n, Eigen::RowMajor>;

} // namespace iguana

#endif // IGUANA_GEOMETRY_POINT_MATRIX_HPP
