/*
 * Copyright (c) 2026 Mario Caballero
 * SPDX-License-Identifier: MIT
 */

#include "grid_crossings.hpp"

#include <algorithm>
#include <cstddef>
#include <optional>
#include <utility>

#include "iguana/embedding/nurbs/axis_crossings.hpp"
#include "iguana/geometry/nurbs/bezier_points.hpp"
#include "iguana/utils/bernstein.hpp"
#include "iguana/utils/multi_index.hpp"

namespace iguana
{

namespace
{

/// @brief Point of an element of a curve at a parameter of [0, 1], from its
///        homogeneous Bezier points
template<std::floating_point T>
Eigen::Vector2<T> position_at(const Eigen::MatrixX<T>& points, T t)
{
    const T weight = de_casteljau<T>(points.col(2), t);

    return {de_casteljau<T>(points.col(0), t) / weight,
            de_casteljau<T>(points.col(1), t) / weight};
}

/**
 * @brief Parameters of [0, 1] at which an element of a curve splits: its
 *        ends and its crossings in increasing order, those closer than the
 *        tolerance to each other or to an end merged
 */
template<std::floating_point T>
std::vector<T> merged_splits(std::vector<T> crossings, T tolerance)
{
    std::ranges::sort(crossings);

    std::vector<T> splits{T{0}};

    for (const T t : crossings) {
        if (t - splits.back() > tolerance && t < 1 - tolerance)
            splits.push_back(t);
    }

    splits.push_back(T{1});

    return splits;
}

/**
 * @brief Index of the cell along an axis whose lines hold a coordinate,
 *        the last one for the end of the lines, or -1 outside them
 */
template<std::floating_point T>
int index_along(const std::vector<T>& values, T coordinate)
{
    if (coordinate < values.front() || coordinate > values.back())
        return -1;

    const auto after = std::ranges::upper_bound(values, coordinate);

    return std::min(static_cast<int>(after - values.begin()) - 1,
                    static_cast<int>(values.size()) - 2);
}

/**
 * @brief Parameters of [0, 1] at which an element of a curve splits, its
 *        ends and its crossings with the lines of a grid
 *
 * Only lines strictly inside the range of the Bezier points can be
 * crossed, and none along an axis on which the element lies. Crossings of
 * both axes at a vertex, or at an end of the element, fall a few roundings
 * apart, so those closer than the tolerance merge
 */
template<std::floating_point T>
std::vector<T> splits_of(const Eigen::MatrixX<T>& points,
                         const std::array<std::optional<T>, 2>& shared,
                         const std::array<std::vector<T>, 2>& lines,
                         T tolerance)
{
    std::vector<T> crossings;

    for (std::size_t axis = 0; axis < 2; ++axis) {
        if (shared[axis])
            continue;

        const Eigen::VectorX<T> coordinates =
            points.col(axis).cwiseQuotient(points.col(2));
        const auto lower =
            std::ranges::upper_bound(lines[axis], coordinates.minCoeff());
        const auto upper =
            std::ranges::lower_bound(lines[axis], coordinates.maxCoeff());

        for (auto line = lower; line < upper; ++line) {
            const std::vector<T> found =
                curve_crossings(points, axis, *line, tolerance);

            crossings.insert(crossings.end(), found.begin(), found.end());
        }
    }

    return merged_splits(std::move(crossings), tolerance);
}

/**
 * @brief Cell of a grid holding a piece of an element of a curve, or -1
 *        outside the grid
 *
 * Off a line, X - c W is a polynomial of degree p, so the piece meets the
 * lines around it at p points at most, each touch a double root, and the
 * mean of p + 1 distinct points inside it lies strictly inside its cell. A
 * piece lying on a line belongs to the cell opposite its normal sign
 * (y', -x'), whose component across the line follows from the
 * displacement along it
 *
 * @param points Homogeneous Bezier points of the element
 * @param start Parameter of [0, 1] at which the piece starts
 * @param end Parameter of [0, 1] at which the piece ends
 * @param sign Sign of the curve, which orients its normal
 * @param held Line on which the element lies along each axis, or -1
 * @param lines Coordinates of the lines of the grid along each axis
 */
template<std::floating_point T>
int holder(const Eigen::MatrixX<T>& points, T start, T end, int sign,
           const std::array<int, 2>& held,
           const std::array<std::vector<T>, 2>& lines)
{
    const Eigen::Index num_samples = points.rows();

    Eigen::Vector2<T> mean = Eigen::Vector2<T>::Zero();

    for (Eigen::Index sample = 1; sample <= num_samples; ++sample)
        mean += position_at<T>(
            points, start + (end - start) * static_cast<T>(sample)
                                / static_cast<T>(num_samples + 1));

    mean /= static_cast<T>(num_samples);

    const Eigen::Vector2<T> displacement =
        position_at<T>(points, end) - position_at<T>(points, start);

    std::array<int, 2> index{};
    std::array<int, 2> counts{};

    for (std::size_t axis = 0; axis < 2; ++axis) {
        const std::vector<T>& values = lines[axis];
        counts[axis] = static_cast<int>(values.size()) - 1;

        if (held[axis] >= 0) {
            // n_0 goes with the rise along the line and n_1 against the run
            const T across = axis == 0 ? displacement(1) : -displacement(0);

            index[axis] = static_cast<T>(sign) * across > T{0}
                              ? held[axis] - 1
                              : held[axis];
        } else {
            index[axis] = index_along(values, mean(axis));
        }

        if (index[axis] < 0 || index[axis] >= counts[axis])
            return -1;
    }

    return flatten(index, counts);
}

/**
 * @brief Parameters of [0, 1] at which an element of a curve splits, its
 *        ends and its crossings with the images of the knot lines of the
 *        map of a disk
 *
 * For the line X_axis = a, with U = X_axis − c_axis W the homogeneous
 * coordinate along the axis from the centre and V that across it, the
 * crossings are the sign changes of (2 − a²) U² + a² V² − R² a² (2 − a²) W²
 * where U has the sign of a, or those of U for a = 0
 */
template<std::floating_point T>
std::vector<T> disk_splits(const Eigen::MatrixX<T>& points,
                           const MappingDisk<T>& disk,
                           const std::array<std::vector<T>, 2>& lines,
                           T tolerance)
{
    const T radius = disk.radius();
    std::vector<T> crossings;

    for (std::size_t axis = 0; axis < 2; ++axis) {
        const Eigen::Index along = static_cast<Eigen::Index>(axis);
        const Eigen::VectorX<T> u =
            points.col(along) - disk.centre()(along) * points.col(2);
        const Eigen::VectorX<T> v =
            points.col(1 - along) - disk.centre()(1 - along) * points.col(2);
        const Eigen::VectorX<T> uu = bernstein_product(u, u);
        const Eigen::VectorX<T> vv = bernstein_product(v, v);
        const Eigen::VectorX<T> ww =
            bernstein_product<T>(points.col(2), points.col(2));

        for (const T line : lines[axis]) {
            const T a = 2 * line - 1;

            if (a == T{0}) {
                const std::vector<T> found = bernstein_crossings(u, tolerance);
                crossings.insert(crossings.end(), found.begin(), found.end());
                continue;
            }

            const T squared = a * a;
            const Eigen::VectorX<T> ellipse =
                (2 - squared) * uu + squared * vv
                - radius * radius * squared * (2 - squared) * ww;

            // The half of the ellipse the line maps onto
            for (const T t : bernstein_crossings(ellipse, tolerance)) {
                if ((de_casteljau(u, t) > T{0}) == (a > T{0}))
                    crossings.push_back(t);
            }
        }
    }

    return merged_splits(std::move(crossings), tolerance);
}

/**
 * @brief Cell of the parameter square of the map of a disk holding a piece
 *        of an element of a curve, or -1 outside it
 *
 * Each of the ellipses of the lines around the piece is a polynomial of
 * degree 2p, so the piece touches them at p points at most along each
 * axis, and the mean of the parameters of 2p + 1 points inside it lies
 * strictly inside its cell
 */
template<std::floating_point T>
int disk_holder(const Eigen::MatrixX<T>& points, T start, T end,
                const MappingDisk<T>& disk,
                const std::array<std::vector<T>, 2>& lines)
{
    const Eigen::Index num_samples = 2 * (points.rows() - 1) + 1;
    PointMatrix<T, 2> positions(num_samples, 2);

    for (Eigen::Index sample = 0; sample < num_samples; ++sample) {
        const T t = start + (end - start) * static_cast<T>(sample + 1)
                                / static_cast<T>(num_samples + 1);
        positions.row(sample) = position_at<T>(points, t).transpose();
    }

    PointMatrix<T, 2> parameters;
    disk.invert(positions, parameters);
    const Eigen::RowVector2<T> mean = parameters.colwise().mean();

    std::array<int, 2> index{};
    std::array<int, 2> counts{};

    for (std::size_t axis = 0; axis < 2; ++axis) {
        counts[axis] = static_cast<int>(lines[axis].size()) - 1;
        index[axis] = index_along(lines[axis],
                                  mean(static_cast<Eigen::Index>(axis)));

        if (index[axis] < 0)
            return -1;
    }

    return flatten(index, counts);
}

} // namespace

template<std::floating_point T>
std::vector<CurvePiece<T>> divide_curve(
    const Patch<TensorNURBS<T, 1>, 2>& curve, int element,
    const Eigen::MatrixX<T>& extraction,
    const std::array<std::vector<T>, 2>& lines, int sign, T tolerance)
{
    const BSpline<T>& bspline = curve.basis().bspline().axis(0);
    const int first = bspline.first_active(element);
    const int count = bspline.degree() + 1;

    const PointMatrix<T, 2> local =
        curve.coefficients().middleRows(first, count);

    // An element whose control points coincide has no length
    if ((local.rowwise() - local.row(0)).cwiseAbs().maxCoeff() == T{0})
        return {};

    // Homogeneous Bezier points (w b, w), one per row
    const Eigen::MatrixX<T> points = bezier_points(curve, element, extraction);

    // Coordinate the control points share along each axis, and the line
    // of the grid at it, or -1
    std::array<std::optional<T>, 2> shared;
    std::array<int, 2> held{-1, -1};

    for (std::size_t axis = 0; axis < 2; ++axis) {
        shared[axis] = shared_coordinate(curve, element, axis);

        if (!shared[axis])
            continue;

        const auto line = std::ranges::lower_bound(lines[axis], *shared[axis]);

        if (line != lines[axis].end() && *line == *shared[axis])
            held[axis] = static_cast<int>(line - lines[axis].begin());
    }

    const std::vector<T> splits = splits_of(points, shared, lines, tolerance);
    std::vector<CurvePiece<T>> pieces;

    for (std::size_t split = 0; split + 1 < splits.size(); ++split) {
        const T start = splits[split];
        const T end = splits[split + 1];
        const int cell = holder(points, start, end, sign, held, lines);

        if (cell >= 0)
            pieces.push_back({start, end, cell});
    }

    return pieces;
}

template<std::floating_point T>
std::vector<CurvePiece<T>> divide_curve(
    const Patch<TensorNURBS<T, 1>, 2>& curve, int element,
    const Eigen::MatrixX<T>& extraction, const MappingDisk<T>& disk,
    const std::array<std::vector<T>, 2>& lines, T tolerance)
{
    const BSpline<T>& bspline = curve.basis().bspline().axis(0);
    const int first = bspline.first_active(element);
    const int count = bspline.degree() + 1;

    const PointMatrix<T, 2> local =
        curve.coefficients().middleRows(first, count);

    // An element whose control points coincide has no length
    if ((local.rowwise() - local.row(0)).cwiseAbs().maxCoeff() == T{0})
        return {};

    // Homogeneous Bezier points (w b, w), one per row
    const Eigen::MatrixX<T> points = bezier_points(curve, element, extraction);
    const std::vector<T> splits = disk_splits(points, disk, lines, tolerance);
    std::vector<CurvePiece<T>> pieces;

    for (std::size_t split = 0; split + 1 < splits.size(); ++split) {
        const T start = splits[split];
        const T end = splits[split + 1];
        const int cell = disk_holder(points, start, end, disk, lines);

        if (cell >= 0)
            pieces.push_back({start, end, cell});
    }

    return pieces;
}

template std::vector<CurvePiece<double>> divide_curve(
    const Patch<TensorNURBS<double, 1>, 2>&, int, const Eigen::MatrixXd&,
    const std::array<std::vector<double>, 2>&, int, double);
template std::vector<CurvePiece<double>> divide_curve(
    const Patch<TensorNURBS<double, 1>, 2>&, int, const Eigen::MatrixXd&,
    const MappingDisk<double>&, const std::array<std::vector<double>, 2>&,
    double);

} // namespace iguana
